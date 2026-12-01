"""Kiểm thử tích hợp end-to-end: server.py (REST /api/agent/voice) + Harness + ASGITransport + Store SQLite thật."""
import json
import uuid

from fastapi.testclient import TestClient

import server
from ai_service.harness import rest_adapter
from ai_service.llm.client import LLMClient


class ScriptedLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def complete(self, messages, **kwargs):
        self.calls.append(messages)
        if not self.responses:
            raise AssertionError("ScriptedLLM hết câu trả lời.")
        return self.responses.pop(0)


def _tool(name, **arguments):
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


def test_llm_client_gguf_and_openai_detection(monkeypatch):
    for k in ("LLM_BASE_URL", "LLM_MODEL", "LLM_GGUF_PATH", "LLM_GGUF_REPO", "LLM_GGUF_FILE", "LLM_BACKEND"):
        monkeypatch.delenv(k, raising=False)
    assert LLMClient.is_configured() is False

    monkeypatch.setenv("LLM_GGUF_REPO", "user/voice-shopping-qwen-gguf")
    monkeypatch.setenv("LLM_GGUF_FILE", "voice-shopping-qwen-q4_k_m.gguf")
    assert LLMClient.is_configured() is True
    client = LLMClient()
    assert client._use_llamacpp() is True

    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "voice-shopping-qwen")
    client2 = LLMClient()
    assert client2._use_llamacpp() is False


def test_rest_end_to_end_search_self_correct_clarify_cart_pin(monkeypatch):
    rest_adapter.reset_sessions()
    session_id = f"e2e-{uuid.uuid4().hex[:8]}"

    # Tắt TTS mạng khi chạy pytest offline.
    monkeypatch.setattr(server, "synthesize_to_result", lambda req: (_ for _ in ()).throw(RuntimeError("offline")))

    # Tìm 1 sản phẩm giày Nike thật từ Store để test add/clarify/checkout chuẩn ID thật.
    with TestClient(server.app) as client:
        res_seed = client.post("/api/v1/products/search", json={"brand": "Nike", "category": "Giày sneaker", "limit": 3})
        assert res_seed.status_code == 200
        nike = res_seed.json()["items"][0]
        nike_id = nike["product_id"]
        chosen_variants = {k: vals[0] for k, vals in nike["variants"].items()}

        scripted = ScriptedLLM([
            # Turn 1: Tự sửa lỗi hãng ASR ("Nai" -> RapidFuzz gợi ý Nike -> gọi lại Nike)
            _tool("search_products", brand="Nai", category="Giày sneaker"),
            _tool("search_products", brand="Nike", category="Giày sneaker"),
            # Turn 2: Thêm giỏ thiếu biến thể -> Guardrail CLARIFY trả clarify chips
            _tool("manage_cart", action="add", product_id=nike_id, quantity=1),
            # Turn 3: Bổ sung đủ biến thể -> thêm vào giỏ SQLite thật
            _tool("manage_cart", action="add", product_id=nike_id, quantity=1, variants=chosen_variants),
            # Turn 4: Áp voucher tốt nhất
            _tool("apply_vouchers", auto_best=True),
            # Turn 5: Chuẩn bị checkout COD -> REQUIRE_PIN (không tự đặt đơn)
            _tool("prepare_checkout", payment_method="COD", shipping_method="Nhanh"),
        ])

        monkeypatch.setattr(
            server,
            "run_agent_turn",
            lambda sid, raw, norm, info: rest_adapter.run_harness_turn(
                server.app, sid, raw, norm, info, llm=scripted,
            ),
        )

        # Turn 1: Self-correction
        r1 = client.post("/api/agent/voice", data={"session_id": session_id, "text": "tìm giày Nai dưới 3 củ"})
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["status"] == "done" and b1["expect_reply"] is False
        assert b1["ui_payload"]["type"] == "products" and len(b1["ui_payload"]["products"]) > 0
        assert any(s["stage"] == "SELF_CORRECTION" for s in b1["harness_logs"])

        # Turn 2: Missing variants -> CLARIFY + clarify_options
        r2 = client.post("/api/agent/voice", data={"session_id": session_id, "text": "thêm đôi số 1 vào giỏ"})
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["status"] == "clarify" and b2["expect_reply"] is True
        assert b2["ui_payload"]["type"] == "clarify"
        assert b2["ui_payload"]["product_id"] == nike_id
        assert len(b2["ui_payload"]["missing_variants"]) >= 1
        assert b2["refresh_cart"] is False

        # Turn 3: Provide variants -> added to real SQLite cart
        v_text = " ".join(f"{k} {v}" for k, v in chosen_variants.items())
        r3 = client.post("/api/agent/voice", data={"session_id": session_id, "text": f"lấy {v_text}"})
        assert r3.status_code == 200
        b3 = r3.json()
        assert b3["status"] == "done" and b3["refresh_cart"] is True

        # Turn 4: Apply best voucher
        r4 = client.post("/api/agent/voice", data={"session_id": session_id, "text": "áp mã tốt nhất cho giỏ"})
        assert r4.status_code == 200
        assert r4.json()["refresh_cart"] is True

        # Turn 5: Prepare checkout -> require_pin=True, checkout_data có checkout_session_id
        r5 = client.post("/api/agent/voice", data={"session_id": session_id, "text": "thanh toán COD giao nhanh"})
        assert r5.status_code == 200
        b5 = r5.json()
        assert b5["status"] == "require_pin"
        assert b5["require_pin"] is True
        assert b5["checkout_data"] and b5["checkout_data"]["checkout_session_id"]

        # Turn 6 (Secure Handoff): Frontend gửi PIN trực tiếp sang Store (không đi qua LLM)
        chk_id = b5["checkout_data"]["checkout_session_id"]
        pin_res = client.post(
            "/api/v1/orders/checkout/confirm-pin",
            json={"session_id": session_id, "checkout_session_id": chk_id, "pin_code": "123456"},
        )
        assert pin_res.status_code == 200
        assert pin_res.json()["status"] == "confirmed"
        assert pin_res.json()["order"]["order_id"]


def test_asr_low_logprob_threshold_calibrated_at_minus_0_50():
    rest_adapter.reset_sessions()
    session_id = f"asr-{uuid.uuid4().hex[:8]}"
    scripted = ScriptedLLM([])  # Không được gọi LLM nếu ASR < -0.50!

    res = rest_adapter.run_harness_turn(
        server.app,
        session_id,
        "nhiễu quá",
        "nhiễu quá",
        {"source": "audio", "avg_logprob": -0.55, "no_speech_prob": 0.1, "latency_ms": 120, "applied_normalizations": []},
        llm=scripted,
    )
    assert res["status"] == "clarify"
    assert res["expect_reply"] is True
    assert scripted.calls == []
