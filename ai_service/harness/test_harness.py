"""Kiểm tra hành vi và tác dụng phụ bằng Store/model giả, không cần GPU/API key."""
import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from ai_service.harness.loop import Harness
from ai_service.harness.state_manager import StateManager
from ai_service.harness.store_client import StoreClient, StoreContractError
from ai_service.llm.client import parse_output
from ai_service.llm.prompt_loader import load_tools
from data_pipeline.llm_data.eval_llm import make_report, score_output
from data_pipeline.llm_data.gen_llm_dataset import load_config, split_samples, validate_sample
from shared.endpoints import SESSION_ID_HEADER, TOOL_ENDPOINT_MAP
from shared.schemas import (
    ASRResult, CartItem, CartState, CatalogSummary, ManageCartResponse,
    ManageOrdersResponse, OrderInfo, OrderStatus, PendingAction, PrepareCheckoutResponse,
    ProductInfoResponse, ProductItem, SearchProductsResponse, TOOL_ARGS_SCHEMA_MAP,
    ToolCallPayload,
)


def product():
    return ProductItem(product_id="TIKI_TEST", name="Giày Nike", brand="Nike", category="Giày sneaker",
                       price=500000, rating=4.5, location="Hà Nội", thumbnail_url="https://example.test/a.png",
                       variants={"color": ["Đen", "Trắng"], "size": ["40", "41"]})


def cart():
    p = product()
    return CartState(items=[CartItem(product_id=p.product_id, name=p.name, brand=p.brand,
                                     unit_price=p.price, quantity=1, selected_variants={"color": "Đen", "size": "40"},
                                     subtotal=p.price)], subtotal=p.price, final_total=p.price)


def order():
    return OrderInfo(order_id="ORDER_TEST", items=cart().items, subtotal=500000, final_total=500000,
                     payment_method="COD", shipping_address="Nhà", shipping_method="Nhanh", status=OrderStatus.CONFIRMED)


def tool(name, **arguments):
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


class FakeLLM:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.messages = []

    async def complete(self, messages):
        self.messages.append(list(messages))
        return next(self.outputs)


class FakeStore:
    def __init__(self, *, suggestions=False, broken_checkout=False):
        self.calls = []
        self.cart = cart()
        self.suggestions = suggestions
        self.broken_checkout = broken_checkout

    async def call(self, name, arguments, session_id):
        self.calls.append((name, dict(arguments), session_id))
        if name == "get_product_info":
            if arguments["product_id"] != "TIKI_TEST":
                request = httpx.Request("POST", "https://store.test/info")
                raise httpx.HTTPStatusError("missing", request=request, response=httpx.Response(404, request=request))
            return ProductInfoResponse(product=product())
        if name == "search_products":
            if self.suggestions and arguments.get("brand") != "Nike":
                return SearchProductsResponse(suggested_brands=["Nike"], hint="brand_mismatch")
            return SearchProductsResponse(items=[product()], total_found=1, applied_filters=arguments)
        if name == "manage_cart":
            return ManageCartResponse(cart=self.cart, message="Đã cập nhật giỏ")
        if name == "prepare_checkout":
            return PrepareCheckoutResponse(checkout_session_id="CHECKOUT_TEST", payment_method="COD",
                                           requires_pin_confirm=not self.broken_checkout, message="Chờ PIN")
        if name == "manage_orders":
            return ManageOrdersResponse(order=order(), message="Đã xử lý đơn")
        raise AssertionError(name)


def engine(outputs, **store_kwargs):
    return Harness(FakeLLM(outputs), FakeStore(**store_kwargs), StateManager())


def run(harness, text="mua hàng", **kwargs):
    return asyncio.run(harness.run("test", text, **kwargs))


def test_registry_matches_shared_schemas():
    registry = {row["function"]["name"]: row["function"]["parameters"] for row in load_tools()}
    assert set(registry) == set(TOOL_ARGS_SCHEMA_MAP)
    for name, schema in TOOL_ARGS_SCHEMA_MAP.items():
        generated = schema.model_json_schema()
        assert set(registry[name]["properties"]) == set(generated["properties"])
        assert registry[name].get("required", []) == generated.get("required", [])
        assert registry[name]["additionalProperties"] is False


@pytest.mark.parametrize("raw", ['{"name":', '[1,2]', '{"reply":"hi"}', ''])
def test_invalid_model_json_is_not_plain_text(raw):
    with pytest.raises(ValueError):
        parse_output(raw)


def test_asr_low_confidence_never_calls_model_or_store():
    h = engine([])
    result = run(h, asr=ASRResult(raw_text="mua", normalized_text="mua", avg_logprob=-4))
    assert result.status == "clarify"
    assert not h.llm.messages and not h.store.calls


def test_repair_malformed_json_then_search():
    h = engine(['{"name":', tool("search_products", brand="Nike")])
    result = run(h)
    assert result.status == "done"
    assert any(step.stage == "SELF_CORRECTION" for step in result.steps)
    assert len(h.llm.messages) == 2


def test_fuzzy_brand_feedback_is_retried():
    h = engine([tool("search_products", brand="Nai"), tool("search_products", brand="Nike")], suggestions=True)
    result = run(h)
    assert result.status == "done"
    assert "Nike" in h.llm.messages[1][-1]["content"]
    assert h.states.get("test").last_viewed_products[0].product_id == "TIKI_TEST"


def test_missing_variants_asks_all_fields_without_mutation():
    h = engine([tool("manage_cart", action="add", product_id="TIKI_TEST")])
    result = run(h)
    assert result.status == "clarify"
    assert "color" in result.reply_text and "size" in result.reply_text
    assert all(name != "manage_cart" for name, _, _ in h.store.calls)


def test_follow_up_resumes_pending_variant_action():
    h = engine([tool("manage_cart", action="add", product_id="TIKI_TEST"),
                tool("manage_cart", action="add", product_id="TIKI_TEST", variants={"color": "Đen", "size": "41"})])
    assert run(h).status == "clarify"
    assert run(h, "đen size 41").status == "done"
    assert h.states.get("test").pending_action is None
    assert any('pending_action' in m["content"] for m in h.llm.messages[1] if m["role"] == "system")


def test_quantity_update_preserves_existing_variants():
    h = engine([tool("manage_cart", action="update", product_id="TIKI_TEST", quantity=2)])
    assert run(h).status == "done"
    args = [args for name, args, _ in h.store.calls if name == "manage_cart" and args["action"] == "update"][0]
    assert args["variants"] == {"color": "Đen", "size": "40"}


def test_hallucinated_id_never_reaches_mutating_tool():
    h = engine([tool("manage_cart", action="add", product_id="TIKI_FAKE")] * 3)
    assert run(h).status == "max_steps_reached"
    assert all(name == "get_product_info" for name, _, _ in h.store.calls)


def test_sort_only_inherits_filters_and_sessions_are_isolated():
    h = engine([tool("search_products", sort_by="price_asc")])
    h.states.get("test").active_filters = {"brand": "Nike", "max_price": 900000}
    run(h)
    args = h.store.calls[-1][1]
    assert args["brand"] == "Nike" and args["max_price"] == 900000
    assert h.states.get("other").active_filters == {}


def test_checkout_prepares_once_then_requires_pin_even_after_yes():
    h = engine([tool("prepare_checkout", payment_method="COD")])
    h.states.get("test").default_address = "Nhà"
    events = []

    async def emit(event):
        events.append(event)

    result = run(h, emit=emit)
    assert result.status == "require_pin_confirm"
    assert any(e.event_type.value == "REQUIRE_PIN_CONFIRM" and e.payload["checkout_session_id"] == "CHECKOUT_TEST" for e in events)
    assert run(h, "đồng ý").status == "require_pin_confirm"
    assert sum(name == "prepare_checkout" for name, _, _ in h.store.calls) == 1
    assert all("confirm-pin" not in name for name, _, _ in h.store.calls)


def test_invalid_checkout_handoff_does_not_retry_prepare():
    h = engine([tool("prepare_checkout", payment_method="COD")], broken_checkout=True)
    h.states.get("test").default_address = "Nhà"
    result = run(h)
    assert result.status != "require_pin_confirm"
    assert sum(name == "prepare_checkout" for name, _, _ in h.store.calls) == 1


def test_cancel_needs_confirmation_and_does_not_repeat():
    h = engine([tool("manage_orders", action="cancel", order_id="ORDER_TEST", cancel_reason="Đổi ý")])
    assert run(h).status == "require_cancel_confirm"
    assert not any(args.get("action") == "cancel" for _, args, _ in h.store.calls)
    assert run(h, "đồng ý").status == "done"
    run(h, "đồng ý")
    assert sum(args.get("action") == "cancel" for _, args, _ in h.store.calls) == 1


def test_expired_confirmation_does_not_cancel():
    h = engine([])
    h.states.get("test").pending_action = PendingAction(
        tool_call=ToolCallPayload(name="manage_orders", arguments={"action": "cancel", "order_id": "ORDER_TEST", "cancel_reason": "Đổi ý"}),
        summary_text="xác nhận?", created_at=datetime.now(timezone.utc) - timedelta(hours=1),
    )
    run(h, "đồng ý")
    assert not h.store.calls


def test_model_cannot_supply_confirmation_argument():
    h = engine([tool("manage_orders", action="cancel", order_id="ORDER_TEST", cancel_reason="Đổi ý", confirmed=True)] * 3)
    assert run(h).status == "max_steps_reached"
    assert not h.store.calls


def test_store_contract_error_is_not_retried_after_mutation():
    count = 0

    def handler(request):
        nonlocal count
        count += 1
        return httpx.Response(200, json={"cart": "invalid"})

    async def check():
        store = StoreClient(transport=httpx.MockTransport(handler))
        store.base_url = "https://store.test"
        try:
            with pytest.raises(StoreContractError):
                await store.call("manage_cart", {"action": "add", "product_id": "TIKI_TEST"}, "s")
        finally:
            await store.close()

    asyncio.run(check())
    assert count == 1


def test_harness_stops_on_invalid_mutating_response():
    class BrokenStore(FakeStore):
        async def call(self, name, arguments, session_id):
            if name == "manage_cart" and arguments.get("action") == "add":
                self.calls.append((name, dict(arguments), session_id))
                raise StoreContractError("malformed response after write")
            return await super().call(name, arguments, session_id)

    h = engine([tool("manage_cart", action="add", product_id="TIKI_TEST", variants={"color": "Đen", "size": "40"})])
    h.store = BrokenStore()
    result = run(h)
    assert result.status == "done"
    assert len(h.llm.messages) == 1
    assert sum(name == "manage_cart" for name, _, _ in h.store.calls) == 1


def test_uncertain_asr_cannot_unlock_pending_cancel():
    h = engine([])
    h.states.get("test").pending_action = PendingAction(
        tool_call=ToolCallPayload(name="manage_orders", arguments={"action": "cancel", "order_id": "ORDER_TEST", "cancel_reason": "Đổi ý"}),
        summary_text="xác nhận?",
    )
    result = run(h, "đồng ý", asr=ASRResult(raw_text="đồng ý", normalized_text="đồng ý", avg_logprob=-4))
    assert result.status == "clarify"
    assert not h.store.calls


def test_http_store_path_header_and_schema():
    def handler(request):
        assert request.url.path == TOOL_ENDPOINT_MAP["search_products"]
        assert request.headers[SESSION_ID_HEADER] == "session-123"
        return httpx.Response(200, json=SearchProductsResponse(items=[product()], total_found=1).model_dump(mode="json"))

    async def check():
        store = StoreClient(transport=httpx.MockTransport(handler))
        store.base_url = "https://store.test"
        try:
            result = await store.call("search_products", {"brand": "Nike"}, "session-123")
            assert result.items[0].product_id == "TIKI_TEST"
        finally:
            await store.close()

    asyncio.run(check())


def sample():
    return {"scenario_id": "search_1", "session_state": {}, "messages": [
        {"role": "user", "content": "Tìm Nike"},
        {"role": "assistant", "content": tool("search_products", brand="Nike")},
    ], "expected": {"tool_call": {"name": "search_products", "arguments": {"brand": "Nike"}},
                    "slots": {"brand": "Nike"}, "guardrail": "EXECUTE", "correction": None}}


def catalog():
    return CatalogSummary(categories=["Giày sneaker"], brands=["Nike"], locations=["Hà Nội"],
                          variant_templates={}, vouchers=[], sample_products=[product().model_dump()])


def test_dataset_rejects_hallucinated_target():
    row = sample()
    row["messages"][-1]["content"] = tool("get_product_info", product_id="FAKE")
    row["expected"]["tool_call"] = {"name": "get_product_info", "arguments": {"product_id": "FAKE"}}
    with pytest.raises(ValueError, match="product_id"):
        validate_sample(row, catalog())


def test_group_split_has_no_leakage():
    cfg = load_config()
    cfg["dataset"]["min_validation_samples"] = 1
    rows = [{"scenario_id": f"group-{i // 2}", "id": str(i)} for i in range(20)]
    train, val = split_samples(rows, cfg)
    assert not {r["scenario_id"] for r in train} & {r["scenario_id"] for r in val}


def test_eval_penalizes_invented_slot_and_small_set_cannot_pass():
    row = validate_sample(sample(), catalog())
    score = score_output(tool("search_products", brand="Nike", max_price=1000000), row, catalog())
    assert score["tool_correct"] and not score["slots_correct"]
    report = make_report([], [], load_config(), model="fake", base_url="https://test", validation_sha256="x", full_validation=False)
    assert report["passed"] is False


def test_text_voice_websocket_and_tts_adapter(monkeypatch):
    from ai_service.main import create_app
    monkeypatch.setenv("ENABLE_TTS", "true")
    monkeypatch.delenv("AGENT_API_KEY", raising=False)
    h = engine([tool("search_products", brand="Nike"), tool("search_products", brand="Nike")])
    app = create_app(harness=h, transcribe=lambda audio: ASRResult(raw_text="Nike", normalized_text="Nike", avg_logprob=-0.1),
                     synthesize=lambda text: b"audio-test")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/test") as ws:
            result = client.post("/api/v1/agent/text", json={"session_id": "test", "text": "Tìm Nike"})
            assert result.status_code == 200 and result.json()["tts"]["audio_base64"]
            events = []
            while True:
                event = ws.receive_json()
                events.append(event["event_type"])
                if event["event_type"] == "AGENT_REPLY":
                    break
            assert "SHOW_PRODUCTS" in events and "PLAY_TTS_AUDIO" in events
        voice = client.post("/api/v1/agent/voice", content=b"audio", headers={SESSION_ID_HEADER: "test"})
        assert voice.status_code == 200 and voice.json()["asr"]["normalized_text"] == "Nike"


def test_silent_audio_is_clarified_and_api_key_is_checked(monkeypatch):
    from ai_service.main import create_app
    monkeypatch.setenv("AGENT_API_KEY", "secret-test")
    monkeypatch.setenv("ENABLE_TTS", "false")
    h = engine([])
    app = create_app(harness=h, transcribe=lambda audio: ASRResult(raw_text="", normalized_text="", avg_logprob=-4))
    with TestClient(app) as client:
        assert client.post("/api/v1/agent/text", json={"session_id": "test", "text": "hi"}).status_code == 401
        result = client.post("/api/v1/agent/voice", content=b"silence",
                             headers={SESSION_ID_HEADER: "test", "X-Agent-Key": "secret-test"})
        assert result.status_code == 200 and result.json()["status"] == "clarify"
        assert not h.store.calls
