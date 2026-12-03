"""Adapter nối Agent Harness (Người A) vào endpoint REST POST /api/agent/voice của server.py (Người B)."""
from __future__ import annotations

import asyncio
import os
import threading
from typing import Any, Dict, List, Optional

import httpx

from ai_service.harness.loop import Harness
from ai_service.harness.state_manager import StateManager
from ai_service.harness.store_client import StoreClient
from ai_service.llm.client import LLMClient
from shared.schemas import ASRResult, WSEvent, WSEventType

_STATES = StateManager()
_SESSION_LOCKS: Dict[str, threading.Lock] = {}
_GLOBAL_LOCK = threading.Lock()
_LLAMACPP_CLIENT: Optional[LLMClient] = None


def reset_sessions() -> None:
    """Xóa trạng thái phiên trong RAM (hữu ích cho kiểm thử tự động)."""
    with _GLOBAL_LOCK:
        _STATES.sessions.clear()
        _SESSION_LOCKS.clear()


def _session_lock(session_id: str) -> threading.Lock:
    with _GLOBAL_LOCK:
        return _SESSION_LOCKS.setdefault(session_id, threading.Lock())


def _get_llamacpp_singleton() -> LLMClient:
    global _LLAMACPP_CLIENT
    with _GLOBAL_LOCK:
        if _LLAMACPP_CLIENT is None:
            _LLAMACPP_CLIENT = LLMClient()
        return _LLAMACPP_CLIENT


def should_use_harness() -> bool:
    mode = os.getenv("AGENT_MODE", "auto").strip().lower()
    if mode == "stub":
        return False
    if mode == "harness":
        return True
    return LLMClient.is_configured()


def _map_status(harness_status: str) -> str:
    if harness_status == "require_pin_confirm":
        return "require_pin"
    if harness_status == "max_steps_reached":
        return "error"
    return harness_status


def _risk_level_from_detail(detail: str) -> int:
    upper = (detail or "").upper()
    if any(k in upper for k in ("CONFIRM_PIN", "CONFIRM_CANCEL", "BLOCK")):
        return 2
    if "CLARIFY" in upper:
        return 1
    return 0


def _build_harness_logs(
    steps,
    raw_text: str,
    normalized_text: str,
    asr_info: Dict[str, Any],
    total_ms: int,
) -> List[Dict[str, Any]]:
    logs: List[Dict[str, Any]] = [
        {
            "step": 1,
            "stage": "ASR",
            "status": "success" if asr_info.get("avg_logprob", 0.0) >= -0.50 else "warning",
            "detail": (
                f"Raw: '{raw_text}' → Chuẩn hóa: '{normalized_text}'"
                if raw_text != normalized_text
                else f"Nhận diện: '{normalized_text}'"
            ),
            "avg_logprob": asr_info.get("avg_logprob", 0.0),
            "applied_normalizations": asr_info.get("applied_normalizations", []),
            "latency_ms": asr_info.get("latency_ms", 0),
        }
    ]
    non_asr = [s for s in steps if s.stage != "ASR"]
    per_step_ms = max(1, total_ms // max(1, len(non_asr)))
    for s in non_asr:
        entry: Dict[str, Any] = {
            "step": len(logs) + 1,
            "stage": s.stage,
            "status": s.status,
            "detail": s.detail,
            "latency_ms": per_step_ms,
        }
        if s.stage == "GUARDRAIL":
            entry["risk_level"] = _risk_level_from_detail(s.detail)
        elif s.stage == "TOOL_EXEC":
            entry["tool_name"] = s.detail.split(".")[0]
        logs.append(entry)
    return logs


def run_harness_turn(
    app: Any,
    session_id: str,
    raw_text: str,
    normalized_text: str,
    asr_info: Dict[str, Any],
    *,
    llm: Any = None,
) -> Dict[str, Any]:
    """Chạy 1 lượt Agent Harness đầy đủ với Store gọi in-memory qua ASGITransport (không deadlock cổng 8000)."""
    lock = _session_lock(session_id)
    with lock:
        state = _STATES.get(session_id)
        if not state.default_address:
            # Khớp địa chỉ mặc định "Nhà riêng" trong store_backend/routers/orders.py cho demo UI.
            state.default_address = "Nhà riêng"

        # Đồng bộ giỏ hàng & trạng thái đơn/checkout thực tế từ SQLite TRƯỚC khi gọi LLM (< 1 ms):
        # 1. Đảm bảo Qwen luôn thấy đúng giỏ hàng kể cả khi người dùng bấm nút trên UI.
        # 2. Xóa pending_action checkout cũ ngay sau khi người dùng đã nhập PIN xác nhận thành công.
        # 3. Nếu người dùng nói "hủy đơn vừa đặt" mà chưa đọc mã ORD..., tự nối mã đơn confirmed gần nhất của phiên.
        effective_text = normalized_text
        try:
            from store_backend.database import db_session
            from store_backend.routers import cart as cart_router, orders as orders_router

            with db_session() as conn:
                state.cart = cart_router.build_cart_state(conn, session_id)
                orders_router.ensure_checkout_sessions_table(conn)

                if state.pending_action and state.pending_action.checkout_session_id:
                    chk_row = conn.execute(
                        "SELECT status FROM checkout_sessions WHERE checkout_session_id = ?;",
                        (state.pending_action.checkout_session_id,),
                    ).fetchone()
                    if chk_row is not None and chk_row["status"] != "pending_pin":
                        state.pending_action = None
                        state.clarify_count = 0

                low_t = effective_text.lower()
                if "hủy đơn" in low_t and "ord" not in low_t:
                    ord_row = conn.execute(
                        """
                        SELECT order_id FROM orders
                        WHERE session_id = ? AND status NOT IN ('cancelled', 'delivered')
                        ORDER BY created_at DESC LIMIT 1;
                        """,
                        (session_id,),
                    ).fetchone()
                    if ord_row is not None:
                        effective_text = f"{effective_text.rstrip('.!? ')} {ord_row['order_id']}."
        except Exception:
            pass

        asr_obj: Optional[ASRResult] = None
        if asr_info.get("source") == "audio":
            asr_obj = ASRResult(
                raw_text=raw_text,
                normalized_text=normalized_text,
                avg_logprob=float(asr_info.get("avg_logprob", 0.0)),
                no_speech_prob=float(asr_info.get("no_speech_prob", 0.0)),
                latency_ms=int(asr_info.get("latency_ms", 0)),
                applied_normalizations=list(asr_info.get("applied_normalizations", [])),
            )

        captured_events: List[WSEvent] = []

        async def _execute() -> Any:
            owns_llm = False
            active_llm = llm
            if active_llm is None:
                probe = LLMClient()
                if probe._use_llamacpp():
                    await probe.close()
                    active_llm = _get_llamacpp_singleton()
                else:
                    active_llm = probe
                    owns_llm = True

            store = StoreClient(
                base_url="http://store.internal",
                transport=httpx.ASGITransport(app=app),
            )

            async def _collect(ev: WSEvent) -> None:
                captured_events.append(ev)

            try:
                harness = Harness(active_llm, store, _STATES)
                return await harness.run(
                    session_id,
                    effective_text,
                    asr=asr_obj,
                    emit=_collect,
                )
            finally:
                await store.close()
                if owns_llm:
                    await active_llm.close()

        result = asyncio.run(_execute())

        ui_payload: Dict[str, Any] = {"type": "none"}
        require_pin = False
        checkout_data: Optional[Dict[str, Any]] = None
        refresh_cart = False
        refresh_orders = False

        for ev in captured_events:
            if ev.event_type == WSEventType.SHOW_PRODUCTS:
                ui_payload = {
                    "type": "products",
                    "products": ev.payload.get("items", []),
                    "suggested_brands": ev.payload.get("suggested_brands", []),
                }
            elif ev.event_type == WSEventType.SHOW_PRODUCT_DETAIL:
                ui_payload = {
                    "type": "product_detail",
                    "selected_product": ev.payload.get("product"),
                    "reviews": ev.payload.get("reviews", []),
                }
            elif ev.event_type == WSEventType.UPDATE_CART:
                refresh_cart = True
                if ui_payload.get("type") == "none":
                    ui_payload = {"type": "cart_updated"}
            elif ev.event_type == WSEventType.UPDATE_ORDER:
                refresh_orders = True
            elif ev.event_type == WSEventType.REQUIRE_PIN_CONFIRM:
                require_pin = True
                checkout_data = ev.payload
                refresh_cart = True
                ui_payload = {"type": "checkout_pin"}

        # Khi đang CLARIFY thiếu biến thể thêm giỏ -> gắn clarify chips cho VoiceDock.
        if result.status == "clarify" and state.pending_action is not None:
            pcall = state.pending_action.tool_call
            if pcall.name == "manage_cart" and pcall.arguments.get("action") in ("add", "update"):
                pid = pcall.arguments.get("product_id")
                prod = next((p for p in state.last_viewed_products if p.product_id == pid), None)
                if prod is not None and prod.variants:
                    given = pcall.arguments.get("variants") or {}
                    missing = [k for k in prod.variants if not given.get(k)]
                    ui_payload = {
                        "type": "clarify",
                        "product_id": prod.product_id,
                        "product_name": prod.name,
                        "missing_variants": missing,
                        "available_variants": prod.variants,
                    }

        rest_status = _map_status(result.status)
        expect_reply = rest_status in ("clarify", "require_cancel_confirm")
        logs = _build_harness_logs(result.steps, raw_text, normalized_text, asr_info, result.latency_ms)

        return {
            "status": rest_status,
            "expect_reply": expect_reply,
            "reply_text": result.reply_text,
            "harness_logs": logs,
            "ui_payload": ui_payload,
            "require_pin": require_pin,
            "checkout_data": checkout_data,
            "refresh_cart": refresh_cart,
            "refresh_orders": refresh_orders,
        }
