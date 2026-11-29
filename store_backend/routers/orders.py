"""
store_backend/routers/orders.py
[NGƯỜI B] Tool 5 (prepare_checkout), Tool 6 (manage_orders) và Endpoint riêng xác nhận PIN (confirm-pin).
Khớp 100% shared/endpoints.py & shared/schemas.py + phát sự kiện WebSocket realtime.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from fastapi import APIRouter, Header

from shared.endpoints import (
    CONFIRM_PIN_ENDPOINT,
    MANAGE_ORDERS_ENDPOINT,
    PREPARE_CHECKOUT_ENDPOINT,
    SESSION_ID_HEADER,
)
from shared.schemas import (
    CartItem,
    ConfirmPinRequest,
    ConfirmPinResponse,
    ManageOrdersArgs,
    ManageOrdersResponse,
    OrderInfo,
    OrderStatus,
    PrepareCheckoutArgs,
    PrepareCheckoutResponse,
    WSEventType,
)
from store_backend.database import db_session
from store_backend.routers.cart import build_cart_state
from store_backend.ws_manager import ws_manager

router = APIRouter(tags=["Orders & Checkout"])

SHIPPING_FEE_MAP: Dict[str, int] = {
    "Hỏa tốc": 45000,
    "Nhanh": 30000,
    "Tiết kiệm": 15000,
}

SAVED_ADDRESS_BOOK: Dict[str, str] = {
    "nhà riêng": "123 Nguyễn Trãi, Thanh Xuân, Hà Nội",
    "công ty": "Tầng 12 Keangnam Landmark, Nam Từ Liêm, Hà Nội",
    "mặc định": "123 Nguyễn Trãi, Thanh Xuân, Hà Nội",
}

CHECKOUT_SESSION_TTL_MINUTES = 15


def ensure_checkout_sessions_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS checkout_sessions (
            checkout_session_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            items_json TEXT NOT NULL,
            subtotal INTEGER NOT NULL,
            discount_amount INTEGER NOT NULL,
            shipping_fee INTEGER NOT NULL,
            final_total INTEGER NOT NULL,
            payment_method TEXT NOT NULL,
            shipping_address TEXT NOT NULL,
            shipping_method TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending_pin',
            expires_at TEXT NOT NULL
        );
        """
    )


def _resolve_address(address_label: Optional[str]) -> str:
    if not address_label or not address_label.strip():
        return SAVED_ADDRESS_BOOK["mặc định"]
    key = address_label.strip().lower()
    return SAVED_ADDRESS_BOOK.get(key, address_label.strip())


def _row_to_order_info(row: sqlite3.Row) -> OrderInfo:
    raw_items = json.loads(row["items_json"]) if isinstance(row["items_json"], str) else []
    items = [CartItem.model_validate(it) for it in raw_items]
    return OrderInfo(
        order_id=row["order_id"],
        items=items,
        subtotal=int(row["subtotal"]),
        discount_amount=int(row["discount_amount"]),
        shipping_fee=int(row["shipping_fee"]),
        final_total=int(row["final_total"]),
        payment_method=row["payment_method"],
        shipping_address=row["shipping_address"],
        shipping_method=row["shipping_method"],
        status=OrderStatus(row["status"]),
        cancel_reason=row["cancel_reason"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


@router.post(PREPARE_CHECKOUT_ENDPOINT, response_model=PrepareCheckoutResponse)
async def api_prepare_checkout(
    args: PrepareCheckoutArgs,
    session_id: str = Header(default="default_session", alias=SESSION_ID_HEADER),
) -> PrepareCheckoutResponse:
    shipping_fee = SHIPPING_FEE_MAP.get(args.shipping_method, 30000)

    with db_session() as conn:
        ensure_checkout_sessions_table(conn)
        cart = build_cart_state(conn, session_id, shipping_fee_base=shipping_fee)
        if not cart.items:
            return PrepareCheckoutResponse(
                status="empty_cart",
                payment_method=args.payment_method,
                shipping_method=args.shipping_method,
                requires_pin_confirm=False,
                message="Giỏ hàng đang trống, không thể chuẩn bị thanh toán.",
            )

        selected_items = cart.items
        if args.item_ids:
            wanted = set(args.item_ids)
            selected_items = [it for it in cart.items if it.product_id in wanted]
            if not selected_items:
                return PrepareCheckoutResponse(
                    status="empty_cart",
                    payment_method=args.payment_method,
                    shipping_method=args.shipping_method,
                    requires_pin_confirm=False,
                    message="Không tìm thấy sản phẩm được chọn trong giỏ hàng.",
                )

        subtotal = sum(it.subtotal for it in selected_items)
        discount = min(cart.discount_amount, subtotal + shipping_fee)
        final_total = max(0, subtotal + shipping_fee - discount)
        shipping_address = _resolve_address(args.address_label)
        checkout_session_id = f"CHK_{uuid.uuid4().hex[:10].upper()}"
        expires_at = (datetime.now(timezone.utc) + timedelta(minutes=CHECKOUT_SESSION_TTL_MINUTES)).isoformat()

        conn.execute(
            """
            INSERT INTO checkout_sessions (
                checkout_session_id, session_id, items_json, subtotal, discount_amount,
                shipping_fee, final_total, payment_method, shipping_address, shipping_method,
                status, expires_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_pin', ?);
            """,
            (
                checkout_session_id,
                session_id,
                json.dumps([it.model_dump(mode="json") for it in selected_items], ensure_ascii=False),
                subtotal,
                discount,
                shipping_fee,
                final_total,
                args.payment_method,
                shipping_address,
                args.shipping_method,
                expires_at,
            ),
        )

    response = PrepareCheckoutResponse(
        status="ready_for_confirm",
        checkout_session_id=checkout_session_id,
        items=selected_items,
        subtotal=subtotal,
        discount_amount=discount,
        shipping_fee=shipping_fee,
        final_total=final_total,
        payment_method=args.payment_method,
        shipping_address=shipping_address,
        shipping_method=args.shipping_method,
        requires_pin_confirm=True,
        message=(
            f"Đơn hàng tổng {final_total:,}đ ({args.payment_method}, giao {args.shipping_method} tới {shipping_address}). "
            "Vui lòng nhập mã PIN trên màn hình để xác nhận đặt hàng."
        ),
    )

    await ws_manager.broadcast(
        session_id,
        WSEventType.REQUIRE_PIN_CONFIRM,
        response.model_dump(mode="json"),
    )
    return response


@router.post(CONFIRM_PIN_ENDPOINT, response_model=ConfirmPinResponse)
async def api_confirm_pin(req: ConfirmPinRequest) -> ConfirmPinResponse:
    """Secure Handoff: Frontend gửi PIN trực tiếp sang store_backend (KHÔNG đi qua LLM)."""
    expected_pin = os.getenv("MOCK_CHECKOUT_PIN", "123456")

    with db_session() as conn:
        ensure_checkout_sessions_table(conn)
        draft = conn.execute(
            """
            SELECT * FROM checkout_sessions
            WHERE checkout_session_id = ? AND session_id = ?;
            """,
            (req.checkout_session_id, req.session_id),
        ).fetchone()

        if draft is None or draft["status"] != "pending_pin":
            return ConfirmPinResponse(
                status="expired",
                order=None,
                message="Phiên thanh toán không tồn tại hoặc đã được xác nhận trước đó.",
            )

        expires_at = datetime.fromisoformat(draft["expires_at"])
        if datetime.now(timezone.utc) > expires_at:
            conn.execute(
                "UPDATE checkout_sessions SET status = 'expired' WHERE checkout_session_id = ?;",
                (req.checkout_session_id,),
            )
            return ConfirmPinResponse(
                status="expired",
                order=None,
                message="Phiên thanh toán đã hết hạn, vui lòng tạo lại yêu cầu đặt hàng.",
            )

        if req.pin_code != expected_pin:
            return ConfirmPinResponse(
                status="invalid_pin",
                order=None,
                message="Mã PIN không chính xác, vui lòng thử lại.",
            )

        raw_items = json.loads(draft["items_json"])
        items = [CartItem.model_validate(it) for it in raw_items]
        order_id = f"ORD{uuid.uuid4().hex[:6].upper()}"
        now_iso = datetime.now(timezone.utc).isoformat()

        conn.execute(
            """
            INSERT INTO orders (
                order_id, session_id, checkout_session_id, items_json,
                subtotal, discount_amount, shipping_fee, final_total,
                payment_method, shipping_address, shipping_method,
                status, cancel_reason, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?);
            """,
            (
                order_id,
                req.session_id,
                req.checkout_session_id,
                draft["items_json"],
                int(draft["subtotal"]),
                int(draft["discount_amount"]),
                int(draft["shipping_fee"]),
                int(draft["final_total"]),
                draft["payment_method"],
                draft["shipping_address"],
                draft["shipping_method"],
                OrderStatus.CONFIRMED.value,
                now_iso,
            ),
        )

        # Trừ tồn kho & xóa sản phẩm đã đặt khỏi giỏ hàng
        for it in items:
            conn.execute(
                "UPDATE products SET stock = MAX(0, stock - ?), sold_count = sold_count + ? WHERE product_id = ?;",
                (it.quantity, it.quantity, it.product_id),
            )
            conn.execute(
                "DELETE FROM cart_items WHERE session_id = ? AND product_id = ?;",
                (req.session_id, it.product_id),
            )

        conn.execute("DELETE FROM session_vouchers WHERE session_id = ?;", (req.session_id,))
        conn.execute(
            "UPDATE checkout_sessions SET status = 'confirmed' WHERE checkout_session_id = ?;",
            (req.checkout_session_id,),
        )

        order_row = conn.execute("SELECT * FROM orders WHERE order_id = ?;", (order_id,)).fetchone()
        order = _row_to_order_info(order_row)
        updated_cart = build_cart_state(conn, req.session_id)

    await ws_manager.broadcast(
        req.session_id,
        WSEventType.UPDATE_CART,
        updated_cart.model_dump(mode="json"),
    )
    await ws_manager.broadcast(
        req.session_id,
        WSEventType.UPDATE_ORDER,
        order.model_dump(mode="json"),
    )

    return ConfirmPinResponse(
        status="confirmed",
        order=order,
        message=f"Xác thực PIN thành công! Đơn hàng {order.order_id} đã được xác nhận.",
    )


@router.post(MANAGE_ORDERS_ENDPOINT, response_model=ManageOrdersResponse)
async def api_manage_orders(
    args: ManageOrdersArgs,
    session_id: str = Header(default="default_session", alias=SESSION_ID_HEADER),
) -> ManageOrdersResponse:
    with db_session() as conn:
        if args.action == "list":
            rows = conn.execute(
                "SELECT * FROM orders WHERE session_id = ? ORDER BY created_at DESC;",
                (session_id,),
            ).fetchall()
            orders = [_row_to_order_info(r) for r in rows]
            return ManageOrdersResponse(
                status="ok",
                orders=orders,
                order=orders[0] if orders else None,
                message=f"Bạn hiện có {len(orders)} đơn hàng.",
            )

        oid = (args.order_id or "").strip().upper()
        row = conn.execute(
            "SELECT * FROM orders WHERE UPPER(order_id) = ? AND session_id = ?;",
            (oid, session_id),
        ).fetchone()
        if row is None:
            return ManageOrdersResponse(
                status="not_found",
                orders=[],
                order=None,
                message=f"Không tìm thấy đơn hàng mã '{oid}'.",
            )

        order = _row_to_order_info(row)
        if args.action == "status":
            return ManageOrdersResponse(
                status="ok",
                orders=[order],
                order=order,
                message=f"Đơn hàng {order.order_id} hiện ở trạng thái '{order.status.value}', tổng {order.final_total:,}đ.",
            )

        # action == "cancel"
        if order.status not in (OrderStatus.PENDING_CONFIRMATION, OrderStatus.CONFIRMED):
            return ManageOrdersResponse(
                status="cannot_cancel",
                orders=[order],
                order=order,
                message=f"Đơn hàng {order.order_id} đang ở trạng thái '{order.status.value}', không thể hủy.",
            )

        reason = (args.cancel_reason or "").strip()
        conn.execute(
            "UPDATE orders SET status = ?, cancel_reason = ? WHERE order_id = ?;",
            (OrderStatus.CANCELLED.value, reason, order.order_id),
        )
        # Hoàn lại tồn kho
        for it in order.items:
            conn.execute(
                "UPDATE products SET stock = stock + ?, sold_count = MAX(0, sold_count - ?) WHERE product_id = ?;",
                (it.quantity, it.quantity, it.product_id),
            )

        updated_row = conn.execute("SELECT * FROM orders WHERE order_id = ?;", (order.order_id,)).fetchone()
        cancelled_order = _row_to_order_info(updated_row)

    response = ManageOrdersResponse(
        status="ok",
        orders=[cancelled_order],
        order=cancelled_order,
        message=f"Đã hủy đơn hàng {cancelled_order.order_id} với lý do: {reason}.",
    )
    await ws_manager.broadcast(
        session_id,
        WSEventType.UPDATE_ORDER,
        response.model_dump(mode="json"),
    )
    return response
