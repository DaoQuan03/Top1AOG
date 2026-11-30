"""
store_backend/routers/cart.py
[NGƯỜI B] Tool 3 (manage_cart) & Tool 4 (apply_vouchers).
Khớp 100% shared/endpoints.py & shared/schemas.py + phát sự kiện UPDATE_CART realtime qua WebSocket.
"""

from __future__ import annotations

import json
import sqlite3
import unicodedata
from typing import Dict, List, Optional, Tuple

from fastapi import APIRouter, Header

from shared.endpoints import (
    APPLY_VOUCHERS_ENDPOINT,
    MANAGE_CART_ENDPOINT,
    SESSION_ID_HEADER,
)
from shared.schemas import (
    ApplyVouchersArgs,
    ApplyVouchersResponse,
    CartItem,
    CartState,
    ManageCartArgs,
    ManageCartResponse,
    VoucherInfo,
    WSEventType,
)
from store_backend.database import db_session
from store_backend.ws_manager import ws_manager

router = APIRouter(tags=["Cart"])

DEFAULT_SHIPPING_FEE = 30000


def _norm(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s.strip().lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).replace("đ", "d")


def _row_to_voucher(row: sqlite3.Row) -> VoucherInfo:
    return VoucherInfo(
        code=row["code"],
        description=row["description"],
        discount_type=row["discount_type"],
        discount_value=int(row["discount_value"]),
        min_order_value=int(row["min_order_value"]),
        max_discount=int(row["max_discount"]) if row["max_discount"] is not None else None,
    )


def compute_voucher_discount(voucher: VoucherInfo, subtotal: int, shipping_fee: int) -> int:
    if subtotal < voucher.min_order_value:
        return 0
    if voucher.discount_type == "freeship":
        cap = voucher.max_discount if voucher.max_discount is not None else voucher.discount_value
        return min(shipping_fee, voucher.discount_value, cap)
    if voucher.discount_type == "fixed":
        cap = voucher.max_discount if voucher.max_discount is not None else voucher.discount_value
        return min(subtotal, voucher.discount_value, cap)
    if voucher.discount_type == "percent":
        raw = int(round(subtotal * voucher.discount_value / 100.0))
        if voucher.max_discount is not None:
            raw = min(raw, voucher.max_discount)
        return min(subtotal, raw)
    return 0


def build_cart_state(conn: sqlite3.Connection, session_id: str, shipping_fee_base: int = DEFAULT_SHIPPING_FEE) -> CartState:
    rows = conn.execute(
        """
        SELECT c.id, c.product_id, c.quantity, c.selected_variants,
               p.name, p.brand, p.price, p.thumbnail_url
        FROM cart_items c
        JOIN products p ON c.product_id = p.product_id
        WHERE c.session_id = ?
        ORDER BY c.id ASC;
        """,
        (session_id,),
    ).fetchall()

    items: List[CartItem] = []
    subtotal = 0
    for r in rows:
        unit_price = int(r["price"])
        qty = int(r["quantity"])
        line_sub = unit_price * qty
        subtotal += line_sub
        sel_var = json.loads(r["selected_variants"]) if isinstance(r["selected_variants"], str) else {}
        items.append(
            CartItem(
                product_id=r["product_id"],
                name=r["name"],
                brand=r["brand"],
                unit_price=unit_price,
                quantity=qty,
                selected_variants=sel_var,
                thumbnail_url=r["thumbnail_url"],
                subtotal=line_sub,
            )
        )

    if not items:
        conn.execute("DELETE FROM session_vouchers WHERE session_id = ?;", (session_id,))
        return CartState()

    shipping_fee = shipping_fee_base
    v_rows = conn.execute(
        """
        SELECT v.*
        FROM session_vouchers sv
        JOIN vouchers v ON sv.voucher_code = v.code
        WHERE sv.session_id = ?;
        """,
        (session_id,),
    ).fetchall()

    applied_codes: List[str] = []
    discount_amount = 0
    for vr in v_rows:
        voucher = _row_to_voucher(vr)
        disc = compute_voucher_discount(voucher, subtotal, shipping_fee)
        if disc > 0:
            applied_codes.append(voucher.code)
            discount_amount += disc

    final_total = max(0, subtotal + shipping_fee - discount_amount)
    return CartState(
        items=items,
        applied_vouchers=applied_codes,
        subtotal=subtotal,
        discount_amount=discount_amount,
        shipping_fee=shipping_fee,
        final_total=final_total,
    )


def _check_missing_and_canonicalize_variants(
    available_variants: Dict[str, List[str]],
    provided_variants: Optional[Dict[str, str]],
) -> Tuple[List[str], Dict[str, str]]:
    """Kiểm tra thiếu phân loại (màu/size/storage/switch) và chuẩn hóa giá trị về đúng tên trong DB."""
    if not available_variants:
        return [], {}

    provided = provided_variants or {}
    norm_provided = {_norm(k): str(v).strip() for k, v in provided.items() if v and str(v).strip()}

    missing: List[str] = []
    canonical: Dict[str, str] = {}
    for req_key, options in available_variants.items():
        if not options:
            continue
        req_key_norm = _norm(req_key)
        val = norm_provided.get(req_key_norm)
        if not val:
            missing.append(req_key)
            continue
        val_norm = _norm(val)
        matched_opt = next((opt for opt in options if _norm(opt) == val_norm or val_norm in _norm(opt)), None)
        if matched_opt is None:
            missing.append(req_key)
        else:
            canonical[req_key] = matched_opt

    return missing, canonical


@router.post(MANAGE_CART_ENDPOINT, response_model=ManageCartResponse)
async def api_manage_cart(
    args: ManageCartArgs,
    session_id: str = Header(default="default_session", alias=SESSION_ID_HEADER),
) -> ManageCartResponse:
    with db_session() as conn:
        if args.action == "view":
            cart = build_cart_state(conn, session_id)
            return ManageCartResponse(
                status="ok",
                cart=cart,
                message=f"Giỏ hàng hiện có {len(cart.items)} sản phẩm, tạm tính {cart.subtotal:,}đ.",
            )

        pid = (args.product_id or "").strip()
        prod_row = conn.execute("SELECT * FROM products WHERE product_id = ?;", (pid,)).fetchone()
        if prod_row is None:
            cart = build_cart_state(conn, session_id)
            return ManageCartResponse(
                status="not_found",
                cart=cart,
                message=f"Không tìm thấy sản phẩm mã '{pid}'.",
            )

        avail_variants: Dict[str, List[str]] = (
            json.loads(prod_row["variants"]) if isinstance(prod_row["variants"], str) else {}
        )
        stock = int(prod_row["stock"])

        if args.action == "add":
            qty = int(args.quantity or 1)
            missing, canonical_variants = _check_missing_and_canonicalize_variants(avail_variants, args.variants)
            if missing:
                cart = build_cart_state(conn, session_id)
                return ManageCartResponse(
                    status="missing_variants",
                    cart=cart,
                    message=f"Sản phẩm '{prod_row['name']}' cần chọn thêm: {', '.join(missing)}.",
                    missing_variants=missing,
                    available_variants=avail_variants,
                )

            if qty > stock:
                cart = build_cart_state(conn, session_id)
                return ManageCartResponse(
                    status="out_of_stock",
                    cart=cart,
                    message=f"Sản phẩm '{prod_row['name']}' chỉ còn {stock} trong kho.",
                )

            variants_json = json.dumps(canonical_variants, ensure_ascii=False, sort_keys=True)
            existing = conn.execute(
                """
                SELECT id, quantity FROM cart_items
                WHERE session_id = ? AND product_id = ? AND selected_variants = ?;
                """,
                (session_id, pid, variants_json),
            ).fetchone()
            if existing:
                new_qty = int(existing["quantity"]) + qty
                if new_qty > stock:
                    cart = build_cart_state(conn, session_id)
                    return ManageCartResponse(
                        status="out_of_stock",
                        cart=cart,
                        message=f"Tổng số lượng vượt tồn kho ({stock}).",
                    )
                conn.execute("UPDATE cart_items SET quantity = ? WHERE id = ?;", (new_qty, existing["id"]))
            else:
                conn.execute(
                    """
                    INSERT INTO cart_items (session_id, product_id, quantity, selected_variants)
                    VALUES (?, ?, ?, ?);
                    """,
                    (session_id, pid, qty, variants_json),
                )

            cart = build_cart_state(conn, session_id)
            response = ManageCartResponse(
                status="ok",
                cart=cart,
                message=f"Đã thêm {qty} x '{prod_row['name']}' vào giỏ hàng.",
            )

        elif args.action == "update":
            existing = conn.execute(
                "SELECT id, quantity, selected_variants FROM cart_items WHERE session_id = ? AND product_id = ? LIMIT 1;",
                (session_id, pid),
            ).fetchone()
            if existing is None:
                cart = build_cart_state(conn, session_id)
                return ManageCartResponse(
                    status="not_found",
                    cart=cart,
                    message=f"Sản phẩm '{prod_row['name']}' chưa có trong giỏ hàng.",
                )

            new_qty = int(args.quantity) if args.quantity is not None else int(existing["quantity"])
            if new_qty > stock:
                cart = build_cart_state(conn, session_id)
                return ManageCartResponse(
                    status="out_of_stock",
                    cart=cart,
                    message=f"Số lượng yêu cầu ({new_qty}) vượt tồn kho ({stock}).",
                )

            cur_variants = json.loads(existing["selected_variants"]) if existing["selected_variants"] else {}
            if args.variants:
                merged = {**cur_variants, **args.variants}
                missing, canonical_variants = _check_missing_and_canonicalize_variants(avail_variants, merged)
                if missing:
                    cart = build_cart_state(conn, session_id)
                    return ManageCartResponse(
                        status="missing_variants",
                        cart=cart,
                        message=f"Phân loại chưa hợp lệ cho: {', '.join(missing)}.",
                        missing_variants=missing,
                        available_variants=avail_variants,
                    )
                cur_variants = canonical_variants

            conn.execute(
                "UPDATE cart_items SET quantity = ?, selected_variants = ? WHERE id = ?;",
                (new_qty, json.dumps(cur_variants, ensure_ascii=False, sort_keys=True), existing["id"]),
            )
            cart = build_cart_state(conn, session_id)
            response = ManageCartResponse(
                status="ok",
                cart=cart,
                message=f"Đã cập nhật '{prod_row['name']}' trong giỏ hàng.",
            )

        else:  # remove
            cur = conn.execute(
                "DELETE FROM cart_items WHERE session_id = ? AND product_id = ?;",
                (session_id, pid),
            )
            cart = build_cart_state(conn, session_id)
            if cur.rowcount == 0:
                return ManageCartResponse(
                    status="not_found",
                    cart=cart,
                    message=f"Sản phẩm '{prod_row['name']}' không có trong giỏ hàng.",
                )
            response = ManageCartResponse(
                status="ok",
                cart=cart,
                message=f"Đã xóa '{prod_row['name']}' khỏi giỏ hàng.",
            )

    await ws_manager.broadcast(
        session_id,
        WSEventType.UPDATE_CART,
        response.cart.model_dump(mode="json"),
    )
    return response


@router.post(APPLY_VOUCHERS_ENDPOINT, response_model=ApplyVouchersResponse)
async def api_apply_vouchers(
    args: ApplyVouchersArgs,
    session_id: str = Header(default="default_session", alias=SESSION_ID_HEADER),
) -> ApplyVouchersResponse:
    with db_session() as conn:
        cart_before = build_cart_state(conn, session_id)
        if not cart_before.items:
            return ApplyVouchersResponse(
                status="empty_cart",
                applied_vouchers=[],
                cart=cart_before,
                message="Giỏ hàng đang trống, hãy thêm sản phẩm trước khi áp mã giảm giá.",
            )

        all_vouchers = [_row_to_voucher(r) for r in conn.execute("SELECT * FROM vouchers;").fetchall()]
        applied_list: List[VoucherInfo] = []

        if args.auto_best:
            best_order_voucher: Optional[VoucherInfo] = None
            best_order_disc = 0
            best_ship_voucher: Optional[VoucherInfo] = None
            best_ship_disc = 0

            for v in all_vouchers:
                disc = compute_voucher_discount(v, cart_before.subtotal, cart_before.shipping_fee)
                if disc <= 0:
                    continue
                if v.discount_type == "freeship":
                    if disc > best_ship_disc:
                        best_ship_disc = disc
                        best_ship_voucher = v
                else:
                    if disc > best_order_disc:
                        best_order_disc = disc
                        best_order_voucher = v

            conn.execute("DELETE FROM session_vouchers WHERE session_id = ?;", (session_id,))
            for chosen in (best_order_voucher, best_ship_voucher):
                if chosen is not None:
                    conn.execute(
                        "INSERT OR IGNORE INTO session_vouchers (session_id, voucher_code) VALUES (?, ?);",
                        (session_id, chosen.code),
                    )
                    applied_list.append(chosen)

            cart_after = build_cart_state(conn, session_id)
            if not applied_list:
                return ApplyVouchersResponse(
                    status="min_order_not_met",
                    applied_vouchers=[],
                    cart=cart_after,
                    message="Đơn hàng chưa đạt giá trị tối thiểu để áp mã giảm giá nào.",
                )
            codes_str = ", ".join(v.code for v in applied_list)
            response = ApplyVouchersResponse(
                status="ok",
                applied_vouchers=applied_list,
                cart=cart_after,
                message=f"Đã tự động áp mã tốt nhất ({codes_str}), tiết kiệm {cart_after.discount_amount:,}đ.",
            )
        else:
            code = (args.voucher_code or "").strip().upper()
            v_row = conn.execute("SELECT * FROM vouchers WHERE UPPER(code) = ?;", (code,)).fetchone()
            if v_row is None:
                return ApplyVouchersResponse(
                    status="invalid_code",
                    applied_vouchers=[],
                    cart=cart_before,
                    message=f"Mã giảm giá '{code}' không tồn tại.",
                )
            voucher = _row_to_voucher(v_row)
            disc = compute_voucher_discount(voucher, cart_before.subtotal, cart_before.shipping_fee)
            if disc <= 0:
                return ApplyVouchersResponse(
                    status="min_order_not_met",
                    applied_vouchers=[],
                    cart=cart_before,
                    message=(
                        f"Mã '{voucher.code}' yêu cầu đơn tối thiểu {voucher.min_order_value:,}đ "
                        f"(hiện tại {cart_before.subtotal:,}đ)."
                    ),
                )

            conn.execute(
                "INSERT OR IGNORE INTO session_vouchers (session_id, voucher_code) VALUES (?, ?);",
                (session_id, voucher.code),
            )
            cart_after = build_cart_state(conn, session_id)
            applied_list = [voucher]
            response = ApplyVouchersResponse(
                status="ok",
                applied_vouchers=applied_list,
                cart=cart_after,
                message=f"Đã áp mã '{voucher.code}', giảm {disc:,}đ. Tổng thanh toán còn {cart_after.final_total:,}đ.",
            )

    await ws_manager.broadcast(
        session_id,
        WSEventType.UPDATE_CART,
        response.cart.model_dump(mode="json"),
    )
    return response
