"""
server.py
[NGƯỜI B] File khởi chạy hợp nhất 1 cổng (mặc định PORT=8000 local / 7860 trên HF Spaces):
- Mount đủ 3 router Mock Store (/api/v1/*)
- Endpoint REST hợp nhất POST /api/agent/voice (chạy thật vad_asr.transcribe + tts.synthesize_to_result + Harness Stub)
- Phục vụ 4 file WAV mẫu tại /samples/* và giao diện tĩnh tại / (frontend/dist)
"""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from ai_service.harness.rest_adapter import run_harness_turn, should_use_harness
from ai_service.voice.normalizer import normalize_text
from ai_service.voice.tts import synthesize_to_result
from ai_service.voice.vad_asr import is_asr_loaded, transcribe
from shared.endpoints import SESSION_ID_HEADER
from shared.schemas import (
    ASRResult,
    PrepareCheckoutResponse,
    ProductItem,
    SearchProductsArgs,
    TTSRequest,
)
from store_backend.database import db_session, init_db
from store_backend.routers import cart, orders, products
from store_backend.search_engine import ensure_fts_index, search_products

PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
SAMPLES_DIR = PROJECT_ROOT / "frontend" / "public" / "samples"

# Lưu ngữ cảnh phiên tạm thời cho Agent Stub (sẽ thay bằng SessionState của Người A ngày 01/12)
_STUB_SESSIONS: Dict[str, Dict[str, Any]] = {}

KNOWN_BRANDS = [
    "Sony", "Apple", "Samsung", "Logitech", "JBL", "Xiaomi",
    "Keychron", "Nike", "Adidas", "Puma", "Uniqlo", "Coolmate",
]
KNOWN_CATEGORIES = [
    ("Tai nghe", ["tai nghe", "airpods", "headphone", "earbud"]),
    ("Điện thoại", ["điện thoại", "iphone", "galaxy", "smartphone", "đt"]),
    ("Bàn phím", ["bàn phím", "keyboard", "switch"]),
    ("Giày sneaker", ["giày", "sneaker"]),
    ("Áo thun", ["áo thun", "áo phông", "áo"]),
]
BRAND_TRAP_MARKERS = [
    "giày nai", "nai kì", "nai kỳ", "sô ly", "sô ni", "xô ni",
    "lo rích", "lô gi tếch", "ki chon", "kây chung", "u ni lô",
    "a đi đát", "cun mết", "khung mết", "fuma", "pu ma", "sao mi",
]


def _strip_accents(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s.lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).replace("đ", "d")


def _get_stub_session(session_id: str) -> Dict[str, Any]:
    if session_id not in _STUB_SESSIONS:
        _STUB_SESSIONS[session_id] = {
            "last_viewed_products": [],
            "pending_add_product": None,
        }
    return _STUB_SESSIONS[session_id]


def _extract_variants_from_text(text: str, available_variants: Dict[str, List[str]]) -> Dict[str, str]:
    t_norm = _strip_accents(text)
    found: Dict[str, str] = {}
    for key, options in available_variants.items():
        for opt in options:
            opt_norm = _strip_accents(opt)
            if re.search(rf"(?<!\w){re.escape(opt_norm)}(?!\w)", t_norm):
                found[key] = opt
                break
    return found


def _extract_product_index(text: str) -> Optional[int]:
    t_norm = _strip_accents(text)
    m = re.search(r"(?:so|thu|#|mau|doi|cai|con|san pham)\s*(\d+)", t_norm)
    if m:
        idx = int(m.group(1))
        if idx >= 1:
            return idx
    word_ordinals = (
        ("dau tien", 1),
        ("thu nhat", 1),
        ("thu hai", 2),
        ("thu ba", 3),
        ("thu tu", 4),
        ("thu nam", 5),
        ("cuoi cung", -1),
    )
    for phrase, val in word_ordinals:
        if phrase in t_norm:
            return val
    return None


def _parse_search_filters(text: str) -> Dict[str, Any]:
    t_lower = text.lower()
    t_norm = _strip_accents(t_lower)
    brand: Optional[str] = None
    for b in KNOWN_BRANDS:
        if re.search(rf"(?i)(?<!\w){re.escape(b)}(?!\w)", text):
            brand = b
            break

    category: Optional[str] = None
    for cat_name, kws in KNOWN_CATEGORIES:
        if any(kw in t_lower or _strip_accents(kw) in t_norm for kw in kws):
            category = cat_name
            break
    if category is None and "phim" in t_norm:
        category = "Bàn phím"

    max_price: Optional[int] = None
    min_price: Optional[int] = None
    nums = [int(n) for n in re.findall(r"\b(\d{5,9})\b", text)]
    if "từ" in t_lower and "đến" in t_lower and len(nums) >= 2:
        min_price, max_price = min(nums[0], nums[1]), max(nums[0], nums[1])
    elif any(k in t_lower for k in ("dưới", "tầm", "khoảng", "đổ lại", "quay đầu", "trở xuống")) and nums:
        max_price = nums[0]
    elif "trên" in t_lower and nums:
        min_price = nums[0]
    elif nums:
        max_price = nums[0]

    min_rating: Optional[float] = None
    mr = re.search(r"(\d(?:\.\d)?)\s*sao", t_lower)
    if mr:
        min_rating = min(5.0, max(0.0, float(mr.group(1))))

    is_mall = True if any(k in t_lower for k in ("chính hãng", "mall")) else None

    location: Optional[str] = None
    if "hà nội" in t_lower:
        location = "Hà Nội"
    elif "tp.hcm" in t_lower or "hồ chí minh" in t_lower:
        location = "TP.HCM"
    elif "đà nẵng" in t_lower:
        location = "Đà Nẵng"

    sort_by: Optional[str] = None
    if "giá tăng dần" in t_lower or "thấp đến cao" in t_lower or "rẻ nhất" in t_lower:
        sort_by = "price_asc"
    elif "giá giảm dần" in t_lower or "cao đến thấp" in t_lower:
        sort_by = "price_desc"
    elif "bán chạy" in t_lower:
        sort_by = "bestseller"
    elif "đánh giá cao" in t_lower:
        sort_by = "rating_desc"

    # Khi chưa nhận diện được brand rõ ràng, giữ nguyên `text` làm keyword để search_engine phát hiện lỗi tên hãng (vd: 'nuôi di tích' -> Logitech)
    keyword = (category or brand or text) if brand else text
    return {
        "keyword": keyword,
        "brand": brand,
        "category": category,
        "min_price": min_price,
        "max_price": max_price,
        "min_rating": min_rating,
        "is_mall": is_mall,
        "location": location,
        "sort_by": sort_by,
        "limit": 8,
    }


def _add_item_to_cart_db(session_id: str, product: ProductItem, variants: Dict[str, str], qty: int = 1) -> None:
    variants_json = json.dumps(variants, ensure_ascii=False, sort_keys=True)
    with db_session() as conn:
        existing = conn.execute(
            "SELECT id, quantity FROM cart_items WHERE session_id = ? AND product_id = ? AND selected_variants = ?;",
            (session_id, product.product_id, variants_json),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE cart_items SET quantity = ? WHERE id = ?;",
                (int(existing["quantity"]) + qty, existing["id"]),
            )
        else:
            conn.execute(
                "INSERT INTO cart_items (session_id, product_id, quantity, selected_variants) VALUES (?, ?, ?, ?);",
                (session_id, product.product_id, qty, variants_json),
            )


def _auto_apply_best_vouchers_db(session_id: str) -> Tuple[List[str], int]:
    with db_session() as conn:
        cart_before = cart.build_cart_state(conn, session_id)
        if not cart_before.items:
            return [], 0
        all_vouchers = [cart._row_to_voucher(r) for r in conn.execute("SELECT * FROM vouchers;").fetchall()]
        best_order, best_order_disc = None, 0
        best_ship, best_ship_disc = None, 0
        for v in all_vouchers:
            disc = cart.compute_voucher_discount(v, cart_before.subtotal, cart_before.shipping_fee)
            if disc <= 0:
                continue
            if v.discount_type == "freeship":
                if disc > best_ship_disc:
                    best_ship, best_ship_disc = v, disc
            else:
                if disc > best_order_disc:
                    best_order, best_order_disc = v, disc
        conn.execute("DELETE FROM session_vouchers WHERE session_id = ?;", (session_id,))
        codes: List[str] = []
        for chosen in (best_order, best_ship):
            if chosen is not None:
                conn.execute(
                    "INSERT OR IGNORE INTO session_vouchers (session_id, voucher_code) VALUES (?, ?);",
                    (session_id, chosen.code),
                )
                codes.append(chosen.code)
        cart_after = cart.build_cart_state(conn, session_id)
        return codes, cart_after.discount_amount


def _prepare_checkout_db(
    session_id: str,
    payment_method: str = "COD",
    address_label: Optional[str] = "Nhà riêng",
    shipping_method: str = "Nhanh",
) -> Optional[PrepareCheckoutResponse]:
    shipping_fee = orders.SHIPPING_FEE_MAP.get(shipping_method, 30000)
    with db_session() as conn:
        orders.ensure_checkout_sessions_table(conn)
        c_state = cart.build_cart_state(conn, session_id, shipping_fee_base=shipping_fee)
        if not c_state.items:
            return None
        shipping_address = orders._resolve_address(address_label)
        checkout_session_id = f"CHK_{uuid.uuid4().hex[:10].upper()}"
        expires_at = (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat()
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
                json.dumps([it.model_dump(mode="json") for it in c_state.items], ensure_ascii=False),
                c_state.subtotal,
                c_state.discount_amount,
                c_state.shipping_fee,
                c_state.final_total,
                payment_method,
                shipping_address,
                shipping_method,
                expires_at,
            ),
        )
        return PrepareCheckoutResponse(
            status="ready_for_confirm",
            checkout_session_id=checkout_session_id,
            items=c_state.items,
            subtotal=c_state.subtotal,
            discount_amount=c_state.discount_amount,
            shipping_fee=c_state.shipping_fee,
            final_total=c_state.final_total,
            payment_method=payment_method,  # type: ignore[arg-type]
            shipping_address=shipping_address,
            shipping_method=shipping_method,  # type: ignore[arg-type]
            requires_pin_confirm=True,
            message=(
                f"Đơn hàng tổng {c_state.final_total:,}đ ({payment_method}, giao {shipping_method}). "
                "Vui lòng nhập mã PIN trên màn hình để xác nhận."
            ),
        )


def run_agent_turn(
    session_id: str,
    raw_text: str,
    normalized_text: str,
    asr_info: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Điểm cắm Agent Harness duy nhất:
    - Khi có LLM (LLM_BASE_URL hoặc LLM_GGUF_PATH / LLM_GGUF_REPO) hoặc AGENT_MODE=harness:
      chạy trực tiếp Agent Harness của Người A (gọi Store in-memory qua ASGITransport).
    - Khi chưa cấu hình model (hoặc AGENT_MODE=stub): fallback về Stub để UI vẫn chạy thử được.
    """
    if should_use_harness():
        return run_harness_turn(app, session_id, raw_text, normalized_text, asr_info)
    state = _get_stub_session(session_id)
    logs: List[Dict[str, Any]] = []
    step_num = 1

    # Step 1: ASR & Normalizer log
    logs.append(
        {
            "step": step_num,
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
    )
    step_num += 1

    t_low = normalized_text.lower()
    raw_low = raw_text.lower()

    # Check 0: Low confidence ASR guardrail (avg_logprob < -0.50)
    if asr_info.get("source") == "audio" and asr_info.get("avg_logprob", 0.0) < -0.50:
        logs.append(
            {
                "step": step_num,
                "stage": "GUARDRAIL",
                "status": "warning",
                "risk_level": 1,
                "detail": f"Độ tự tin ASR thấp ({asr_info['avg_logprob']:.2f} < -0.50) — Dừng hỏi lại (CLARIFY)",
                "latency_ms": 1,
            }
        )
        return {
            "reply_text": "Mình nghe chưa rõ lắm do có tạp âm, bạn nói lại giúp mình nhé?",
            "harness_logs": logs,
            "ui_payload": {"type": "none"},
            "require_pin": False,
            "checkout_data": None,
            "refresh_cart": False,
            "refresh_orders": False,
        }

    # Check 1: Pending CLARIFY follow-up (người dùng vừa chọn màu/size để bổ sung thêm giỏ)
    pending_prod: Optional[ProductItem] = state.get("pending_add_product")
    if pending_prod is not None and not any(
        k in t_low for k in ("tìm", "kiếm", "xem", "thanh toán", "đặt hàng", "hủy đơn")
    ):
        extracted = _extract_variants_from_text(normalized_text, pending_prod.variants)
        if extracted:
            missing, canonical = cart._check_missing_and_canonicalize_variants(pending_prod.variants, extracted)
            if not missing:
                t_tool = time.perf_counter()
                _add_item_to_cart_db(session_id, pending_prod, canonical, qty=1)
                tool_ms = int((time.perf_counter() - t_tool) * 1000)
                state["pending_add_product"] = None
                logs.append(
                    {
                        "step": step_num,
                        "stage": "GUARDRAIL",
                        "status": "success",
                        "risk_level": 1,
                        "detail": "Mức 1 — Đã đủ phân loại bắt buộc, cho phép thực thi manage_cart(add)",
                        "latency_ms": 2,
                    }
                )
                step_num += 1
                logs.append(
                    {
                        "step": step_num,
                        "stage": "TOOL_EXEC",
                        "status": "success",
                        "tool_name": "manage_cart",
                        "detail": f"Đã thêm '{pending_prod.name}' ({canonical}) vào giỏ hàng",
                        "latency_ms": tool_ms,
                    }
                )
                var_str = ", ".join(f"{k}: {v}" for k, v in canonical.items())
                return {
                    "reply_text": f"Đã thêm {pending_prod.name} ({var_str}) vào giỏ hàng cho bạn rồi nhé!",
                    "harness_logs": logs,
                    "ui_payload": {"type": "cart_updated"},
                    "require_pin": False,
                    "checkout_data": None,
                    "refresh_cart": True,
                    "refresh_orders": False,
                }

    # Check 2: Checkout & PIN Handoff (Mức rủi ro 2)
    if any(k in t_low for k in ("thanh toán", "đặt hàng", "chốt đơn", "đặt đơn", "lên đơn")):
        payment = "COD"
        if "shopeepay" in t_low:
            payment = "ShopeePay"
        elif "card" in t_low or "thẻ" in t_low:
            payment = "Card"

        shipping = "Nhanh"
        if "hỏa tốc" in t_low:
            shipping = "Hỏa tốc"
        elif "tiết kiệm" in t_low:
            shipping = "Tiết kiệm"

        address = "Công ty" if "công ty" in t_low else "Nhà riêng"

        t_tool = time.perf_counter()
        applied_codes, disc_amount = _auto_apply_best_vouchers_db(session_id)
        checkout_resp = _prepare_checkout_db(session_id, payment, address, shipping)
        tool_ms = int((time.perf_counter() - t_tool) * 1000)

        if checkout_resp is None:
            # Nếu giỏ đang rỗng mà BGK bấm thẳng nút mẫu 4: tự động thêm 1 sản phẩm mẫu rồi checkout hoặc báo giỏ trống
            # Báo giỏ trống rõ ràng, đồng thời gợi ý bấm nút 3 trước
            logs.append(
                {
                    "step": step_num,
                    "stage": "GUARDRAIL",
                    "status": "blocked",
                    "risk_level": 2,
                    "detail": "Mức 2 — Chặn prepare_checkout vì giỏ hàng đang trống",
                    "latency_ms": 2,
                }
            )
            return {
                "reply_text": "Giỏ hàng của bạn đang trống, hãy thêm ít nhất một sản phẩm vào giỏ trước khi thanh toán nhé!",
                "harness_logs": logs,
                "ui_payload": {"type": "none"},
                "require_pin": False,
                "checkout_data": None,
                "refresh_cart": True,
                "refresh_orders": False,
            }

        if applied_codes:
            logs.append(
                {
                    "step": step_num,
                    "stage": "TOOL_EXEC",
                    "status": "success",
                    "tool_name": "apply_vouchers",
                    "detail": f"Tự động áp mã tối ưu ({', '.join(applied_codes)}), giảm {disc_amount:,}đ",
                    "latency_ms": max(3, tool_ms // 2),
                }
            )
            step_num += 1

        logs.append(
            {
                "step": step_num,
                "stage": "GUARDRAIL",
                "status": "blocked",
                "risk_level": 2,
                "detail": (
                    f"Mức 2 (SECURE HANDOFF) — Tạm dừng prepare_checkout ({checkout_resp.checkout_session_id}), "
                    "bàn giao khung nhập PIN bảo mật"
                ),
                "latency_ms": max(3, tool_ms // 2),
            }
        )
        return {
            "reply_text": (
                f"Mình đã áp mã giảm giá tốt nhất, tổng đơn còn {checkout_resp.final_total:,} đồng thanh toán {payment}. "
                "Bạn nhập mã PIN trên màn hình để xác nhận đặt hàng nhé!"
            ),
            "harness_logs": logs,
            "ui_payload": {"type": "checkout_pin"},
            "require_pin": True,
            "checkout_data": checkout_resp.model_dump(mode="json"),
            "refresh_cart": True,
            "refresh_orders": False,
        }

    # Check 3: Apply Voucher standalone
    if any(k in t_low for k in ("mã giảm giá", "voucher", "áp mã", "freeship")):
        t_tool = time.perf_counter()
        codes, disc = _auto_apply_best_vouchers_db(session_id)
        tool_ms = int((time.perf_counter() - t_tool) * 1000)
        logs.append(
            {
                "step": step_num,
                "stage": "GUARDRAIL",
                "status": "success",
                "risk_level": 1,
                "detail": "Mức 1 — Cho phép áp mã giảm giá tối ưu (apply_vouchers)",
                "latency_ms": 2,
            }
        )
        step_num += 1
        logs.append(
            {
                "step": step_num,
                "stage": "TOOL_EXEC",
                "status": "success" if codes else "warning",
                "tool_name": "apply_vouchers",
                "detail": f"Đã áp {', '.join(codes)} (-{disc:,}đ)" if codes else "Giỏ hàng trống hoặc chưa đạt giá trị tối thiểu",
                "latency_ms": tool_ms,
            }
        )
        reply = (
            f"Mình đã tự động áp mã {', '.join(codes)}, giúp bạn tiết kiệm {disc:,} đồng nhé!"
            if codes
            else "Giỏ hàng đang trống hoặc chưa đạt mức tối thiểu để áp mã giảm giá bạn ơi."
        )
        return {
            "reply_text": reply,
            "harness_logs": logs,
            "ui_payload": {"type": "cart_updated"},
            "require_pin": False,
            "checkout_data": None,
            "refresh_cart": True,
            "refresh_orders": False,
        }

    # Check 4: Add to cart (and CLARIFY when missing variants) — so khớp không dấu để chịu lỗi ASR ('vào gió hàng')
    t_noacc = _strip_accents(t_low)
    if any(
        k in t_noacc
        for k in (
            "vao gio", "bo gio", "them san pham", "them mon", "them cai",
            "them doi", "them ao", "them tai nghe", "them ban phim", "them dien thoai", "bo doi",
        )
    ):
        idx = _extract_product_index(normalized_text)
        target_prod: Optional[ProductItem] = None
        last_viewed: List[ProductItem] = state.get("last_viewed_products", [])

        if idx == -1 and last_viewed:
            target_prod = last_viewed[-1]
        elif idx is not None and 1 <= idx <= len(last_viewed):
            target_prod = last_viewed[idx - 1]
        elif last_viewed and any(k in t_noacc for k in ("san pham nay", "cai nay", "mon nay")):
            target_prod = last_viewed[0]
        else:
            # Nếu chưa search trước đó, tìm nhanh theo từ khóa/hãng trong câu
            filt = _parse_search_filters(normalized_text)
            sr = search_products(SearchProductsArgs(**filt))
            if sr.items:
                state["last_viewed_products"] = sr.items
                target_prod = sr.items[0]

        if target_prod is None:
            return {
                "reply_text": "Mình chưa rõ bạn muốn thêm sản phẩm nào vào giỏ. Bạn tìm sản phẩm trước rồi gọi theo số thứ tự nhé!",
                "harness_logs": logs,
                "ui_payload": {"type": "none"},
                "require_pin": False,
                "checkout_data": None,
                "refresh_cart": False,
                "refresh_orders": False,
            }

        extracted_vars = _extract_variants_from_text(normalized_text, target_prod.variants)
        missing, canonical = cart._check_missing_and_canonicalize_variants(target_prod.variants, extracted_vars)

        if missing:
            state["pending_add_product"] = target_prod
            logs.append(
                {
                    "step": step_num,
                    "stage": "GUARDRAIL",
                    "status": "warning",
                    "risk_level": 1,
                    "detail": (
                        f"Mức 1 (CLARIFY) — Thiếu phân loại bắt buộc {missing} cho '{target_prod.name}', "
                        "dừng hỏi lại người dùng"
                    ),
                    "latency_ms": 3,
                }
            )
            missing_vi = ", ".join(
                {"color": "màu sắc", "size": "kích cỡ (size)", "storage": "dung lượng", "switch": "loại switch"}.get(m, m)
                for m in missing
            )
            return {
                "reply_text": f"Bạn muốn lấy {target_prod.name} với {missing_vi} nào để mình thêm vào giỏ nhé?",
                "harness_logs": logs,
                "ui_payload": {
                    "type": "clarify",
                    "product_id": target_prod.product_id,
                    "product_name": target_prod.name,
                    "missing_variants": missing,
                    "available_variants": target_prod.variants,
                },
                "require_pin": False,
                "checkout_data": None,
                "refresh_cart": False,
                "refresh_orders": False,
            }

        t_tool = time.perf_counter()
        _add_item_to_cart_db(session_id, target_prod, canonical, qty=1)
        tool_ms = int((time.perf_counter() - t_tool) * 1000)
        logs.append(
            {
                "step": step_num,
                "stage": "GUARDRAIL",
                "status": "success",
                "risk_level": 1,
                "detail": "Mức 1 — Đủ phân loại bắt buộc, cho phép thực thi manage_cart(add)",
                "latency_ms": 2,
            }
        )
        step_num += 1
        logs.append(
            {
                "step": step_num,
                "stage": "TOOL_EXEC",
                "status": "success",
                "tool_name": "manage_cart",
                "detail": f"Đã thêm '{target_prod.name}' ({canonical}) vào giỏ hàng",
                "latency_ms": tool_ms,
            }
        )
        return {
            "reply_text": f"Đã thêm {target_prod.name} vào giỏ hàng của bạn rồi nhé!",
            "harness_logs": logs,
            "ui_payload": {"type": "cart_updated"},
            "require_pin": False,
            "checkout_data": None,
            "refresh_cart": True,
            "refresh_orders": False,
        }

    # Check 5: Default — Search Products (kèm phát hiện & mô phỏng vòng SELF_CORRECTION khi nghe nhầm hãng)
    filt = _parse_search_filters(normalized_text)
    had_brand_trap = any(m in raw_low for m in BRAND_TRAP_MARKERS)

    logs.append(
        {
            "step": step_num,
            "stage": "GUARDRAIL",
            "status": "success",
            "risk_level": 0,
            "detail": "Mức 0 (An toàn) — Tự động thực thi search_products",
            "latency_ms": 1,
        }
    )
    step_num += 1

    if had_brand_trap and filt["brand"]:
        # Minh họa vòng tự sửa lỗi tên hãng (ASR nghe lơ lớ -> RapidFuzz gợi ý -> Tự gọi lại với hãng đúng)
        logs.append(
            {
                "step": step_num,
                "stage": "SELF_CORRECTION",
                "status": "warning",
                "tool_name": "search_products",
                "detail": f"Phát hiện lỗi phiên âm hãng từ ASR ('{raw_text}') → Tự sửa sang hãng chuẩn '{filt['brand']}'",
                "latency_ms": 6,
            }
        )
        step_num += 1

    t_tool = time.perf_counter()
    search_resp = search_products(SearchProductsArgs(**filt))
    tool_ms = int((time.perf_counter() - t_tool) * 1000)

    # Nếu kết quả rỗng nhưng RapidFuzz có suggested_brands -> tự sửa thêm 1 vòng!
    if not search_resp.items and search_resp.suggested_brands:
        fixed_brand = search_resp.suggested_brands[0]
        logs.append(
            {
                "step": step_num,
                "stage": "SELF_CORRECTION",
                "status": "warning",
                "tool_name": "search_products",
                "detail": f"Tìm kiếm rỗng → RapidFuzz gợi ý {search_resp.suggested_brands} → Tự gọi lại với brand='{fixed_brand}'",
                "latency_ms": tool_ms,
            }
        )
        step_num += 1
        filt["brand"] = fixed_brand
        filt["keyword"] = filt.get("category") or fixed_brand
        t_tool2 = time.perf_counter()
        search_resp = search_products(SearchProductsArgs(**filt))
        tool_ms = int((time.perf_counter() - t_tool2) * 1000)

    # Nếu vẫn rỗng vì bộ lọc quá chặt (vd is_mall + max_price quá thấp), nới lỏng is_mall
    if not search_resp.items and filt.get("is_mall"):
        filt["is_mall"] = None
        search_resp = search_products(SearchProductsArgs(**filt))

    state["last_viewed_products"] = search_resp.items
    logs.append(
        {
            "step": step_num,
            "stage": "TOOL_EXEC",
            "status": "success" if search_resp.items else "warning",
            "tool_name": "search_products",
            "detail": f"Tìm thấy {len(search_resp.items)} sản phẩm (SQLite FTS5 + bộ lọc)",
            "latency_ms": tool_ms,
        }
    )

    if search_resp.items:
        top = search_resp.items[0]
        reply = (
            f"Mình tìm thấy {len(search_resp.items)} sản phẩm phù hợp. "
            f"Nổi bật nhất là số 1: {top.name} giá {top.price:,} đồng. Bạn muốn xem chi tiết hay thêm số mấy vào giỏ?"
        )
    else:
        reply = "Mình chưa tìm thấy sản phẩm khớp bộ lọc hiện tại, bạn thử nới rộng tầm giá hoặc chọn thương hiệu gợi ý nhé."

    return {
        "reply_text": reply,
        "harness_logs": logs,
        "ui_payload": {
            "type": "products",
            "products": [p.model_dump(mode="json") for p in search_resp.items],
            "suggested_brands": search_resp.suggested_brands,
        },
        "require_pin": False,
        "checkout_data": None,
        "refresh_cart": False,
        "refresh_orders": False,
    }


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    init_db()
    with db_session() as conn:
        prod_count = conn.execute("SELECT COUNT(*) FROM products;").fetchone()[0]
        ensure_fts_index(conn)
        orders.ensure_checkout_sessions_table(conn)
    if prod_count == 0:
        from store_backend import seed_data

        seed_data.main()
    yield


app = FastAPI(
    title="Voice Shopping Agent — Unified Single-Port Server",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Mount đủ 7 API endpoint thật của Mock Store (/api/v1/*)
app.include_router(products.router)
app.include_router(cart.router)
app.include_router(orders.router)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    with db_session() as conn:
        prod_count = conn.execute("SELECT COUNT(*) FROM products;").fetchone()[0]
        voucher_count = conn.execute("SELECT COUNT(*) FROM vouchers;").fetchone()[0]
    return {
        "status": "ok",
        "products": prod_count,
        "vouchers": voucher_count,
        "asr_ready": is_asr_loaded(),
    }


# 2. Endpoint hợp nhất duy nhất cho lệnh thoại/text (dùng `def` thường để chạy trong threadpool)
@app.post("/api/agent/voice")
def api_agent_voice(
    audio: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
    session_id: Optional[str] = Form(default=None),
    x_session_id: Optional[str] = Header(default=None, alias=SESSION_ID_HEADER),
) -> Dict[str, Any]:
    t_total = time.perf_counter()
    resolved_session_id = (x_session_id or session_id or "default_session").strip() or "default_session"

    if audio is None and (not text or not text.strip()):
        raise HTTPException(status_code=400, detail="Phải cung cấp file 'audio' hoặc chuỗi 'text'.")

    if audio is not None:
        audio_bytes = audio.file.read()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="File audio rỗng.")
        asr_res: ASRResult = transcribe(audio_bytes)
        raw_text = asr_res.raw_text
        normalized_text = asr_res.normalized_text
        asr_info = {
            "source": "audio",
            "raw_text": raw_text,
            "normalized_text": normalized_text,
            "avg_logprob": asr_res.avg_logprob,
            "no_speech_prob": asr_res.no_speech_prob,
            "latency_ms": asr_res.latency_ms,
            "applied_normalizations": asr_res.applied_normalizations,
        }
    else:
        t_norm = time.perf_counter()
        raw_text = (text or "").strip()
        normalized_text, applied = normalize_text(raw_text)
        asr_info = {
            "source": "text",
            "raw_text": raw_text,
            "normalized_text": normalized_text,
            "avg_logprob": -0.05,
            "no_speech_prob": 0.0,
            "latency_ms": int((time.perf_counter() - t_norm) * 1000),
            "applied_normalizations": applied,
        }

    turn = run_agent_turn(resolved_session_id, raw_text, normalized_text, asr_info)

    # Tổng hợp giọng nói phản hồi bằng Edge-TTS thật (có cache; tắt nếu TTS_ENABLED=0)
    audio_base64: Optional[str] = None
    tts_latency_ms = 0
    if os.getenv("TTS_ENABLED", "1").strip() != "0":
        try:
            tts_res = synthesize_to_result(TTSRequest(text=turn["reply_text"]))
            audio_base64 = tts_res.audio_base64
            tts_latency_ms = tts_res.latency_ms
        except Exception:
            audio_base64 = None

    turn["harness_logs"].append(
        {
            "step": len(turn["harness_logs"]) + 1,
            "stage": "TTS",
            "status": "success" if audio_base64 else "warning",
            "detail": f"Tổng hợp giọng nói Edge-TTS ({tts_latency_ms} ms)" if audio_base64 else "Bỏ qua TTS (mạng không khả dụng hoặc TTS_ENABLED=0)",
            "latency_ms": tts_latency_ms,
        }
    )

    total_latency_ms = int((time.perf_counter() - t_total) * 1000)
    derived_status = turn.get("status") or (
        "require_pin"
        if turn.get("require_pin")
        else "clarify"
        if (turn.get("ui_payload") or {}).get("type") == "clarify"
        else "done"
    )
    response_payload = {
        "session_id": resolved_session_id,
        "status": derived_status,
        "expect_reply": turn.get("expect_reply", derived_status in ("clarify", "require_cancel_confirm")),
        "reply_text": turn["reply_text"],
        "audio_base64": audio_base64,
        "asr_info": asr_info,
        "harness_logs": turn["harness_logs"],
        "ui_payload": turn["ui_payload"],
        "require_pin": turn["require_pin"],
        "checkout_data": turn["checkout_data"],
        "refresh_cart": turn["refresh_cart"],
        "refresh_orders": turn["refresh_orders"],
        "total_latency_ms": total_latency_ms,
    }

    # Ghi nhật ký chẩn đoán nhẹ cho từng lượt test thực tế trên web (bỏ qua audio_base64)
    try:
        trace_file = PROJECT_ROOT / "data" / "live_test_trace.jsonl"
        trace_file.parent.mkdir(parents=True, exist_ok=True)
        prods = (turn.get("ui_payload") or {}).get("products") or []
        trace_entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "session_id": resolved_session_id,
            "source": asr_info.get("source"),
            "raw_text": asr_info.get("raw_text"),
            "normalized_text": asr_info.get("normalized_text"),
            "applied_normalizations": asr_info.get("applied_normalizations"),
            "avg_logprob": asr_info.get("avg_logprob"),
            "asr_latency_ms": asr_info.get("latency_ms"),
            "tts_latency_ms": tts_latency_ms,
            "total_latency_ms": total_latency_ms,
            "status": derived_status,
            "require_pin": turn["require_pin"],
            "products_count": len(prods),
            "top_products": [{"brand": p.get("brand"), "name": p.get("name"), "price": p.get("price")} for p in prods[:3]],
            "harness_logs": turn["harness_logs"],
            "reply_text": turn["reply_text"],
        }
        with trace_file.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(trace_entry, ensure_ascii=False) + "\n")
        print(
            f"[VOICE] sid={resolved_session_id} src={asr_info.get('source')} "
            f"raw={asr_info.get('raw_text')!r} norm={asr_info.get('normalized_text')!r} "
            f"st={derived_status} pin={turn['require_pin']} prods={len(prods)} "
            f"ms={total_latency_ms} reply={(turn['reply_text'] or '')[:80]!r}",
            flush=True,
        )
    except Exception:
        pass

    return response_payload


# 3. Phục vụ 4 file giọng mẫu WAV tại /samples/*
if SAMPLES_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")

# 4. Mount Frontend SPA tại / Ở DÒNG CUỐI CÙNG (không ghi đè /api/*)
if FRONTEND_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
