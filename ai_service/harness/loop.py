"""Vòng lặp hữu hạn: LLM -> Validator -> Guardrail -> Store -> UI."""
import json
import re
import time
import unicodedata
from datetime import datetime, timezone

import httpx
from pydantic import ValidationError

from ai_service.harness.guardrail import Guardrail
from ai_service.harness.store_client import StoreContractError
from ai_service.harness.validator import validate_tool
from ai_service.llm.client import parse_output
from ai_service.llm.prompt_loader import load_policies, load_tools, render_prompt, response_text
from shared.schemas import (
    AgentTurnResponse, GuardrailDecisionType as Decision, HarnessStepLog,
    PendingAction, ToolCallPayload, WSEvent, WSEventType,
)


def _norm_vi_text(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(s).lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c)).replace("đ", "d")


def _extract_variants_for_product(utterance: str, product_variants: dict) -> dict:
    """
    Trích xuất chuẩn xác phân loại từ phát ngôn tiếng Việt của người dùng theo đúng schema biến thể của sản phẩm:
    - switch: hỗ trợ nói thẳng tiếng Việt 'đỏ' -> 'Red Switch', 'nâu' -> 'Brown Switch', 'xanh' -> 'Blue Switch'
      (không cần phải phát âm từ tiếng Anh 'Red/Blue/Brown Switch').
    - color, size, storage: khớp không dấu / đồng nghĩa phổ biến (vd: '100 gb'/'128' -> '128GB', 'xanh' -> 'Xanh Navy').
    """
    if not utterance or not product_variants:
        return {}
    t_norm = _norm_vi_text(utterance)
    found: dict = {}

    # 1. Color (khớp tên dài trước, vd 'xanh navy', 'xanh titan' trước 'xanh')
    if "color" in product_variants:
        colors = list(product_variants["color"])
        for opt in sorted(colors, key=len, reverse=True):
            opt_n = _norm_vi_text(opt)
            if re.search(rf"(?<!\w){re.escape(opt_n)}(?!\w)", t_norm):
                found["color"] = opt
                break
        if "color" not in found and re.search(r"(?<!\w)xanh(?!\w)", t_norm):
            xanh_opts = [opt for opt in colors if "xanh" in _norm_vi_text(opt)]
            if len(xanh_opts) == 1:
                found["color"] = xanh_opts[0]

    # 2. Switch (chỉ dùng cho bàn phím: hỗ trợ nói gọn tiếng Việt đỏ / nâu / xanh không cần nói 'switch')
    if "switch" in product_variants:
        switches = list(product_variants["switch"])
        for opt in switches:
            opt_n = _norm_vi_text(opt)
            if re.search(rf"(?<!\w){re.escape(opt_n)}(?!\w)", t_norm):
                found["switch"] = opt
                break
        if "switch" not in found:
            if re.search(r"(?<!\w)(?:do|red)(?!\w)", t_norm):
                for opt in switches:
                    if "red" in opt.lower():
                        found["switch"] = opt
                        break
            elif re.search(r"(?<!\w)(?:nau|brown)(?!\w)", t_norm):
                for opt in switches:
                    if "brown" in opt.lower():
                        found["switch"] = opt
                        break
            elif re.search(r"(?<!\w)(?:xanh|blue|blu)(?!\w)", t_norm):
                for opt in switches:
                    if "blue" in opt.lower():
                        found["switch"] = opt
                        break

    # 3. Size (giày 39..43 hoặc áo M/L/XL)
    if "size" in product_variants:
        sizes = list(product_variants["size"])
        for opt in sorted(sizes, key=len, reverse=True):
            opt_n = _norm_vi_text(opt)
            if opt_n.isdigit():
                if re.search(rf"(?<!\w){re.escape(opt_n)}(?!\w)", t_norm):
                    found["size"] = opt
                    break
            else:
                if re.search(rf"(?<!\w)(?:size|sai|co)?\s*{re.escape(opt_n)}(?!\w)", t_norm):
                    found["size"] = opt
                    break

    # 4. Storage (128GB, 256GB, 512GB — hỗ trợ cả '100 gb' / '128' do ASR)
    if "storage" in product_variants:
        storages = list(product_variants["storage"])
        for opt in storages:
            digits = re.sub(r"[^0-9]", "", opt)
            if digits and re.search(rf"(?<!\w){re.escape(digits)}\s*(?:gb|g|ghi)?(?!\w)", t_norm):
                found["storage"] = opt
                break
        if "storage" not in found and re.search(r"(?<!\w)(?:100|mot tram)\s*(?:gb|g|ghi)(?!\w)", t_norm):
            for opt in storages:
                if "128" in opt:
                    found["storage"] = opt
                    break

    return found


def _resolve_active_checkout_slots(llm_text: str, history: list[dict]) -> dict | None:
    """
    Chỉ khi người dùng đã nói rõ CẢ phương thức thanh toán lẫn địa chỉ giao hàng
    trong hội thoại thanh toán hiện tại nhưng LLM vẫn hỏi lặp lại, hợp nhất đúng
    tham số để gọi prepare_checkout (vẫn luôn đi qua Validator + Guardrail PIN).
    """
    utterances = [llm_text]
    for msg in reversed(history):
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if role == "assistant":
            low_a = content.lower()
            if any(stop in low_a for stop in ("xác nhận bằng pin", "đã chuẩn bị", "đã hủy", "đã thêm", "tìm thấy")):
                break
        elif role == "user" and content:
            utterances.append(content)
            if len(utterances) >= 4:
                break

    # Xác nhận đây thực sự là ngữ cảnh thanh toán/giao hàng (tránh kích hoạt ngoài ý muốn)
    joined_low = " ".join(utterances).lower()
    if not any(k in joined_low for k in ("thanh toán", "chốt đơn", "đặt hàng", "giao hàng", "giao về", "nhà riêng", "công ty")):
        return None

    payment_method = None
    address_label = None
    shipping_method = None
    for utt in utterances:  # ưu tiên phát ngôn mới nhất của người dùng
        low = utt.lower()
        if payment_method is None:
            if "shopeepay" in low:
                payment_method = "ShopeePay"
            elif re.search(r"\bcod\b|tiền\s*mặt", low):
                payment_method = "COD"
            elif re.search(r"\bcard\b|\bthẻ\b", low):
                payment_method = "Card"
        if address_label is None:
            if re.search(r"công\s*ty|văn\s*phòng", low):
                address_label = "Công ty"
            elif re.search(r"nhà\s*riêng|về\s*nhà|tại\s*nhà", low):
                address_label = "Nhà riêng"
        if shipping_method is None:
            if re.search(r"hỏa\s*tốc", low):
                shipping_method = "Hỏa tốc"
            elif re.search(r"tiết\s*kiệm", low):
                shipping_method = "Tiết kiệm"
            elif re.search(r"giao\s*nhanh|\bnhanh\b", low):
                shipping_method = "Nhanh"

    if payment_method and address_label:
        return {
            "payment_method": payment_method,
            "address_label": address_label,
            "shipping_method": shipping_method or "Nhanh",
        }
    return None


def result_reply(name, result):
    if hasattr(result, "message"):
        return result.message
    if name == "search_products":
        # Báo đúng số lượng sản phẩm thực sự trả về & hiển thị trên màn hình (len(result.items))
        return response_text("search", count=len(result.items)) if result.items else response_text("no_results")
    if name == "get_product_info":
        reviews = response_text(
            "reviews", positive=result.review_summary_stats.get("positive", 0),
            negative=result.review_summary_stats.get("negative", 0),
            excerpts=" ".join(review.comment for review in result.reviews[:2]),
        ) if result.reviews else ""
        return response_text("product", name=result.product.name, price=result.product.price, reviews=reviews)
    return response_text("refused")


class Harness:
    def __init__(self, llm, store, states):
        self.llm, self.store, self.states = llm, store, states
        self.policy = load_policies()
        self.guardrail = Guardrail()

    async def run(self, session_id, text, *, asr=None, emit=None, confirmation=None):
        started = time.perf_counter()
        state = self.states.get(session_id)
        steps = []
        remembered_text = text

        async def event(kind, payload):
            if emit:
                await emit(WSEvent(event_type=kind, session_id=session_id, payload=payload))

        async def log(stage, detail, status="success"):
            entry = HarnessStepLog(step=len(steps) + 1, stage=stage, status=status, detail=detail)
            steps.append(entry)
            await event(WSEventType.SHOW_HARNESS_STEP, entry.model_dump(mode="json"))

        async def finish(reply, status="done"):
            if isinstance(reply, str):
                # Ẩn tên tham số kỹ thuật (vd: (auto_best=true), (auto_best=false)) nếu LLM lỡ in ra câu nói với khách
                reply = re.sub(r"\s*\(\s*auto_best\s*=\s*(?:true|false)\s*\)", "", reply, flags=re.IGNORECASE)
                reply = re.sub(r"\bauto_best\s*=\s*(?:true|false)\b", "", reply, flags=re.IGNORECASE)
                reply = re.sub(r"\s+([?.!,])", r"\1", re.sub(r"  +", " ", reply)).strip()
            self.states.remember(state, remembered_text, reply)
            return AgentTurnResponse(
                session_id=session_id, asr=asr, reply_text=reply, status=status,
                steps=steps, latency_ms=int((time.perf_counter() - started) * 1000),
            )

        async def clarify(question, call=None):
            if state.clarify_count >= self.policy["max_clarifications"]:
                state.clarify_count = 0
                state.pending_action = None
                return await finish(response_text("clarification_limit"))
            state.clarify_count += 1
            if call:
                state.pending_action = PendingAction(tool_call=call, summary_text=question)
            await log("INTERRUPT", question, "warning")
            return await finish(question, "clarify")

        if asr:
            await log("ASR", asr.normalized_text)
        if not self.guardrail.check_asr(asr):
            return await clarify(response_text("unclear"))

        # Chỉ câu xác nhận trực tiếp của người dùng hoặc API xác nhận được mở khóa hủy đơn.
        answer = text.strip().lower().rstrip(".!? ")
        if confirmation is None:
            if answer in self.policy["confirmation"]["yes"]:
                confirmation = True
            elif answer in self.policy["confirmation"]["no"]:
                confirmation = False
        pending = state.pending_action
        if confirmation is not None:
            if not pending:
                return await finish(response_text("no_pending"))
            age = (datetime.now(timezone.utc) - pending.created_at).total_seconds()
            if age > self.policy["session"]["pending_ttl_seconds"]:
                state.pending_action = None
                return await finish(response_text("expired"))
            if not confirmation:
                state.pending_action = None
                state.clarify_count = 0
                return await finish(response_text("cancelled_action"))
            if pending.checkout_session_id:
                return await finish(response_text("pin_pending"), "require_pin_confirm")
            if pending.tool_call.name == "manage_orders" and pending.tool_call.arguments.get("action") == "cancel":
                try:
                    result = await self.store.call("manage_orders", pending.tool_call.arguments, session_id)
                    state.pending_action = None
                    state.clarify_count = 0
                    await event(WSEventType.UPDATE_ORDER, result.model_dump(mode="json"))
                    await log("TOOL_EXEC", "manage_orders.cancel")
                    return await finish(result_reply("manage_orders", result))
                except (httpx.HTTPError, StoreContractError, ValueError, KeyError):
                    await log("TOOL_EXEC", "store_unavailable", "error")
                    return await finish(response_text("unavailable"))
            # "Có" không phải một lựa chọn màu/size hoặc địa chỉ cụ thể.
            return await clarify(pending.summary_text, pending.tool_call)

        await log("CONTEXT", "session_loaded")

        # Thoát sớm (Early Exit -> clarify): người dùng gọi theo thứ tự ("số 1", "đôi số 2", "cái kia")
        # để xem chi tiết / thêm giỏ khi danh sách đang xem (last_viewed_products) còn rỗng.
        t_low = text.strip().lower()
        has_ordinal_ref = bool(
            re.search(r"\b(?:số|thứ)\s*[1-9]\b|\bcái kia\b|\bmón lúc nãy\b|\bđầu tiên\b|\bcuối cùng\b", t_low)
        )
        is_item_action = any(
            k in t_low
            for k in (
                "giỏ", "review", "chi tiết", "đánh giá", "thông tin", "thêm", "bỏ", "mở",
                "mua", "lấy", "coi", "đọc", "xem", "chốt", "nhận xét", "bình luận", "thông số", "mô tả",
            )
        )
        is_search_intent = any(k in t_low for k in ("tìm", "kiếm", "lọc", "sắp xếp"))
        if not state.last_viewed_products and has_ordinal_ref and is_item_action and not is_search_intent:
            return await clarify("Bạn chưa tìm sản phẩm nào trước đó, bạn muốn mình tìm sản phẩm gì trước nhé?")

        # Chuẩn hóa thực thể tiếng Anh đọc lệch (thương hiệu, ShopeePay/COD/Card, review/sneaker, giỏ hàng)
        # trước khi đưa vào LLM để Qwen gọi đúng tool ngay từ bước 1.
        llm_text = text
        try:
            from store_backend.search_engine import resolve_phonetic_entities_in_text

            resolved_text, entity_fixes = resolve_phonetic_entities_in_text(text)
            if entity_fixes:
                llm_text = resolved_text
                remembered_text = llm_text
                summary = ", ".join(f"'{a}' -> '{b}'" for a, b in entity_fixes)
                await log("SELF_CORRECTION", f"phonetic_entities: {summary}", "warning")
        except Exception:
            llm_text = text

        messages = [{"role": "system", "content": render_prompt(
            "agent_system", tools=load_tools(), state=self.states.context(state),
        )}, *state.history, {"role": "user", "content": llm_text}]

        seen_empty_searches = set()
        for attempt in range(self.policy["max_steps"]):
            raw = None
            try:
                raw = await self.llm.complete(messages)
                call = parse_output(raw)
                await log("LLM", "tool_call" if isinstance(call, ToolCallPayload) else "reply")
                if isinstance(call, str):
                    if state.cart.items:
                        reply_low = call.lower()
                        low_u = llm_text.lower()
                        # 1. Ưu tiên xử lý yêu cầu áp mã tự động tốt nhất nếu LLM chỉ nói miệng hoặc ảo giác giỏ trống
                        has_explicit_code = bool(re.search(r"\b(?:freeship30k|giam10pt|tech200k|fashion50k|vip15pt|newuser25k)\b", low_u))
                        if (
                            not has_explicit_code
                            and any(k in low_u for k in ("áp mã", "voucher", "mã giảm giá"))
                            and any(k in low_u for k in ("tốt nhất", "tự động", "tối ưu", "auto"))
                        ):
                            call = ToolCallPayload(name="apply_vouchers", arguments={"auto_best": True})
                            await log("SELF_CORRECTION", "resolved_auto_best_voucher", "warning")

                        # 2. Hợp nhất đủ phương thức thanh toán + địa chỉ nếu người dùng đã nói rõ (kể cả qua 2 lượt)
                        #    dù LLM hỏi lặp, nói trần thuật ("đang chuẩn bị giao...") hay ảo giác giỏ trống.
                        if isinstance(call, str) and any(
                            k in reply_low for k in ("địa chỉ", "thanh toán", "giao hàng", "chuẩn bị", "giỏ hàng", "cod", "shopeepay", "card")
                        ):
                            resolved_chk = _resolve_active_checkout_slots(llm_text, state.history)
                            if resolved_chk is not None:
                                call = ToolCallPayload(name="prepare_checkout", arguments=resolved_chk)
                                await log(
                                    "SELF_CORRECTION",
                                    f"checkout_slots_resolved: {resolved_chk['payment_method']}, {resolved_chk['address_label']}",
                                    "warning",
                                )

                        # 3. Chặn ảo giác LLM báo "giỏ hàng trống" hoặc đếm nhầm số dòng thay vì tổng quantity
                        if isinstance(call, str):
                            total_qty = sum(item.quantity for item in state.cart.items)
                            if "giỏ hàng" in reply_low and any(
                                k in reply_low for k in ("trống", "chưa có sản phẩm", "không có sản phẩm")
                            ):
                                await log("GUARDRAIL", "blocked_empty_cart_hallucination", "warning")
                                safe_reply = (
                                    f"Giỏ hàng hiện đang có {total_qty} sản phẩm "
                                    f"(tổng tạm tính {state.cart.final_total:,} đồng). "
                                    "Bạn muốn thanh toán toàn bộ bằng COD, ShopeePay hay Card?"
                                )
                                return await clarify(safe_reply)
                            m_cnt = re.search(r"(giỏ hàng(?:\s+hiện)?(?:\s+đang)?\s+có\s+)(\d+)(\s+sản phẩm)", call, flags=re.IGNORECASE)
                            if m_cnt and int(m_cnt.group(2)) != total_qty:
                                call = call[: m_cnt.start(2)] + str(total_qty) + call[m_cnt.end(2) :]
                    if isinstance(call, str) and state.pending_action is not None:
                        pcall = state.pending_action.tool_call
                        if pcall.name == "manage_cart" and pcall.arguments.get("action") in ("add", "update"):
                            pid = pcall.arguments.get("product_id")
                            prod_brief = next((p for p in state.last_viewed_products if p.product_id == pid), None)
                            if prod_brief is not None and prod_brief.variants:
                                new_vars = _extract_variants_for_product(llm_text, prod_brief.variants)
                                if new_vars:
                                    merged_vars = {**(pcall.arguments.get("variants") or {}), **new_vars}
                                    new_args = {**pcall.arguments, "variants": merged_vars}
                                    state.clarify_count = 0
                                    call = ToolCallPayload(name="manage_cart", arguments=new_args)
                                    await log("SELF_CORRECTION", f"merged_pending_variants: {merged_vars}", "warning")
                    if isinstance(call, str):
                        # Nếu LLM hỏi chọn biến thể (color/size/switch/storage) bằng text thuần mà chưa đặt pending_action,
                        # lưu lại pending_action manage_cart(add) theo sản phẩm người dùng vừa chọn để lượt trả lời sau khớp 100%.
                        if (
                            state.pending_action is None
                            and state.last_viewed_products
                            and call.endswith("?")
                            and any(k in call.lower() for k in ("color", "size", "switch", "storage", "màu", "kích cỡ", "phân loại"))
                        ):
                            m_idx = re.search(r"(?:số|thứ|#)\s*(\d+)", llm_text.lower())
                            idx_choice = int(m_idx.group(1)) if m_idx else (1 if any(k in llm_text.lower() for k in ("đầu tiên", "thứ nhất")) else None)
                            if idx_choice is not None and 1 <= idx_choice <= len(state.last_viewed_products):
                                target_p = state.last_viewed_products[idx_choice - 1]
                                pre_vars = _extract_variants_for_product(llm_text, target_p.variants)
                                pending_call = ToolCallPayload(
                                    name="manage_cart",
                                    arguments={
                                        "action": "add",
                                        "product_id": target_p.product_id,
                                        "quantity": 1,
                                        **({"variants": pre_vars} if pre_vars else {}),
                                    },
                                )
                                return await clarify(call, pending_call)
                        if call.endswith("?") or state.pending_action:
                            return await clarify(call)
                        state.clarify_count = 0
                        return await finish(call)
                # Đọc giỏ mới nhất vì người dùng cũng có thể sửa giỏ trực tiếp trên UI.
                if call.name in ("apply_vouchers", "prepare_checkout") or (
                    call.name == "manage_cart" and call.arguments.get("action") in ("update", "remove")
                ):
                    cart_result = await self.store.call("manage_cart", {"action": "view"}, session_id)
                    state.cart = cart_result.cart
                call, product = await validate_tool(call, state, self.store)
                # Hợp nhất biến thể: luôn ưu tiên giá trị hợp lệ (không để LLM ghi đè 'color: Xanh' sai lên 'color: Trắng'
                # khi người dùng nói 'xanh'/'đỏ'/'nâu' để chọn switch bàn phím!)
                if call.name == "manage_cart" and call.arguments.get("action") in ("add", "update") and product and product.variants:
                    cur_v = dict(call.arguments.get("variants") or {})
                    prev_v = {}
                    if (
                        state.pending_action is not None
                        and state.pending_action.tool_call.name == "manage_cart"
                        and state.pending_action.tool_call.arguments.get("product_id") == call.arguments.get("product_id")
                    ):
                        prev_v = dict(state.pending_action.tool_call.arguments.get("variants") or {})
                    spoken_v = _extract_variants_for_product(llm_text, product.variants)
                    # Bắt đầu từ prev_v + spoken_v, chỉ giữ giá trị từ cur_v nếu nó thực sự hợp lệ với product.variants
                    valid_cur_v = {
                        k: v for k, v in cur_v.items()
                        if k in product.variants and v in product.variants[k]
                    }
                    merged_v = {**prev_v, **valid_cur_v, **spoken_v}
                    # Giữ lại lỗi invalid thật (vd color='Vàng' khi người dùng cố tình chọn màu không tồn tại) nếu không có lựa chọn hợp lệ thay thế
                    for k_bad, v_bad in cur_v.items():
                        if k_bad not in merged_v and not (k_bad == "color" and "switch" in product.variants and "switch" in merged_v):
                            merged_v[k_bad] = v_bad
                    if merged_v != cur_v:
                        call = ToolCallPayload(name=call.name, arguments={**call.arguments, "variants": merged_v})
                        call, product = await validate_tool(call, state, self.store)
                        if len([k for k, v in merged_v.items() if v in product.variants.get(k, [])]) > len(prev_v):
                            state.clarify_count = 0
                await log("VALIDATOR", "valid")
                guard = self.guardrail.check(call, state, product)
                await log("GUARDRAIL", guard.decision.value)
                if guard.decision == Decision.CLARIFY:
                    return await clarify(guard.question, call)
                if guard.decision == Decision.CONFIRM_CANCEL:
                    state.pending_action = PendingAction(tool_call=call, summary_text=guard.question)
                    await log("INTERRUPT", guard.question, "blocked")
                    return await finish(guard.question, "require_cancel_confirm")
                if guard.decision == Decision.BLOCK:
                    return await finish(response_text("refused"))

                result = await self.store.call(call.name, call.arguments, session_id)
                await log("TOOL_EXEC", call.name)
                if call.name == "search_products" and not result.items:
                    # Nếu LLM kéo theo `category` cũ từ lịch sử phiên (vd: 'Giày sneaker' cho brand='Logitech')
                    # dù câu nói hiện tại KHÔNG hề nhắc tên danh mục nào, tự gỡ `category` thừa và tìm lại 1 lần.
                    if call.arguments.get("brand") and call.arguments.get("category"):
                        _cat_cue_pat = (
                            r"(?i)\b(?:giày|giay|sneaker|áo|ao|thun|tai\s*nghe|điện\s*thoại|dien\s*thoai|"
                            r"bàn\s*phím|ban\s*phim|phím|laptop|tủ\s*lạnh|tu\s*lanh|máy\s*giặt|may\s*giat|"
                            r"đồng\s*hồ|dong\s*ho|tivi|tv|loa|chuột|chuot|quần|quan|váy|vay|balo|túi|tui)\b"
                        )
                        if not re.search(_cat_cue_pat, llm_text):
                            clean_args = {k: v for k, v in call.arguments.items() if k != "category"}
                            retry_res = await self.store.call("search_products", clean_args, session_id)
                            if retry_res.items:
                                call = ToolCallPayload(name="search_products", arguments=clean_args)
                                result = retry_res
                                await log("SELF_CORRECTION", "dropped_stale_category", "warning")

                if call.name == "search_products" and not result.items:
                    suggested = list(result.suggested_brands or [])
                    hint_msg = result.hint
                    # Cầu nối LLM <-> Search: nếu LLM lỡ cắt rơi cụm tên hãng bị ASR đọc lệch (vd: 'lô di tích')
                    # khỏi arguments khiến Store trả suggested_brands=[], dò lại trực tiếp trên câu nói gốc `text`.
                    if not suggested:
                        try:
                            from store_backend.search_engine import suggest_brands_for_text

                            suggested = suggest_brands_for_text(text, exclude_brand=call.arguments.get("brand"), top_k=3)
                            if suggested:
                                hint_msg = (
                                    f"Gợi ý các thương hiệu gần giống với câu nói của người dùng trong kho: {', '.join(suggested)}. "
                                    "Hãy gọi lại search_products với tham số brand là tên hãng gợi ý (không giữ keyword bị lỗi phiên âm)."
                                )
                        except Exception:
                            suggested = []
                    if suggested:
                        search_sig = json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)
                        if search_sig not in seen_empty_searches:
                            seen_empty_searches.add(search_sig)
                            feedback = {"suggested_brands": suggested, "hint": hint_msg}
                            messages.extend([
                                {"role": "assistant", "content": json.dumps(call.model_dump(), ensure_ascii=False)},
                                {"role": "user", "content": render_prompt("self_correction", feedback=feedback)},
                            ])
                            await log("SELF_CORRECTION", f"suggested_brands: {suggested}", "warning")
                            continue
                self.states.update(state, call.name, result)
                if call.name == "manage_cart" and result.status == "missing_variants":
                    return await clarify(response_text("missing_variants", fields=result.missing_variants,
                                                       options=result.available_variants), call)
                if call.name == "prepare_checkout":
                    if result.status != "ready_for_confirm":
                        return await clarify(result.message, call)
                    # prepare không phải commit; tuyệt đối không gọi endpoint confirm-pin từ Harness.
                    if not result.requires_pin_confirm or not result.checkout_session_id:
                        await log("INTERRUPT", "invalid_checkout_handoff", "blocked")
                        return await finish(response_text("unavailable"))
                    state.pending_action = PendingAction(
                        tool_call=call, checkout_session_id=result.checkout_session_id,
                        summary_text=response_text("pin"),
                    )
                    state.clarify_count = 0
                    await event(WSEventType.REQUIRE_PIN_CONFIRM, result.model_dump(mode="json"))
                    await log("INTERRUPT", "require_pin_confirm", "blocked")
                    return await finish(response_text("pin"), "require_pin_confirm")
                kind = {
                    "search_products": WSEventType.SHOW_PRODUCTS,
                    "get_product_info": WSEventType.SHOW_PRODUCT_DETAIL,
                    "manage_cart": WSEventType.UPDATE_CART,
                    "apply_vouchers": WSEventType.UPDATE_CART,
                    "manage_orders": WSEventType.UPDATE_ORDER,
                }[call.name]
                payload = result.cart.model_dump(mode="json") if hasattr(result, "cart") else result.model_dump(mode="json")
                await event(kind, payload)
                state.pending_action = None
                state.clarify_count = 0
                return await finish(result_reply(call.name, result))
            except StoreContractError:
                await log("TOOL_EXEC", "invalid_store_response", "error")
                return await finish(response_text("unavailable"))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in (400, 404, 422):
                    await log("TOOL_EXEC", "http_error", "error")
                    return await finish(response_text("unavailable"))
                feedback = {"error": "not_found_or_invalid_request", "http_status": exc.response.status_code}
            except httpx.HTTPError:
                await log("TOOL_EXEC", "connection_error", "error")
                return await finish(response_text("unavailable"))
            except (ValueError, KeyError, TypeError, ValidationError) as exc:
                feedback = {"error": str(exc)}
            if isinstance(raw, str) and raw:
                messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": render_prompt("self_correction", feedback=feedback)})
            await log("SELF_CORRECTION", "invalid_tool_call", "warning")

        await log("INTERRUPT", "max_steps_reached", "blocked")
        return await finish(response_text("max_steps"), "max_steps_reached")
