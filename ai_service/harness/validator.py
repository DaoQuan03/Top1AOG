"""Tách lỗi schema (model có thể sửa) và thông tin thiếu (người dùng phải chọn)."""
import re
import unicodedata

from shared.schemas import TOOL_ARGS_SCHEMA_MAP, ToolCallPayload

_VARIANT_KEYS = ("color", "size", "storage", "switch")


def _norm_vi(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(s).strip().lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c)).replace("đ", "d")


def _canonicalize_variant_value(key: str, raw_val: str, available: list[str]) -> str:
    """Ánh xạ linh hoạt tiếng Việt / chữ thường về đúng nhãn chuẩn trong product.variants."""
    val = str(raw_val).strip()
    if not val or not available:
        return val
    if val in available:
        return val
    vn = _norm_vi(val)
    norm_map = {_norm_vi(opt): opt for opt in available}
    if vn in norm_map:
        return norm_map[vn]
    if key == "switch":
        if any(tok in vn for tok in ("do", "red")):
            for opt in available:
                if "red" in opt.lower():
                    return opt
        if any(tok in vn for tok in ("nau", "brown")):
            for opt in available:
                if "brown" in opt.lower():
                    return opt
        if any(tok in vn for tok in ("xanh", "blue", "blu")):
            for opt in available:
                if "blue" in opt.lower():
                    return opt
    if key == "storage":
        digits = re.sub(r"[^0-9]", "", vn)
        if digits in ("100", "128"):
            digits = "128"
        for opt in available:
            if digits and re.sub(r"[^0-9]", "", opt) == digits:
                return opt
    if key == "color" and vn == "xanh":
        xanh_opts = [opt for opt in available if "xanh" in _norm_vi(opt)]
        if len(xanh_opts) == 1:
            return xanh_opts[0]
    if key == "size":
        clean_sz = re.sub(r"^(?:size|sai|co)\s*", "", vn).strip()
        if clean_sz in norm_map:
            return norm_map[clean_sz]
    return val


async def validate_tool(call, state, store):
    schema = TOOL_ARGS_SCHEMA_MAP[call.name]
    arguments = dict(call.arguments)
    if call.name in ("search_products", "manage_cart"):
        # Nếu LLM đặt color/size/storage/switch ở cấp ngoài, gom vào dict `variants` hợp lệ.
        moved = {k: arguments.pop(k) for k in _VARIANT_KEYS if k in arguments}
        if moved:
            raw_variants = arguments.get("variants")
            merged = dict(raw_variants) if isinstance(raw_variants, dict) else {}
            for k, v in moved.items():
                if v is not None and str(v).strip():
                    merged.setdefault(k, str(v).strip())
            if merged:
                arguments["variants"] = merged
        if isinstance(arguments.get("variants"), dict):
            arguments["variants"] = {
                str(k): str(v).strip()
                for k, v in arguments["variants"].items()
                if v is not None and str(v).strip()
            }
    if call.name == "search_products":
        for price_key in ("min_price", "max_price"):
            val = arguments.get(price_key)
            if isinstance(val, float) and val.is_integer():
                arguments[price_key] = int(val)
            elif isinstance(val, str) and val.strip().isdigit():
                arguments[price_key] = int(val.strip())
        if isinstance(arguments.get("min_rating"), int):
            arguments["min_rating"] = float(arguments["min_rating"])
    extras = set(arguments) - set(schema.model_fields)
    if extras:
        raise ValueError(f"Tham số không được khai báo: {sorted(extras)}")
    if call.name == "search_products" and arguments.get("sort_by"):
        # Bộ lọc mới chỉ ghi đè phần người dùng vừa thay đổi.
        inherited = {k: v for k, v in state.active_filters.items() if k in schema.model_fields}
        arguments = {**inherited, **arguments}
    validated = schema.model_validate(arguments, strict=True)
    arguments = validated.model_dump(exclude_none=True)
    product = None
    product_id = arguments.get("product_id")
    if product_id:
        viewed = next((p for p in state.last_viewed_products if p.product_id == product_id), None)
        # Kiểm tra tồn tại với API đọc; không thể xác thực chỉ bằng prefix TIKI_.
        if not viewed or call.name == "manage_cart":
            result = await store.call("get_product_info", {"product_id": product_id}, state.session_id)
            product = result.product
        else:
            product = viewed
    if call.name == "manage_cart" and arguments["action"] in ("add", "update") and product and product.variants:
        cur_vars = dict(arguments.get("variants") or {})
        for vk, vv in list(cur_vars.items()):
            if vk in product.variants and vv:
                cur_vars[vk] = _canonicalize_variant_value(vk, vv, product.variants[vk])
        if cur_vars:
            arguments["variants"] = cur_vars
    if call.name == "manage_cart" and arguments["action"] in ("update", "remove"):
        item = next((p for p in state.cart.items if p.product_id == product_id), None)
        if not item:
            raise ValueError("Sản phẩm không có trong giỏ hiện tại.")
        if arguments["action"] == "update":
            arguments["variants"] = {**item.selected_variants, **arguments.get("variants", {})}
    if call.name == "prepare_checkout" and arguments.get("item_ids") is not None:
        cart_ids = {p.product_id for p in state.cart.items}
        if not arguments["item_ids"] or not set(arguments["item_ids"]).issubset(cart_ids):
            raise ValueError("item_ids phải là danh sách sản phẩm có trong giỏ.")
    if call.name == "manage_orders" and arguments["action"] in ("status", "cancel"):
        result = await store.call("manage_orders", {"action": "status", "order_id": arguments["order_id"]}, state.session_id)
        if result.status != "ok" or not result.order or result.order.order_id != arguments["order_id"]:
            raise ValueError("order_id không tồn tại trong phiên hiện tại.")
    return ToolCallPayload(name=call.name, arguments=arguments), product
