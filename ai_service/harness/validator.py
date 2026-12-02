"""Tách lỗi schema (model có thể sửa) và thông tin thiếu (người dùng phải chọn)."""
from shared.schemas import TOOL_ARGS_SCHEMA_MAP, ToolCallPayload

_VARIANT_KEYS = ("color", "size", "storage", "switch")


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
