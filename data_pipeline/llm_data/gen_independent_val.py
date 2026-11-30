"""Tạo bộ validation tiếng Việt tự nhiên, độc lập (không dùng template của gen_mock_dataset)."""
import argparse
import hashlib
import json
from pathlib import Path

from ai_service.llm.prompt_loader import render_prompt, resolve_path
from data_pipeline.llm_data.gen_llm_dataset import (
    load_config,
    near_duplicate,
    read_jsonl,
    user_tokens,
    validate_sample,
    write_jsonl,
)
from shared.schemas import CatalogSummary, SessionState

# 6 sản phẩm tồn tại đồng thời trong cả catalog_summary.json (30 mẫu) và mock_store.db đã lọc (347 mẫu).
ANCHOR_IDS = [
    "TIKI_160906816",  # 0: Tai nghe Sony (549,000, color)
    "TIKI_200029008",  # 1: Bàn phím Sony (695,520, color + switch)
    "TIKI_200029120",  # 2: Bàn phím Samsung (496,800, color + switch)
    "TIKI_278505394",  # 3: Điện thoại Samsung A17 LTE (6,990,000, color + storage)
    "TIKI_278890829",  # 4: Điện thoại Samsung A17 5G (6,990,000, color + storage)
    "TIKI_279732010",  # 5: Điện thoại Samsung A07s (5,990,000, color + storage)
]


def _pick_products(catalog):
    by_id = {p["product_id"]: p for p in catalog.sample_products}
    if all(pid in by_id for pid in ANCHOR_IDS):
        return [by_id[pid] for pid in ANCHOR_IDS]
    # Fallback nếu người dùng cung cấp catalog hoàn toàn mới: chọn 6 sản phẩm đầu tiên có biến thể.
    with_variants = [p for p in catalog.sample_products if p.get("variants")]
    if len(with_variants) < 3:
        raise ValueError("Catalog cần ít nhất 3 sản phẩm có biến thể để tạo bộ đánh giá độc lập.")
    return [with_variants[i % len(with_variants)] for i in range(6)]


def _brief(product, index):
    return {
        "index": index,
        "product_id": product["product_id"],
        "name": product["name"],
        "brand": product["brand"],
        "price": product["price"],
        "rating": product["rating"],
        "variants": product["variants"],
    }


def _cart_item(product, quantity=1, variants=None):
    chosen = variants or {k: v[0] for k, v in product["variants"].items()}
    return {
        "product_id": product["product_id"],
        "name": product["name"],
        "brand": product["brand"],
        "unit_price": product["price"],
        "quantity": quantity,
        "selected_variants": chosen,
        "subtotal": product["price"] * quantity,
    }


def _make_state(viewed=None, cart_items=None, active_filters=None, default_address=None):
    state = SessionState(session_id="independent-eval").model_dump(mode="json")
    if viewed:
        state["last_viewed_products"] = [_brief(p, idx) for idx, p in enumerate(viewed, 1)]
    if cart_items:
        subtotal = sum(item["subtotal"] for item in cart_items)
        state["cart"].update(items=cart_items, subtotal=subtotal, final_total=subtotal)
    if active_filters:
        state["active_filters"] = active_filters
    if default_address is not None:
        state["default_address"] = default_address
    return state


def _row(scenario_id, scenario, user_text, state, *, call=None, answer_text=None, guardrail="EXECUTE", bad=None, feedback=None):
    messages = [{"role": "user", "content": user_text}]
    correction = None
    if bad is not None and feedback is not None:
        messages.append({"role": "assistant", "content": bad})
        messages.append({"role": "user", "content": render_prompt("self_correction", feedback=feedback)})
        correction = {"bad_output": bad, "feedback": feedback}
    if call is not None:
        answer = json.dumps(call, ensure_ascii=False)
        slots = call["arguments"]
    else:
        answer = answer_text
        slots = {}
    messages.append({"role": "assistant", "content": answer})
    return {
        "scenario_id": scenario_id,
        "scenario": scenario,
        "data_origin": "handcrafted_independent",
        "tags": [scenario, "independent_eval", "natural_vi"],
        "session_state": state,
        "messages": messages,
        "expected": {
            "tool_call": call,
            "slots": slots,
            "guardrail": guardrail,
            "correction": correction,
        },
    }


def build_independent_samples(catalog):
    p0, p1, p2, p3, p4, p5 = _pick_products(catalog)
    samples = []

    # =========================================================================
    # 1. search_products (28 mẫu tự nhiên, đa dạng điều kiện lọc & sắp xếp)
    # =========================================================================
    search_cases = [
        ("hc_search_01", "Kiếm thử mấy mẫu tai nghe Sony tầm dưới 1 triệu rưỡi coi.",
         {"category": "Tai nghe", "brand": "Sony", "max_price": 1500000}, {}),
        ("hc_search_02", "Có con điện thoại Samsung nào giá dưới 7 củ không?",
         {"category": "Điện thoại", "brand": "Samsung", "max_price": 7000000}, {}),
        ("hc_search_03", "Tìm bàn phím Logitech khoảng từ 500 nghìn đến 2 triệu đi.",
         {"category": "Bàn phím", "brand": "Logitech", "min_price": 500000, "max_price": 2000000}, {}),
        ("hc_search_04", "Lọc cho tôi giày sneaker Nike chính hãng Mall bán ở TP.HCM.",
         {"category": "Giày sneaker", "brand": "Nike", "is_mall": True, "location": "TP.HCM"}, {}),
        ("hc_search_05", "Xem mấy mẫu tai nghe Apple có đánh giá từ 4.5 sao trở lên tại Hà Nội.",
         {"category": "Tai nghe", "brand": "Apple", "min_rating": 4.5, "location": "Hà Nội"}, {}),
        ("hc_search_06", "Tìm điện thoại Xiaomi giá từ 3 củ đến 6 củ nhé.",
         {"category": "Điện thoại", "brand": "Xiaomi", "min_price": 3000000, "max_price": 6000000}, {}),
        ("hc_search_07", "Cho xem tai nghe JBL hàng Mall ở Đà Nẵng đi bạn.",
         {"category": "Tai nghe", "brand": "JBL", "is_mall": True, "location": "Đà Nẵng"}, {}),
        ("hc_search_08", "Tìm đôi giày sneaker Puma dưới 2 triệu đồng.",
         {"category": "Giày sneaker", "brand": "Puma", "max_price": 2000000}, {}),
        ("hc_search_09", "Sắp xếp lại danh sách đang lọc theo giá tăng dần giúp mình.",
         {"category": "Tai nghe", "brand": "Sony", "sort_by": "price_asc"},
         {"category": "Tai nghe", "brand": "Sony"}),
        ("hc_search_10", "Giữ nguyên bộ lọc hiện tại, xếp mấy món bán chạy nhất lên đầu nhé.",
         {"category": "Điện thoại", "brand": "Samsung", "sort_by": "bestseller"},
         {"category": "Điện thoại", "brand": "Samsung"}),
        ("hc_search_11", "Vẫn giữ lọc cũ rồi xếp theo giá từ cao xuống thấp xem sao.",
         {"category": "Bàn phím", "brand": "Logitech", "sort_by": "price_desc"},
         {"category": "Bàn phím", "brand": "Logitech"}),
        ("hc_search_12", "Giữ mấy tiêu chí nãy giờ, ưu tiên đánh giá cao nhất lên trước.",
         {"category": "Giày sneaker", "brand": "Nike", "sort_by": "rating_desc"},
         {"category": "Giày sneaker", "brand": "Nike"}),
        ("hc_search_13", "Tìm điện thoại Apple hàng Mall tại Hà Nội.",
         {"category": "Điện thoại", "brand": "Apple", "is_mall": True, "location": "Hà Nội"}, {}),
        ("hc_search_14", "Có mẫu bàn phím nào dưới 800 nghìn ở TP.HCM không?",
         {"category": "Bàn phím", "max_price": 800000, "location": "TP.HCM"}, {}),
        ("hc_search_15", "Tìm tai nghe đánh giá từ 4.8 sao trở lên ở Đà Nẵng.",
         {"category": "Tai nghe", "min_rating": 4.8, "location": "Đà Nẵng"}, {}),
        ("hc_search_16", "Lọc giày sneaker giá từ 1 triệu tới 3 triệu rưỡi.",
         {"category": "Giày sneaker", "min_price": 1000000, "max_price": 3500000}, {}),
        ("hc_search_17", "Tìm điện thoại Samsung đánh giá từ 4.5 sao tại Đà Nẵng.",
         {"category": "Điện thoại", "brand": "Samsung", "min_rating": 4.5, "location": "Đà Nẵng"}, {}),
        ("hc_search_18", "Kiếm tai nghe Xiaomi giá rẻ nhất xếp từ thấp đến cao coi.",
         {"category": "Tai nghe", "brand": "Xiaomi", "sort_by": "price_asc"}, {}),
        ("hc_search_19", "Tìm bàn phím Logitech bán chạy nhất hiện nay.",
         {"category": "Bàn phím", "brand": "Logitech", "sort_by": "bestseller"}, {}),
        ("hc_search_20", "Cho mình xem giày sneaker Puma hàng Mall ở Hà Nội.",
         {"category": "Giày sneaker", "brand": "Puma", "is_mall": True, "location": "Hà Nội"}, {}),
        ("hc_search_21", "Tìm tai nghe Sony từ 400 nghìn đến 2 triệu rưỡi.",
         {"category": "Tai nghe", "brand": "Sony", "min_price": 400000, "max_price": 2500000}, {}),
        ("hc_search_22", "Có con điện thoại Apple nào dưới 15 củ không?",
         {"category": "Điện thoại", "brand": "Apple", "max_price": 15000000}, {}),
        ("hc_search_23", "Tìm bàn phím Samsung dưới 1 củ ở Hà Nội.",
         {"category": "Bàn phím", "brand": "Samsung", "max_price": 1000000, "location": "Hà Nội"}, {}),
        ("hc_search_24", "Xem mấy đôi giày sneaker Nike đánh giá trên 4.5 sao nhé.",
         {"category": "Giày sneaker", "brand": "Nike", "min_rating": 4.5}, {}),
        ("hc_search_25", "Tìm tai nghe JBL dưới 1 triệu 2.",
         {"category": "Tai nghe", "brand": "JBL", "max_price": 1200000}, {}),
        ("hc_search_26", "Tìm điện thoại Xiaomi hàng Mall bán tại TP.HCM.",
         {"category": "Điện thoại", "brand": "Xiaomi", "is_mall": True, "location": "TP.HCM"}, {}),
        ("hc_search_27", "Tìm bàn phím Sony đánh giá từ 4.0 sao ở TP.HCM.",
         {"category": "Bàn phím", "brand": "Sony", "min_rating": 4.0, "location": "TP.HCM"}, {}),
        ("hc_search_28", "Tìm tai nghe Apple xếp theo giá giảm dần.",
         {"category": "Tai nghe", "brand": "Apple", "sort_by": "price_desc"}, {}),
    ]
    for sid, text, args, active_filters in search_cases:
        samples.append(_row(
            sid, "search_products", text,
            _make_state(viewed=[p0, p3, p1], active_filters=active_filters),
            call={"name": "search_products", "arguments": args},
        ))

    # =========================================================================
    # 2. get_product_info (12 mẫu: tham chiếu sản phẩm số 1, 2 và 3)
    # =========================================================================
    info_cases = [
        ("hc_info_01", "Mở thông tin chi tiết cái đầu tiên kèm toàn bộ review đi.", [p0, p1, p3], p0, "all"),
        ("hc_info_02", "Cho xem chi tiết mẫu số 2 và lọc mấy đánh giá chê thôi.", [p0, p1, p3], p1, "negative"),
        ("hc_info_03", "Kiểm tra sản phẩm thứ 3 xem người mua khen gì nhiều.", [p0, p1, p3], p3, "positive"),
        ("hc_info_04", "Xem kỹ hơn chiếc điện thoại số 1 với tất cả đánh giá.", [p4, p5, p3], p4, "all"),
        ("hc_info_05", "Đọc review tiêu cực của sản phẩm thứ 2 giúp tôi.", [p4, p5, p3], p5, "negative"),
        ("hc_info_06", "Cho xem chi tiết món số 3 cùng nhận xét tích cực nhé.", [p4, p5, p3], p3, "positive"),
        ("hc_info_07", "Xem cấu hình và tất cả bình luận của mẫu bàn phím số 1.", [p2, p1, p0], p2, "all"),
        ("hc_info_08", "Món thứ 2 có ai chê không, xem chi tiết và review tiêu cực.", [p2, p1, p0], p1, "negative"),
        ("hc_info_09", "Xem chi tiết cái tai nghe thứ 3 và mấy đánh giá tốt đi.", [p2, p1, p0], p0, "positive"),
        ("hc_info_10", "Cho tôi coi thông số chi tiết mẫu số 1 với toàn bộ đánh giá.", [p3, p0, p2], p3, "all"),
        ("hc_info_11", "Mở chi tiết sản phẩm số 2 xem đánh giá tích cực nha.", [p3, p0, p2], p0, "positive"),
        ("hc_info_12", "Coi thử chi tiết cái thứ 3 xem có review nào tiêu cực không.", [p3, p0, p2], p2, "negative"),
    ]
    for sid, text, viewed, target_p, rfilter in info_cases:
        samples.append(_row(
            sid, "get_product_info", text,
            _make_state(viewed=viewed),
            call={"name": "get_product_info", "arguments": {
                "product_id": target_p["product_id"],
                "include_reviews": True,
                "review_filter": rfilter,
            }},
        ))

    # =========================================================================
    # 3. manage_cart (20 mẫu: add index 1/2/3, update qty/variant, remove, view)
    # =========================================================================
    cart_cases = [
        ("hc_cart_01", "Bỏ 1 cái sản phẩm số 1 màu Đen vào giỏ giúp mình.",
         _make_state(viewed=[p0, p1, p3]),
         {"action": "add", "product_id": p0["product_id"], "quantity": 1, "variants": {"color": "Đen"}}),
        ("hc_cart_02", "Lấy 2 cái mẫu số 2, màu Trắng, Blue Switch cho vào giỏ đi.",
         _make_state(viewed=[p0, p1, p3]),
         {"action": "add", "product_id": p1["product_id"], "quantity": 2, "variants": {"color": "Trắng", "switch": "Blue Switch"}}),
        ("hc_cart_03", "Thêm chiếc thứ 3 vào giỏ, bản 256GB màu Xanh Titan, số lượng 1.",
         _make_state(viewed=[p0, p1, p3]),
         {"action": "add", "product_id": p3["product_id"], "quantity": 1, "variants": {"color": "Xanh Titan", "storage": "256GB"}}),
        ("hc_cart_04", "Cho 3 chiếc sản phẩm số 1 màu Bạc vào giỏ hàng.",
         _make_state(viewed=[p0, p2, p4]),
         {"action": "add", "product_id": p0["product_id"], "quantity": 3, "variants": {"color": "Bạc"}}),
        ("hc_cart_05", "Đặt mẫu số 2 vào giỏ, màu Xám, Red Switch, 1 cái thôi.",
         _make_state(viewed=[p0, p2, p4]),
         {"action": "add", "product_id": p2["product_id"], "quantity": 1, "variants": {"color": "Xám", "switch": "Red Switch"}}),
        ("hc_cart_06", "Lấy 2 máy số 3 bản 512GB màu Tím bỏ vào giỏ nhé.",
         _make_state(viewed=[p0, p2, p4]),
         {"action": "add", "product_id": p4["product_id"], "quantity": 2, "variants": {"color": "Tím", "storage": "512GB"}}),
        ("hc_cart_07", "Thêm sản phẩm số 1 bản 128GB màu Đen, 1 chiếc vào giỏ.",
         _make_state(viewed=[p5, p0, p1]),
         {"action": "add", "product_id": p5["product_id"], "quantity": 1, "variants": {"color": "Đen", "storage": "128GB"}}),
        ("hc_cart_08", "Bỏ mẫu số 3 màu Đen, Brown Switch số lượng 2 vào giỏ luôn.",
         _make_state(viewed=[p5, p0, p1]),
         {"action": "add", "product_id": p1["product_id"], "quantity": 2, "variants": {"color": "Đen", "switch": "Brown Switch"}}),
        ("hc_cart_09", "Chỉnh số lượng mẫu số 1 trong giỏ lên thành 3 cái đi.",
         _make_state(viewed=[p0, p1], cart_items=[_cart_item(p0, 1, {"color": "Đen"})]),
         {"action": "update", "product_id": p0["product_id"], "quantity": 3}),
        ("hc_cart_10", "Đổi số lượng chiếc bàn phím trong giỏ thành 2 giúp mình.",
         _make_state(viewed=[p1, p2], cart_items=[_cart_item(p1, 1, {"color": "Đen", "switch": "Red Switch"})]),
         {"action": "update", "product_id": p1["product_id"], "quantity": 2}),
        ("hc_cart_11", "Sửa số lượng điện thoại số 1 trong giỏ thành 4 chiếc.",
         _make_state(viewed=[p3, p4], cart_items=[_cart_item(p3, 1, {"color": "Đen", "storage": "128GB"})]),
         {"action": "update", "product_id": p3["product_id"], "quantity": 4}),
        ("hc_cart_12", "Giảm số lượng tai nghe số 1 trong giỏ xuống còn 1 thôi.",
         _make_state(viewed=[p0, p3], cart_items=[_cart_item(p0, 3, {"color": "Trắng"})]),
         {"action": "update", "product_id": p0["product_id"], "quantity": 1}),
        ("hc_cart_13", "Đổi màu chiếc tai nghe trong giỏ sang màu Xanh giúp mình.",
         _make_state(viewed=[p0, p1], cart_items=[_cart_item(p0, 1, {"color": "Đen"})]),
         {"action": "update", "product_id": p0["product_id"], "variants": {"color": "Xanh"}}),
        ("hc_cart_14", "Xóa sản phẩm số 1 ra khỏi giỏ hàng đi bạn.",
         _make_state(viewed=[p0, p1], cart_items=[_cart_item(p0, 1, {"color": "Đen"})]),
         {"action": "remove", "product_id": p0["product_id"]}),
        ("hc_cart_15", "Bỏ chiếc điện thoại số 1 khỏi giỏ, không mua nữa.",
         _make_state(viewed=[p3, p5], cart_items=[_cart_item(p3, 1, {"color": "Tím", "storage": "256GB"})]),
         {"action": "remove", "product_id": p3["product_id"]}),
        ("hc_cart_16", "Gỡ mẫu bàn phím số 1 trong giỏ ra giúp tôi.",
         _make_state(viewed=[p2, p1], cart_items=[_cart_item(p2, 2, {"color": "Xám", "switch": "Blue Switch"})]),
         {"action": "remove", "product_id": p2["product_id"]}),
        ("hc_cart_17", "Trong giỏ hàng của tôi đang có những món nào rồi?",
         _make_state(viewed=[p0, p1], cart_items=[_cart_item(p0, 1, {"color": "Đen"})]),
         {"action": "view"}),
        ("hc_cart_18", "Mở giỏ hàng ra kiểm tra lại giúp mình nha.",
         _make_state(viewed=[p3, p4], cart_items=[_cart_item(p3, 1, {"color": "Đen", "storage": "128GB"})]),
         {"action": "view"}),
        ("hc_cart_19", "Cho xem giỏ hàng lúc này tổng hết bao nhiêu.",
         _make_state(viewed=[p2, p0]),
         {"action": "view"}),
        ("hc_cart_20", "Kiểm tra giỏ hiện tại đi bạn.",
         _make_state(viewed=[p5, p0], cart_items=[_cart_item(p5, 1, {"color": "Trắng", "storage": "256GB"})]),
         {"action": "view"}),
    ]
    for sid, text, state, args in cart_cases:
        samples.append(_row(
            sid, "manage_cart", text, state,
            call={"name": "manage_cart", "arguments": args},
        ))

    # =========================================================================
    # 4. apply_vouchers (12 mẫu: auto_best + cả 6 mã voucher)
    # =========================================================================
    cart_big = [_cart_item(p3, 1, {"color": "Đen", "storage": "256GB"})]
    voucher_cases = [
        ("hc_voucher_01", "Tự tìm mã giảm giá nào lợi nhất rồi áp vào giỏ cho mình.", {"auto_best": True}),
        ("hc_voucher_02", "Có voucher nào giảm mạnh nhất thì tự động áp luôn đi.", {"auto_best": True}),
        ("hc_voucher_03", "Giúp mình chọn mã ưu đãi tối ưu cho giỏ hàng này.", {"auto_best": True}),
        ("hc_voucher_04", "Áp giúp tôi mã tốt nhất hiện có nhé.", {"auto_best": True}),
        ("hc_voucher_05", "Thử dùng mã FREESHIP30K cho đơn trong giỏ xem được không.", {"auto_best": False, "voucher_code": "FREESHIP30K"}),
        ("hc_voucher_06", "Nhập mã giảm giá GIAM10PT vào giỏ hàng đi bạn.", {"auto_best": False, "voucher_code": "GIAM10PT"}),
        ("hc_voucher_07", "Cho mình áp mã TECH200K cho giỏ này nhé.", {"auto_best": False, "voucher_code": "TECH200K"}),
        ("hc_voucher_08", "Dùng mã FASHION50K cho giỏ hàng giúp mình.", {"auto_best": False, "voucher_code": "FASHION50K"}),
        ("hc_voucher_09", "Áp mã VIP15PT vào giỏ hiện tại luôn.", {"auto_best": False, "voucher_code": "VIP15PT"}),
        ("hc_voucher_10", "Thử áp voucher NEWUSER25K xem có giảm thêm không.", {"auto_best": False, "voucher_code": "NEWUSER25K"}),
        ("hc_voucher_11", "Mình có mã TECH200K, áp vô giỏ hàng giúp với.", {"auto_best": False, "voucher_code": "TECH200K"}),
        ("hc_voucher_12", "Chọn mã khuyến mãi tốt nhất tự áp giùm tôi nha.", {"auto_best": True}),
    ]
    for sid, text, args in voucher_cases:
        samples.append(_row(
            sid, "apply_vouchers", text,
            _make_state(viewed=[p3, p0], cart_items=cart_big),
            call={"name": "apply_vouchers", "arguments": args},
        ))

    # =========================================================================
    # 5. prepare_checkout (12 mẫu — tất cả đều CONFIRM_PIN)
    # =========================================================================
    checkout_cases = [
        ("hc_checkout_01", "Lên đơn thanh toán COD, ship Nhanh về địa chỉ mặc định nhé.",
         {"payment_method": "COD", "shipping_method": "Nhanh"}, "12 Nguyễn Trãi, Hà Nội"),
        ("hc_checkout_02", "Chốt giỏ này bằng ShopeePay, giao Hỏa tốc tới địa chỉ đã lưu.",
         {"payment_method": "ShopeePay", "shipping_method": "Hỏa tốc"}, "45 Lê Lợi, TP.HCM"),
        ("hc_checkout_03", "Chuẩn bị thanh toán qua Card, chọn vận chuyển Tiết kiệm, giao địa chỉ mặc định.",
         {"payment_method": "Card", "shipping_method": "Tiết kiệm"}, "88 Bạch Đằng, Đà Nẵng"),
        ("hc_checkout_04", "Mình thanh toán tiền mặt COD, giao Hỏa tốc về Nhà riêng nha.",
         {"payment_method": "COD", "shipping_method": "Hỏa tốc", "address_label": "Nhà riêng"}, None),
        ("hc_checkout_05", "Tạo đơn thanh toán bằng ShopeePay, giao Nhanh tới Công ty giúp mình.",
         {"payment_method": "ShopeePay", "shipping_method": "Nhanh", "address_label": "Công ty"}, None),
        ("hc_checkout_06", "Thanh toán bằng thẻ Card, ship Hỏa tốc dùng địa chỉ mặc định.",
         {"payment_method": "Card", "shipping_method": "Hỏa tốc"}, "100 Cầu Giấy, Hà Nội"),
        ("hc_checkout_07", "Đặt hàng giỏ hiện tại, trả COD và giao Tiết kiệm về địa chỉ mặc định.",
         {"payment_method": "COD", "shipping_method": "Tiết kiệm"}, "22 Võ Văn Tần, TP.HCM"),
        ("hc_checkout_08", "Chuẩn bị thanh toán ShopeePay, vận chuyển Tiết kiệm, giao về Nhà riêng.",
         {"payment_method": "ShopeePay", "shipping_method": "Tiết kiệm", "address_label": "Nhà riêng"}, None),
        ("hc_checkout_09", "Lên đơn trả bằng Card, ship Nhanh giao địa chỉ mặc định đi bạn.",
         {"payment_method": "Card", "shipping_method": "Nhanh"}, "15 Trần Phú, Đà Nẵng"),
        ("hc_checkout_10", "Tiến hành chuẩn bị thanh toán COD, chọn giao Nhanh tới Công ty.",
         {"payment_method": "COD", "shipping_method": "Nhanh", "address_label": "Công ty"}, None),
        ("hc_checkout_11", "Chuẩn bị đơn giúp mình, thanh toán ShopeePay, ship Hỏa tốc về địa chỉ mặc định.",
         {"payment_method": "ShopeePay", "shipping_method": "Hỏa tốc"}, "50 Láng Hạ, Hà Nội"),
        ("hc_checkout_12", "Mình muốn chốt thanh toán Card, giao Hỏa tốc về Nhà riêng.",
         {"payment_method": "Card", "shipping_method": "Hỏa tốc", "address_label": "Nhà riêng"}, None),
    ]
    for sid, text, args, default_addr in checkout_cases:
        samples.append(_row(
            sid, "prepare_checkout", text,
            _make_state(viewed=[p3, p0], cart_items=cart_big, default_address=default_addr),
            call={"name": "prepare_checkout", "arguments": args},
            guardrail="CONFIRM_PIN",
        ))

    # =========================================================================
    # 6. manage_orders (12 mẫu: 3 list, 3 status, 6 cancel CONFIRM_CANCEL)
    # =========================================================================
    order_cases = [
        ("hc_order_01", "Mở danh sách các đơn hàng mình đã đặt coi.", {"action": "list"}, "EXECUTE"),
        ("hc_order_02", "Cho xem lại toàn bộ đơn hàng của tôi gần đây nhé.", {"action": "list"}, "EXECUTE"),
        ("hc_order_03", "Kiểm tra xem tôi đang có những đơn hàng nào.", {"action": "list"}, "EXECUTE"),
        ("hc_order_04", "Đơn hàng ORD_9012 đang giao tới đâu rồi bạn?", {"action": "status", "order_id": "ORD_9012"}, "EXECUTE"),
        ("hc_order_05", "Tra cứu tình trạng đơn ORD_4501 giúp mình với.", {"action": "status", "order_id": "ORD_4501"}, "EXECUTE"),
        ("hc_order_06", "Xem trạng thái đơn ORD_7788 coi đã xác nhận chưa.", {"action": "status", "order_id": "ORD_7788"}, "EXECUTE"),
        ("hc_order_07", "Hủy giúp mình đơn ORD_3310 với lý do đặt nhầm mẫu.",
         {"action": "cancel", "order_id": "ORD_3310", "cancel_reason": "đặt nhầm mẫu"}, "CONFIRM_CANCEL"),
        ("hc_order_08", "Mình muốn hủy đơn ORD_6621 vì tìm thấy chỗ rẻ hơn.",
         {"action": "cancel", "order_id": "ORD_6621", "cancel_reason": "tìm thấy chỗ rẻ hơn"}, "CONFIRM_CANCEL"),
        ("hc_order_09", "Cho hủy đơn ORD_5104 do muốn đổi sang màu khác.",
         {"action": "cancel", "order_id": "ORD_5104", "cancel_reason": "muốn đổi sang màu khác"}, "CONFIRM_CANCEL"),
        ("hc_order_10", "Hủy đơn ORD_8820 giùm tôi vì không còn nhu cầu nữa.",
         {"action": "cancel", "order_id": "ORD_8820", "cancel_reason": "không còn nhu cầu nữa"}, "CONFIRM_CANCEL"),
        ("hc_order_11", "Nhờ bạn hủy đơn ORD_1945 vì nhập sai địa chỉ giao hàng.",
         {"action": "cancel", "order_id": "ORD_1945", "cancel_reason": "nhập sai địa chỉ giao hàng"}, "CONFIRM_CANCEL"),
        ("hc_order_12", "Hủy giùm đơn ORD_2099 với lý do thời gian giao quá lâu.",
         {"action": "cancel", "order_id": "ORD_2099", "cancel_reason": "thời gian giao quá lâu"}, "CONFIRM_CANCEL"),
    ]
    for sid, text, args, guard in order_cases:
        samples.append(_row(
            sid, "manage_orders", text,
            _make_state(viewed=[p0, p3]),
            call={"name": "manage_orders", "arguments": args},
            guardrail=guard,
        ))

    # =========================================================================
    # 7. clarification (10 mẫu CLARIFY — không tự bịa biến thể/thanh toán/địa chỉ)
    # =========================================================================
    clarify_cases = [
        ("hc_clarify_01", "Cho cái tai nghe số 1 vào giỏ luôn đi bạn.",
         _make_state(viewed=[p0, p1]),
         "Bạn muốn chọn màu nào cho sản phẩm số 1 (Đen, Trắng, Bạc hay Xanh)?"),
        ("hc_clarify_02", "Lấy cho mình chiếc bàn phím số 1 bỏ vào giỏ.",
         _make_state(viewed=[p1, p2]),
         "Bạn chọn màu sắc và loại switch giúp mình trước khi thêm vào giỏ nhé?"),
        ("hc_clarify_03", "Thêm chiếc điện thoại số 2 màu Đen vào giỏ giúp tôi.",
         _make_state(viewed=[p0, p3]),
         "Bạn muốn chọn dung lượng 128GB, 256GB hay 512GB cho sản phẩm số 2?"),
        ("hc_clarify_04", "Chốt thanh toán giỏ hàng này luôn nhé.",
         _make_state(viewed=[p3], cart_items=cart_big, default_address="12 Nguyễn Trãi, Hà Nội"),
         "Bạn muốn thanh toán bằng COD, ShopeePay hay Card?"),
        ("hc_clarify_05", "Thanh toán COD giao Nhanh giúp mình.",
         _make_state(viewed=[p3], cart_items=cart_big, default_address=None),
         "Bạn muốn giao về địa chỉ nào (ví dụ Nhà riêng hay Công ty)?"),
        ("hc_clarify_06", "Áp mã giảm giá tốt nhất vào giỏ cho mình đi.",
         _make_state(viewed=[p0, p3], cart_items=[]),
         "Giỏ hàng hiện đang trống, bạn cần thêm sản phẩm trước khi áp mã giảm giá nhé."),
        ("hc_clarify_07", "Thanh toán COD giúp mình luôn đi.",
         _make_state(viewed=[p0, p3], cart_items=[], default_address="12 Nguyễn Trãi, Hà Nội"),
         "Giỏ hàng đang trống nên chưa thể thanh toán, bạn muốn chọn sản phẩm nào trước không?"),
        ("hc_clarify_08", "Hủy giúp mình đơn hàng ORD_5500 nhé.",
         _make_state(viewed=[p0]),
         "Bạn cho mình biết lý do muốn hủy đơn ORD_5500 để mình xử lý nhé?"),
        ("hc_clarify_09", "Mua luôn cái bàn phím số 2 màu Trắng đi.",
         _make_state(viewed=[p0, p2]),
         "Bạn muốn chọn loại switch nào (Red Switch, Brown Switch hay Blue Switch)?"),
        ("hc_clarify_10", "Đặt giúp tôi chiếc điện thoại số 1 bản 256GB vào giỏ.",
         _make_state(viewed=[p4, p5]),
         "Bạn muốn chọn màu nào (Đen, Trắng, Xanh Titan hay Tím) cho mẫu số 1?"),
    ]
    for sid, text, state, ans in clarify_cases:
        samples.append(_row(
            sid, "clarification", text, state,
            answer_text=ans, guardrail="CLARIFY",
        ))

    # =========================================================================
    # 8. self_correction (12 mẫu tự sửa lỗi sau feedback từ Harness/Store)
    # =========================================================================
    correction_cases = [
        ("hc_corr_01", "Tìm tai nghe của hãng Sô ni đi bạn.",
         {"name": "search_products", "arguments": {"category": "Tai nghe", "brand": "Sô ni"}},
         {"suggested_brands": ["Sony"], "hint": "Không tìm thấy hãng 'Sô ni'; thử gợi ý gần âm."},
         {"name": "search_products", "arguments": {"category": "Tai nghe", "brand": "Sony"}}),
        ("hc_corr_02", "Kiếm điện thoại hãng Sam sung giúp mình.",
         {"name": "search_products", "arguments": {"category": "Điện thoại", "brand": "Sam sung"}},
         {"suggested_brands": ["Samsung"], "hint": "Không tìm thấy hãng 'Sam sung'; kiểm tra gợi ý."},
         {"name": "search_products", "arguments": {"category": "Điện thoại", "brand": "Samsung"}}),
        ("hc_corr_03", "Tìm bàn phím của Lô gi tếch coi.",
         {"name": "search_products", "arguments": {"category": "Bàn phím", "brand": "Lô gi tếch"}},
         {"suggested_brands": ["Logitech"], "hint": "Không tìm thấy hãng 'Lô gi tếch'; thử hãng gợi ý."},
         {"name": "search_products", "arguments": {"category": "Bàn phím", "brand": "Logitech"}}),
        ("hc_corr_04", "Lọc giày sneaker hãng Nai kỳ nhé.",
         {"name": "search_products", "arguments": {"category": "Giày sneaker", "brand": "Nai kỳ"}},
         {"suggested_brands": ["Nike"], "hint": "Không tìm thấy hãng 'Nai kỳ'; thử gợi ý gần âm."},
         {"name": "search_products", "arguments": {"category": "Giày sneaker", "brand": "Nike"}}),
        ("hc_corr_05", "Tìm tai nghe của A pồ giúp tôi.",
         {"name": "search_products", "arguments": {"category": "Tai nghe", "brand": "A pồ"}},
         {"suggested_brands": ["Apple"], "hint": "Không tìm thấy hãng 'A pồ'; thử hãng trong gợi ý."},
         {"name": "search_products", "arguments": {"category": "Tai nghe", "brand": "Apple"}}),
        ("hc_corr_06", "Tìm điện thoại Xao mi dưới 6 củ đi.",
         {"name": "search_products", "arguments": {"category": "Điện thoại", "brand": "Xao mi", "max_price": 6000000}},
         {"suggested_brands": ["Xiaomi"], "hint": "Không tìm thấy hãng 'Xao mi'; gợi ý hãng đúng."},
         {"name": "search_products", "arguments": {"category": "Điện thoại", "brand": "Xiaomi", "max_price": 6000000}}),
        ("hc_corr_07", "Kiếm giày sneaker hãng Piu ma ở Hà Nội.",
         {"name": "search_products", "arguments": {"category": "Giày sneaker", "brand": "Piu ma", "location": "Hà Nội"}},
         {"suggested_brands": ["Puma"], "hint": "Không tìm thấy hãng 'Piu ma'; thử hãng gợi ý."},
         {"name": "search_products", "arguments": {"category": "Giày sneaker", "brand": "Puma", "location": "Hà Nội"}}),
        ("hc_corr_08", "Tìm tai nghe hãng J B L dưới 2 triệu.",
         {"name": "search_products", "arguments": {"category": "Tai nghe", "brand": "J B L", "max_price": 2000000}},
         {"suggested_brands": ["JBL"], "hint": "Không tìm thấy hãng 'J B L'; gợi ý gần âm: JBL."},
         {"name": "search_products", "arguments": {"category": "Tai nghe", "brand": "JBL", "max_price": 2000000}}),
        ("hc_corr_09", "Tìm bàn phím của Sô ni tại TP.HCM nhé.",
         {"name": "search_products", "arguments": {"category": "Bàn phím", "brand": "Sô ni", "location": "TP.HCM"}},
         {"suggested_brands": ["Sony"], "hint": "Không tìm thấy hãng 'Sô ni'; thử gợi ý Sony."},
         {"name": "search_products", "arguments": {"category": "Bàn phím", "brand": "Sony", "location": "TP.HCM"}}),
        ("hc_corr_10", "Kiếm tai nghe Sam sung hàng Mall giúp mình.",
         {"name": "search_products", "arguments": {"category": "Tai nghe", "brand": "Sam sung", "is_mall": True}},
         {"suggested_brands": ["Samsung"], "hint": "Không tìm thấy hãng 'Sam sung'; thử gợi ý Samsung."},
         {"name": "search_products", "arguments": {"category": "Tai nghe", "brand": "Samsung", "is_mall": True}}),
        ("hc_corr_11", "Tìm điện thoại A pồ ở Đà Nẵng đi bạn.",
         {"name": "search_products", "arguments": {"category": "Điện thoại", "brand": "A pồ", "location": "Đà Nẵng"}},
         {"suggested_brands": ["Apple"], "hint": "Không tìm thấy hãng 'A pồ'; thử gợi ý Apple."},
         {"name": "search_products", "arguments": {"category": "Điện thoại", "brand": "Apple", "location": "Đà Nẵng"}}),
        ("hc_corr_12", "Tìm tai nghe Lô gi tếch đánh giá từ 4.5 sao.",
         {"name": "search_products", "arguments": {"category": "Tai nghe", "brand": "Lô gi tếch", "min_rating": 4.5}},
         {"suggested_brands": ["Logitech"], "hint": "Không tìm thấy hãng 'Lô gi tếch'; thử gợi ý Logitech."},
         {"name": "search_products", "arguments": {"category": "Tai nghe", "brand": "Logitech", "min_rating": 4.5}}),
    ]
    for sid, text, bad_call, feedback, good_call in correction_cases:
        samples.append(_row(
            sid, "self_correction", text,
            _make_state(viewed=[p0, p3]),
            call=good_call,
            bad=json.dumps(bad_call, ensure_ascii=False),
            feedback=feedback,
        ))

    # =========================================================================
    # 9. conversation (6 mẫu hội thoại tự nhiên, không gọi tool)
    # =========================================================================
    conv_cases = [
        ("hc_conv_01", "Alo trợ lý ơi, có nghe mình nói không?",
         "Chào bạn, mình đang nghe đây. Bạn muốn tìm sản phẩm nào hôm nay?"),
        ("hc_conv_02", "Bạn hỗ trợ mình mua sắm những gì được?",
         "Mình có thể tìm sản phẩm, xem đánh giá, quản lý giỏ hàng, áp mã giảm giá, chuẩn bị thanh toán và kiểm tra đơn hàng."),
        ("hc_conv_03", "Cảm ơn nhiều nha, lát mình quay lại mua sau.",
         "Không có gì ạ, khi nào cần hỗ trợ mua sắm bạn cứ gọi mình nhé."),
        ("hc_conv_04", "Mình mới mở app lên coi dạo thôi chưa định mua gì.",
         "Vâng, bạn cứ xem thoải mái nhé. Cần tìm món gì thì nhắn mình hỗ trợ."),
        ("hc_conv_05", "Chào buổi tối nhé trợ lý!",
         "Chào buổi tối bạn, hôm nay bạn đang tìm mua sản phẩm nào ạ?"),
        ("hc_conv_06", "Ok cảm ơn bạn đã giải thích rõ ràng nha.",
         "Rất vui được hỗ trợ bạn! Nếu cần thêm thông tin cứ bảo mình nhé."),
    ]
    for sid, text, ans in conv_cases:
        samples.append(_row(
            sid, "conversation", text,
            _make_state(viewed=[p0]),
            answer_text=ans, guardrail="EXECUTE",
        ))

    return samples


def generate_independent_validation(config, *, output_path=None, train_path=None):
    catalog = CatalogSummary.model_validate_json(
        resolve_path(config["catalog_path"]).read_text(encoding="utf-8")
    )
    validated = [validate_sample(row, catalog) for row in build_independent_samples(catalog)]

    if train_path and Path(train_path).exists():
        train_rows = read_jsonl(train_path)
        overlap_sc = {r["scenario_id"] for r in train_rows} & {r["scenario_id"] for r in validated}
        overlap_id = {r["id"] for r in train_rows} & {r["id"] for r in validated}
        if overlap_sc or overlap_id:
            raise ValueError(f"Trùng dữ liệu với train: scenario_id={overlap_sc}, id={overlap_id}")
        train_tokens = [user_tokens(r) for r in train_rows]
        threshold = config["dataset"]["near_duplicate_threshold"]
        for row in validated:
            if near_duplicate(row, train_tokens, threshold):
                raise ValueError(f"Mẫu độc lập gần trùng train: {row['scenario_id']}")

    target = Path(output_path) if output_path else resolve_path(config["dataset_dir"]) / "val_independent.jsonl"
    write_jsonl(target, validated)
    return {
        "output_path": str(target),
        "sample_count": len(validated),
        "data_origin": "handcrafted_independent",
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--output")
    parser.add_argument("--train")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train_path = args.train or str(resolve_path(cfg["dataset_dir"]) / "train.jsonl")
    report = generate_independent_validation(cfg, output_path=args.output, train_path=train_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
