"""Tạo hội thoại tổng hợp có nhãn từ Mock Store (v2 đa dạng ngôn ngữ tự nhiên), không cần Teacher API."""
import argparse
import hashlib
import json
import math
import random
import sqlite3
import zipfile
from collections import Counter
from pathlib import Path

from ai_service.llm.prompt_loader import render_prompt, resolve_path
from data_pipeline.llm_data.gen_llm_dataset import (
    catalog_issues, load_config, near_duplicate, split_samples, user_tokens,
    validate_sample, write_jsonl,
)
from shared.schemas import CatalogSummary, ProductItem, SessionState, VoucherInfo

MOCK_GENERATOR_VERSION = "v2"

PREFIXES = [
    "Cho mình nhờ một việc nhé,", "Mình đang lựa đồ, bạn giúp mình", "Giờ mình muốn",
    "Bạn hỗ trợ mình thao tác này:", "Làm giúp mình yêu cầu sau nhé:", "Mình cần bạn",
    "Đang mua hàng nên mình muốn", "Bạn xử lý giúp mình nhé,", "Phiền bạn một chút,",
    "Mình vừa xem qua rồi, giờ", "Nhờ trợ lý giúp mình", "Tiếp tục mua sắm nhé,",
    "Mình quyết định rồi, bạn", "Giúp mình kiểm tra yêu cầu này:", "À mình muốn nhờ bạn",
    "Trợ lý ơi, mình cần", "Mình muốn thao tác như sau:", "Bây giờ bạn giúp mình",
    "Làm ơn hỗ trợ bước này:", "Có thể giúp mình yêu cầu này không:",
]
SUFFIXES = [
    "nhé", "giúp mình với", "được không bạn", "nha", "cho mình nhé",
    "mình đang cần", "cảm ơn bạn", "với nha", "đi bạn", "giùm tôi",
]
FAMILIES = ["request", "polite", "instruction", "casual", "question", "followup", "direct"]

PHONETIC_BRAND_TYPOS = {
    "Sony": ["Sô ni", "So ny", "Xô ni"],
    "Samsung": ["Sam sung", "Xam xung", "Săm sung"],
    "Logitech": ["Lô gi tếch", "Lo gi tec", "Lô gi tét"],
    "Nike": ["Nai kỳ", "Nai ki", "Nai cờ"],
    "Apple": ["A pồ", "Ép pồ", "Áp pồ"],
    "Xiaomi": ["Xao mi", "Si ao mi", "Sào mì"],
    "Puma": ["Piu ma", "Pu ma", "Biu ma"],
    "JBL": ["J B L", "Gi bi eo", "Dây bi eo"],
    "Adidas": ["A đi đát", "Á đi dát"],
    "Keychron": ["Ki chơ ron", "Ky cron"],
    "Uniqlo": ["U ni cờ lô", "Yêu ni lô"],
    "Coolmate": ["Cun mét", "Cuôn mết"],
}

INDEX_PHRASES = {
    1: ["sản phẩm số 1", "mẫu số 1", "cái đầu tiên", "món số 1", "chiếc số 1"],
    2: ["sản phẩm số 2", "mẫu số 2", "cái thứ 2", "món số 2", "chiếc thứ 2"],
    3: ["sản phẩm số 3", "mẫu số 3", "cái thứ 3", "món số 3", "chiếc thứ 3"],
}

CATEGORY_SURFACE = {
    "Tai nghe": ["tai nghe", "Tai nghe", "mẫu tai nghe"],
    "Bàn phím": ["bàn phím", "Bàn phím", "mẫu bàn phím"],
    "Điện thoại": ["điện thoại", "Điện thoại", "con điện thoại"],
    "Giày sneaker": ["giày sneaker", "Giày sneaker", "đôi giày sneaker"],
    "Áo thun": ["áo thun", "Áo thun", "chiếc áo thun"],
}


def _format_price(amount, rng):
    """Chuyển số nguyên VNĐ sang cách nói tự nhiên tiếng Việt (triệu rưỡi, củ, nghìn, k...)."""
    if amount < 1_000_000:
        thousands = amount // 1000
        return rng.choice([f"{thousands} nghìn", f"{thousands}k", f"{thousands} ngàn", f"{amount} đồng"])
    millions = amount // 1_000_000
    rem = (amount % 1_000_000) // 100_000
    if rem == 0:
        return rng.choice([f"{millions} triệu", f"{millions} củ", f"{millions} triệu đồng", f"{amount} đồng"])
    if rem == 5:
        return rng.choice([f"{millions} triệu rưỡi", f"{millions} củ rưỡi", f"{millions}.5 triệu", f"{amount} đồng"])
    return rng.choice([f"{millions} triệu {rem}", f"{millions} triệu {rem}00 nghìn", f"{millions} củ {rem}", f"{amount} đồng"])


def _spoken_category(category, rng):
    return rng.choice(CATEGORY_SURFACE.get(category, [category.lower(), category]))


def _spoken_variants(variants, rng):
    parts = []
    for key, value in variants.items():
        if key == "color":
            parts.append(rng.choice([f"màu {value}", f"color {value}", value]))
        elif key == "storage":
            parts.append(rng.choice([f"bản {value}", f"dung lượng {value}", f"bộ nhớ {value}", value]))
        elif key == "switch":
            parts.append(rng.choice([value, f"loại {value}", f"switch {value}"]))
        elif key == "size":
            parts.append(rng.choice([f"size {value}", f"cỡ {value}"]))
        else:
            parts.append(f"{key} {value}")
    rng.shuffle(parts)
    return ", ".join(parts)


def load_mock_catalog(catalog_path, database_path=None):
    if database_path is None:
        return CatalogSummary.model_validate_json(Path(catalog_path).read_text(encoding="utf-8"))
    path = Path(database_path).resolve()
    # Chỉ SELECT từ DB có sẵn; tuyệt đối không chạy init_db/seed_data.
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        products = []
        for record in connection.execute("SELECT * FROM products ORDER BY product_id"):
            product = dict(record)
            product["variants"] = json.loads(product["variants"])
            product["applicable_vouchers"] = json.loads(product.get("applicable_vouchers", "[]"))
            product["is_mall"] = bool(product["is_mall"])
            ProductItem.model_validate(product)
            products.append(product)
        vouchers = [VoucherInfo.model_validate(dict(row)) for row in connection.execute("SELECT * FROM vouchers ORDER BY code")]
    templates = {}
    for product in products:
        templates.setdefault(product["category"], product["variants"])
    return CatalogSummary(categories=sorted(templates), brands=sorted({p["brand"] for p in products}),
                          locations=sorted({p["location"] for p in products}), variant_templates=templates,
                          vouchers=vouchers, sample_products=products)


def make_state(products, chosen, rng, *, with_cart=False, random_position=True):
    others = [p for p in products if p["product_id"] != chosen["product_id"]]
    distractors = rng.sample(others, min(2, len(others)))
    shown = [chosen, *distractors]
    if random_position and len(shown) > 1:
        rng.shuffle(shown)
    target_idx = next(i for i, p in enumerate(shown, 1) if p["product_id"] == chosen["product_id"])
    brief_fields = ("product_id", "name", "brand", "price", "rating", "variants")
    state = SessionState(session_id="mock-training").model_dump(mode="json")
    state["last_viewed_products"] = [{"index": i, **{key: p[key] for key in brief_fields}} for i, p in enumerate(shown, 1)]
    if with_cart:
        price = chosen["price"]
        item = {"product_id": chosen["product_id"], "name": chosen["name"], "brand": chosen["brand"],
                "unit_price": price, "quantity": 1, "selected_variants": {k: v[0] for k, v in chosen["variants"].items()},
                "subtotal": price}
        state["cart"].update(items=[item], subtotal=price, final_total=price)
    return state, target_idx


def candidate(scenario, family, catalog, rng):
    product = rng.choice(catalog.sample_products)
    p_id, brand, category = product["product_id"], product["brand"], product["category"]
    variants = {key: rng.choice(values) for key, values in product["variants"].items()}
    state, target_idx = make_state(catalog.sample_products, product, rng)
    idx_word = rng.choice(INDEX_PHRASES[target_idx])
    cat_word = _spoken_category(category, rng)
    call, feedback, bad = None, None, None
    guard = "EXECUTE"
    args = {}

    if scenario == "search_products":
        choice = rng.randrange(10)
        location = rng.choice(catalog.locations)
        stars = rng.choice([3.5, 4.0, 4.5, 4.8])
        # Bao phủ giá lẻ (triệu rưỡi, triệu 2, trăm nghìn) lẫn số chẵn.
        ceiling_options = [
            500_000, 800_000, 1_000_000, 1_200_000, 1_500_000, 1_800_000,
            2_000_000, 2_500_000, 3_000_000, 3_500_000, 4_500_000, 5_000_000,
            6_000_000, 7_000_000, 8_500_000, 10_000_000, 15_000_000,
        ]
        ceiling = rng.choice(ceiling_options)
        floor = rng.choice([200_000, 300_000, 400_000, 500_000, 800_000, 1_000_000, 2_000_000, 3_000_000])
        upper = floor + rng.choice([500_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000, 3_000_000, 4_000_000])

        if choice == 0:
            intent = f"tìm {cat_word} {brand} dưới {_format_price(ceiling, rng)}"
            args = {"category": category, "brand": brand, "max_price": ceiling}
        elif choice == 1:
            intent = f"tìm {cat_word} {brand} giá từ {_format_price(floor, rng)} đến {_format_price(upper, rng)}"
            args = {"category": category, "brand": brand, "min_price": floor, "max_price": upper}
        elif choice == 2:
            intent = f"lọc {cat_word} giá từ {_format_price(floor, rng)} tới {_format_price(upper, rng)}"
            args = {"category": category, "min_price": floor, "max_price": upper}
        elif choice == 3:
            intent = f"tìm {cat_word} {brand} hàng Mall ở {location}"
            args = {"category": category, "brand": brand, "is_mall": True, "location": location}
        elif choice == 4:
            intent = f"tìm {cat_word} chính hãng Mall tại {location}"
            args = {"category": category, "is_mall": True, "location": location}
        elif choice == 5:
            intent = f"xem {cat_word} {brand} đánh giá từ {stars} sao tại {location}"
            args = {"category": category, "brand": brand, "min_rating": stars, "location": location}
        elif choice == 6:
            if rng.randrange(2):
                intent = f"lọc {cat_word} {brand} đánh giá từ {stars} sao trở lên"
                args = {"category": category, "brand": brand, "min_rating": stars}
            else:
                intent = f"lọc {cat_word} đánh giá từ {stars} sao ở {location}"
                args = {"category": category, "min_rating": stars, "location": location}
        elif choice == 7:
            sort = rng.choice(["price_asc", "price_desc", "rating_desc", "bestseller"])
            words = {
                "price_asc": "giá từ thấp lên cao",
                "price_desc": "giá từ cao xuống thấp",
                "rating_desc": "đánh giá cao nhất trước",
                "bestseller": "bán chạy nhất",
            }[sort]
            intent = f"tìm {cat_word} {brand} xếp theo {words}"
            args = {"category": category, "brand": brand, "sort_by": sort}
        elif choice == 8:
            state["active_filters"] = {"brand": brand, "category": category}
            sort = rng.choice(["price_asc", "price_desc", "rating_desc", "bestseller"])
            words = {
                "price_asc": "giá tăng dần",
                "price_desc": "giá giảm dần",
                "rating_desc": "đánh giá cao trước",
                "bestseller": "bán chạy nhất lên đầu",
            }[sort]
            intent = f"giữ bộ lọc đang dùng rồi sắp xếp theo {words}"
            args = {**state["active_filters"], "sort_by": sort}
        else:
            if rng.randrange(2):
                intent = f"tìm {cat_word} {brand} dưới {_format_price(ceiling, rng)} ở {location}"
                args = {"category": category, "brand": brand, "max_price": ceiling, "location": location}
            else:
                intent = f"kiếm {cat_word} dưới {_format_price(ceiling, rng)} tại {location}"
                args = {"category": category, "max_price": ceiling, "location": location}

    elif scenario == "get_product_info":
        review_filter = rng.choice(["all", "positive", "negative"])
        meaning = {
            "all": rng.choice(["tất cả đánh giá", "toàn bộ review", "tất cả bình luận"]),
            "positive": rng.choice(["đánh giá tích cực", "review khen", "nhận xét tốt"]),
            "negative": rng.choice(["đánh giá tiêu cực", "review chê", "bình luận chê"]),
        }[review_filter]
        intent = f"xem chi tiết {idx_word} kèm {meaning}"
        args = {"product_id": p_id, "include_reviews": True, "review_filter": review_filter}

    elif scenario == "manage_cart":
        choice = rng.randrange(7)
        quantity = rng.randrange(1, 5)
        state, target_idx = make_state(catalog.sample_products, product, rng, with_cart=choice >= 2)
        idx_word = rng.choice(INDEX_PHRASES[target_idx])
        if choice in (0, 1):
            spoken = _spoken_variants(variants, rng)
            intent = rng.choice([
                f"thêm {quantity} {idx_word} vào giỏ, chọn {spoken}",
                f"bỏ {idx_word} ({spoken}) số lượng {quantity} vào giỏ hàng",
                f"lấy {quantity} cái {idx_word} {spoken} cho vào giỏ",
            ])
            args = {"action": "add", "product_id": p_id, "quantity": quantity, "variants": variants}
        elif choice in (2, 3):
            intent = rng.choice([
                f"đổi số lượng {idx_word} trong giỏ thành {quantity}",
                f"chỉnh số lượng {idx_word} trong giỏ hàng lên {quantity} cái",
            ])
            args = {"action": "update", "product_id": p_id, "quantity": quantity}
        elif choice == 4:
            # Đổi 1 biến thể của sản phẩm đang có trong giỏ.
            vkey = rng.choice(list(product["variants"]))
            current_val = state["cart"]["items"][0]["selected_variants"][vkey]
            alternatives = [v for v in product["variants"][vkey] if v != current_val]
            new_val = rng.choice(alternatives) if alternatives else current_val
            vphrase = _spoken_variants({vkey: new_val}, rng)
            intent = f"đổi {idx_word} trong giỏ sang {vphrase}"
            args = {"action": "update", "product_id": p_id, "variants": {vkey: new_val}}
        elif choice == 5:
            intent = rng.choice([
                f"bỏ {idx_word} khỏi giỏ hàng",
                f"xóa {idx_word} ra khỏi giỏ đi",
            ])
            args = {"action": "remove", "product_id": p_id}
        else:
            intent = rng.choice([
                "xem giỏ hàng hiện tại",
                "kiểm tra trong giỏ hàng đang có gì",
                "mở giỏ hàng ra coi giúp mình",
            ])
            args = {"action": "view"}

    elif scenario == "apply_vouchers":
        product = max(catalog.sample_products, key=lambda p: p["price"])
        state, _ = make_state(catalog.sample_products, product, rng, with_cart=True)
        voucher = rng.choice(catalog.vouchers)
        if rng.randrange(2):
            intent = rng.choice([
                f"áp mã {voucher.code} cho giỏ hiện tại",
                f"dùng mã giảm giá {voucher.code} vào giỏ hàng",
                f"nhập voucher {voucher.code} cho đơn trong giỏ",
            ])
            args = {"auto_best": False, "voucher_code": voucher.code}
        else:
            intent = rng.choice([
                "chọn mã giảm giá tốt nhất cho giỏ hàng",
                "tự tìm và áp voucher ưu đãi mạnh nhất vào giỏ",
            ])
            args = {"auto_best": True}

    elif scenario == "prepare_checkout":
        state, _ = make_state(catalog.sample_products, product, rng, with_cart=True)
        payment = rng.choice(["COD", "ShopeePay", "Card"])
        shipping = rng.choice(["Nhanh", "Hỏa tốc", "Tiết kiệm"])
        pay_word = {
            "COD": rng.choice(["COD", "tiền mặt COD"]),
            "ShopeePay": rng.choice(["ShopeePay", "ví ShopeePay"]),
            "Card": rng.choice(["Card", "thẻ Card"]),
        }[payment]
        if rng.randrange(2):
            state["default_address"] = rng.choice(["12 Nguyễn Trãi, Hà Nội", "45 Lê Lợi, TP.HCM", "88 Bạch Đằng, Đà Nẵng"])
            intent = f"chuẩn bị thanh toán bằng {pay_word}, giao {shipping}, dùng địa chỉ mặc định"
            args = {"payment_method": payment, "shipping_method": shipping}
        else:
            state["default_address"] = None
            label = rng.choice(["Nhà riêng", "Công ty"])
            intent = f"lên đơn thanh toán {pay_word}, ship {shipping} giao về {label}"
            args = {"payment_method": payment, "shipping_method": shipping, "address_label": label}
        guard = "CONFIRM_PIN"

    elif scenario == "manage_orders":
        action = rng.choice(["list", "status", "cancel"])
        order_id = f"{rng.choice(['MOCK_ORDER', 'ORD'])}_{rng.randrange(100, 10000)}"
        if action == "list":
            intent = rng.choice(["xem danh sách đơn hàng của mình", "kiểm tra các đơn hàng tôi đã đặt"])
            args = {"action": "list"}
        elif action == "status":
            intent = rng.choice([f"kiểm tra trạng thái đơn {order_id}", f"tra cứu tình trạng đơn hàng {order_id}"])
            args = {"action": "status", "order_id": order_id}
        else:
            reason = rng.choice([
                "đổi ý", "chọn nhầm sản phẩm", "muốn đổi địa chỉ",
                "không còn nhu cầu", "đặt nhầm mẫu", "muốn đổi màu khác", "giao hàng quá lâu",
            ])
            intent = rng.choice([f"hủy đơn {order_id} vì {reason}", f"hủy đơn {order_id} với lý do {reason}"])
            args = {"action": "cancel", "order_id": order_id, "cancel_reason": reason}
            guard = "CONFIRM_CANCEL"

    elif scenario == "clarification":
        guard = "CLARIFY"
        c_type = rng.randrange(6)
        multi_var_products = [p for p in catalog.sample_products if len(p.get("variants", {})) >= 2]
        if c_type == 0:
            # Thêm giỏ nhưng thiếu toàn bộ biến thể.
            intent = f"thêm {idx_word} vào giỏ hàng"
            answer = "Bạn chọn " + ", ".join(product["variants"]) + f" cho sản phẩm số {target_idx} giúp mình nhé?"
        elif c_type == 1 and multi_var_products:
            # Thêm giỏ có 1 biến thể nhưng vẫn thiếu biến thể còn lại.
            mp = rng.choice(multi_var_products)
            state, target_idx = make_state(catalog.sample_products, mp, rng)
            idx_word = rng.choice(INDEX_PHRASES[target_idx])
            keys = list(mp["variants"])
            given_k, missing_k = keys[0], keys[1]
            given_v = rng.choice(mp["variants"][given_k])
            intent = f"thêm {idx_word} {_spoken_variants({given_k: given_v}, rng)} vào giỏ"
            answer = f"Bạn chọn thêm {missing_k} ({', '.join(mp['variants'][missing_k])}) giúp mình nhé?"
        elif c_type == 2:
            # Checkout thiếu phương thức thanh toán.
            state, _ = make_state(catalog.sample_products, product, rng, with_cart=True)
            state["default_address"] = "12 Nguyễn Trãi, Hà Nội"
            intent = rng.choice(["mua luôn cả giỏ hàng đi", "chốt thanh toán giỏ này nhé"])
            answer = "Bạn muốn thanh toán bằng COD, ShopeePay hay Card?"
        elif c_type == 3:
            # Checkout khi default_address=None và user chưa nói địa chỉ.
            state, _ = make_state(catalog.sample_products, product, rng, with_cart=True)
            state["default_address"] = None
            payment = rng.choice(["COD", "ShopeePay", "Card"])
            intent = f"thanh toán bằng {payment}, giao Nhanh giúp mình"
            answer = "Bạn muốn giao hàng tới địa chỉ nào (ví dụ Nhà riêng hay Công ty)?"
        elif c_type == 4:
            # Giỏ hàng trống nhưng yêu cầu áp voucher hoặc thanh toán.
            state, _ = make_state(catalog.sample_products, product, rng, with_cart=False)
            state["default_address"] = "12 Nguyễn Trãi, Hà Nội"
            if rng.randrange(2):
                intent = "áp mã giảm giá tốt nhất cho giỏ hàng"
                answer = "Giỏ hàng hiện đang trống, bạn thêm sản phẩm trước khi áp mã giảm giá nhé."
            else:
                intent = "thanh toán COD giỏ hàng giúp mình"
                answer = "Giỏ hàng đang trống nên chưa thể lên đơn thanh toán, bạn muốn chọn sản phẩm nào trước không?"
        else:
            # Hủy đơn nhưng thiếu lý do hủy.
            oid = f"ORD_{rng.randrange(1000, 9999)}"
            intent = f"hủy giúp mình đơn hàng {oid}"
            answer = f"Bạn cho mình biết lý do muốn hủy đơn {oid} để mình tiếp tục nhé?"

    elif scenario == "self_correction":
        typo_choices = PHONETIC_BRAND_TYPOS.get(brand, []) + [" ".join(brand)]
        typo = rng.choice(typo_choices)
        extra_args = {}
        extra_text = ""
        extra_mode = rng.randrange(5)
        if extra_mode == 1:
            price = rng.choice([1_000_000, 1_500_000, 2_000_000, 5_000_000, 6_000_000])
            extra_args = {"max_price": price}
            extra_text = f" dưới {_format_price(price, rng)}"
        elif extra_mode == 2:
            loc = rng.choice(catalog.locations)
            extra_args = {"location": loc}
            extra_text = f" ở {loc}"
        elif extra_mode == 3:
            extra_args = {"is_mall": True}
            extra_text = " hàng Mall"
        elif extra_mode == 4:
            stars = rng.choice([4.0, 4.5])
            extra_args = {"min_rating": stars}
            extra_text = f" đánh giá từ {stars} sao"
        intent = f"tìm {cat_word} hãng {typo}{extra_text}"
        args = {"category": category, "brand": brand, **extra_args}
        bad = json.dumps({"name": "search_products", "arguments": {"category": category, "brand": typo, **extra_args}}, ensure_ascii=False)
        feedback = {"suggested_brands": [brand], "hint": f"Không tìm thấy hãng '{typo}', thử gợi ý gần âm."}
        call = {"name": "search_products", "arguments": args}

    else:
        intent, answer = rng.choice([
            ("chào bạn", "Chào bạn, mình có thể giúp tìm sản phẩm và quản lý giỏ hàng."),
            ("alo trợ lý ơi", "Chào bạn, mình đang nghe đây. Bạn muốn tìm sản phẩm nào ạ?"),
            ("bạn giúp được việc gì", "Mình hỗ trợ tìm hàng, xem đánh giá, giỏ hàng, voucher và chuẩn bị thanh toán."),
            ("cảm ơn bạn đã hỗ trợ", "Rất vui được giúp bạn."),
            ("mình chỉ đang tham khảo thôi", "Bạn cứ xem nhé, khi cần mình sẽ hỗ trợ."),
            ("chào buổi sáng nhé", "Chào bạn, hôm nay bạn muốn tìm mua sản phẩm gì?"),
        ])

    if scenario not in ("clarification", "conversation"):
        call = call or {"name": scenario, "arguments": args}
        answer = json.dumps(call, ensure_ascii=False)

    forms = [
        "{prefix} {intent} {suffix}",
        "{intent}, {prefix} {suffix}",
        "Yêu cầu của mình là: {intent}. {prefix} {suffix}",
        "{prefix} bây giờ {intent}, {suffix}",
        "{prefix} bạn giúp mình {intent} được không, {suffix}",
        "{prefix} sau bước vừa rồi thì {intent}, {suffix}",
        "{intent_cap}.",
    ]
    intent_cap = intent[0].upper() + intent[1:] if intent else intent
    text = forms[FAMILIES.index(family)].format(
        prefix=rng.choice(PREFIXES), intent=intent, intent_cap=intent_cap, suffix=rng.choice(SUFFIXES),
    )
    messages = [{"role": "user", "content": text}]
    correction = None
    if bad:
        messages.extend([
            {"role": "assistant", "content": bad},
            {"role": "user", "content": render_prompt("self_correction", feedback=feedback)},
        ])
        correction = {"bad_output": bad, "feedback": feedback}
    messages.append({"role": "assistant", "content": answer})
    return {
        "scenario_id": f"{scenario}_{family}",
        "scenario": scenario,
        "data_origin": "synthetic_templates",
        "tags": [scenario, "mock_catalog", family, MOCK_GENERATOR_VERSION],
        "session_state": state,
        "messages": messages,
        "expected": {"tool_call": call, "slots": args if call else {}, "guardrail": guard, "correction": correction},
    }


def generate_mock_dataset(config, *, database_path=None):
    directory = resolve_path(config["dataset_dir"])
    existing = [directory / name for name in ("train.jsonl", "val.jsonl")]
    if any(path.exists() for path in existing):
        previous = directory / "mock_dataset_report.json"
        if not previous.exists() or json.loads(previous.read_text(encoding="utf-8")).get("data_origin") != "synthetic_templates":
            raise ValueError("Thư mục đã có dữ liệu ngoài bộ sinh mock; chọn dataset_dir khác để tránh ghi đè")
    source = load_mock_catalog(resolve_path(config["catalog_path"]), database_path)
    issues = catalog_issues(source, config)
    excluded = {item["product_id"] for item in issues}
    kept = [p for p in source.sample_products if p["product_id"] not in excluded and p.get("variants")]
    if not kept or not source.vouchers:
        raise ValueError("Không còn đủ sản phẩm/biến thể/voucher sau bộ lọc nhãn; cần sửa nguồn mock data")
    templates = {}
    for p in kept:
        templates.setdefault(p["category"], p["variants"])
    catalog = CatalogSummary(categories=sorted(templates), brands=sorted({p["brand"] for p in kept}),
                             locations=source.locations, variant_templates=templates,
                             vouchers=source.vouchers, sample_products=kept)
    target = config["dataset"]["target_samples"]
    if not 500 <= target <= 2000:
        raise ValueError("Số mẫu phải trong khoảng 500–2000")
    rng = random.Random(config["seed"])
    rows, tokens, rejected, counts = [], [], Counter(), Counter()
    quotas = {name: math.floor(target * weight) for name, weight in config["dataset"]["scenarios"].items()}
    quotas[next(iter(quotas))] += target - sum(quotas.values())
    for scenario, quota in quotas.items():
        for _ in range(max(8000, quota * 120)):
            if counts[scenario] >= quota:
                break
            try:
                row = validate_sample(candidate(scenario, rng.choice(FAMILIES), catalog, rng), catalog)
                if near_duplicate(row, tokens, config["dataset"]["near_duplicate_threshold"]):
                    rejected["near_duplicate"] += 1
                    continue
                rows.append(row)
                tokens.append(user_tokens(row))
                counts[scenario] += 1
            except (ValueError, KeyError, TypeError) as exc:
                rejected[str(exc)] += 1
        if counts[scenario] < quota:
            raise ValueError(f"Chưa đủ đa dạng cho {scenario}: {counts[scenario]}/{quota}; không xuất bộ thiếu")
    train, val = split_samples(rows, config)
    directory.mkdir(parents=True, exist_ok=True)
    write_jsonl(directory / "train.jsonl", train)
    write_jsonl(directory / "val.jsonl", val)
    (directory / "catalog_summary.json").write_text(catalog.model_dump_json(indent=2), encoding="utf-8")
    report = {
        "data_origin": "synthetic_templates",
        "generator_version": MOCK_GENERATOR_VERSION,
        "target_samples": target,
        "source_products": len(source.sample_products),
        "retained_products": len(kept),
        "categories": catalog.categories,
        "excluded_products": len(excluded),
        "catalog_suspicions": issues,
        "train": len(train),
        "validation": len(val),
        "scenario_counts": dict(counts),
        "rejected": dict(rejected),
        "auto_checks_passed": True,
        "note": "Lọc nhãn bằng heuristic và schema, không phải chứng nhận nhãn chính xác hoặc quality gate thực tế.",
    }
    report["sha256"] = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                        for name in ("train.jsonl", "val.jsonl", "catalog_summary.json")}
    (directory / "mock_dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with zipfile.ZipFile(directory / "mock_training_data.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in (*report["sha256"], "mock_dataset_report.json"):
            archive.write(directory / name, name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", help="SQLite Mock Store; chỉ đọc, không sửa DB")
    parser.add_argument("--config")
    args = parser.parse_args()
    report = generate_mock_dataset(load_config(args.config), database_path=args.database)
    print(json.dumps({k: v for k, v in report.items() if k != "catalog_suspicions"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
