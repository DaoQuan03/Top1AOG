"""
store_backend/seed_data.py
[NGƯỜI B] Kéo dữ liệu sản phẩm thật từ Public API Tiki, chạy kiểm duyệt (Data Quality Check),
sinh bổ sung variants / location / vouchers / reviews theo configs/seed_enrichment.yaml,
nạp vào SQLite/PostgreSQL và xuất data_pipeline/catalog_summary.json bản đầy đủ.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from store_backend.database import db_session, init_db  # noqa: E402


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "seed_enrichment.yaml"
DEFAULT_CATALOG_SUMMARY_PATH = PROJECT_ROOT / "data_pipeline" / "catalog_summary.json"

TIKI_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
    "Referer": "https://tiki.vn/",
}


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_brand(
    raw_brand: Optional[str],
    product_name: str,
    fallback_brand: str,
    brand_norm_map: Dict[str, str],
) -> Optional[str]:
    """Chuẩn hóa tên thương hiệu về đúng danh sách target_brands trong seed_enrichment.yaml."""
    if raw_brand:
        key = raw_brand.strip().lower()
        if key in brand_norm_map:
            return brand_norm_map[key]
        for alias, canonical in brand_norm_map.items():
            if alias in key:
                return canonical

    name_lower = product_name.lower()
    for alias, canonical in brand_norm_map.items():
        if alias in name_lower:
            return canonical

    fb_key = fallback_brand.strip().lower()
    return brand_norm_map.get(fb_key)


def fetch_tiki_page(
    api_url: str,
    query: str,
    category: str,
    expected_brand: str,
    page: int,
    per_page: int,
    timeout_sec: int,
) -> List[Dict[str, Any]]:
    """Kéo 1 trang sản phẩm từ Public API Tiki."""
    params = {
        "limit": per_page,
        "q": query,
        "page": page,
    }
    for attempt in range(3):
        try:
            resp = requests.get(api_url, params=params, headers=TIKI_HEADERS, timeout=timeout_sec)
            if resp.status_code == 200:
                payload = resp.json()
                items = payload.get("data", [])
                return [
                    {
                        "raw": item,
                        "category": category,
                        "expected_brand": expected_brand,
                    }
                    for item in items
                    if isinstance(item, dict)
                ]
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(0.5 * (attempt + 1))
                continue
            return []
        except requests.RequestException:
            time.sleep(0.4 * (attempt + 1))
    return []


def crawl_tiki_products(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Kéo song song sản phẩm từ Public API Tiki theo ma trận (category x brand)."""
    crawler_cfg = config["tiki_crawler"]
    api_url: str = crawler_cfg["api_url"]
    per_page: int = int(crawler_cfg.get("per_page", 40))
    max_pages: int = int(crawler_cfg.get("max_pages_per_query", 4))
    timeout_sec: int = int(crawler_cfg.get("request_timeout_sec", 12))
    crawl_workers: int = int(crawler_cfg.get("crawl_workers", 6))
    cat_brand_queries: Dict[str, List[str]] = crawler_cfg["category_brand_queries"]

    tasks: List[Tuple[str, str, str, int]] = []
    for category, brands in cat_brand_queries.items():
        for brand in brands:
            query = f"{category} {brand}"
            for page in range(1, max_pages + 1):
                tasks.append((query, category, brand, page))

    print(f"[1/4] Bắt đầu kéo dữ liệu Tiki Public API ({len(tasks)} request theo 5 danh mục x 12 hãng)...")
    collected: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=crawl_workers) as executor:
        futures = [
            executor.submit(
                fetch_tiki_page,
                api_url,
                query,
                category,
                brand,
                page,
                per_page,
                timeout_sec,
            )
            for (query, category, brand, page) in tasks
        ]
        for fut in as_completed(futures):
            try:
                collected.extend(fut.result())
            except Exception:
                continue

    print(f"      -> Đã kéo tổng cộng {len(collected)} bản ghi thô từ Tiki.")
    return collected


def check_image_alive(url: str, timeout_sec: int) -> bool:
    """Kiểm tra link ảnh sống (HTTP 200 và là định dạng ảnh)."""
    if not url or not url.startswith(("http://", "https://")):
        return False
    try:
        resp = requests.head(url, headers=TIKI_HEADERS, timeout=timeout_sec, allow_redirects=True)
        if resp.status_code == 200:
            ctype = resp.headers.get("Content-Type", "").lower()
            if not ctype or "image" in ctype or "octet-stream" in ctype:
                return True
        if resp.status_code in (403, 405):
            r2 = requests.get(
                url,
                headers={**TIKI_HEADERS, "Range": "bytes=0-1024"},
                timeout=timeout_sec,
                stream=True,
            )
            ok = r2.status_code in (200, 206)
            r2.close()
            return ok
    except requests.RequestException:
        return False
    return False


def assign_random_vouchers(
    category: str,
    price: int,
    vouchers: List[Dict[str, Any]],
    rng: random.Random,
) -> List[str]:
    """Sinh ngẫu nhiên 1-3 mã voucher hợp lệ cho từng sản phẩm dựa trên danh mục và giá."""
    tech_categories = {"Tai nghe", "Điện thoại", "Bàn phím"}
    fashion_categories = {"Giày sneaker", "Áo thun"}

    eligible: List[str] = []
    for v in vouchers:
        code = v["code"]
        if code == "TECH200K" and category not in tech_categories:
            continue
        if code == "FASHION50K" and category not in fashion_categories:
            continue
        if price >= int(v.get("min_order_value", 0)) * 0.5:
            eligible.append(code)

    if not eligible:
        eligible = [v["code"] for v in vouchers[:2]]

    k = rng.randint(1, min(3, len(eligible)))
    return sorted(rng.sample(eligible, k))


def generate_reviews_for_product(
    product_id: str,
    fallback_reviews: Dict[str, List[Dict[str, Any]]],
    min_reviews: int,
    max_reviews: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Sinh 3-5 đánh giá mẫu (pha trộn tích cực/trung tính/tiêu cực) cho Tool 2."""
    positives = fallback_reviews.get("positive", [])
    neutrals = fallback_reviews.get("neutral", [])
    negatives = fallback_reviews.get("negative", [])

    total = rng.randint(min_reviews, max_reviews)
    chosen: List[Dict[str, Any]] = []

    if positives:
        pos_count = max(1, total - 2)
        for _ in range(pos_count):
            chosen.append(rng.choice(positives))
    if negatives and len(chosen) < total:
        chosen.append(rng.choice(negatives))
    if neutrals and len(chosen) < total:
        chosen.append(rng.choice(neutrals))
    while len(chosen) < total and positives:
        chosen.append(rng.choice(positives))

    now = datetime.now(timezone.utc)
    result: List[Dict[str, Any]] = []
    for idx, rev in enumerate(chosen[:total], start=1):
        days_ago = rng.randint(1, 120)
        created_at = (now - timedelta(days=days_ago)).strftime("%Y-%m-%d")
        result.append(
            {
                "review_id": f"REV_{product_id}_{idx}",
                "product_id": product_id,
                "author": rev["author"],
                "rating": float(rev["rating"]),
                "comment": rev["comment"],
                "sentiment": rev["sentiment"],
                "created_at": created_at,
            }
        )
    return result


def validate_and_enrich(
    raw_records: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Bước 1: Kiểm duyệt tên, giá, rating, trùng lặp & link ảnh sống 100%.
    Bước 2: Bổ sung variants, location, vouchers, reviews, stock từ seed_enrichment.yaml.
    """
    rng = random.Random(42)
    dq = config["data_quality"]
    min_price = int(dq.get("min_price", 10000))
    check_http = bool(dq.get("check_thumbnail_http", True))
    thumb_timeout = int(dq.get("thumbnail_timeout_sec", 5))
    thumb_workers = int(dq.get("thumbnail_check_workers", 24))
    min_rev = int(dq.get("min_reviews_per_product", 3))
    max_rev = int(dq.get("max_reviews_per_product", 5))
    stock_min, stock_max = dq.get("default_stock_range", [15, 200])

    brand_norm_map: Dict[str, str] = {
        k.lower(): v for k, v in config["brand_normalization"].items()
    }
    variant_templates: Dict[str, Dict[str, List[str]]] = config["variant_templates"]
    locations: List[str] = config["locations"]
    vouchers: List[Dict[str, Any]] = config["vouchers"]
    fallback_reviews: Dict[str, List[Dict[str, Any]]] = config["fallback_reviews"]
    target_products = int(config["tiki_crawler"].get("target_products", 2000))

    print("[2/4] Đang lọc trùng lặp, kiểm duyệt trường lõi (tên, giá, hãng, rating)...")
    seen_ids = set()
    candidates: List[Dict[str, Any]] = []

    for rec in raw_records:
        item = rec["raw"]
        tiki_id = item.get("id")
        if not tiki_id:
            continue
        product_id = f"TIKI_{tiki_id}"
        if product_id in seen_ids:
            continue

        name = str(item.get("name") or "").strip()
        if not name or len(name) < 5:
            continue

        price = item.get("price")
        if not isinstance(price, (int, float)) or int(price) < min_price:
            continue
        price_int = int(price)

        orig_price = item.get("original_price")
        orig_price_int = int(orig_price) if isinstance(orig_price, (int, float)) and int(orig_price) >= price_int else None

        thumb = str(item.get("thumbnail_url") or "").strip()
        if not thumb.startswith(("http://", "https://")):
            continue

        raw_brand = item.get("brand_name")
        canonical_brand = normalize_brand(raw_brand, name, rec["expected_brand"], brand_norm_map)
        if not canonical_brand:
            continue

        rating_raw = item.get("rating_average", 0.0)
        try:
            rating_val = round(float(rating_raw), 2)
        except (TypeError, ValueError):
            rating_val = 0.0
        if rating_val < 0.0 or rating_val > 5.0:
            continue
        if rating_val == 0.0:
            rating_val = round(rng.uniform(4.2, 4.9), 1)

        qty_sold_obj = item.get("quantity_sold")
        if isinstance(qty_sold_obj, dict):
            sold_count = int(qty_sold_obj.get("value") or 0)
        elif isinstance(qty_sold_obj, int):
            sold_count = max(0, qty_sold_obj)
        else:
            sold_count = rng.randint(5, 500)

        badges = item.get("badges_new") or item.get("badges") or []
        is_mall = any(
            isinstance(b, dict) and str(b.get("code", "")).lower() in ("is_official", "official_store", "tikinow")
            for b in badges
        ) or bool(item.get("is_authentic", False))

        seen_ids.add(product_id)
        candidates.append(
            {
                "product_id": product_id,
                "name": name,
                "brand": canonical_brand,
                "category": rec["category"],
                "price": price_int,
                "original_price": orig_price_int,
                "rating": rating_val,
                "sold_count": max(0, sold_count),
                "is_mall": is_mall,
                "thumbnail_url": thumb,
                "description": str(item.get("short_description") or f"{name} chính hãng {canonical_brand}.").strip(),
            }
        )

    print(f"      -> Còn {len(candidates)} sản phẩm hợp lệ sau lọc trùng & trường lõi.")

    # Cân bằng trước khi check HTTP nếu số ứng viên quá lớn (giữ dư 15% phòng link chết)
    max_to_check = int(target_products * 1.15)
    if len(candidates) > max_to_check:
        by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in candidates:
            by_cat[c["category"]].append(c)
        balanced: List[Dict[str, Any]] = []
        per_cat_quota = max_to_check // max(1, len(by_cat))
        leftovers: List[Dict[str, Any]] = []
        for cat, items in by_cat.items():
            rng.shuffle(items)
            balanced.extend(items[:per_cat_quota])
            leftovers.extend(items[per_cat_quota:])
        if len(balanced) < max_to_check:
            rng.shuffle(leftovers)
            balanced.extend(leftovers[: max_to_check - len(balanced)])
        candidates = balanced

    # Kiểm tra link ảnh sống 100%
    valid_products: List[Dict[str, Any]] = []
    dead_count = 0
    if check_http:
        print(f"      -> Đang kiểm tra HTTP ảnh sống cho {len(candidates)} sản phẩm ({thumb_workers} luồng)...")
        with ThreadPoolExecutor(max_workers=thumb_workers) as executor:
            future_map = {
                executor.submit(check_image_alive, prod["thumbnail_url"], thumb_timeout): prod
                for prod in candidates
            }
            for fut in as_completed(future_map):
                prod = future_map[fut]
                try:
                    if fut.result():
                        valid_products.append(prod)
                    else:
                        dead_count += 1
                except Exception:
                    dead_count += 1
        print(f"      -> Ảnh sống: {len(valid_products)} | Loại bỏ ảnh chết: {dead_count}")
    else:
        valid_products = candidates

    # Cắt về đúng target_products (nếu vượt)
    if len(valid_products) > target_products:
        rng.shuffle(valid_products)
        valid_products = valid_products[:target_products]

    # Bước 2: Sinh bổ sung variants, location, vouchers, reviews, stock
    all_reviews: List[Dict[str, Any]] = []
    for idx, prod in enumerate(valid_products):
        cat = prod["category"]
        prod["variants"] = variant_templates.get(cat, {"color": ["Đen", "Trắng"]})
        prod["location"] = locations[idx % len(locations)]
        prod["applicable_vouchers"] = assign_random_vouchers(cat, prod["price"], vouchers, rng)
        prod["stock"] = rng.randint(stock_min, stock_max)
        all_reviews.extend(
            generate_reviews_for_product(prod["product_id"], fallback_reviews, min_rev, max_rev, rng)
        )

    return valid_products, all_reviews


def seed_database(
    products: List[Dict[str, Any]],
    reviews: List[Dict[str, Any]],
    vouchers: List[Dict[str, Any]],
) -> Path:
    """Nạp toàn bộ products, reviews, vouchers vào SQLite DB."""
    db_path = init_db()
    print(f"[3/4] Đang nạp dữ liệu vào database: {db_path} ...")
    with db_session() as conn:
        conn.execute("DELETE FROM reviews;")
        conn.execute("DELETE FROM cart_items;")
        conn.execute("DELETE FROM session_vouchers;")
        conn.execute("DELETE FROM products;")
        conn.execute("DELETE FROM vouchers;")

        conn.executemany(
            """
            INSERT INTO vouchers (code, description, discount_type, discount_value, min_order_value, max_discount)
            VALUES (:code, :description, :discount_type, :discount_value, :min_order_value, :max_discount)
            """,
            vouchers,
        )

        conn.executemany(
            """
            INSERT INTO products (
                product_id, name, brand, category, price, original_price, rating,
                sold_count, is_mall, location, thumbnail_url, variants,
                applicable_vouchers, description, stock
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    p["product_id"],
                    p["name"],
                    p["brand"],
                    p["category"],
                    p["price"],
                    p["original_price"],
                    p["rating"],
                    p["sold_count"],
                    1 if p["is_mall"] else 0,
                    p["location"],
                    p["thumbnail_url"],
                    json.dumps(p["variants"], ensure_ascii=False),
                    json.dumps(p["applicable_vouchers"], ensure_ascii=False),
                    p["description"],
                    p["stock"],
                )
                for p in products
            ],
        )

        conn.executemany(
            """
            INSERT INTO reviews (review_id, product_id, author, rating, comment, sentiment, created_at)
            VALUES (:review_id, :product_id, :author, :rating, :comment, :sentiment, :created_at)
            """,
            reviews,
        )
    print(f"      -> Đã nạp thành công {len(products)} sản phẩm, {len(reviews)} đánh giá, {len(vouchers)} voucher.")
    return db_path


def export_catalog_summary(
    products: List[Dict[str, Any]],
    config: Dict[str, Any],
    output_path: Path = DEFAULT_CATALOG_SUMMARY_PATH,
) -> Path:
    """Xuất data_pipeline/catalog_summary.json bản đầy đủ (kèm sample_products thật từ DB)."""
    print(f"[4/4] Đang xuất bản đầy đủ {output_path} ...")
    per_cat = int(config["tiki_crawler"].get("sample_products_per_category", 6))

    by_cat_brand: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for p in products:
        by_cat_brand[p["category"]][p["brand"]].append(p)

    sample_products: List[Dict[str, Any]] = []
    for cat in config["categories"]:
        brand_dict = by_cat_brand.get(cat, {})
        picked: List[Dict[str, Any]] = []
        # Ưu tiên lấy mỗi hãng ít nhất 1 sản phẩm tiêu biểu (rating cao / mall)
        for brand in sorted(brand_dict.keys()):
            items = sorted(brand_dict[brand], key=lambda x: (x["is_mall"], x["rating"], x["sold_count"]), reverse=True)
            if items:
                picked.append(items[0])
        # Nếu chưa đủ quota per_cat thì bổ sung thêm
        if len(picked) < per_cat:
            picked_ids = {x["product_id"] for x in picked}
            extras = [p for p in products if p["category"] == cat and p["product_id"] not in picked_ids]
            extras.sort(key=lambda x: (x["is_mall"], x["rating"], x["sold_count"]), reverse=True)
            picked.extend(extras[: per_cat - len(picked)])

        for p in picked[: max(per_cat, len(brand_dict))]:
            sample_products.append(
                {
                    "product_id": p["product_id"],
                    "name": p["name"],
                    "brand": p["brand"],
                    "category": p["category"],
                    "price": p["price"],
                    "rating": p["rating"],
                    "is_mall": p["is_mall"],
                    "location": p["location"],
                    "variants": p["variants"],
                    "applicable_vouchers": p["applicable_vouchers"],
                }
            )

    actual_brands = sorted({p["brand"] for p in products})
    actual_categories = [c for c in config["categories"] if any(p["category"] == c for p in products)]

    summary = {
        "categories": actual_categories,
        "brands": actual_brands,
        "locations": config["locations"],
        "variant_templates": config["variant_templates"],
        "vouchers": config["vouchers"],
        "sample_products": sample_products,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"      -> Đã cập nhật catalog_summary.json với {len(sample_products)} sample_products thật.")
    return output_path


def print_stats(products: List[Dict[str, Any]]) -> None:
    cat_counts: Dict[str, int] = defaultdict(int)
    brand_counts: Dict[str, int] = defaultdict(int)
    loc_counts: Dict[str, int] = defaultdict(int)
    for p in products:
        cat_counts[p["category"]] += 1
        brand_counts[p["brand"]] += 1
        loc_counts[p["location"]] += 1

    print("\n=== THỐNG KÊ KHO SẢN PHẨM ĐÃ NẠP ===")
    print(f"Tổng số sản phẩm: {len(products)}")
    print("Theo danh mục:", dict(cat_counts))
    print("Theo thương hiệu:", dict(sorted(brand_counts.items())))
    print("Theo nơi bán:", dict(loc_counts))


def main() -> None:
    config_path = Path(os.getenv("SEED_ENRICHMENT_PATH", str(DEFAULT_CONFIG_PATH)))
    catalog_path = Path(os.getenv("CATALOG_SUMMARY_PATH", str(DEFAULT_CATALOG_SUMMARY_PATH)))

    config = load_config(config_path)
    raw_records = crawl_tiki_products(config)
    if not raw_records:
        raise RuntimeError("Không kéo được sản phẩm nào từ Tiki Public API. Kiểm tra kết nối mạng.")

    products, reviews = validate_and_enrich(raw_records, config)
    if not products:
        raise RuntimeError("Không có sản phẩm nào vượt qua bước kiểm duyệt dữ liệu.")

    seed_database(products, reviews, config["vouchers"])
    export_catalog_summary(products, config, catalog_path)
    print_stats(products)


if __name__ == "__main__":
    main()
