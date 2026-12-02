"""
store_backend/search_engine.py
[NGƯỜI B] Hybrid Search tốc độ cao (< 30 ms trên 1.675 sản phẩm):
- SQLite FTS5 (BM25) + bộ lọc cứng (brand, category, price, rating, is_mall, location, variants, sort_by)
- RapidFuzz gợi ý tên hãng (suggested_brands + hint) khi tìm kiếm rỗng để Agent Harness tự sửa lỗi ASR.
"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from rapidfuzz import fuzz, process, utils

from shared.schemas import ProductItem, SearchProductsArgs, SearchProductsResponse
from store_backend.database import db_session


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).replace("đ", "d").replace("Đ", "D")


_FTS_STOPWORDS = {
    "co", "gia", "cac", "cai", "chiec", "doi", "cho", "minh", "to", "ho",
    "duoi", "tren", "tam", "khoang", "den",
}


def _tokenize_fts_query(keyword: str, operator: str = "AND") -> str:
    """Chuyển keyword tự do thành biểu thức FTS5 an toàn (lọc hư từ vô nghĩa, tránh lỗi cú pháp)."""
    tokens = re.findall(r"[0-9A-Za-zÀ-ỹ]+", keyword.strip())
    if not tokens:
        return ""
    filtered = [tok for tok in tokens if _strip_accents(tok.lower()) not in _FTS_STOPWORDS]
    use_tokens = filtered if filtered else tokens
    return f" {operator} ".join(f'"{tok}"*' for tok in use_tokens)


_GENERIC_SEARCH_TOKENS = {
    "giay", "sneaker", "ao", "thun", "tai", "nghe", "dien", "thoai",
    "ban", "phim", "co", "chup", "chay", "bo", "the", "thao", "nam", "nu",
    "mau", "trang", "den", "xanh", "xam", "bac", "tim", "do", "hong", "size",
    "chinh", "hang", "mall", "gia", "re", "tot", "dep", "moi", "cu",
    "kiem", "tim", "xem", "loc", "mua", "lay", "cac", "san", "pham", "cua",
    "cho", "minh", "to", "mot", "hai", "ba", "duoi", "tren", "tu", "den",
    "trieu", "nghin", "ngan", "dong", "khong", "nhe", "nha", "voi",
    "giup", "ho", "cai", "chiec", "doi", "loai", "thuong", "hieu",
}


def _extract_brand_probe_ngrams(text: Optional[str]) -> List[str]:
    """
    Trích xuất ứng viên tên hãng dạng bỏ dấu viết liền theo n-gram (3 từ, 2 từ, 1 từ)
    sau khi bỏ các từ khóa chung — giúp bắt tên hãng tiếng Anh đọc kiểu Việt
    như 'lưu di tích' -> 'luuditich' (~Logitech), 'u ni cờ lô' -> 'unicolo' (~Uniqlo).
    """
    if not text or not text.strip():
        return []
    raw_tokens = re.findall(r"[0-9A-Za-zÀ-ỹ]+", text.strip())
    kept = [
        _strip_accents(t.lower())
        for t in raw_tokens
        if not t.isdigit() and len(t) >= 1 and _strip_accents(t.lower()) not in _GENERIC_SEARCH_TOKENS
    ]
    if not kept:
        return []
    probes: List[str] = []
    # Ưu tiên cụm 3 từ và 2 từ liền nhau (viết liền không dấu) trước, rồi đến từ đơn >= 3 ký tự
    for n in (3, 2):
        for i in range(len(kept) - n + 1):
            joined = "".join(kept[i : i + n])
            if len(joined) >= 4:
                probes.append(joined)
    for tok in kept:
        if len(tok) >= 3:
            probes.append(tok)
    return list(dict.fromkeys(probes))


def _has_typo_brand_token(conn: sqlite3.Connection, keyword: Optional[str]) -> bool:
    """Kiểm tra xem keyword có chứa cụm gần âm với tên hãng trong kho hay không (vd: 'giày nai', 'lưu di tích')."""
    if not keyword or not keyword.strip():
        return False
    canonical = [r["brand"] for r in conn.execute("SELECT DISTINCT brand FROM products;").fetchall()]
    canonical_lower = [b.strip().lower() for b in canonical]
    canonical_set = set(canonical_lower)
    for probe in _extract_brand_probe_ngrams(keyword):
        if probe in canonical_set:
            continue
        match = process.extractOne(probe, canonical_lower, scorer=fuzz.ratio)
        if match and match[1] >= 55.0:
            return True
    return False


def ensure_fts_index(conn: sqlite3.Connection) -> None:
    """Khởi tạo và đồng bộ bảng ảo SQLite FTS5 nếu chưa có hoặc chưa có dữ liệu."""
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS products_fts USING fts5(
            product_id UNINDEXED,
            name,
            brand,
            category,
            description,
            tokenize='unicode61 remove_diacritics 2'
        );
        """
    )
    fts_count = conn.execute("SELECT COUNT(*) FROM products_fts;").fetchone()[0]
    prod_count = conn.execute("SELECT COUNT(*) FROM products;").fetchone()[0]
    if fts_count != prod_count and prod_count > 0:
        conn.execute("DELETE FROM products_fts;")
        conn.execute(
            """
            INSERT INTO products_fts (product_id, name, brand, category, description)
            SELECT product_id, name, brand, category, COALESCE(description, '')
            FROM products;
            """
        )


def _row_to_product_item(row: sqlite3.Row) -> ProductItem:
    variants_raw = row["variants"]
    variants = json.loads(variants_raw) if isinstance(variants_raw, str) else (variants_raw or {})
    return ProductItem(
        product_id=row["product_id"],
        name=row["name"],
        brand=row["brand"],
        category=row["category"],
        price=int(row["price"]),
        original_price=int(row["original_price"]) if row["original_price"] is not None else None,
        rating=float(row["rating"]),
        sold_count=int(row["sold_count"]),
        is_mall=bool(row["is_mall"]),
        location=row["location"],
        thumbnail_url=row["thumbnail_url"],
        variants=variants,
        description=row["description"],
        stock=int(row["stock"]),
    )


def _matches_variants(product_variants: Dict[str, List[str]], requested: Optional[Dict[str, str]]) -> bool:
    if not requested:
        return True
    norm_prod = {
        k.strip().lower(): [_strip_accents(str(v).strip().lower()) for v in vals]
        for k, vals in product_variants.items()
    }
    for req_k, req_v in requested.items():
        if not req_v or not str(req_v).strip():
            continue
        k_lower = req_k.strip().lower()
        v_norm = _strip_accents(str(req_v).strip().lower())
        available = norm_prod.get(k_lower, [])
        if not available:
            return False
        if not any(v_norm == avail or v_norm in avail or avail in v_norm for avail in available):
            return False
    return True


def _suggest_brands(
    conn: sqlite3.Connection,
    brand_query: Optional[str],
    keyword: Optional[str],
    top_k: int = 3,
) -> List[str]:
    rows = conn.execute("SELECT DISTINCT brand FROM products ORDER BY brand;").fetchall()
    canonical_brands = [r["brand"] for r in rows]
    if not canonical_brands:
        return []
    canonical_lower = [b.lower() for b in canonical_brands]

    probe_terms: List[str] = []
    if brand_query and brand_query.strip():
        bq_joined = "".join(_strip_accents(brand_query).lower().split())
        if bq_joined:
            probe_terms.append(bq_joined)
        probe_terms.extend(_extract_brand_probe_ngrams(brand_query))
    if keyword and keyword.strip():
        probe_terms.extend(_extract_brand_probe_ngrams(keyword))
    probe_terms = list(dict.fromkeys(probe_terms))

    best_scores: Dict[str, float] = {}
    for term in probe_terms:
        matches = process.extract(term, canonical_lower, scorer=fuzz.ratio, limit=top_k)
        for _cand_low, score, idx in matches:
            if score >= 55.0:
                cand_brand = canonical_brands[idx]
                best_scores[cand_brand] = max(best_scores.get(cand_brand, 0.0), float(score))

    ranked = sorted(best_scores.items(), key=lambda x: x[1], reverse=True)
    return [b for b, _ in ranked[:top_k]]


def _vn_phonetic_key(s: str) -> str:
    """Khóa ngữ âm tiếng Việt tổng quát để so khớp các từ tiếng Anh đọc kiểu Việt (vd: 'xóp bị bay' ~ 'shopeepay')."""
    k = "".join(_strip_accents(s).lower().split())
    k = k.replace("sh", "s").replace("x", "s").replace("ee", "i").replace("oo", "u").replace("b", "p").replace("ph", "f")
    return re.sub(r"(.)\1+", r"\1", k)


def resolve_phonetic_entities_in_text(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Chuẩn hóa tổng quát trước LLM cho các thực thể tiếng Anh & cụm giỏ hàng hay bị PhoWhisper Việt hóa:
    1. Phương thức thanh toán: ShopeePay (khóa ngữ âm >= 78), COD ('xe ô đê'/'xi ô đi'), Card (sau 'thanh toán bằng/bâng ...').
    2. Từ khóa mua sắm tiếng Anh phổ biến: review, sneaker, Red/Brown/Blue Switch.
    3. Cụm 'giỏ hàng' bị sai dấu thanh điệu (gió hàng, giỏ hang, giỏ an, nhỏ hàng).
    4. 12 thương hiệu đa âm tiết qua resolve_phonetic_brand_in_text (khóa 2 lớp score >= 55, margin >= 15).
    """
    if not text or not text.strip():
        return text, []

    updated = text
    fixes: List[Tuple[str, str]] = []

    # 1. Sửa lỗi sai dấu phổ biến của cụm "giỏ hàng" khi dùng PhoWhisper
    cart_pat = re.compile(r"(?i)\b(?:gió\s+hàng|giỏ\s+hang|giỏ\s+an|nhỏ\s+hàng|vỏ\s+hàng)\b")
    m_cart = cart_pat.search(updated)
    if m_cart:
        raw_c = m_cart.group(0)
        updated = cart_pat.sub("giỏ hàng", updated)
        fixes.append((raw_c, "giỏ hàng"))

    # 2. Chuẩn hóa phương thức thanh toán: ShopeePay (bằng khóa ngữ âm đa từ, không hardcode từng biến thể)
    if "shopeepay" not in updated.lower():
        tokens = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[0-9A-Za-zÀ-ỹ]+", updated)]
        target_key = _vn_phonetic_key("ShopeePay")  # "sopipay"
        # Ưu tiên thay trọn cụm 3 từ (vd: 'shop bi bạch', 'sốc bi bay') trước khi rơi về 2 từ ('bi bay') để không để thừa từ rác
        _sp_skip_first = {"bang", "qua", "voi", "la", "toan", "mua", "tra", "dung", "chon", "cua", "cho"}
        best_sp = None
        for n in (3, 2):
            for i in range(len(tokens) - n + 1):
                sl = tokens[i : i + n]
                if _strip_accents(sl[0][0].lower()) in _sp_skip_first:
                    continue
                raw_span = updated[sl[0][1] : sl[-1][2]]
                score = float(fuzz.ratio(_vn_phonetic_key(raw_span), target_key))
                if score >= 78.0 and (best_sp is None or score > best_sp[0]):
                    best_sp = (score, sl[0][1], sl[-1][2], raw_span)
            if best_sp is not None:
                break
        if best_sp is not None:
            _, st, en, raw_sp = best_sp
            updated = updated[:st] + "ShopeePay" + updated[en:]
            fixes.append((raw_sp, "ShopeePay"))

    # 3. Chuẩn hóa COD (đọc rời C-O-D: 'xe ô đê', 'xi ô đi', 'xê ô đê') và Card (sau ngữ cảnh thanh toán)
    cod_pat = re.compile(r"(?i)\b(?:x[eêi]|c[eêi])\s*[oô]\s*[dđ][eêi]\b")
    m_cod = cod_pat.search(updated)
    if m_cod:
        raw_cod = m_cod.group(0)
        updated = cod_pat.sub("COD", updated)
        fixes.append((raw_cod, "COD"))

    card_ctx_pat = re.compile(r"(?i)(\b(?:thanh\s+toán|trả)\s+(?:bằng|bâng|qua|thẻ)\s+)(cạc|cạt|cạch|cọt|cát)\b")
    m_card = card_ctx_pat.search(updated)
    if m_card:
        raw_card = m_card.group(2)
        updated = card_ctx_pat.sub(r"\1Card", updated)
        fixes.append((raw_card, "Card"))

    # 4. Một số từ khóa mua sắm tiếng Anh đọc phiên âm Việt (review, sneaker, switch)
    en_patterns = (
        (re.compile(r"(?i)\b(?:ri\s*viu|rì\s*viu)\b"), "review"),
        (re.compile(r"(?i)\b(?:sờ\s*ních\s*cơ|ních\s*cơ|snick\s*cơ)\b"), "sneaker"),
        (re.compile(r"(?i)\b(?:bờ\s*rao\s*sờ\s*uýt|brao\s*switch)\b"), "Brown Switch"),
        (re.compile(r"(?i)\b(?:rét\s*sờ\s*uýt|red\s*sờ\s*uýt)\b"), "Red Switch"),
        (re.compile(r"(?i)\b(?:bờ\s*lu\s*sờ\s*uýt|blu\s*sờ\s*uýt)\b"), "Blue Switch"),
    )
    for pat, repl in en_patterns:
        m_en = pat.search(updated)
        if m_en:
            fixes.append((m_en.group(0), repl))
            updated = pat.sub(repl, updated)

    # 5. Chuẩn hóa 12 thương hiệu đa âm tiết từ DB
    updated, brand_fix = resolve_phonetic_brand_in_text(updated)
    if brand_fix:
        fixes.append(brand_fix)

    return updated, fixes


def resolve_phonetic_brand_in_text(text: str, *, min_score: float = 55.0, min_margin: float = 15.0) -> Tuple[str, Optional[Tuple[str, str]]]:
    """
    Tầng chuẩn hóa tên hãng gần âm trước LLM (chỉ xử lý cụm đa âm tiết 2–4 từ như
    'lỗi di tích' -> 'Logitech', 'u ni cờ lô' -> 'Uniqlo', 'a đi đát' -> 'Adidas').
    Khóa an toàn 2 lớp (score >= 55 và khoảng cách top1 - top2 >= 15) để không bao giờ
    ép nhầm sản phẩm ngoài kho (laptop Dell, tủ lạnh, đồng hồ Casio...).
    Trả về (normalized_text, (original_span, canonical_brand) | None).
    """
    if not text or not text.strip():
        return text, None
    try:
        with db_session() as conn:
            canonical_brands = [
                r["brand"] for r in conn.execute("SELECT DISTINCT brand FROM products ORDER BY brand;").fetchall()
            ]
    except Exception:
        return text, None

    if not canonical_brands:
        return text, None
    b_low = [b.lower() for b in canonical_brands]
    low_t = text.lower()
    # Nếu câu đã chứa đúng tên hãng chuẩn trong kho thì không đụng vào
    if any(re.search(rf"(?<!\w){re.escape(b)}(?!\w)", low_t) for b in b_low):
        return text, None

    tokens = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[0-9A-Za-zÀ-ỹ]+", text)]
    # Trong cụm đa âm tiết, giữ lại 'co' ở giữa để bắt 'u ni cờ lô', chỉ chặn từ đầu/cuối là từ chung
    hard_stop = _GENERIC_SEARCH_TOKENS - {"co"}
    best = None  # (score, start, end, raw_span, canonical_brand)
    for n in (4, 3, 2):
        for i in range(len(tokens) - n + 1):
            slice_t = tokens[i : i + n]
            norms = [_strip_accents(w.lower()) for w, _, _ in slice_t]
            if norms[0] in _GENERIC_SEARCH_TOKENS or norms[-1] in _GENERIC_SEARCH_TOKENS:
                continue
            if any(w.isdigit() or w in hard_stop for w in norms):
                continue
            joined = "".join(norms)
            if len(joined) < 4:
                continue
            top2 = process.extract(joined, b_low, scorer=fuzz.ratio, limit=2)
            s1, idx1 = float(top2[0][1]), int(top2[0][2])
            s2 = float(top2[1][1]) if len(top2) > 1 else 0.0
            if s1 >= min_score and (s1 - s2) >= min_margin:
                if best is None or s1 > best[0]:
                    best = (s1, slice_t[0][1], slice_t[-1][2], text[slice_t[0][1] : slice_t[-1][2]], canonical_brands[idx1])

    if best is None:
        return text, None
    _, start, end, raw_span, canonical_brand = best
    updated = text[:start] + canonical_brand + text[end:]
    return updated, (raw_span, canonical_brand)


def suggest_brands_for_text(text: str, *, exclude_brand: Optional[str] = None, top_k: int = 3) -> List[str]:
    """
    Gợi ý thương hiệu gần âm trực tiếp từ câu nói gốc của người dùng (dùng làm cầu nối SELF_CORRECTION
    khi LLM cắt rơi cụm tên hãng bị ASR đọc lệch, vd: 'hàng lô di tích' -> ['Logitech']).
    """
    if not text or not text.strip():
        return []
    try:
        with db_session() as conn:
            canonical_lower = {
                r["brand"].strip().lower()
                for r in conn.execute("SELECT DISTINCT brand FROM products;").fetchall()
            }
            if exclude_brand and exclude_brand.strip().lower() in canonical_lower:
                return []
            return _suggest_brands(conn, None, text, top_k=top_k)
    except Exception:
        return []


def _resolve_canonical_category(
    conn: sqlite3.Connection,
    raw_category: str,
    score_cutoff: float = 82.0,
) -> Tuple[str, bool]:
    """
    Ánh xạ category không dấu + RapidFuzz có khóa ngưỡng chặt (score_cutoff=82) về đúng 1 trong 5 danh mục kho.
    Trả về (canonical_value, matched). Nếu dưới ngưỡng (hàng ngoài kho như 'laptop', 'tủ lạnh') giữ nguyên chuỗi gốc.
    """
    cleaned = " ".join(raw_category.strip().split())
    if not cleaned:
        return cleaned, False
    cats = [r["category"] for r in conn.execute("SELECT DISTINCT category FROM products ORDER BY category;").fetchall()]
    norm_map = {_strip_accents(c).lower(): c for c in cats}
    norm_in = _strip_accents(cleaned).lower()

    if norm_in in norm_map:
        return norm_map[norm_in], True

    # Khớp theo cụm từ nguyên vẹn (vd: 'giay' -> 'Giày sneaker', 'ban phim co' -> 'Bàn phím')
    if len(norm_in) >= 4:
        in_words = set(norm_in.split())
        for norm_cat, orig_cat in norm_map.items():
            cat_words = set(norm_cat.split())
            if norm_in in cat_words or norm_cat in norm_in:
                return orig_cat, True
            if len(cat_words) >= 2 and cat_words.issubset(in_words):
                return orig_cat, True

        match = process.extractOne(
            norm_in,
            list(norm_map.keys()),
            scorer=fuzz.WRatio,
            score_cutoff=score_cutoff,
        )
        if match:
            return norm_map[match[0]], True

    return cleaned, False


def _resolve_canonical_location(
    conn: sqlite3.Connection,
    raw_location: str,
    score_cutoff: float = 82.0,
) -> Tuple[str, bool]:
    """Ánh xạ location không dấu + RapidFuzz có khóa ngưỡng chặt (score_cutoff=82) về khu vực trong kho."""
    cleaned = " ".join(raw_location.strip().split())
    if not cleaned:
        return cleaned, False
    locs = [r["location"] for r in conn.execute("SELECT DISTINCT location FROM products ORDER BY location;").fetchall()]
    norm_map = {_strip_accents(loc).lower(): loc for loc in locs}
    norm_in = _strip_accents(cleaned).lower()
    norm_compact = re.sub(r"[^a-z0-9\s]", " ", norm_in).strip()

    if norm_in in norm_map:
        return norm_map[norm_in], True

    # Chuẩn hóa viết tắt phổ biến của TP.HCM
    if any(alias in norm_compact for alias in ("hcm", "ho chi minh", "sai gon")):
        for orig_loc in locs:
            if "hcm" in _strip_accents(orig_loc).lower():
                return orig_loc, True

    if len(norm_in) >= 4:
        match = process.extractOne(
            norm_in,
            list(norm_map.keys()),
            scorer=fuzz.WRatio,
            score_cutoff=score_cutoff,
        )
        if match:
            return norm_map[match[0]], True

    return cleaned, False


def search_products(args: SearchProductsArgs) -> SearchProductsResponse:
    """Thực thi Hybrid Search (SQLite FTS5 BM25 + lọc cứng không dấu + RapidFuzz suggestion)."""
    with db_session() as conn:
        ensure_fts_index(conn)

        where_clauses: List[str] = ["p.stock > 0"]
        params: List[Any] = []
        cat_matched = False

        if args.brand and args.brand.strip():
            where_clauses.append("LOWER(p.brand) = LOWER(?)")
            params.append(args.brand.strip())

        # Nếu keyword có lặp lại chính tên brand đã lọc cứng ở trên, hoặc chỉ gồm từ chung ("sản phẩm", "hãng")
        # hay chuỗi lỗi âm của chính brand đó ("lỗ di tích" với brand="Logitech"), lọc sạch khỏi FTS5
        # để tránh trả về 0 sản phẩm khi người dùng nói "tìm sản phẩm của hãng Logitech".
        effective_keyword = args.keyword or ""
        if effective_keyword and args.brand and args.brand.strip():
            brand_norm = _strip_accents(args.brand.strip().lower())
            brand_fillers = {"san", "pham", "hang", "cua", "thuong", "hieu", "cac", "nhung", "tim", "kiem", "xem", "cho", "minh", "to"}
            rem_tokens = [
                tok for tok in re.findall(r"[0-9A-Za-zÀ-ỹ]+", effective_keyword)
                if _strip_accents(tok.lower()) != brand_norm and _strip_accents(tok.lower()) not in brand_fillers
            ]
            # Nếu phần còn lại chính là cách đọc gần âm của brand đang lọc (vd: 'lỗ di tích' ~ 'logitech'), bỏ khỏi FTS5
            if rem_tokens:
                joined_rem = "".join(_strip_accents(t.lower()) for t in rem_tokens)
                if fuzz.ratio(joined_rem, brand_norm) >= 55.0:
                    rem_tokens = []
            effective_keyword = " ".join(rem_tokens)

        fts_query = _tokenize_fts_query(effective_keyword) if effective_keyword else ""
        use_fts = bool(fts_query)

        if args.category and args.category.strip():
            resolved_cat, cat_matched = _resolve_canonical_category(conn, args.category)
            if cat_matched:
                where_clauses.append("LOWER(p.category) = LOWER(?)")
                params.append(resolved_cat)
            else:
                where_clauses.append("LOWER(p.category) LIKE LOWER(?)")
                params.append(f"%{resolved_cat}%")

        if args.min_price is not None:
            where_clauses.append("p.price >= ?")
            params.append(args.min_price)

        if args.max_price is not None:
            where_clauses.append("p.price <= ?")
            params.append(args.max_price)

        if args.min_rating is not None:
            where_clauses.append("p.rating >= ?")
            params.append(args.min_rating)

        if args.is_mall is not None:
            where_clauses.append("p.is_mall = ?")
            params.append(1 if args.is_mall else 0)

        if args.location and args.location.strip():
            resolved_loc, loc_matched = _resolve_canonical_location(conn, args.location)
            if loc_matched:
                where_clauses.append("LOWER(p.location) = LOWER(?)")
                params.append(resolved_loc)
            else:
                where_clauses.append("LOWER(p.location) LIKE LOWER(?)")
                params.append(f"%{resolved_loc}%")

        sort_sql_map = {
            "price_asc": "p.price ASC, p.rating DESC",
            "price_desc": "p.price DESC, p.rating DESC",
            "rating_desc": "p.rating DESC, p.sold_count DESC",
            "bestseller": "p.sold_count DESC, p.rating DESC",
        }

        if use_fts:
            order_by = sort_sql_map.get(args.sort_by, "bm25(products_fts) ASC, p.rating DESC, p.sold_count DESC")
            sql = f"""
                SELECT p.*
                FROM products p
                JOIN products_fts ON p.product_id = products_fts.product_id
                WHERE products_fts MATCH ? AND {' AND '.join(where_clauses)}
                ORDER BY {order_by}
                LIMIT ?
            """
            # Ưu tiên khớp chặt AND trước; chỉ fallback OR khi đã khóa trong 1 danh mục kho hợp lệ (tránh lọt hàng ngoài kho)
            fts_and = _tokenize_fts_query(effective_keyword, operator="AND")
            rows = conn.execute(sql, [fts_and, *params, max(args.limit * 5, 50)]).fetchall()
            if not rows and cat_matched and not _has_typo_brand_token(conn, effective_keyword):
                fts_or = _tokenize_fts_query(effective_keyword, operator="OR")
                if fts_or and fts_or != fts_and:
                    rows = conn.execute(sql, [fts_or, *params, max(args.limit * 5, 50)]).fetchall()
        else:
            order_by = sort_sql_map.get(args.sort_by, "p.is_mall DESC, p.rating DESC, p.sold_count DESC")
            sql = f"""
                SELECT p.*
                FROM products p
                WHERE {' AND '.join(where_clauses)}
                ORDER BY {order_by}
                LIMIT ?
            """
            query_params = [*params, max(args.limit * 5, 50)]
            rows = conn.execute(sql, query_params).fetchall()
        matched_items: List[ProductItem] = []
        for row in rows:
            prod = _row_to_product_item(row)
            if _matches_variants(prod.variants, args.variants):
                matched_items.append(prod)

        total_found = len(matched_items)
        final_items = matched_items[: args.limit]

        applied_filters = {
            k: v
            for k, v in args.model_dump(exclude_none=True).items()
            if k not in ("app", "limit")
        }

        suggested_brands: List[str] = []
        hint: Optional[str] = None
        if not final_items:
            canonical_lower = {
                r["brand"].strip().lower()
                for r in conn.execute("SELECT DISTINCT brand FROM products;").fetchall()
            }
            brand_is_known = bool(args.brand and args.brand.strip().lower() in canonical_lower)
            # Chỉ sinh suggested_brands khi tên hãng KHÔNG có trong DB (tránh vòng lặp giả khi chỉ hết hàng/sai tầm giá)
            if (
                (args.brand and not brand_is_known)
                or (not args.brand and not args.category)
                or (not args.brand and _has_typo_brand_token(conn, args.keyword))
            ):
                suggested_brands = _suggest_brands(conn, args.brand, args.keyword, top_k=3)

            if suggested_brands:
                queried = args.brand or args.keyword or ""
                hint = (
                    f"Không tìm thấy sản phẩm khớp với '{queried}'. "
                    f"Gợi ý các thương hiệu gần giống trong kho: {', '.join(suggested_brands)}. "
                    "Hãy thử gọi lại search_products với tên hãng gợi ý."
                )
            else:
                hint = "Không tìm thấy sản phẩm phù hợp với bộ lọc hiện tại. Hãy thử nới lỏng khoảng giá hoặc khu vực."

        return SearchProductsResponse(
            items=final_items,
            total_found=total_found,
            applied_filters=applied_filters,
            suggested_brands=suggested_brands,
            hint=hint,
        )
