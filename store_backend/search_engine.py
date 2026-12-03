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
    "co", "gia", "cac", "nhung", "cai", "chiec", "doi", "cho", "minh", "to", "toi", "ter", "ho",
    "duoi", "tren", "tam", "khoang", "den",
    "san", "pham", "cua", "hang", "thuoc", "thuong", "hieu", "nhan",
    "tim", "kiem", "xem", "lay", "mua", "tat", "ca", "loai", "nay", "kia",
    "gi", "nao", "nhe", "nha", "giup", "voi", "chu",
}

_GENERIC_CATEGORY_PLACEHOLDERS = {
    "san pham", "cac san pham", "tat ca", "tat ca san pham",
    "all", "do", "hang", "hang hoa", "mat hang", "moi thu", "sản phẩm",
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
    "vai", "cotton", "mat", "me", "day", "da", "mua", "he", "nhe", "ben", "em", "chong", "nuoc", "on",
    "switch", "blue", "brown", "red", "review", "shopeepay", "cod", "card",
    "ap", "ma", "voucher", "giam", "khuyen", "mai", "thanh", "toan", "them", "xoa", "sua", "huy", "don", "gio", "dat", "chot", "pin", "nhat",
    "ve", "cong", "ty", "nha", "rieng", "giao", "hoa", "toc", "tiet", "nhanh",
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


_BRAND_PHONETIC_ANCHORS: Dict[str, Tuple[str, ...]] = {
    "Sony": ("sony", "soni"),
    "Apple": ("apple", "appo", "eppo"),
    "Samsung": ("samsung", "samsun"),
    "Logitech": ("logitech", "loditech", "loditich"),
    "JBL": ("jbl", "dibieo", "gibieo", "dibien", "gaybieo"),
    "Xiaomi": ("xiaomi", "saomi", "siomi"),
    "Keychron": ("keychron", "kichon", "keichon", "kichron"),
    "Nike": ("nike", "naiki", "naike"),
    "Adidas": ("adidas", "adidat"),
    "Puma": ("puma", "fuma", "poma"),
    "Uniqlo": ("uniqlo", "unilo", "unicolo"),
    "Coolmate": ("coolmate", "kunmet", "conmet", "khungmet"),
}

_PRODUCT_LINE_TO_BRAND: Dict[str, str] = {
    "iphone": "Apple",
    "aiphon": "Apple",
    "ipad": "Apple",
    "macbook": "Apple",
    "airpods": "Apple",
    "airpod": "Apple",
    "galaxy": "Samsung",
    "redmi": "Xiaomi",
    "poco": "Xiaomi",
}

_OUT_OF_CATALOG_BRANDS = {
    "dell", "casio", "lg", "asus", "acer", "hp", "lenovo", "msi",
    "oppo", "vivo", "realme", "huawei", "honor", "nokia", "oneplus", "google", "pixel",
    "gucci", "zara", "hm", "converse", "vans", "skechers", "fila", "lacoste",
    "mizuno", "asics", "reebok", "dior", "chanel", "hermes", "prada", "balenciaga",
    "anker", "razer", "corsair", "steelseries", "akko", "dareu", "edra", "aula",
    "canon", "nikon", "fujifilm", "panasonic", "toshiba", "sharp", "electrolux",
    "philips", "bose", "marshall", "sennheiser", "beats", "jabra", "soundpeats",
    "baseus", "ugreen", "sandisk", "kingston", "rolex", "seiko", "citizen", "orient",
}

_OOC_PRODUCT_TOKENS = {
    "laptop", "tu", "lanh", "may", "giat", "tivi", "tv", "dong", "ho",
    "dieu", "hoa", "quat", "noi", "com", "bep", "loa", "anh", "chieu",
    "xe", "dap", "tui", "xach", "balo", "quan", "vay", "dam", "khoac",
    "so", "mi", "dep", "mu", "non", "kinh", "nuoc", "son", "kem",
}

_BRAND_CUE_WORDS = {
    "hang", "hieu", "thuong", "cua", "thuoc", "nhan",
    "giay", "ao", "thun", "nghe", "thoai", "phim", "loa", "chuot", "sneaker", "pham",
}


def _brand_phonetic_key(s: str) -> str:
    """Khóa ngữ âm Anh-Việt tổng quát dùng chung cho cả 12 hãng trong kho."""
    k = "".join(_strip_accents(s).lower().split())
    k = re.sub(r"[^a-z0-9]", "", k)
    k = k.replace("ph", "f").replace("sh", "s").replace("x", "s").replace("qu", "k")
    k = k.replace("ee", "i").replace("oo", "o").replace("y", "i")
    k = k.replace("ch", "k").replace("c", "k").replace("q", "k")
    k = k.replace("gi", "di").replace("z", "d").replace("j", "d")
    k = k.replace("b", "p").replace("u", "o")
    return re.sub(r"(.)\1+", r"\1", k)


def _score_brand_against_catalog(
    raw_text: str,
    canonical_brands: List[str],
) -> List[Tuple[float, float, str]]:
    """
    Chấm điểm ứng viên tên hãng theo cả raw ratio và khóa ngữ âm neo của 12 hãng.
    Trả về danh sách sắp giảm dần: [(combined_score, raw_score, canonical_brand), ...].
    """
    joined = "".join(_strip_accents(raw_text).lower().split())
    joined = re.sub(r"[^a-z0-9]", "", joined)
    if not joined:
        return []
    pk = _brand_phonetic_key(raw_text)
    scored: List[Tuple[float, float, str]] = []
    for b in canonical_brands:
        b_low = b.lower()
        raw_s = float(fuzz.ratio(joined, b_low))
        best_s = raw_s
        anchors = _BRAND_PHONETIC_ANCHORS.get(b, (b_low,))
        for anc in anchors:
            best_s = max(best_s, float(fuzz.ratio(joined, anc)), float(fuzz.ratio(pk, _brand_phonetic_key(anc))))
        scored.append((best_s, raw_s, b))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return scored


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

    probe_terms: List[str] = []
    if brand_query and brand_query.strip():
        bq_joined = "".join(_strip_accents(brand_query).lower().split())
        if bq_joined in _OUT_OF_CATALOG_BRANDS:
            return []
        if bq_joined:
            probe_terms.append(bq_joined)
        probe_terms.extend(_extract_brand_probe_ngrams(brand_query))
    if keyword and keyword.strip():
        probe_terms.extend(_extract_brand_probe_ngrams(keyword))
    probe_terms = list(dict.fromkeys(probe_terms))

    best_scores: Dict[str, float] = {}
    for term in probe_terms:
        if term in _OUT_OF_CATALOG_BRANDS or term in _OOC_PRODUCT_TOKENS:
            continue
        if term in _PRODUCT_LINE_TO_BRAND:
            mapped = _PRODUCT_LINE_TO_BRAND[term]
            if mapped in canonical_brands:
                best_scores[mapped] = max(best_scores.get(mapped, 0.0), 95.0)
            continue
        ranked_term = _score_brand_against_catalog(term, canonical_brands)
        for comb_s, raw_s, cand_brand in ranked_term[:top_k]:
            if raw_s >= 55.0 or comb_s >= 74.0:
                best_scores[cand_brand] = max(best_scores.get(cand_brand, 0.0), comb_s)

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

    # 0. Sửa lỗi mở đầu câu hay bị PhoWhisper nghe nhầm ('phim cho tở', 'tim chú tở' -> 'tìm cho tớ')
    lead_pat = re.compile(r"(?i)^\s*(?:phim|tim|tìm)\s+(?:chú|cho|chó)\s+(?:tở|tờ|tới|tơ|tớ)\b")
    m_lead = lead_pat.search(updated)
    if m_lead and m_lead.group(0).strip().lower() != "tìm cho tớ":
        raw_lead = m_lead.group(0).strip()
        updated = lead_pat.sub("tìm cho tớ", updated, count=1)
        fixes.append((raw_lead, "tìm cho tớ"))

    # 1. Sửa lỗi sai dấu phổ biến của cụm "giỏ hàng" khi dùng PhoWhisper
    cart_pat = re.compile(r"(?i)\b(?:gió\s+hàng|giỏ\s+hang|giỏ\s+an|nhỏ\s+hàng|vỏ\s+hàng)\b")
    m_cart = cart_pat.search(updated)
    if m_cart:
        raw_c = m_cart.group(0)
        updated = cart_pat.sub("giỏ hàng", updated)
        fixes.append((raw_c, "giỏ hàng"))

    # 2. Chuẩn hóa phương thức thanh toán: ShopeePay (bằng khóa ngữ âm đa từ + viết tắt 'sáu pp')
    if "shopeepay" not in updated.lower():
        pp_pat = re.compile(r"(?i)\b(?:sáu|số|sốp|shop)\s*p\.?\s*p\.?\b")
        m_pp = pp_pat.search(updated)
        if m_pp:
            fixes.append((m_pp.group(0), "ShopeePay"))
            updated = pp_pat.sub("ShopeePay", updated)

    if "shopeepay" not in updated.lower():
        tokens = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[0-9A-Za-zÀ-ỹ]+", updated)]
        target_key = _vn_phonetic_key("ShopeePay")  # "sopipay"
        # Ưu tiên thay trọn cụm 3 từ (vd: 'shop bi bạch', 'sốc bi bay', 'só pi pi') trước khi rơi về 2 từ ('bi bay')
        _sp_skip_first = {"bang", "qua", "voi", "la", "toan", "mua", "tra", "dung", "chon", "cua", "cho"}
        best_sp = None
        for n in (3, 2):
            for i in range(len(tokens) - n + 1):
                sl = tokens[i : i + n]
                first_norm = _strip_accents(sl[0][0].lower())
                if first_norm in _sp_skip_first:
                    continue
                raw_span = updated[sl[0][1] : sl[-1][2]]
                score = float(fuzz.ratio(_vn_phonetic_key(raw_span), target_key))
                cutoff = 74.0 if (n == 3 and first_norm.startswith(("s", "x", "c"))) else 78.0
                if score >= cutoff and (best_sp is None or score > best_sp[0]):
                    best_sp = (score, sl[0][1], sl[-1][2], raw_span)
            if best_sp is not None:
                break
        if best_sp is not None:
            _, st, en, raw_sp = best_sp
            updated = updated[:st] + "ShopeePay" + updated[en:]
            fixes.append((raw_sp, "ShopeePay"))

    # 3. Chuẩn hóa COD ('xe ô đê', 'tiền mặt cót'/'bằng cót') và Card ('thẻ các'/'thể các'/'cạc'...)
    cod_pat = re.compile(r"(?i)\b(?:x[eêi]|c[eêi])\s*[oô]\s*[dđ][eêi]\b")
    m_cod = cod_pat.search(updated)
    if m_cod:
        raw_cod = m_cod.group(0)
        updated = cod_pat.sub("COD", updated)
        fixes.append((raw_cod, "COD"))

    cod_ctx_pat = re.compile(r"(?i)(\b(?:tiền\s+mặt|thanh\s+toán\s+bằng|trả\s+bằng|bằng)\s+)(cót|cốt|cọt)\b")
    m_cod2 = cod_ctx_pat.search(updated)
    if m_cod2:
        raw_cod2 = m_cod2.group(2)
        updated = cod_ctx_pat.sub(r"\1COD", updated)
        fixes.append((raw_cod2, "COD"))

    card_ctx_pat = re.compile(r"(?i)(\b(?:thanh\s+toán|trả)\s+(?:bằng|bâng|qua)\s+)(?:(?:thẻ|thể)\s+)?(các|cạc|cạt|cạch|cọt|cát)\b")
    m_card = card_ctx_pat.search(updated)
    if m_card:
        raw_card = m_card.group(0)
        updated = card_ctx_pat.sub(r"\1thẻ Card", updated)
        fixes.append((raw_card, "thẻ Card"))
    else:
        card_simple_pat = re.compile(r"(?i)\b(?:thẻ|thể)\s+(các|cạc|cạt|cạch|cọt|cát)\b")
        m_card2 = card_simple_pat.search(updated)
        if m_card2:
            fixes.append((m_card2.group(0), "thẻ Card"))
            updated = card_simple_pat.sub("thẻ Card", updated)

    # 4. Một số từ khóa mua sắm tiếng Anh đọc phiên âm Việt (voucher, size áo, review, sneaker, switch, giao nhanh)
    _sw_tail = r"(?:[sx][ơờoô]?\s*(?:uýt|quýt|uých|wít|vít|uít|ít)|suýt|xuýt|quýt|switch)"
    en_patterns = (
        (re.compile(r"(?i)\b(?:vô|vào|vâu|vo|vau|bô)\s*(?:ch[ơờởớ]|tr[ơờởớ])\b"), "voucher"),
        (re.compile(r"(?i)\b(?:áp|ắp)\s+(?:mà|má|ma)(?=\s+(?:voucher|giảm|khuyến|tốt|cho|vào|đơn|giỏ|$|[.,!?]))"), "áp mã"),
        (re.compile(r"(?i)\b(?:size|sai|say|xai)\s+(?:em\s*m[ơờ]|m[ơờ])\b"), "size M"),
        (re.compile(r"(?i)\b(?:size|sai|say|xai)\s+(?:e\s*l[ơờ]|l[ơờ])\b"), "size L"),
        (re.compile(r"(?i)\b(?:size|sai|say|xai)\s+(?:ích\s*e?\s*l[ơờ]|x\s*l[ơờ])\b"), "size XL"),
        (re.compile(r"(?i)\brau\s+nhanh\b"), "giao nhanh"),
        (re.compile(r"(?i)\b(?:ri\s*viu|rì\s*viu)\b"), "review"),
        (re.compile(r"(?i)\b(?:sờ\s*ních\s*cơ|ních\s*cơ|snick\s*cơ)\b"), "sneaker"),
        (re.compile(rf"(?i)\b(?:b[ơờa]?\s*r[aoâu][ou]?|brown|brao|rao)\s+{_sw_tail}\b"), "Brown Switch"),
        (re.compile(rf"(?i)\b(?:r[eéèê][tc]|red|zét)\s+{_sw_tail}\b"), "Red Switch"),
        (re.compile(rf"(?i)\b(?:b[ơờưùoô]?\s*l[uư][uơ]?|blue|blu)\s+{_sw_tail}\b"), "Blue Switch"),
    )
    for pat, repl in en_patterns:
        m_en = pat.search(updated)
        if m_en:
            fixes.append((m_en.group(0), repl))
            updated = pat.sub(repl, updated)

    # 5. Chuẩn hóa 12 thương hiệu từ DB (bỏ qua các câu thao tác thanh toán/giao hàng/áp mã/hủy đơn để không bao giờ sửa nhầm 'về công ty' -> 'Keychron')
    low_u = updated.lower()
    is_non_search_action = any(
        k in low_u for k in ("thanh toán", "chốt đơn", "giao hàng", "giao nhanh", "hỏa tốc", "tiết kiệm", "nhà riêng", "công ty", "áp mã", "voucher", "hủy đơn")
    ) and not any(k in low_u for k in ("tìm", "hãng", "hạng", "thương hiệu"))
    if not is_non_search_action:
        updated, brand_fix = resolve_phonetic_brand_in_text(updated)
        if brand_fix:
            fixes.append(brand_fix)

    return updated, fixes


def resolve_phonetic_brand_in_text(text: str, *, min_score: float = 55.0, min_margin: float = 15.0) -> Tuple[str, Optional[Tuple[str, str]]]:
    """
    Tầng chuẩn hóa tên hãng gần âm trước LLM cho đủ 12 hãng trong kho:
    - Cụm đa âm tiết 2–4 từ (vd: 'lỗi di tích' -> 'Logitech', 'u ni cờ lô' -> 'Uniqlo', 'áp pồ' -> 'Apple')
    - Từ đơn có ngữ cảnh hãng/sản phẩm đứng trước (vd: 'thuộc hạng sunni' -> 'thuộc hãng Sony',
      'của hàng iphone' -> 'của hãng Apple', 'tai nghe sunny' -> 'tai nghe Sony').
    Khóa an toàn đa lớp + danh sách hãng ngoài kho để KHÔNG BAO GIỜ ép nhầm Dell, Casio, LG, Oppo, Converse...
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

    brand_alt = "|".join(re.escape(b) for b in sorted(canonical_brands, key=len, reverse=True))
    hang_fix_pat = re.compile(rf"(?i)\b(thuộc|của|sản\s+phẩm|các)\s+(hạng|hàng|hăng)\s+({brand_alt})\b")

    # 0. Nếu người dùng nói "hãng/hạng/hàng + dòng sản phẩm" (vd: 'hàng iphone', 'hạng galaxy') -> quy về hãng mẹ
    line_alt = "|".join(re.escape(k) for k in sorted(_PRODUCT_LINE_TO_BRAND.keys(), key=len, reverse=True))
    m_line = re.search(rf"(?i)\b(hãng|hạng|hàng|hăng|thương\s+hiệu)\s+({line_alt})\b", text)
    if m_line:
        parent_brand = _PRODUCT_LINE_TO_BRAND[m_line.group(2).lower()]
        if parent_brand in canonical_brands:
            raw_span = m_line.group(0)
            prefix = "thương hiệu" if "thương" in m_line.group(1).lower() else "hãng"
            updated = text[: m_line.start()] + f"{prefix} {parent_brand}" + text[m_line.end() :]
            return updated, (raw_span, f"{prefix} {parent_brand}")

    b_low = [b.lower() for b in canonical_brands]
    low_t = text.lower()
    # Nếu câu đã chứa tên hãng ngoài kho rõ ràng (Dell, Casio, LG, Oppo, Converse...) -> tuyệt đối không ép sang hãng trong kho
    norm_words = {_strip_accents(w.lower()) for w in re.findall(r"[0-9A-Za-zÀ-ỹ]+", text)}
    if norm_words & _OUT_OF_CATALOG_BRANDS:
        return text, None
    # Nếu câu đã chứa đúng tên hãng chuẩn trong kho, chỉ sửa nhẹ 'thuộc hạng/của hàng <Brand>' -> 'hãng <Brand>'
    if any(re.search(rf"(?<!\w){re.escape(b)}(?!\w)", low_t) for b in b_low):
        m_hf = hang_fix_pat.search(text)
        if m_hf:
            raw_hf = m_hf.group(0)
            updated = hang_fix_pat.sub(r"\1 hãng \3", text)
            return updated, (raw_hf, f"{m_hf.group(1)} hãng {m_hf.group(3)}")
        return text, None

    tokens = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[0-9A-Za-zÀ-ỹ]+", text)]
    # Trong cụm đa âm tiết, giữ lại 'co' ở giữa để bắt 'u ni cờ lô', chỉ chặn từ đầu/cuối là từ chung
    hard_stop = _GENERIC_SEARCH_TOKENS - {"co"}
    blocked_tokens = _OUT_OF_CATALOG_BRANDS | _OOC_PRODUCT_TOKENS
    best = None  # (score, start, end, raw_span, canonical_brand)

    # 1. Quét cụm đa âm tiết (4, 3, 2 từ) với khóa ngữ âm neo 12 hãng
    for n in (4, 3, 2):
        for i in range(len(tokens) - n + 1):
            slice_t = tokens[i : i + n]
            norms = [_strip_accents(w.lower()) for w, _, _ in slice_t]
            if norms[0] in _GENERIC_SEARCH_TOKENS or norms[-1] in _GENERIC_SEARCH_TOKENS:
                continue
            if any(w.isdigit() or w in hard_stop or w in blocked_tokens for w in norms):
                continue
            joined = "".join(norms)
            if len(joined) < 4 or joined in _OUT_OF_CATALOG_BRANDS:
                continue
            ranked = _score_brand_against_catalog(" ".join(w for w, _, _ in slice_t), canonical_brands)
            if len(ranked) < 2:
                continue
            s1, raw1, b1 = ranked[0]
            s2, raw2, _ = ranked[1]
            has_cue = i > 0 and _strip_accents(tokens[i - 1][0].lower()) in _BRAND_CUE_WORDS
            passed_phonetic = (
                (s1 >= 75.0 and (s1 - s2) >= 12.0)
                if has_cue
                else (s1 >= 84.0 and (s1 - s2) >= 15.0)
            )
            passed_raw = raw1 >= min_score and (raw1 - raw2) >= min_margin
            if passed_phonetic or passed_raw:
                if best is None or s1 > best[0]:
                    best = (s1, slice_t[0][1], slice_t[-1][2], text[slice_t[0][1] : slice_t[-1][2]], b1)

    # 2. Nếu chưa khớp cụm đa từ, kiểm tra từ đơn (n = 1) đứng ngay sau từ gợi ý thương hiệu/sản phẩm
    if best is None:
        for i in range(1, len(tokens)):
            prev_norm = _strip_accents(tokens[i - 1][0].lower())
            if prev_norm not in _BRAND_CUE_WORDS:
                continue
            raw_tok, st, en = tokens[i]
            tok_norm = _strip_accents(raw_tok.lower())
            if (
                len(tok_norm) < 3
                or tok_norm.isdigit()
                or tok_norm in _GENERIC_SEARCH_TOKENS
                or tok_norm in blocked_tokens
            ):
                continue
            ranked = _score_brand_against_catalog(raw_tok, canonical_brands)
            if len(ranked) < 2:
                continue
            s1, _, b1 = ranked[0]
            s2, _, _ = ranked[1]
            if (s1 >= 78.0 and (s1 - s2) >= 12.0) or (s1 >= 82.0 and (s1 - s2) >= 10.0):
                if best is None or s1 > best[0]:
                    best = (s1, st, en, raw_tok, b1)

    if best is None:
        return text, None
    _, start, end, raw_span, canonical_brand = best
    updated = text[:start] + canonical_brand + text[end:]
    # Chuẩn hóa luôn 'thuộc hạng/của hàng <Brand>' -> 'thuộc hãng/của hãng <Brand>' để LLM bắt brand chắc chắn
    updated = hang_fix_pat.sub(r"\1 hãng \3", updated)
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

        effective_brand = args.brand.strip() if args.brand and args.brand.strip() else ""
        if effective_brand:
            eb_key = "".join(_strip_accents(effective_brand).lower().split())
            if eb_key in _PRODUCT_LINE_TO_BRAND:
                effective_brand = _PRODUCT_LINE_TO_BRAND[eb_key]
            where_clauses.append("LOWER(p.brand) = LOWER(?)")
            params.append(effective_brand)

        # Nếu keyword có lặp lại chính tên brand đã lọc cứng ở trên, hoặc chỉ gồm từ chung ("sản phẩm", "thuộc hạng")
        # hay chuỗi lỗi âm của chính brand đó ("lỗ di tích" với brand="Logitech", "sunny" với brand="Sony"),
        # lọc sạch khỏi FTS5 để tránh trả về 0 sản phẩm sau SELF_CORRECTION.
        effective_keyword = args.keyword or ""
        if effective_keyword and effective_brand:
            brand_norm = _strip_accents(effective_brand.lower())
            brand_anchors = _BRAND_PHONETIC_ANCHORS.get(effective_brand, (brand_norm,))
            brand_anchor_pks = [_brand_phonetic_key(a) for a in brand_anchors]
            brand_fillers = {
                "san", "pham", "hang", "cua", "thuong", "hieu", "thuoc", "nhan",
                "cac", "nhung", "tim", "kiem", "xem", "cho", "minh", "to", "toi",
                "ter", "chu", "em", "anh", "chi", "gi", "nao", "di",
                "loai", "do", "ben", "nha", "tu", "nay", "kia", "moi", "tat", "ca",
                "nhe", "voi", "giup", "ho",
            }
            protected_product_tokens = (
                _OOC_PRODUCT_TOKENS
                | {
                    "tai", "nghe", "giay", "sneaker", "ao", "thun", "dien", "thoai",
                    "ban", "phim", "co", "sac", "cap", "op", "chuot", "loa",
                    "iphone", "ipad", "macbook", "airpods", "galaxy", "redmi",
                }
            )
            raw_kw_tokens = re.findall(r"[0-9A-Za-zÀ-ỹ]+", effective_keyword)
            rem_tokens = []
            for idx_tok, tok in enumerate(raw_kw_tokens):
                t_norm = _strip_accents(tok.lower())
                if t_norm == brand_norm or t_norm in brand_fillers:
                    continue
                # Loại chữ 'phim' đứng lẻ do ASR nghe nhầm 'tìm' (nhưng giữ nguyên nếu đi sau 'bàn' trong 'bàn phím')
                if t_norm == "phim" and (idx_tok == 0 or _strip_accents(raw_kw_tokens[idx_tok - 1].lower()) != "ban"):
                    continue
                # Loại cả từ đơn đọc lệch âm của chính brand đang lọc (khớp cùng ngưỡng 55/62 của _suggest_brands,
                # vd: 'rooney'/'sunny'/'sunni' khi brand='Sony'), nhưng tuyệt đối không động vào từ danh mục/ngoài kho.
                if len(t_norm) >= 3 and t_norm not in protected_product_tokens:
                    t_pk = _brand_phonetic_key(tok)
                    raw_match = float(fuzz.ratio(t_norm, brand_norm)) >= 55.0
                    phon_match = any(
                        max(float(fuzz.ratio(t_norm, a)), float(fuzz.ratio(t_pk, apk))) >= 62.0
                        for a, apk in zip(brand_anchors, brand_anchor_pks)
                    )
                    if raw_match or phon_match:
                        continue
                rem_tokens.append(tok)
            # Nếu cụm còn lại chính là cách đọc đa âm tiết của brand đang lọc (vd: 'lỗ di tích' ~ 'Logitech'), bỏ khỏi FTS5
            if rem_tokens and not any(_strip_accents(t.lower()) in protected_product_tokens for t in rem_tokens):
                joined_rem = "".join(_strip_accents(t.lower()) for t in rem_tokens)
                joined_pk = _brand_phonetic_key(" ".join(rem_tokens))
                if fuzz.ratio(joined_rem, brand_norm) >= 55.0 or any(
                    max(float(fuzz.ratio(joined_rem, a)), float(fuzz.ratio(joined_pk, apk))) >= 62.0
                    for a, apk in zip(brand_anchors, brand_anchor_pks)
                ):
                    rem_tokens = []
            effective_keyword = " ".join(rem_tokens)

        fts_query = _tokenize_fts_query(effective_keyword) if effective_keyword else ""
        use_fts = bool(fts_query)

        if args.category and args.category.strip():
            cat_norm_check = " ".join(_strip_accents(args.category.strip().lower()).split())
            if cat_norm_check not in _GENERIC_CATEGORY_PLACEHOLDERS:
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
                    "Hãy gọi lại search_products với brand là tên hãng gợi ý và bỏ từ khóa bị lỗi phiên âm."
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
