"""
ai_service/voice/normalizer.py
[NGƯỜI B] Chuẩn hóa văn bản ASR tiếng Việt:
- Đọc động toàn bộ quy tắc từ configs/slang_mapping.yaml (không hardcode).
- Chuẩn hóa tiếng lóng giá tiền (củ, chai, lít, xị, cành, ca, triệu...),
  phiên âm tên hãng/từ tiếng Anh, mã voucher, mã đơn hàng, size, dung lượng, số sao.
- Trả về (normalized_text, applied_normalizations) phục vụ ASRResult và HarnessLog.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SLANG_CONFIG = PROJECT_ROOT / "configs" / "slang_mapping.yaml"


class VoiceTextNormalizer:
    def __init__(self, config_path: str | Path | None = None) -> None:
        resolved = Path(
            config_path or os.getenv("SLANG_MAPPING_PATH", str(DEFAULT_SLANG_CONFIG))
        )
        if not resolved.is_absolute():
            resolved = (PROJECT_ROOT / resolved).resolve()
        self.config_path = resolved
        self.config: Dict[str, Any] = self._load_config(resolved)
        self._compile_patterns()

    @staticmethod
    def _load_config(path: Path) -> Dict[str, Any]:
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _compile_patterns(self) -> None:
        # 1. Order ID pattern: e.g., "o r d một không một" -> "ORD101"
        digit_words = {
            k: str(v)
            for k, v in self.config.get("number_words", {}).items()
            if isinstance(v, int) and 0 <= v <= 9
        }
        self._digit_words = digit_words
        digit_alt = "|".join(re.escape(w) for w in sorted(digit_words.keys(), key=len, reverse=True))
        order_prefixes = self.config.get("order_id_prefixes", {})
        self._order_prefixes = {k.lower(): v for k, v in order_prefixes.items()}
        if self._order_prefixes and digit_alt:
            pref_alt = "|".join(re.escape(k) for k in sorted(self._order_prefixes.keys(), key=len, reverse=True))
            self._order_pattern = re.compile(
                rf"(?i)(?<!\w)(?P<prefix>{pref_alt})\s+(?P<d1>{digit_alt})\s+(?P<d2>{digit_alt})\s+(?P<d3>{digit_alt})(?!\w)"
            )
        else:
            self._order_pattern = None

        # 2. Phrase replacements (sorted longest first)
        phrase_map = self.config.get("phrase_replacements", {})
        self._phrase_rules: List[Tuple[re.Pattern[str], str]] = [
            (re.compile(rf"(?i)(?<!\w){re.escape(src)}(?!\w)"), dst)
            for src, dst in sorted(phrase_map.items(), key=lambda x: len(x[0]), reverse=True)
        ]

        # 3. Brand / English mishearings (sorted longest first)
        brand_map = self.config.get("brand_mishearings", {})
        self._brand_rules: List[Tuple[re.Pattern[str], str]] = [
            (re.compile(rf"(?i)(?<!\w){re.escape(src)}(?!\w)"), dst)
            for src, dst in sorted(brand_map.items(), key=lambda x: len(x[0]), reverse=True)
        ]

        # 4. Special price phrases (e.g., "nửa củ" -> 500000)
        special_prices = self.config.get("special_price_phrases", {})
        self._special_price_rules: List[Tuple[re.Pattern[str], str]] = [
            (re.compile(rf"(?i)(?<!\w){re.escape(src)}(?!\w)"), str(val))
            for src, val in sorted(special_prices.items(), key=lambda x: len(x[0]), reverse=True)
        ]

        # 5. Dynamic Vietnamese price slang regex:
        #    <number_word|digits> <price_unit> [fractional_suffix]
        num_words = self.config.get("number_words", {})
        self._number_words = {k.lower(): int(v) for k, v in num_words.items()}
        price_units = self.config.get("price_units", {})
        self._price_units = {k.lower(): int(v) for k, v in price_units.items()}
        frac_map = self.config.get("fractional_suffixes", {})
        self._frac_map = {k.lower(): float(v) for k, v in frac_map.items()}

        num_alt = "|".join(re.escape(w) for w in sorted(self._number_words.keys(), key=len, reverse=True))
        unit_alt = "|".join(re.escape(u) for u in sorted(self._price_units.keys(), key=len, reverse=True))
        frac_alt = "|".join(re.escape(f) for f in sorted(self._frac_map.keys(), key=len, reverse=True))

        # Chỉ khớp fractional_suffix khi KHÔNG đứng trước đơn vị tiền tệ khác (tránh ăn nhầm "hai củ ... hai chai")
        if num_alt and unit_alt:
            self._price_pattern = re.compile(
                rf"(?i)(?<!\w)(?P<num>{num_alt}|\d+(?:[.,]\d+)?)\s+(?P<unit>{unit_alt})"
                rf"(?:\s+(?P<frac>{frac_alt})(?!\s+(?:{unit_alt}|sao|cái|chiếc|đôi|món|phẩy|trăm)))?(?!\w)"
            )
        else:
            self._price_pattern = None

    def normalize(self, text: str) -> Tuple[str, List[str]]:
        """Chuẩn hóa văn bản và ghi log các quy đổi đã áp dụng."""
        if not text or not text.strip():
            return "", []

        result = re.sub(r"\s+", " ", text.strip())
        applied: List[str] = []

        # Bước 1: Chuẩn hóa mã đơn hàng (vd: O R D một không một -> ORD101)
        if self._order_pattern is not None:
            def _order_repl(m: re.Match[str]) -> str:
                pref = self._order_prefixes[m.group("prefix").lower()]
                code = (
                    pref
                    + self._digit_words[m.group("d1").lower()]
                    + self._digit_words[m.group("d2").lower()]
                    + self._digit_words[m.group("d3").lower()]
                )
                applied.append(f"{m.group(0)} -> {code}")
                return code

            result = self._order_pattern.sub(_order_repl, result)

        # Bước 1b: Quy tắc ngữ âm tổng quát cho mã đơn bị Whisper nghe 'ORG' thay vì 'ORD' (vd: ORG308 -> ORD308)
        def _org_repl(m: re.Match[str]) -> str:
            target = f"ORD{m.group(1)}"
            applied.append(f"{m.group(0)} -> {target}")
            return target

        result = re.sub(r"(?i)(?<!\w)ORG\s*(\d{3})(?!\w)", _org_repl, result)

        # Bước 2: Cụm cố định (voucher, địa điểm, size, dung lượng, sao, số thứ tự)
        for pattern, dst in self._phrase_rules:
            def _phrase_repl(m: re.Match[str], target: str = dst) -> str:
                if m.group(0) != target:
                    applied.append(f"{m.group(0)} -> {target}")
                return target

            result = pattern.sub(_phrase_repl, result)

        # Bước 3: Phiên âm tên hãng / từ tiếng Anh nghe nhầm
        for pattern, dst in self._brand_rules:
            def _brand_repl(m: re.Match[str], target: str = dst) -> str:
                if m.group(0) != target:
                    applied.append(f"{m.group(0)} -> {target}")
                return target

            result = pattern.sub(_brand_repl, result)

        # Bước 4: Cụm giá đặc biệt (nửa củ -> 500000)
        for pattern, dst in self._special_price_rules:
            def _spec_repl(m: re.Match[str], target: str = dst) -> str:
                applied.append(f"{m.group(0)} -> {target}")
                return target

            result = pattern.sub(_spec_repl, result)

        # Bước 5: Quy đổi tiếng lóng giá tiền động (hai củ rưỡi -> 2500000)
        if self._price_pattern is not None:
            def _price_repl(m: re.Match[str]) -> str:
                num_str = m.group("num").lower()
                unit_str = m.group("unit").lower()
                frac_str = m.group("frac").lower() if m.group("frac") else None

                # Tránh quy đổi nhầm "năm mươi ca" nếu đã dính vào voucher, hoặc "mười ca" không rõ ngữ cảnh
                if num_str in self._number_words:
                    base_num = float(self._number_words[num_str])
                else:
                    base_num = float(num_str.replace(",", "."))

                multiplier = self._price_units[unit_str]
                total_val = base_num * multiplier
                if frac_str and frac_str in self._frac_map:
                    # Chỉ cộng phần thập phân khi đơn vị >= 100.000 (củ/chai/triệu/lít/xị)
                    if multiplier >= 100000:
                        total_val += self._frac_map[frac_str] * multiplier
                    else:
                        # Giữ nguyên từ phía sau nếu đơn vị nhỏ hơn 100k
                        val_int = int(round(total_val))
                        applied.append(f"{m.group('num')} {m.group('unit')} -> {val_int}")
                        return f"{val_int} {m.group('frac')}"

                val_int = int(round(total_val))
                applied.append(f"{m.group(0)} -> {val_int}")
                return str(val_int)

            result = self._price_pattern.sub(_price_repl, result)

        # Bước 5b: Đơn vị tiền tiếng lóng viết tắt '4L' / '5L' trong ngữ cảnh giá (không đụng 'size L')
        def _lit_abbr_repl(m: re.Match[str]) -> str:
            val_int = int(m.group(2)) * 100000
            applied.append(f"{m.group(2)}L -> {val_int}")
            return f"{m.group(1)} {val_int}"

        result = re.sub(
            r"(?i)\b(dưới|tầm|khoảng|trên|giá|từ|đến|tới)\s+(\d{1,2})\s*L\b",
            _lit_abbr_repl,
            result,
        )

        # Bước 5c: Đổi dấu phẩy thập phân trong số sao (vd: '4,5 sao' -> '4.5 sao')
        def _rating_repl(m: re.Match[str]) -> str:
            target = f"{m.group(1)}.{m.group(2)} sao"
            applied.append(f"{m.group(0)} -> {target}")
            return target

        result = re.sub(r"(?i)(\d),(\d)\s+sao\b", _rating_repl, result)

        result = re.sub(r"\s+", " ", result).strip()
        return result, applied


_DEFAULT_NORMALIZER: VoiceTextNormalizer | None = None


def get_normalizer() -> VoiceTextNormalizer:
    global _DEFAULT_NORMALIZER
    if _DEFAULT_NORMALIZER is None:
        _DEFAULT_NORMALIZER = VoiceTextNormalizer()
    return _DEFAULT_NORMALIZER


def normalize_text(text: str) -> Tuple[str, List[str]]:
    """Hàm tiện ích gọi nhanh normalizer mặc định."""
    return get_normalizer().normalize(text)
