"""
ai_service/voice/vad_asr.py
[NGƯỜI B] Pipeline Silero VAD (ONNX tích hợp trong faster-whisper) + Whisper (CTranslate2)
+ VoiceTextNormalizer, trả về đúng schema shared.schemas.ASRResult.
Xuất hàm chuẩn: transcribe(audio_bytes: bytes) -> ASRResult.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import wave
from collections import Counter
from pathlib import Path
from typing import Any, List, Optional, Tuple, get_args

import numpy as np

from ai_service.voice.normalizer import get_normalizer
from shared.schemas import ASRResult, PrepareCheckoutArgs

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "data_pipeline" / "catalog_summary.json"
DEFAULT_DB_PATH = PROJECT_ROOT / "store_backend" / "mock_store.db"
DEFAULT_LOCAL_PHOWHISPER_DIR = PROJECT_ROOT / "models" / "phowhisper-small-ct2-int8"


def _load_env_file() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _dedupe_terms(terms: List[str], max_words: int = 120) -> str:
    seen = set()
    kept: List[str] = []
    word_count = 0
    for term in terms:
        clean = " ".join(str(term).strip().split())
        if not clean:
            continue
        key = clean.lower()
        if key in seen:
            continue
        n_words = len(clean.split())
        if word_count + n_words > max_words:
            break
        seen.add(key)
        kept.append(clean)
        word_count += n_words
    return ", ".join(kept)


def _build_domain_hotwords() -> str:
    """
    Sinh chuỗi hotwords động từ mock_store.db (và schema thanh toán) cho Contextual Biasing
    của faster-whisper: chỉ gồm thực thể đóng (danh mục, thương hiệu, mã voucher, địa điểm,
    biến thể kỹ thuật & dòng sản phẩm tiếng Anh phổ biến trong kho), giữ gọn < 120 từ.
    """
    terms: List[str] = []
    db_path = Path(os.getenv("STORE_DB_PATH", str(DEFAULT_DB_PATH)))
    if not db_path.is_absolute():
        db_path = (PROJECT_ROOT / db_path).resolve()

    loaded_from_db = False
    if db_path.exists():
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                categories = [r[0] for r in conn.execute("SELECT DISTINCT category FROM products ORDER BY category;")]
                brands = [r[0] for r in conn.execute("SELECT DISTINCT brand FROM products ORDER BY brand;")]
                locations = [r[0] for r in conn.execute("SELECT DISTINCT location FROM products ORDER BY location;")]
                vouchers = [r[0] for r in conn.execute("SELECT code FROM vouchers ORDER BY code;")]
                terms.extend(brands)
                terms.extend(categories)
                terms.extend(vouchers)
                terms.extend(locations)

                # Trích động biến thể kỹ thuật (storage/switch) từ cột variants của DB
                variant_vals: List[str] = []
                for (raw_v,) in conn.execute("SELECT DISTINCT variants FROM products WHERE variants IS NOT NULL;"):
                    try:
                        parsed = json.loads(raw_v) if isinstance(raw_v, str) else {}
                    except Exception:
                        parsed = {}
                    for k in ("storage", "switch"):
                        for val in parsed.get(k, []) or []:
                            variant_vals.append(str(val))
                terms.extend(sorted(set(variant_vals)))

                # Trích động tên dòng sản phẩm có dạng CamelCase phổ biến (tần suất không phân biệt hoa thường >= 10,
                # vd: AirPods, iPhone) từ products.name, loại bỏ các từ hiếm/tên shop gây nhiễu bias.
                known_lower = {t.lower() for t in terms}
                token_counter: Counter[str] = Counter()
                camel_spelling: dict[str, str] = {}
                for (name,) in conn.execute("SELECT name FROM products WHERE name IS NOT NULL;"):
                    for tok in re.findall(r"\b[A-Za-z][A-Za-z0-9]{4,}\b", name):
                        low = tok.lower()
                        if low in known_lower or "shop" in low or "store" in low:
                            continue
                        token_counter[low] += 1
                        if any(ch.islower() for ch in tok) and any(ch.isupper() for ch in tok[1:]):
                            camel_spelling[low] = tok
                camel_ranked = sorted(
                    ((low, token_counter[low]) for low in camel_spelling if token_counter[low] >= 10),
                    key=lambda x: x[1],
                    reverse=True,
                )
                for low, _cnt in camel_ranked[:6]:
                    terms.append(camel_spelling[low])
                loaded_from_db = True
            finally:
                conn.close()
        except Exception:
            loaded_from_db = False

    if not loaded_from_db:
        catalog_path = Path(os.getenv("CATALOG_SUMMARY_PATH", str(DEFAULT_CATALOG_PATH)))
        if not catalog_path.is_absolute():
            catalog_path = (PROJECT_ROOT / catalog_path).resolve()
        if catalog_path.exists():
            try:
                data = json.loads(catalog_path.read_text(encoding="utf-8"))
                terms.extend(data.get("brands", []))
                terms.extend(data.get("categories", []))
                terms.extend(v["code"] for v in data.get("vouchers", []) if "code" in v)
                terms.extend(data.get("locations", []))
            except Exception:
                pass

    # Bổ sung phương thức thanh toán đóng từ schema PrepareCheckoutArgs (COD, ShopeePay, Card)
    payment_field = PrepareCheckoutArgs.model_fields.get("payment_method")
    if payment_field is not None:
        terms.extend(str(v) for v in get_args(payment_field.annotation))

    return _dedupe_terms(terms, max_words=120)


def _resolve_ffmpeg_exe() -> str:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    import imageio_ffmpeg  # type: ignore

    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_audio_bytes_to_16k_float(audio_bytes: bytes, sample_rate: int = 16000) -> Tuple[np.ndarray, float]:
    """
    Chuyển bytes audio (WAV/MP3/WebM/OGG) về mảng float32 mono 16kHz và thời lượng (giây).
    Ưu tiên fast-path đọc trực tiếp WAV PCM_16 16kHz mono để đạt độ trễ thấp nhất.
    """
    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                if wf.getframerate() == sample_rate and wf.getnchannels() == 1 and wf.getsampwidth() == 2:
                    raw = wf.readframes(wf.getnframes())
                    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    duration = round(len(samples) / sample_rate, 2)
                    return samples, duration
        except Exception:
            pass

    # Fallback: dùng ffmpeg decode mọi định dạng từ micro trình duyệt (WebM/Opus/MP3/Ogg)
    ffmpeg_exe = _resolve_ffmpeg_exe()
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        cmd = [
            ffmpeg_exe,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            tmp_path,
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "pipe:1",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"Không thể decode audio_bytes qua ffmpeg: {err}")
        samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        duration = round(len(samples) / sample_rate, 2)
        return samples, duration
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _detect_auto_device_and_model() -> Tuple[str, str, str]:
    """Tự chọn GPU CUDA nếu khả dụng; trên CPU ưu tiên PhoWhisper-small CT2 cục bộ nếu có, fallback 'small' int8."""
    try:
        import ctranslate2  # type: ignore

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "large-v3-turbo", "float16"
    except Exception:
        pass
    if (DEFAULT_LOCAL_PHOWHISPER_DIR / "model.bin").exists():
        return "cpu", str(DEFAULT_LOCAL_PHOWHISPER_DIR), "int8"
    return "cpu", "small", "int8"


def _resolve_model_identifier(raw_name: str) -> str:
    """Nếu là đường dẫn thư mục cục bộ tương đối (vd: models/phowhisper-small-ct2-int8), chuẩn hóa theo PROJECT_ROOT."""
    candidate = Path(raw_name)
    if candidate.is_absolute():
        return str(candidate)
    rel = PROJECT_ROOT / candidate
    if rel.exists():
        return str(rel)
    return raw_name


def _condition_audio_for_asr(samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """
    Tiền xử lý tín hiệu âm thanh chuẩn phòng thu (< 1 ms, thuần NumPy):
    1. Khử DC offset (độ lệch điện áp micro).
    2. Lọc thông cao mượt (50–90 Hz) bằng FFT để cắt ù quạt laptop / nhiễu điện 50Hz, giữ trọn giọng nói (90–7500 Hz).
    3. Cân bằng âm lượng theo RMS các khung tiếng nói chủ động (target = 0.085 ≈ -21 dBFS) — tránh bị 1 tiếng
       click chuột làm hỏng chuẩn hóa đỉnh sóng, kèm giới hạn mềm (soft-knee limiter > 0.85) chống vỡ đỉnh sóng.
    """
    x = samples.astype(np.float32, copy=True)
    if x.size == 0:
        return x

    # 1. Khử DC offset
    x -= float(np.mean(x))

    # 2. Lọc thông cao phổ mượt (50 Hz -> 0.0, 90 Hz -> 1.0)
    if x.size >= 512:
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
        gain_curve = np.ones_like(freqs, dtype=np.float32)
        gain_curve[freqs <= 50.0] = 0.0
        trans = (freqs > 50.0) & (freqs < 90.0)
        gain_curve[trans] = 0.5 * (1.0 - np.cos(np.pi * (freqs[trans] - 50.0) / 40.0))
        x = np.fft.irfft(spec * gain_curve, n=x.size).astype(np.float32)

    # 3. Chuẩn hóa RMS theo các khung giọng nói chủ động (khung 20 ms = 320 mẫu)
    frame_len = max(160, int(sample_rate * 0.02))
    n_frames = x.size // frame_len
    if n_frames >= 3:
        framed = x[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(framed ** 2, axis=1))
        p90 = float(np.percentile(frame_rms, 90))
        active = frame_rms[frame_rms >= max(0.004, p90 * 0.25)]
        speech_rms = float(np.median(active)) if active.size > 0 else float(np.sqrt(np.mean(x ** 2)))
    else:
        speech_rms = float(np.sqrt(np.mean(x ** 2)))

    if speech_rms >= 0.004:
        target_rms = 0.085
        scale = min(10.0, max(0.5, target_rms / speech_rms))
        x = x * np.float32(scale)

    # 4. Soft-knee limiter cho đỉnh vượt 0.85 (giữ tuyến tính 100% dưới 0.85, không cắt phẳng waveform)
    over = np.abs(x) > 0.85
    if np.any(over):
        sign = np.sign(x[over])
        excess = (np.abs(x[over]) - 0.85) / 0.15
        x[over] = sign * (0.85 + 0.14 * np.tanh(excess))

    return np.clip(x, -1.0, 1.0).astype(np.float32)


class VoiceASRService:
    """Dịch vụ VAD + ASR + Normalizer dùng faster-whisper (CTranslate2), tự động GPU/CPU."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        vad_threshold: Optional[float] = None,
        beam_size: Optional[int] = None,
    ) -> None:
        _load_env_file()
        auto_device, auto_model, auto_compute = _detect_auto_device_and_model()
        env_device = os.getenv("ASR_DEVICE", "auto").strip().lower()
        if device:
            self.device = device
        elif env_device in ("", "auto"):
            self.device = auto_device
        else:
            self.device = env_device

        env_model = (os.getenv("ASR_MODEL_NAME") or os.getenv("ASR_MODEL") or "auto").strip()
        if model_name:
            self.model_name = _resolve_model_identifier(model_name)
        elif env_model.lower() in ("", "auto"):
            self.model_name = "large-v3-turbo" if self.device == "cuda" else auto_model
        else:
            self.model_name = _resolve_model_identifier(env_model)

        default_compute = "float16" if self.device == "cuda" else "int8"
        self.compute_type = compute_type or os.getenv("ASR_COMPUTE_TYPE", default_compute)
        self.vad_threshold = float(
            vad_threshold if vad_threshold is not None else os.getenv("VAD_THRESHOLD", "0.35")
        )
        default_beam = "5" if self.device == "cuda" else "1"
        self.beam_size = int(
            beam_size if beam_size is not None else os.getenv("ASR_BEAM_SIZE", default_beam)
        )
        self.language = os.getenv("ASR_LANGUAGE", "vi")
        self._is_phowhisper = "phowhisper" in self.model_name.lower()
        # PhoWhisper của VinAI được fine-tune không dùng tiền tố <|startofprev|> (hotwords) và timestamps;
        # truyền hotwords vào PhoWhisper sẽ gây dừng sớm EOS ("."). Chỉ bật hotwords cho Whisper chuẩn.
        self.hotwords = "" if self._is_phowhisper else _build_domain_hotwords()
        self._model: Any = None
        self._model_lock = threading.Lock()
        self._normalizer = get_normalizer()

    def _get_model(self) -> Any:
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    from faster_whisper import WhisperModel  # type: ignore

                    default_threads = str(min(8, os.cpu_count() or 4))
                    cpu_threads = int(os.getenv("ASR_CPU_THREADS", default_threads))
                    num_workers = int(os.getenv("ASR_NUM_WORKERS", "1"))
                    self._model = WhisperModel(
                        self.model_name,
                        device=self.device,
                        compute_type=self.compute_type,
                        cpu_threads=cpu_threads,
                        num_workers=num_workers,
                    )
        return self._model

    def transcribe_array(self, samples: np.ndarray, duration_sec: float) -> ASRResult:
        t0 = time.perf_counter()

        # Cổng năng lượng chặn audio im lặng tuyệt đối (tránh gọi model vô ích)
        if samples.size == 0 or float(np.sqrt(np.mean(samples ** 2))) < 0.004:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            return ASRResult(
                raw_text="",
                normalized_text="",
                avg_logprob=-2.5,
                no_speech_prob=1.0,
                duration_sec=duration_sec,
                latency_ms=latency_ms,
                applied_normalizations=[],
            )

        model = self._get_model()

        # Tiền xử lý tín hiệu sạch: khử DC offset, lọc thông cao 50–90Hz (cắt ù quạt laptop),
        # cân bằng RMS theo khung giọng nói chủ động (~-21 dBFS) & soft-knee limiter chống clipping.
        samples = _condition_audio_for_asr(samples, sample_rate=16000)

        # Đệm 0.25s khoảng lặng sạch ở đầu & cuối để tránh cắt cụt âm tiết đầu ("tìm", "hủy", "thanh") và âm cuối
        pad_samples = np.zeros(int(16000 * 0.25), dtype=np.float32)
        padded_samples = np.concatenate([pad_samples, samples, pad_samples])

        def _run_whisper(use_vad: bool) -> List[Any]:
            kwargs: dict[str, Any] = {
                "language": self.language,
                "beam_size": self.beam_size,
                "temperature": (0.0, 0.2),
                "compression_ratio_threshold": 2.2,
                "repetition_penalty": 1.1,
                "no_repeat_ngram_size": 3,
                "vad_filter": use_vad,
                "initial_prompt": None,
                "hotwords": self.hotwords or None,
                "without_timestamps": self._is_phowhisper,
                "condition_on_previous_text": False,
            }
            if use_vad:
                kwargs["vad_parameters"] = {
                    "threshold": self.vad_threshold,
                    "min_silence_duration_ms": 450,
                    "speech_pad_ms": 400,
                }
            seg_iter, _info = model.transcribe(padded_samples, **kwargs)
            return list(seg_iter)

        # Với lệnh Push-to-Talk ngắn (<= 8s), tắt cắt Silero VAD để không cắt lẹm 100-150ms đầu/cuối âm tiết
        use_vad_initial = duration_sec > 8.0
        segments = _run_whisper(use_vad=use_vad_initial)
        if not segments and use_vad_initial:
            segments = _run_whisper(use_vad=False)

        if not segments:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            return ASRResult(
                raw_text="",
                normalized_text="",
                avg_logprob=-2.5,
                no_speech_prob=1.0,
                duration_sec=duration_sec,
                latency_ms=latency_ms,
                applied_normalizations=[],
            )

        raw_parts: List[str] = []
        weighted_logprob = 0.0
        weighted_nospeech = 0.0
        total_weight = 0.0

        for seg in segments:
            text_piece = (seg.text or "").strip()
            if text_piece:
                raw_parts.append(text_piece)
            seg_dur = max(0.1, float(seg.end - seg.start))
            weighted_logprob += float(seg.avg_logprob) * seg_dur
            weighted_nospeech += float(seg.no_speech_prob) * seg_dur
            total_weight += seg_dur

        raw_text = " ".join(raw_parts).strip()
        avg_logprob = round(weighted_logprob / max(total_weight, 1e-6), 4)
        no_speech_prob = round(min(1.0, max(0.0, weighted_nospeech / max(total_weight, 1e-6))), 4)

        normalized_text, applied = self._normalizer.normalize(raw_text)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        return ASRResult(
            raw_text=raw_text,
            normalized_text=normalized_text,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
            duration_sec=duration_sec,
            latency_ms=latency_ms,
            applied_normalizations=applied,
        )

    def transcribe(self, audio_bytes: bytes) -> ASRResult:
        samples, duration_sec = decode_audio_bytes_to_16k_float(audio_bytes)
        return self.transcribe_array(samples, duration_sec)

    def transcribe_file(self, audio_path: str | Path) -> ASRResult:
        data = Path(audio_path).read_bytes()
        return self.transcribe(data)


_DEFAULT_ASR_SERVICE: Optional[VoiceASRService] = None
_SERVICE_INIT_LOCK = threading.Lock()


def get_asr_service() -> VoiceASRService:
    global _DEFAULT_ASR_SERVICE
    if _DEFAULT_ASR_SERVICE is None:
        with _SERVICE_INIT_LOCK:
            if _DEFAULT_ASR_SERVICE is None:
                _DEFAULT_ASR_SERVICE = VoiceASRService()
    return _DEFAULT_ASR_SERVICE


def is_asr_loaded() -> bool:
    return _DEFAULT_ASR_SERVICE is not None and _DEFAULT_ASR_SERVICE._model is not None


def transcribe(audio_bytes: bytes) -> ASRResult:
    """Hàm chuẩn xuất ra cho ai_service/main.py (Hợp đồng Mục 3)."""
    return get_asr_service().transcribe(audio_bytes)


def transcribe_file(audio_path: str | Path) -> ASRResult:
    """Hàm tiện ích cho eval_asr.py đọc trực tiếp file WAV."""
    return get_asr_service().transcribe_file(audio_path)
