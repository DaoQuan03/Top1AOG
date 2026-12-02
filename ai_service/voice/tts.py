"""
ai_service/voice/tts.py
[NGƯỜI B] Tổng hợp giọng nói phản hồi tiếng Việt dùng Edge-TTS, có disk cache
cho các câu phản hồi lặp lại. Khớp 100% TTSRequest / TTSResult trong shared/schemas.py.
Xuất hàm chuẩn: synthesize(text: str) -> bytes và synthesize_to_result(request: TTSRequest) -> TTSResult.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import time
from pathlib import Path
from typing import Optional

from shared.schemas import TTSRequest, TTSResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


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


class VoiceTTSService:
    """Dịch vụ tổng hợp giọng nói tiếng Việt dùng Edge-TTS + cache ổ đĩa."""

    def __init__(
        self,
        default_voice: Optional[str] = None,
        default_rate: Optional[str] = None,
        cache_dir: Optional[str | Path] = None,
    ) -> None:
        _load_env_file()
        self.default_voice = default_voice or os.getenv("TTS_DEFAULT_VOICE", "vi-VN-HoaiMyNeural")
        self.default_rate = default_rate or os.getenv("TTS_DEFAULT_RATE", "+10%")
        raw_cache = cache_dir or os.getenv("TTS_CACHE_DIR", str(PROJECT_ROOT / ".cache" / "tts"))
        cache_path = Path(raw_cache)
        if not cache_path.is_absolute():
            cache_path = (PROJECT_ROOT / cache_path).resolve()
        cache_path.mkdir(parents=True, exist_ok=True)
        self.cache_dir = cache_path

    def _cache_file_for(self, text: str, voice: str, rate: str) -> Path:
        digest = hashlib.sha256(f"{voice}|{rate}|{text.strip()}".encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"tts_{digest}.mp3"

    async def synthesize_async(
        self,
        text: str,
        voice: Optional[str] = None,
        rate: Optional[str] = None,
    ) -> bytes:
        import edge_tts  # type: ignore

        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Nội dung text truyền vào TTS không được rỗng.")

        use_voice = voice or self.default_voice
        use_rate = rate or self.default_rate
        # Edge-TTS v7.3.1 có thể từ chối rate âm trên giọng vi-VN -> fallback về "+0%"
        if use_rate.startswith("-"):
            use_rate = "+0%"

        cache_file = self._cache_file_for(clean_text, use_voice, use_rate)
        if cache_file.exists() and cache_file.stat().st_size > 256:
            return cache_file.read_bytes()

        timeout_sec = float(os.getenv("TTS_TIMEOUT_SECONDS", "4.0"))
        last_err: Optional[Exception] = None
        for attempt in range(1, 3):
            try:
                cur_rate = use_rate if attempt == 1 else "+0%"
                communicate = edge_tts.Communicate(text=clean_text, voice=use_voice, rate=cur_rate)

                async def _collect() -> bytes:
                    chunks: list[bytes] = []
                    async for chunk in communicate.stream():
                        if chunk["type"] == "audio":
                            chunks.append(chunk["data"])
                    return b"".join(chunks)

                audio_bytes = await asyncio.wait_for(_collect(), timeout=timeout_sec)
                if not audio_bytes:
                    raise RuntimeError("Edge-TTS trả về luồng audio rỗng.")
                cache_file.write_bytes(audio_bytes)
                return audio_bytes
            except Exception as exc:
                last_err = exc
                if attempt < 2:
                    await asyncio.sleep(0.3)

        raise RuntimeError(f"Tổng hợp TTS thất bại sau 2 lần thử: {last_err}")

    def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        rate: Optional[str] = None,
    ) -> bytes:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # Tránh lỗi 'asyncio.run() cannot be called from a running event loop' trong FastAPI
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, self.synthesize_async(text, voice, rate)).result()
        return asyncio.run(self.synthesize_async(text, voice, rate))

    async def synthesize_to_result_async(self, request: TTSRequest) -> TTSResult:
        t0 = time.perf_counter()
        audio_bytes = await self.synthesize_async(
            text=request.text,
            voice=request.voice,
            rate=request.rate,
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        # Ước lượng thời lượng MP3 Edge-TTS (~48 kbps = 6000 bytes/giây)
        est_duration = round(len(audio_bytes) / 6000.0, 2)
        b64 = base64.b64encode(audio_bytes).decode("ascii")
        return TTSResult(
            audio_url=None,
            audio_base64=b64,
            duration_sec=est_duration,
            latency_ms=latency_ms,
        )

    def synthesize_to_result(self, request: TTSRequest) -> TTSResult:
        t0 = time.perf_counter()
        audio_bytes = self.synthesize(
            text=request.text,
            voice=request.voice,
            rate=request.rate,
        )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        est_duration = round(len(audio_bytes) / 6000.0, 2)
        b64 = base64.b64encode(audio_bytes).decode("ascii")
        return TTSResult(
            audio_url=None,
            audio_base64=b64,
            duration_sec=est_duration,
            latency_ms=latency_ms,
        )


_DEFAULT_TTS_SERVICE: Optional[VoiceTTSService] = None


def get_tts_service() -> VoiceTTSService:
    global _DEFAULT_TTS_SERVICE
    if _DEFAULT_TTS_SERVICE is None:
        _DEFAULT_TTS_SERVICE = VoiceTTSService()
    return _DEFAULT_TTS_SERVICE


def synthesize(text: str) -> bytes:
    """Hàm chuẩn xuất ra cho ai_service/main.py (Hợp đồng Mục 3)."""
    return get_tts_service().synthesize(text)


def synthesize_to_result(request: TTSRequest) -> TTSResult:
    """Trả về đối tượng TTSResult chuẩn schema (có audio_base64 và latency_ms)."""
    return get_tts_service().synthesize_to_result(request)
