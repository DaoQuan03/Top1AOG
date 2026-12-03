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

    @staticmethod
    def _split_tts_chunks(text: str, max_chars: int = 180) -> list[str]:
        """Tách câu dài thành các đoạn <= 180 ký tự theo dấu câu/khoảng trắng cho Google TTS tiếng Việt."""
        if len(text) <= max_chars:
            return [text]
        chunks: list[str] = []
        remaining = text.strip()
        while remaining:
            if len(remaining) <= max_chars:
                chunks.append(remaining)
                break
            cut = -1
            for sep in (". ", "! ", "? ", "; ", ", ", " "):
                pos = remaining.rfind(sep, 0, max_chars)
                if pos > 20:
                    cut = pos + len(sep)
                    break
            if cut <= 0:
                cut = max_chars
            chunks.append(remaining[:cut].strip())
            remaining = remaining[cut:].strip()
        return [c for c in chunks if c]

    async def _synthesize_gtts_vi(self, text: str, timeout_sec: float = 3.5) -> bytes:
        """Tổng hợp giọng nữ tiếng Việt MP3 qua Google Translate TTS (không bị chặn IP cloud như Edge-TTS)."""
        import httpx

        parts = self._split_tts_chunks(text, max_chars=180)
        out: list[bytes] = []
        async with httpx.AsyncClient(timeout=timeout_sec, follow_redirects=True) as client:
            for part in parts:
                resp = await client.get(
                    "https://translate.google.com/translate_tts",
                    params={"ie": "UTF-8", "client": "tw-ob", "tl": "vi", "q": part},
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                resp.raise_for_status()
                if len(resp.content) < 256:
                    raise RuntimeError("Google TTS trả về audio rỗng.")
                out.append(resp.content)
        return b"".join(out)

    async def synthesize_async(
        self,
        text: str,
        voice: Optional[str] = None,
        rate: Optional[str] = None,
    ) -> bytes:
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Nội dung text truyền vào TTS không được rỗng.")

        provider = os.getenv("TTS_PROVIDER", "auto").strip().lower()
        use_voice = voice or self.default_voice
        use_rate = rate or self.default_rate
        if use_rate.startswith("-"):
            use_rate = "+0%"

        cache_voice = f"{provider}:{use_voice}" if provider == "gtts" else use_voice
        cache_file = self._cache_file_for(clean_text, cache_voice, use_rate)
        if cache_file.exists() and cache_file.stat().st_size > 256:
            return cache_file.read_bytes()

        timeout_sec = float(os.getenv("TTS_TIMEOUT_SECONDS", "4.0"))

        # Chế độ gtts ưu tiên (cho Modal/cloud nơi Microsoft chặn WebSocket Edge-TTS)
        if provider == "gtts":
            audio_bytes = await self._synthesize_gtts_vi(clean_text, timeout_sec=timeout_sec)
            cache_file.write_bytes(audio_bytes)
            return audio_bytes

        import edge_tts  # type: ignore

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

        # Fallback tự động sang giọng tiếng Việt Google TTS nếu Edge-TTS bị chặn mạng
        if provider != "edge":
            try:
                audio_bytes = await self._synthesize_gtts_vi(clean_text, timeout_sec=timeout_sec)
                cache_file.write_bytes(audio_bytes)
                return audio_bytes
            except Exception as g_exc:
                last_err = g_exc

        raise RuntimeError(f"Tổng hợp TTS thất bại: {last_err}")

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
