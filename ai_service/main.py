"""Chạy: python -m uvicorn ai_service.main:app --workers 1 (state trong RAM)."""
import asyncio
import base64
import importlib
import inspect
import json
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from ai_service.harness.loop import Harness
from ai_service.harness.state_manager import StateManager
from ai_service.harness.store_client import StoreClient
from ai_service.llm.client import LLMClient
from ai_service.llm.prompt_loader import load_policies, resolve_path, response_text
from shared.endpoints import SESSION_ID_HEADER
from shared.schemas import ASRResult, TTSResult, WSEvent, WSEventType


class TextTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1)
    default_address: str | None = None


class CancelConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(min_length=1, max_length=128)
    confirmed: bool


async def voice_function(module, name, argument):
    try:
        function = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise HTTPException(503, f"Voice của B chưa sẵn sàng: {name}") from exc
    if inspect.iscoroutinefunction(function):
        return await function(argument)
    return await asyncio.to_thread(function, argument)


def create_app(*, harness=None, transcribe=None, synthesize=None):
    states = harness.states if harness else StateManager()
    engine = harness or Harness(LLMClient(), StoreClient(), states)
    sockets, locks = {}, {}
    policy = load_policies()

    @asynccontextmanager
    async def lifespan(app):
        try:
            if harness is None:
                path = resolve_path(os.getenv("EVAL_REPORT_PATH", "data_pipeline/llm_data/reports/eval_report.json"))
                if not path.exists():
                    raise RuntimeError(f"Chưa có báo cáo quality gate: {path}. Chạy eval_llm.py trước khi khởi động.")
                report = json.loads(path.read_text(encoding="utf-8"))
                if (report.get("passed") is not True or report.get("model") != engine.llm.model
                        or report.get("base_url") != engine.llm.base_url):
                    raise RuntimeError("Model/endpoint chưa có báo cáo quality gate đạt yêu cầu.")
            yield
        finally:
            if harness is None:
                await engine.llm.close()
                await engine.store.close()

    app = FastAPI(title="Voice Shopping Agent — Người A", lifespan=lifespan)
    app.state.harness = engine
    origins = [value.strip() for value in os.getenv("CORS_ORIGINS", "").split(",") if value.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["POST", "GET"],
                           allow_headers=["Content-Type", SESSION_ID_HEADER, "X-Agent-Key"])

    @app.middleware("http")
    async def check_key(request, call_next):
        from secrets import compare_digest
        from starlette.responses import JSONResponse
        key = os.getenv("AGENT_API_KEY", "")
        if key and request.url.path != "/health" and request.method != "OPTIONS":
            if not compare_digest(request.headers.get("X-Agent-Key", ""), key):
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        return await call_next(request)

    async def emit(event):
        disconnected = []
        for ws in list(sockets.get(event.session_id, [])):
            try:
                await ws.send_json(event.model_dump(mode="json"))
            except (RuntimeError, WebSocketDisconnect, OSError):
                disconnected.append(ws)
        for ws in disconnected:
            sockets.get(event.session_id, set()).discard(ws)

    async def invoke_voice(function, module, name, value):
        if function:
            result = function(value)
            return await result if inspect.isawaitable(result) else result
        return await voice_function(module, name, value)

    async def turn(session_id, text, *, asr=None, address=None, confirmation=None):
        if not session_id.strip() or len(session_id) > 128:
            raise HTTPException(422, "session_id không hợp lệ")
        if (not text.strip() and asr is None) or len(text) > policy["api"]["max_text_chars"]:
            raise HTTPException(422, "text rỗng hoặc vượt giới hạn cấu hình")
        lock = locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            started = time.perf_counter()
            if address is not None:
                states.get(session_id).default_address = address.strip() or None
            result = await engine.run(session_id, text, asr=asr, emit=emit, confirmation=confirmation)
            if os.getenv("ENABLE_TTS", "false").lower() == "true":
                try:
                    audio = await invoke_voice(synthesize, "ai_service.voice.tts", "synthesize", result.reply_text)
                    if isinstance(audio, bytes):
                        audio = TTSResult(audio_base64=base64.b64encode(audio).decode("ascii"))
                    result.tts = audio if isinstance(audio, TTSResult) else TTSResult.model_validate(audio)
                    await emit(WSEvent(event_type=WSEventType.PLAY_TTS_AUDIO, session_id=session_id,
                                       payload=result.tts.model_dump(mode="json")))
                except Exception as exc:
                    logging.getLogger(__name__).warning("TTS unavailable: %s", type(exc).__name__)
                    await emit(WSEvent(event_type=WSEventType.ERROR, session_id=session_id,
                                       payload={"code": "tts_unavailable", "message": response_text("unavailable")}))
            result.latency_ms = int((time.perf_counter() - started) * 1000) + (asr.latency_ms if asr else 0)
            await emit(WSEvent(event_type=WSEventType.AGENT_REPLY, session_id=session_id,
                               payload=result.model_dump(mode="json")))
            return result

    @app.get("/health")
    async def health():
        return {"status": "ok", "voice_enabled": os.getenv("ENABLE_TTS", "false").lower() == "true"}

    @app.post("/api/v1/agent/text")
    async def text_turn(body: TextTurn):
        return await turn(body.session_id, body.text, address=body.default_address)

    @app.post("/api/v1/agent/voice")
    async def voice_turn(request: Request):
        session_id = request.headers.get(SESSION_ID_HEADER, "")
        if not session_id.strip():
            raise HTTPException(422, f"Thiếu header {SESSION_ID_HEADER}")
        audio = bytearray()
        async for chunk in request.stream():
            audio.extend(chunk)
            if len(audio) > policy["api"]["max_audio_bytes"]:
                raise HTTPException(413, "Audio quá lớn")
        if not audio:
            raise HTTPException(422, "Audio rỗng")
        asr = await invoke_voice(transcribe, "ai_service.voice.vad_asr", "transcribe", bytes(audio))
        asr = asr if isinstance(asr, ASRResult) else ASRResult.model_validate(asr)
        # Đoạn không có tiếng nói vẫn đi qua confidence gate để hỏi lại an toàn.
        return await turn(session_id, asr.normalized_text or " ", asr=asr)

    @app.post("/api/v1/agent/confirm-cancel")
    async def confirm_cancel(body: CancelConfirmation):
        return await turn(body.session_id, "confirmed" if body.confirmed else "declined",
                          confirmation=body.confirmed)

    @app.websocket("/ws/{session_id}")
    async def websocket(ws: WebSocket, session_id: str):
        from secrets import compare_digest
        key = os.getenv("AGENT_API_KEY", "")
        # Trình duyệt gửi key trong frame đầu tiên để tránh lộ key trong URL/log truy cập.
        if not session_id.strip() or len(session_id) > 128:
            await ws.close(code=1008)
            return
        await ws.accept()
        if key:
            try:
                credentials = await asyncio.wait_for(ws.receive_json(), timeout=policy["http"]["timeout_seconds"])
                if not compare_digest(str(credentials.get("key", "")), key):
                    await ws.close(code=1008)
                    return
            except (asyncio.TimeoutError, ValueError, AttributeError, WebSocketDisconnect):
                await ws.close(code=1008)
                return
        sockets.setdefault(session_id, set()).add(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            sockets[session_id].discard(ws)
            if not sockets[session_id]:
                del sockets[session_id]

    return app


app = create_app()
