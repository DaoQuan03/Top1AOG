"""Client LLM hỗ trợ cả API tương thích OpenAI (/v1) và nạp trực tiếp GGUF qua llama-cpp-python."""
import asyncio
import json
import os
import threading
from pathlib import Path

import httpx

from ai_service.llm.prompt_loader import load_policies
from shared.schemas import ToolCallPayload


def parse_output(value):
    if isinstance(value, ToolCallPayload):
        return value
    if isinstance(value, dict):
        if set(value) != {"name", "arguments"}:
            raise ValueError("Tool call chỉ gồm name và arguments.")
        return ToolCallPayload.model_validate(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Model trả nội dung rỗng.")
    value = value.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines[-1].strip() != "```":
            raise ValueError("Khối JSON chưa đóng.")
        value = "\n".join(lines[1:-1]).strip()
    if value.startswith(("{", "[")):
        return parse_output(json.loads(value))
    return value


class LLMClient:
    def __init__(self, *, teacher=False, transport=None):
        self.prefix = "TEACHER" if teacher else "LLM"
        self.base_url = os.getenv(f"{self.prefix}_BASE_URL", "").rstrip("/")
        self.model = os.getenv(f"{self.prefix}_MODEL", "")
        self.key = os.getenv(f"{self.prefix}_API_KEY", "")
        self.gguf_path = "" if teacher else os.getenv("LLM_GGUF_PATH", "").strip()
        self.gguf_repo = "" if teacher else os.getenv("LLM_GGUF_REPO", "").strip()
        self.gguf_file = "" if teacher else os.getenv("LLM_GGUF_FILE", "").strip()
        self.backend = "" if teacher else os.getenv("LLM_BACKEND", "").strip().lower()
        self.policy = load_policies()
        self._llama = None
        self._llama_lock = threading.Lock()
        self.http = httpx.AsyncClient(
            timeout=self.policy["http"]["timeout_seconds"], transport=transport,
        )

    @classmethod
    def is_configured(cls):
        if os.getenv("LLM_BASE_URL", "").strip() and os.getenv("LLM_MODEL", "").strip():
            return True
        if os.getenv("LLM_GGUF_PATH", "").strip():
            return True
        if os.getenv("LLM_GGUF_REPO", "").strip() and os.getenv("LLM_GGUF_FILE", "").strip():
            return True
        return False

    def _use_llamacpp(self):
        has_gguf = bool(self.gguf_path or (self.gguf_repo and self.gguf_file))
        if self.backend == "llamacpp":
            return True
        if self.base_url and self.model:
            return False
        return has_gguf

    def _resolve_gguf_path(self):
        if self.gguf_path:
            path = Path(self.gguf_path).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"Không tìm thấy file GGUF tại LLM_GGUF_PATH={path}")
            return str(path)
        if not (self.gguf_repo and self.gguf_file):
            raise ValueError("Cần đặt LLM_GGUF_PATH hoặc cặp LLM_GGUF_REPO + LLM_GGUF_FILE.")
        from huggingface_hub import hf_hub_download

        token = os.getenv("HF_TOKEN", "").strip() or None
        return hf_hub_download(repo_id=self.gguf_repo, filename=self.gguf_file, token=token)

    def _get_llama(self):
        if self._llama is None:
            with self._llama_lock:
                if self._llama is None:
                    from llama_cpp import Llama

                    model_path = self._resolve_gguf_path()
                    n_ctx = int(os.getenv("LLM_CTX", "4096"))
                    n_threads = int(os.getenv("LLM_THREADS", str(max(2, os.cpu_count() or 2))))
                    n_gpu_layers = int(os.getenv("LLM_GPU_LAYERS", "0"))
                    self._llama = Llama(
                        model_path=model_path,
                        n_ctx=n_ctx,
                        n_threads=n_threads,
                        n_gpu_layers=n_gpu_layers,
                        verbose=False,
                    )
        return self._llama

    def _complete_llamacpp_sync(self, messages, *, max_tokens, temperature):
        llama = self._get_llama()
        with self._llama_lock:
            result = llama.create_chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        return result["choices"][0]["message"].get("content", "")

    async def complete(self, messages, *, max_tokens=None, temperature=None):
        temp = self.policy["llm"]["temperature"] if temperature is None else temperature
        tokens = max_tokens or self.policy["llm"]["max_tokens"]

        if self._use_llamacpp():
            return await asyncio.to_thread(
                self._complete_llamacpp_sync, messages, max_tokens=tokens, temperature=temp,
            )

        if not self.base_url or not self.model:
            raise ValueError(f"Thiếu {self.prefix}_BASE_URL hoặc {self.prefix}_MODEL trong .env.")
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        result = await self.http.post(
            f"{self.base_url}/chat/completions", headers=headers,
            json={"model": self.model, "messages": messages, "temperature": temp, "max_tokens": tokens},
        )
        result.raise_for_status()
        message = result.json()["choices"][0]["message"]
        calls = message.get("tool_calls")
        if calls:
            if len(calls) != 1:
                raise ValueError("Mỗi bước chỉ chấp nhận một tool call.")
            function = calls[0]["function"]
            return json.dumps({"name": function["name"],
                               "arguments": json.loads(function["arguments"])}, ensure_ascii=False)
        return message.get("content", "")

    async def close(self):
        await self.http.aclose()
