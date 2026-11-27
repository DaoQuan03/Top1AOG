"""Client API tương thích OpenAI; model trả JSON tool call hoặc câu tiếng Việt."""
import json
import os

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
        self.policy = load_policies()
        self.http = httpx.AsyncClient(
            timeout=self.policy["http"]["timeout_seconds"], transport=transport,
        )

    async def complete(self, messages, *, max_tokens=None, temperature=None):
        if not self.base_url or not self.model:
            raise ValueError(f"Thiếu {self.prefix}_BASE_URL hoặc {self.prefix}_MODEL trong .env.")
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        result = await self.http.post(
            f"{self.base_url}/chat/completions", headers=headers,
            json={"model": self.model, "messages": messages,
                  "temperature": self.policy["llm"]["temperature"] if temperature is None else temperature,
                  "max_tokens": max_tokens or self.policy["llm"]["max_tokens"]},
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
