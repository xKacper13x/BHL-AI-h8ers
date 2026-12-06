"""Klient LLM (OpenAI Responses API). Na podstawie llm_client.py z warsztatów BHL."""
from __future__ import annotations

import json
import os
import sys
from typing import Any

from openai import OpenAI

from .agent import ModelResponse, ToolCall


class OpenAIModelClient:
    def __init__(self, model: str, client: OpenAI, temperature: float | None = None):
        self.model = model
        self.client = client
        self.temperature = temperature

    @classmethod
    def from_environ(cls, env=os.environ) -> "OpenAIModelClient":
        base_url = env.get("OPENAI_BASE_URL") or "http://localhost:11434/v1"
        client = OpenAI(
            base_url=base_url,
            api_key=env.get("OPENAI_API_KEY") or "ollama",
            timeout=float(env.get("OPENAI_TIMEOUT_SECONDS", "120")),
        )
        temp = env.get("OPENAI_TEMPERATURE")
        temperature = float(temp) if temp is not None and temp != "" else 0.0
        return cls(env.get("OPENAI_MODEL", "qwen2.5:7b"), client, temperature)

    def complete(self, messages: list[dict], tools: list[dict]) -> ModelResponse:
        instructions, items = to_input(messages)
        kwargs: dict[str, Any] = {"model": self.model, "input": items, "instructions": instructions}
        if tools:
            kwargs["tools"] = [to_responses_tool(t) for t in tools]
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        try:
            response = self.client.responses.create(**kwargs)
        except Exception as exc:
            print(f"[medic] model error: {exc!r}", file=sys.stderr)
            raise RuntimeError(f"Błąd modelu: {exc}") from exc

        calls = tuple(
            ToolCall(id=o.call_id, name=o.name, args=parse_args(o.arguments))
            for o in response.output
            if o.type == "function_call"
        )
        if calls:
            return ModelResponse(tool_calls=calls)
        return ModelResponse(final_text=response.output_text)


def to_input(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """Wiadomości z rolami -> (instructions, input) dla Responses API."""
    system, items = [], []
    for m in messages:
        role, content = m.get("role"), m.get("content") or ""
        if role == "system":
            system.append(content)
        elif role == "user":
            items.append({"role": "user", "content": content})
        elif role == "assistant":
            if content:
                items.append({"role": "assistant", "content": content})
            for c in m.get("tool_calls") or []:
                items.append({
                    "type": "function_call",
                    "call_id": c["id"],
                    "name": c["name"],
                    "arguments": json.dumps(c.get("args", {}), ensure_ascii=False),
                })
        elif role == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": content})
    return "\n\n".join(system) or None, items


def parse_args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}

def to_responses_tool(t: dict) -> dict:
    fn = t.get("function")
    if fn:  # format Chat Completions -> format Responses API
        t = {
            "type": "function",
            "name": fn["name"],
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
        }
    return {**t, "strict": False}