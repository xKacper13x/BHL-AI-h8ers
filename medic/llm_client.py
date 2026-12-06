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
        model = (env.get("OPENAI_MODEL") or "qwen2.5:7b").strip()
        explicit_url = (env.get("OPENAI_BASE_URL") or "").strip()
        api_key = (env.get("OPENAI_API_KEY") or "").strip()
        is_openai_cloud = not explicit_url and (
            api_key.startswith("sk-") or model.startswith(("gpt-", "o1", "o3", "o4"))
        )
        base_url = explicit_url or (None if is_openai_cloud else "http://localhost:11434/v1")
        client = OpenAI(
            base_url=base_url,
            api_key=api_key or "ollama",
            timeout=float(env.get("OPENAI_TIMEOUT_SECONDS", "120")),
        )
        temp = env.get("OPENAI_TEMPERATURE")
        if temp is not None and temp != "":
            temperature: float | None = float(temp)
        elif model.startswith(("gpt-5", "o1", "o3", "o4")):
            temperature = None  # modele rozumujące OpenAI odrzucają parametr temperature
        else:
            temperature = 0.0
        return cls(model, client, temperature)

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


MAX_HISTORY_CHARS = int(os.getenv("MEDIC_MAX_HISTORY_CHARS", "4500"))
MAX_OLD_TOOL_CHARS = 900


def to_input(messages: list[dict], max_history_chars: int = MAX_HISTORY_CHARS) -> tuple[str | None, list[dict]]:
    """Wiadomości z rolami -> (instructions, input) dla Responses API, z przycięciem starej historii pod okno 4096."""
    system = [m.get("content") or "" for m in messages if m.get("role") == "system"]
    non_system = [m for m in messages if m.get("role") != "system"]

    # Grupuj w pełne tury (od wiadomości 'user' do kolejnej 'user'), żeby nigdy nie osierocić function_call_output
    turns: list[list[dict]] = []
    for m in non_system:
        if m.get("role") == "user" or not turns:
            turns.append([m])
        else:
            turns[-1].append(m)

    # Przytnij duże wyniki narzędzi w starszych turach, a w razie przekroczenia budżetu odrzuć najstarsze tury
    selected_turns: list[list[dict]] = []
    used_chars = 0
    for idx, turn in enumerate(reversed(turns)):
        is_latest_turn = idx == 0
        trimmed_turn: list[dict] = []
        turn_chars = 0
        for m in turn:
            mc = dict(m)
            content = mc.get("content") or ""
            if not is_latest_turn and mc.get("role") == "tool" and len(content) > MAX_OLD_TOOL_CHARS:
                content = content[:MAX_OLD_TOOL_CHARS] + "...[skrót]"
                mc["content"] = content
            turn_chars += len(content) + sum(len(json.dumps(c, ensure_ascii=False)) for c in (mc.get("tool_calls") or []))
            trimmed_turn.append(mc)
        if selected_turns and used_chars + turn_chars > max_history_chars:
            break
        selected_turns.append(trimmed_turn)
        used_chars += turn_chars

    selected_turns.reverse()
    items: list[dict] = []
    for turn in selected_turns:
        for m in turn:
            role, content = m.get("role"), m.get("content") or ""
            if role == "user":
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