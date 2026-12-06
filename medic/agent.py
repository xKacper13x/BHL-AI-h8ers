"""Pętla agenta (tool-use / ReAct). Na podstawie agent.py z warsztatów BHL.

1. Wyślij historię + narzędzia do modelu.
2. Model zwraca odpowiedź końcową albo wywołania narzędzi.
3. Wykonaj narzędzia, dopisz wyniki do historii.
4. Powtarzaj, aż model odpowie tekstem albo skończą się iteracje.
"""
from __future__ import annotations

import contextlib
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from .tools import PUBLIC_REASON_ARG, analyze_photo_for_turn, dispatch_tool, extract_image_paths, get_tool_definitions, resolve_tool_approval


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class ModelResponse:
    final_text: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()


class ModelClient(Protocol):
    def complete(self, messages: list[dict], tools: list[dict]) -> ModelResponse: ...


@dataclass(frozen=True)
class AgentConfig:
    max_iterations: int = 8
    max_tool_output_chars: int = 8000
    trace_file: str | Path | None = None


@dataclass
class AgentResult:
    status: str  # "success" | "failed"
    iterations: int
    final_answer: str | None = None
    reason: str | None = None
    tool_results: list[dict[str, Any]] = field(default_factory=list)


class Agent:
    def __init__(self, model_client: ModelClient, system_prompt: str, config: AgentConfig | None = None):
        self.model_client = model_client
        self.system_prompt = system_prompt
        self.config = config or AgentConfig()
        if self.config.trace_file:
            Path(self.config.trace_file).parent.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        messages: list[dict[str, Any]],
        user_text: str,
        on_event: Callable[[str], None] | None = None,
        confirm_proposal: Callable[[str, str, str], bool] | None = None,
    ) -> AgentResult:
        """`messages` to historia sesji - lista jest modyfikowana w miejscu,
        więc agent pamięta poprzednie wiadomości w tej samej sesji."""
        # Ostatnie pytanie agenta - krótka odpowiedź ("tak") odnosi się do niego.
        # Tylko gdy pytanie było JEDNO: przy liście pytań samo "tak" jest niejednoznaczne.
        prev_question = next((m.get("content") or "" for m in reversed(messages)
                              if m.get("role") == "assistant" and m.get("content")), "")
        evidence = (prev_question + "\n" + user_text) if prev_question.count("?") == 1 else user_text

        if not messages:
            messages.append({"role": "system", "content": self.system_prompt})

        # Deterministyczne wykrycie i klasyfikacja zdjęcia rany PRZED wywołaniem LLM
        tool_results: list[dict[str, Any]] = []
        image_paths = extract_image_paths(user_text)
        if len(image_paths) > 1:
            msg = "W wiadomości wykryto kilka zdjęć. Wyślij proszę po jednym zdjęciu na każdego poszkodowanego w osobnych wiadomościach."
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": msg})
            self.trace({"type": "user", "text": user_text, "images": image_paths})
            self.trace({"type": "final", "iteration": 0, "text": msg})
            return AgentResult("success", 0, final_answer=msg, tool_results=tool_results)

        detected_image = image_paths[0] if image_paths else None
        llm_user_text = user_text
        if detected_image:
            emit(on_event, f"📷 Analiza zdjęcia (YOLO offline): {Path(detected_image).name}")
            photo_res, prompt_note = analyze_photo_for_turn(detected_image)
            self.trace({"type": "pre_vision", "image_path": detected_image, "result": photo_res})
            tool_results.append({"tool": "classify_wound_photo", "args": {"image_path": detected_image}, "result": photo_res})
            llm_user_text = f"{user_text}\n\n{prompt_note}"

        messages.append({"role": "user", "content": llm_user_text})
        self.trace({"type": "user", "text": user_text})

        tools = get_tool_definitions()

        for iteration in range(1, self.config.max_iterations + 1):
            # 1. Zapytaj model
            try:
                response = self.model_client.complete(messages, tools)
            except Exception as exc:
                self.trace({"type": "error", "iteration": iteration, "error": str(exc)})
                return AgentResult("failed", iteration, reason=str(exc), tool_results=tool_results)

            messages.append(model_message(response))

            # 2. Brak narzędzi = odpowiedź końcowa
            if not response.tool_calls:
                text = (response.final_text or "").strip()
                self.trace({"type": "final", "iteration": iteration, "text": text})
                if not text:
                    return AgentResult("failed", iteration, reason="model zwrócił pustą odpowiedź", tool_results=tool_results)
                return AgentResult("success", iteration, final_answer=text, tool_results=tool_results)

            # 3. Wykonaj narzędzia i dopisz wyniki do historii
            for call in response.tool_calls:
                reason = call.args.get(PUBLIC_REASON_ARG)
                args = {k: v for k, v in call.args.items() if k != PUBLIC_REASON_ARG}
                emit(on_event, f"🔧 {call.name}" + (f": {reason}" if isinstance(reason, str) and reason.strip() else ""))

                result = safe_dispatch(
                    call.name,
                    args,
                    user_text,
                    dry_run_register=(confirm_proposal is not None),
                    evidence=evidence,
                    image_path=detected_image,
                )
                if confirm_proposal is not None:
                    try:
                        result = resolve_tool_approval(call.name, result, confirm_proposal)
                        if result.get("approved") is True:
                            emit(on_event, f"✅ Zatwierdzono: {call.name}")
                        elif result.get("approved") is False:
                            emit(on_event, f"❌ Odrzucono: {call.name}")
                    except Exception as exc:
                        print(f"[medic] approval {call.name} error: {exc!r}", file=sys.stderr)
                        result = {**result, "approved": False, "approval_error": str(exc)}
                self.trace({"type": "tool", "iteration": iteration, "tool": call.name, "args": args, "result": result})
                tool_results.append({"tool": call.name, "args": args, "result": result})
                messages.append(tool_result_message(call, result, self.config.max_tool_output_chars))

        self.trace({"type": "final", "reason": "max iterations"})
        return AgentResult("failed", self.config.max_iterations, reason="przekroczono limit iteracji", tool_results=tool_results)

    def trace(self, event: dict[str, Any]) -> None:
        """Czarna skrzynka: jedna linia JSON na zdarzenie."""
        if not self.config.trace_file:
            return
        event = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **event}
        with open(self.config.trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


# =============================================================================
# Pomocnicze
# =============================================================================


def safe_dispatch(
    name: str,
    args: dict[str, Any],
    raw_report: str = "",
    dry_run_register: bool = False,
    evidence: str = "",
    image_path: str | None = None,
) -> dict[str, Any]:
    """Narzędzie nigdy nie wywala pętli - błąd wraca do modelu jako wynik."""
    try:
        result = dispatch_tool(
            name,
            args,
            raw_report=raw_report,
            dry_run_register=dry_run_register,
            evidence=evidence,
            image_path=image_path,
        )
    except Exception as exc:
        print(f"[medic] tool {name} crashed: {exc!r}", file=sys.stderr)
        return {"ok": False, "error": f"Narzędzie {name} zgłosiło błąd: {exc}"}
    return result if isinstance(result, dict) else {"ok": True, "result": result}


def model_message(response: ModelResponse) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": response.final_text or "",
        "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in response.tool_calls],
    }


def tool_result_message(call: ToolCall, result: dict[str, Any], max_chars: int) -> dict[str, Any]:
    content = json.dumps(result, ensure_ascii=False, default=str)
    if len(content) > max_chars:
        content = content[:max_chars] + "...[ucięte]"
    return {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": content}


def emit(on_event: Callable[[str], None] | None, text: str) -> None:
    if on_event:
        try:
            on_event(text)
        except Exception as exc:
            print(f"[medic] on_event error: {exc!r}", file=sys.stderr)