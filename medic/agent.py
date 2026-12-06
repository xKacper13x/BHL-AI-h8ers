"""Pętla agenta (tool-use + deterministyczna orkiestracja po triażu SALT).

1. Python przed wywołaniem LLM wykrywa ścieżki zdjęć i uruchamia klasyfikator YOLO offline.
2. LLM działa jako ekstraktor parametrów z chaotycznego języka polskiego -> wywołuje narzędzie.
3. Po wywołaniu narzędzia Python przejmuje sterowanie:
   - prosi operatora o zgodę (ACP request_permission / terminal),
   - dla needs_info natychmiast zwraca listę pytań (bez kolejnej iteracji i samo-odpowiadania LLM),
   - dla RED/YELLOW/GREEN/BLACK uruchamia deterministyczny pipeline (personel / sprzęt / samopomoc + QR)
     i renderuje gotową kartę Markdown w Pythonie (medic/render.py).
"""
from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from .render import render_patient_card, render_standalone_tool
from .tools import (
    PUBLIC_REASON_ARG,
    analyze_photo_for_turn,
    dispatch_tool,
    extract_image_paths,
    get_tool_definitions,
    resolve_tool_approval,
)

_TOOL_LABELS_PL = {
    "register_patient": "Rejestracja / ocena SALT poszkodowanego",
    "get_status": "Sprawdzenie stanu szpitala / zasobów",
    "assign_specialists": "Przydział personelu medycznego",
    "allocate_supplies": "Dobór sprzętu z magazynu",
    "patient_guidance": "Instrukcja postępowania i kod QR",
    "manage_inventory": "Aktualizacja stanu magazynu",
    "relieve_staff": "Odciążenie personelu",
    "release_patient": "Zakończenie opieki nad pacjentem",
}
_NEW_PATIENT_CUES = re.compile(r"\b(now[ya]\s+(?:pacjent|ranny|poszkodowan)|kolejn[ya]|drug[ia]\s+rann|następn[ya]|nastepn[ya])\b", re.IGNORECASE)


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
    max_iterations: int = 6
    max_tool_output_chars: int = 2600
    trace_file: str | Path | None = None


@dataclass
class AgentResult:
    status: str  # "success" | "failed"
    iterations: int
    final_answer: str | None = None
    reason: str | None = None
    tool_results: list[dict[str, Any]] = field(default_factory=list)


def _last_pending_draft_id(messages: list[dict[str, Any]]) -> str | None:
    """Jeśli poprzednia tura zakończyła się pojedynczym szkicem needs_info, zwraca jego patient_id."""
    last_user_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            last_user_idx = i
            break
    if last_user_idx < 0:
        return None
    draft_ids: list[str] = []
    for m in messages[last_user_idx + 1:]:
        if m.get("role") == "tool" and m.get("name") == "register_patient":
            try:
                payload = json.loads(m.get("content") or "{}")
            except json.JSONDecodeError:
                continue
            if payload.get("status") == "needs_info" and payload.get("patient_id"):
                draft_ids.append(payload["patient_id"])
            elif payload.get("ok") is True:
                return None
    return draft_ids[0] if len(draft_ids) == 1 else None


class Agent:
    def __init__(self, model_client: ModelClient, system_prompt: str, config: AgentConfig | None = None):
        self.model_client = model_client
        self.system_prompt = system_prompt
        self.config = config or AgentConfig()
        if self.config.trace_file:
            Path(self.config.trace_file).parent.mkdir(parents=True, exist_ok=True)

    def _exec_step(
        self,
        name: str,
        args: dict[str, Any],
        *,
        user_text: str,
        evidence: str,
        detected_image: str | None,
        on_event: Callable[[str], None] | None,
        confirm_proposal: Callable[[str, str, str], bool] | None,
        iteration: int,
        tool_results: list[dict[str, Any]],
        label_suffix: str = "",
    ) -> dict[str, Any]:
        label = _TOOL_LABELS_PL.get(name, name)
        emit(on_event, f"🔧 {label}" + (f" ({label_suffix})" if label_suffix else ""))
        result = safe_dispatch(
            name,
            args,
            user_text,
            dry_run_register=(confirm_proposal is not None),
            evidence=evidence,
            image_path=detected_image if name == "register_patient" else None,
            auto_assign=False,
        )
        if confirm_proposal is not None:
            try:
                result = resolve_tool_approval(name, result, confirm_proposal)
                if result.get("approved") is True:
                    emit(on_event, f"✅ Zatwierdzono: {label}")
                elif result.get("approved") is False:
                    emit(on_event, f"❌ Odrzucono: {label}")
            except Exception as exc:
                print(f"[medic] approval {name} error: {exc!r}", file=sys.stderr)
                result = {**result, "approved": False, "approval_error": str(exc)}
        self.trace({"type": "tool", "iteration": iteration, "tool": name, "args": args, "result": result})
        tool_results.append({"tool": name, "args": args, "result": result})
        return result

    def _run_post_triage_pipeline(
        self,
        reg_res: dict[str, Any],
        *,
        user_text: str,
        evidence: str,
        on_event: Callable[[str], None] | None,
        confirm_proposal: Callable[[str, str, str], bool] | None,
        iteration: int,
        tool_results: list[dict[str, Any]],
    ) -> str:
        """Deterministyczny dobór personelu, sprzętu i instrukcji samopomocy/QR na podstawie koloru SALT."""
        if not reg_res.get("ok") or reg_res.get("status") in ("needs_info", "rejected"):
            return render_patient_card(reg_res)

        pid = reg_res.get("patient_id")
        color = reg_res.get("triage_color")
        if not pid or color not in ("RED", "YELLOW", "GREEN", "BLACK"):
            return render_patient_card(reg_res)

        spec_res: dict[str, Any] | None = None
        sup_res: dict[str, Any] | None = None
        guid_res: dict[str, Any] | None = None

        if color in ("RED", "YELLOW"):
            spec_res = self._exec_step(
                "assign_specialists",
                {"patient_ids": [pid]},
                user_text=user_text,
                evidence=evidence,
                detected_image=None,
                on_event=on_event,
                confirm_proposal=confirm_proposal,
                iteration=iteration,
                tool_results=tool_results,
                label_suffix=pid,
            )
            assigned_here = any(a.get("patient_id") == pid for a in (spec_res.get("assignments") or []))
            has_active_staff = assigned_here and spec_res.get("approved") is not False
            if not has_active_staff:
                guid_res = self._exec_step(
                    "patient_guidance",
                    {"patient": pid, "audience": "patient"},
                    user_text=user_text,
                    evidence=evidence,
                    detected_image=None,
                    on_event=on_event,
                    confirm_proposal=None,
                    iteration=iteration,
                    tool_results=tool_results,
                    label_suffix=pid,
                )
            sup_res = self._exec_step(
                "allocate_supplies",
                {"patient_ids": [pid]},
                user_text=user_text,
                evidence=evidence,
                detected_image=None,
                on_event=on_event,
                confirm_proposal=confirm_proposal,
                iteration=iteration,
                tool_results=tool_results,
                label_suffix=pid,
            )

        elif color == "GREEN":
            guid_res = self._exec_step(
                "patient_guidance",
                {"patient": pid, "audience": "patient"},
                user_text=user_text,
                evidence=evidence,
                detected_image=None,
                on_event=on_event,
                confirm_proposal=None,
                iteration=iteration,
                tool_results=tool_results,
                label_suffix=pid,
            )
            sup_res = self._exec_step(
                "allocate_supplies",
                {"patient_ids": [pid]},
                user_text=user_text,
                evidence=evidence,
                detected_image=None,
                on_event=on_event,
                confirm_proposal=confirm_proposal,
                iteration=iteration,
                tool_results=tool_results,
                label_suffix=pid,
            )

        # Dla BLACK nie rezerwujemy ani personelu, ani sprzętu (zgodnie z protokołem SALT).
        return render_patient_card(reg_res, spec_res=spec_res, sup_res=sup_res, guid_res=guid_res)

    def run(
        self,
        messages: list[dict[str, Any]],
        user_text: str,
        on_event: Callable[[str], None] | None = None,
        confirm_proposal: Callable[[str, str, str], bool] | None = None,
    ) -> AgentResult:
        """`messages` to historia sesji - lista jest modyfikowana w miejscu."""
        prev_question = next(
            (m.get("content") or "" for m in reversed(messages) if m.get("role") == "assistant" and m.get("content")),
            "",
        )
        evidence = (prev_question + "\n" + user_text) if "?" in prev_question else user_text
        pending_draft_id = _last_pending_draft_id(messages)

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
        elif pending_draft_id and not _NEW_PATIENT_CUES.search(user_text):
            llm_user_text = f"{user_text}\n\n[Kontynuacja uzupełniania szkicu karty patient_id='{pending_draft_id}']"

        messages.append({"role": "user", "content": llm_user_text})
        self.trace({"type": "user", "text": user_text})

        tools = get_tool_definitions()

        for iteration in range(1, self.config.max_iterations + 1):
            try:
                response = self.model_client.complete(messages, tools)
            except Exception as exc:
                self.trace({"type": "error", "iteration": iteration, "error": str(exc)})
                return AgentResult("failed", iteration, reason=str(exc), tool_results=tool_results)

            messages.append(model_message(response))

            if not response.tool_calls:
                text = (response.final_text or "").strip()
                self.trace({"type": "final", "iteration": iteration, "text": text})
                if not text:
                    return AgentResult("failed", iteration, reason="model zwrócił pustą odpowiedź", tool_results=tool_results)
                return AgentResult("success", iteration, final_answer=text, tool_results=tool_results)

            has_register = any(c.name == "register_patient" for c in response.tool_calls)
            reg_calls_count = sum(1 for c in response.tool_calls if c.name == "register_patient")
            rendered_blocks: list[str] = []
            needs_llm_retry = False

            for call in response.tool_calls:
                args = {k: v for k, v in call.args.items() if k != PUBLIC_REASON_ARG}

                # Jeśli w tej samej turze jest register_patient, pomijamy równoległe wywołania post-triażowe od LLM
                # (wykona je deterministycznie nasz pipeline po zatwierdzeniu karty).
                if has_register and call.name in ("assign_specialists", "allocate_supplies", "patient_guidance"):
                    skipped = {"ok": True, "skipped": "handled_by_post_triage_pipeline"}
                    messages.append(tool_result_message(call, skipped, self.config.max_tool_output_chars))
                    continue

                if (
                    call.name == "register_patient"
                    and reg_calls_count == 1
                    and not args.get("patient_id")
                    and pending_draft_id
                    and not _NEW_PATIENT_CUES.search(user_text)
                ):
                    args["patient_id"] = pending_draft_id

                result = self._exec_step(
                    call.name,
                    args,
                    user_text=user_text,
                    evidence=evidence,
                    detected_image=detected_image,
                    on_event=on_event,
                    confirm_proposal=confirm_proposal,
                    iteration=iteration,
                    tool_results=tool_results,
                )
                messages.append(tool_result_message(call, result, self.config.max_tool_output_chars))

                if call.name == "register_patient":
                    if result.get("ok") is False and result.get("status") not in ("needs_info", "rejected"):
                        needs_llm_retry = True
                    else:
                        rendered_blocks.append(
                            self._run_post_triage_pipeline(
                                result,
                                user_text=user_text,
                                evidence=evidence,
                                on_event=on_event,
                                confirm_proposal=confirm_proposal,
                                iteration=iteration,
                                tool_results=tool_results,
                            )
                        )
                else:
                    block = render_standalone_tool(call.name, result)
                    if block is None:
                        needs_llm_retry = True
                    else:
                        rendered_blocks.append(block)

            if rendered_blocks and not needs_llm_retry:
                final_md = "\n\n---\n\n".join(rendered_blocks)
                messages.append({"role": "assistant", "content": final_md})
                self.trace({"type": "final", "iteration": iteration, "text": final_md, "deterministic": True})
                return AgentResult("success", iteration, final_answer=final_md, tool_results=tool_results)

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
    auto_assign: bool = False,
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
            auto_assign=auto_assign,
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
    if len(content) > max_chars and isinstance(result, dict) and result.get("text"):
        slim = {
            k: result[k]
            for k in ("ok", "status", "patient_id", "triage_color", "counts", "report_files", "mist", "error", "text")
            if k in result
        }
        content = json.dumps(slim, ensure_ascii=False, default=str)
    if len(content) > max_chars:
        content = content[:max_chars] + "...[ucięte]"
    return {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": content}


def emit(on_event: Callable[[str], None] | None, text: str) -> None:
    if on_event:
        try:
            on_event(text)
        except Exception as exc:
            print(f"[medic] on_event error: {exc!r}", file=sys.stderr)
