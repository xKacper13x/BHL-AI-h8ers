"""Serwer ACP: łączy JetBrains Air z pętlą agenta medyka (z pełnym Human-in-the-loop)."""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # przed importem klienta - IDE uruchamia nas z innego cwd

from acp import PROTOCOL_VERSION, Agent as AcpAgent, InitializeResponse, NewSessionResponse, PromptResponse, run_agent
from acp.interfaces import Client
from acp.schema import AgentMessageChunk, TextContentBlock

from medic.agent import Agent, AgentConfig
from medic.llm_client import OpenAIModelClient
from medic.prompts import SYSTEM_PROMPT
from medic.tools.specialists import assign_specialists as _assign_specialists
from medic.tools import call as _call_tool


def log(msg: str) -> None:
    print(f"[medic] {msg}", file=sys.stderr, flush=True)  # stdout zarezerwowany dla protokołu!


def prompt_text(prompt: list[Any]) -> str:
    return "\n".join(b.text for b in prompt if isinstance(getattr(b, "text", None), str))


def proposed_assignments(result) -> list[dict[str, Any]]:
    """Propozycje przydziału z tej tury (dry_run) - ostatnia propozycja dla danego pacjenta wygrywa."""
    found: dict[str, dict[str, Any]] = {}
    for tr in result.tool_results:
        r = tr.get("result") or {}
        if tr.get("tool") == "assign_specialists" and r.get("ok") and r.get("dry_run"):
            for a in r.get("assignments", []):
                found[a["patient_id"]] = a
    return list(found.values())

def refresh_cards(assigned_ids: list[str], unassigned_ids: list[str]) -> str:
    """Po zmianie przydziału generuje na nowo karty i kody QR (stare pliki są nadpisywane)."""
    if not assigned_ids and not unassigned_ids:
        return ""
    con = _db.connect()
    out = []
    try:
        jobs = ([(pid, "specialist", "Karta dla personelu") for pid in assigned_ids]
                + [(pid, "patient", "Karta dla pacjenta") for pid in assigned_ids]
                + [(pid, "patient", "Karta dla pacjenta (wraca do kolejki)") for pid in unassigned_ids])
        for pid, audience, label in jobs:
            try:
                g = _call_tool("patient_guidance", {"patient": pid, "audience": audience}, con)
                text = g.get("text", "") if isinstance(g, dict) else str(g)
            except Exception as exc:
                text = f"⚠️ nie udało się odświeżyć karty: {exc}"
            out.append(f"\n\n🔄 **{label} {pid} (zaktualizowana):**\n{text}")
    finally:
        con.close()
    return "".join(out)

class MedicAcpAgent(AcpAgent):
    def __init__(self) -> None:
        self.agent = Agent(
            OpenAIModelClient.from_environ(os.environ),
            SYSTEM_PROMPT,
            AgentConfig(
                max_iterations=int(os.getenv("MEDIC_MAX_ITERATIONS", "6")),
                trace_file=ROOT / "logs" / "trace.jsonl",
            ),
        )
        self.sessions: dict[str, list[dict[str, Any]]] = {}

    def on_connect(self, conn: Client) -> None:
        self._conn = conn

    async def initialize(self, protocol_version: int, **kwargs: Any) -> InitializeResponse:
        return InitializeResponse(protocol_version=PROTOCOL_VERSION)

    async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
        session_id = uuid4().hex
        self.sessions[session_id] = []
        log(f"new session {session_id}")
        return NewSessionResponse(session_id=session_id)

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        log(f"cancel {session_id} (ignorowane)")

    async def _send(self, session_id: str, text: str) -> None:
        await self._conn.session_update(
            session_id=session_id,
            update=AgentMessageChunk(content=TextContentBlock(text=text)),
        )

    # ------------------------------------------------------------------
    # Zgoda operatora (ACP session/request_permission) dla wszystkich zapisów
    # ------------------------------------------------------------------
    async def _ask_permission(self, session_id: str, title: str, summary: str = "") -> bool:
        from acp.schema import PermissionOption, ToolCallUpdate

        if summary.strip():
            await self._send(session_id, f"📋 **{title}**\n{summary}\n\n")
        try:
            resp = await self._conn.request_permission(
                session_id=session_id,
                tool_call=ToolCallUpdate(tool_call_id=uuid4().hex, title=title),
                options=[
                    PermissionOption(option_id="approve", name="Zatwierdź", kind="allow_once"),
                    PermissionOption(option_id="reject", name="Odrzuć", kind="reject_once"),
                ],
            )
        except Exception as exc:
            log(f"permission error: {exc!r}")
            await self._send(session_id, f"\n\n⚠️ Nie udało się poprosić o zgodę: {exc}\n\n")
            return False
        outcome = getattr(resp, "outcome", None)
        log(f"permission outcome ({title}): {outcome!r}")
        option = getattr(outcome, "option_id", None) or getattr(getattr(outcome, "root", None), "option_id", None)
        return option == "approve"

    async def _approve_assignments(self, session_id: str, history: list[dict[str, Any]], result) -> None:
        proposed = proposed_assignments(result)
        if not proposed:
            return
        lines = [f"{a['patient_id']} ({a['triage_color']}) → {a['staff_name']}, {a['staff_role']}" for a in proposed]
        approved = await self._ask_permission(session_id, "Zatwierdź przydział personelu: " + "; ".join(lines))
        ids = [a["patient_id"] for a in proposed]

        if approved:
            try:
                # przeliczenie z aktualnym stanem bazy + zapis (kopia zapasowa, transakcja, audyt jako 'operator')
                res = await asyncio.to_thread(_assign_specialists, patient_ids=ids, dry_run=False, actor="operator")
                done = [f"- {a['patient_id']} → {a['staff_name']} ({a['staff_role']})" for a in res.get("assignments", [])]
                waiting = [f"- {w['patient_id']}: czeka – {w['reason']}" for w in res.get("waiting", [])]
                msg = "✅ **Zatwierdzono przydział:**\n" + "\n".join(done + waiting or ["- bez zmian"])
                assigned_ids = [a["patient_id"] for a in res.get("assignments", [])]
                unassigned_ids = [u["patient_id"] for u in res.get("unassigned_preempted", [])]
                msg += await asyncio.to_thread(refresh_cards, assigned_ids, unassigned_ids)
            except Exception as exc:
                log(f"apply error: {exc!r}")
                msg = f"⚠️ Nie zapisano przydziału: {exc}"
        else:
            con = _db.connect()
            try:
                with con:
                    _db.audit(con, "operator", "specialists.reject", {"patients": ids})
            finally:
                con.close()
            msg = "❌ **Operator odrzucił przydział.** Pacjenci zostają w kolejce: " + ", ".join(ids)

        history.append({"role": "assistant", "content": msg})  # agent wie o decyzji w kolejnych turach
        await self._send(session_id, "\n\n" + msg)

    # ------------------------------------------------------------------
    async def prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> PromptResponse:
        user_text = prompt_text(prompt)
        log(f"prompt: {user_text}")
        history = self.sessions.setdefault(session_id, [])
        loop = asyncio.get_running_loop()

        def on_event(text: str) -> None:
            future = asyncio.run_coroutine_threadsafe(self._send(session_id, text + "\n\n"), loop)
            try:
                future.result(timeout=5)
            except Exception as exc:
                log(f"send error: {exc!r}")

        def confirm_proposal(tool_name: str, title: str, summary: str) -> bool:
            future = asyncio.run_coroutine_threadsafe(
                self._ask_permission(session_id, title, summary),
                loop,
            )
            try:
                return bool(future.result(timeout=300))
            except Exception as exc:
                log(f"confirm_proposal error ({tool_name}): {exc!r}")
                return False

        try:
            result = await asyncio.to_thread(
                self.agent.run,
                history,
                user_text,
                on_event,
                confirm_proposal,
            )
            answer = result.final_answer or f"⚠️ Nie udało się: {result.reason}"
        except Exception as exc:
            log(f"agent crashed: {exc!r}")
            answer = f"⚠️ Błąd agenta: {exc}"

        await self._send(session_id, answer)
        return PromptResponse(stop_reason="end_turn")


def main() -> None:
    asyncio.run(run_agent(MedicAcpAgent()))
