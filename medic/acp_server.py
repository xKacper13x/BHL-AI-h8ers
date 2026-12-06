"""Serwer ACP: łączy JetBrains Air z pętlą agenta medyka (w tym zgody session/request_permission)."""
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

from acp import (
    PROTOCOL_VERSION,
    Agent as AcpAgent,
    InitializeResponse,
    NewSessionResponse,
    PromptResponse,
    run_agent,
)
from acp.interfaces import Client
from acp.schema import (
    AgentMessageChunk,
    ContentToolCallContent,
    PermissionOption,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)

from medic.agent import Agent, AgentConfig
from medic.llm_client import OpenAIModelClient
from medic.prompts import SYSTEM_PROMPT


def log(msg: str) -> None:
    print(f"[medic] {msg}", file=sys.stderr, flush=True)  # stdout zarezerwowany dla protokołu!


def prompt_text(prompt: list[Any]) -> str:
    return "\n".join(b.text for b in prompt if isinstance(getattr(b, "text", None), str))


class MedicAcpAgent(AcpAgent):
    def __init__(self) -> None:
        self.agent = Agent(
            OpenAIModelClient.from_environ(os.environ),
            SYSTEM_PROMPT,
            AgentConfig(
                max_iterations=int(os.getenv("MEDIC_MAX_ITERATIONS", "8")),
                trace_file=ROOT / "logs" / "trace.jsonl",
            ),
        )
        self.sessions: dict[str, list[dict[str, Any]]] = {}
        self.permission_timeout = float(os.getenv("MEDIC_PERMISSION_TIMEOUT", "300"))

    def on_connect(self, conn: Client) -> None:
        self._conn = conn

    async def initialize(self, protocol_version: int, **kwargs: Any) -> InitializeResponse:
        return InitializeResponse(protocol_version=PROTOCOL_VERSION)

    async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
        session_id = uuid4().hex
        self.sessions[session_id] = []
        log(f"new session {session_id}")
        return NewSessionResponse(session_id=session_id)

    async def _send(self, session_id: str, text: str) -> None:
        await self._conn.session_update(
            session_id=session_id,
            update=AgentMessageChunk(content=TextContentBlock(text=text)),
        )

    async def _ask_permission(self, session_id: str, tool_name: str, title: str, summary: str) -> bool:
        """Wysyła session/request_permission do JetBrains Air przed zapisem magazynu lub przydziału."""
        tool_call_id = f"perm_{uuid4().hex[:10]}"
        content = [ContentToolCallContent(content=TextContentBlock(text=summary))]

        await self._conn.session_update(
            session_id=session_id,
            update=ToolCallStart(
                tool_call_id=tool_call_id,
                title=title,
                name=tool_name,
                kind="edit",
                status="pending",
                content=content,
            ),
        )

        resp = await self._conn.request_permission(
            session_id=session_id,
            tool_call=ToolCallUpdate(
                tool_call_id=tool_call_id,
                title=title,
                name=tool_name,
                kind="edit",
                status="pending",
                content=content,
            ),
            options=[
                PermissionOption(option_id="approve", name="Zatwierdź", kind="allow_once"),
                PermissionOption(option_id="reject", name="Odrzuć", kind="reject_once"),
            ],
        )

        outcome = resp.outcome
        approved = getattr(outcome, "outcome", None) == "selected" and getattr(outcome, "option_id", None) == "approve"
        log(f"permission {tool_name} ({tool_call_id}) -> approved={approved}")

        await self._conn.session_update(
            session_id=session_id,
            update=ToolCallProgress(
                tool_call_id=tool_call_id,
                status="completed" if approved else "failed",
            ),
        )
        return approved

    async def prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> PromptResponse:
        user_text = prompt_text(prompt)
        log(f"prompt: {user_text}")
        history = self.sessions.setdefault(session_id, [])
        loop = asyncio.get_running_loop()

        def on_event(text: str) -> None:
            # wywoływane z wątku roboczego -> wysyłamy przez pętlę asyncio
            future = asyncio.run_coroutine_threadsafe(self._send(session_id, text + "\n\n"), loop)
            try:
                future.result(timeout=5)
            except Exception as exc:
                log(f"send error: {exc!r}")

        def confirm_proposal(tool_name: str, title: str, summary: str) -> bool:
            future = asyncio.run_coroutine_threadsafe(
                self._ask_permission(session_id, tool_name, title, summary),
                loop,
            )
            try:
                return bool(future.result(timeout=self.permission_timeout))
            except Exception as exc:
                log(f"permission error ({tool_name}): {exc!r}")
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
