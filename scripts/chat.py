"""
Rozmowa z agentem w terminalu — bez IDE i bez ACP (do szybkich testów).

    python scripts/chat.py

Ustawienia modelu bierze z .env (OPENAI_BASE_URL, OPENAI_MODEL...), tak jak serwer ACP.
Wyjście: pusta linia, "exit" albo Ctrl+C.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from medic.agent import Agent, AgentConfig  # noqa: E402
from medic.llm_client import OpenAIModelClient  # noqa: E402
from medic.prompts import SYSTEM_PROMPT  # noqa: E402


def _confirm_in_terminal(tool_name: str, title: str, summary: str) -> bool:
    print(f"\n   [ZGODA OPERATORA — {title}]")
    for line in summary.splitlines():
        print(f"   {line}")
    try:
        ans = input("   Zatwierdzić? [T/n]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return ans in ("", "t", "tak", "y", "yes", "1")


def main() -> None:
    agent = Agent(OpenAIModelClient.from_environ(os.environ), SYSTEM_PROMPT,
                  AgentConfig(trace_file=ROOT / "logs" / "trace.jsonl"))
    print(f"Medic — model {os.getenv('OPENAI_MODEL', 'qwen2.5:7b')} @ {os.getenv('OPENAI_BASE_URL', 'http://localhost:11434/v1')}")
    print("Pisz meldunki i pytania. Pusta linia albo 'exit' kończy.\n")
    history: list[dict] = []
    while True:
        try:
            text = input("ty> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text.lower() in {"exit", "quit", "koniec"}:
            break
        result = agent.run(
            history,
            text,
            on_event=lambda e: print(f"   {e}"),
            confirm_proposal=_confirm_in_terminal,
        )
        if result.status == "success":
            print(f"medic> {result.final_answer}\n")
        else:
            print(f"medic> [błąd] {result.reason}\n")


if __name__ == "__main__":
    main()
