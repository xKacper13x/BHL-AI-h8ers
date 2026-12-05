"""Szybki test: najpierw narzędzia bez LLM, potem cały agent z LLM (bez IDE).

Uruchom z katalogu głównego repo:
    python scripts/smoke_test.py          # tylko narzędzia (bez modelu, za darmo)
    python scripts/smoke_test.py --llm    # dodatkowo agent z modelem z .env

Uwaga: zapisuje do prawdziwej bazy. Po teście: python -m medic.db --reset
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from medic.tools import dispatch_tool, get_tool_definitions


def show(title, obj):
    print(f"\n=== {title} ===")
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str)[:2000])


# 1. Czy schematy narzędzi się budują
defs = get_tool_definitions()
show("narzędzia widoczne dla modelu", [d.get("name") or d["function"]["name"] for d in defs])
show("schemat register_patient (początek)", defs[0])

# 2. Narzędzia wywołane ręcznie, bez modelu
show("register_patient", dispatch_tool("register_patient", {
    "raw_report": "mężczyzna ok. 40 lat, rana postrzałowa uda, mocno krwawi, przytomny, nie chodzi",
    "age": 40,
    "can_walk": False,
    "breathing": True,
    "mental_status": "A",
    "severe_bleeding": True,
    "injuries": [{"type": "gunshot_wound"}],
}))
show("register_patient (niepełny meldunek -> oczekiwane missing_fields)", dispatch_tool("register_patient", {
    "raw_report": "dziewczyna, boli ją ręka",
}))
show("assign_specialists", dispatch_tool("assign_specialists", {}))
show("allocate_supplies", dispatch_tool("allocate_supplies", {}))

# 3. Cały agent z modelem
if "--llm" in sys.argv:
    from medic.agent import Agent, AgentConfig
    from medic.llm_client import OpenAIModelClient
    from medic.prompts import SYSTEM_PROMPT

    agent = Agent(
        OpenAIModelClient.from_environ(os.environ),
        SYSTEM_PROMPT,
        AgentConfig(trace_file=ROOT / "logs" / "smoke.jsonl"),
    )
    history: list = []
    for msg in [
        "starsza kobieta, krwawi z przedramienia, blada, mówi że kręci jej się w głowie, chodzi sama",
        "przypisz jej lekarza",
    ]:
        print(f"\n>>> {msg}")
        res = agent.run(history, msg, print)
        show("wynik agenta", {
            "status": res.status,
            "odpowiedź": res.final_answer,
            "błąd": res.reason,
            "narzędzia": [t["tool"] for t in res.tool_results],
        })
