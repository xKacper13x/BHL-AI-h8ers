"""
Rejestr narzędzi agenta: nazwa → moduł z NAME, ARGS (model Pydantic = schemat dla LLM) i run(args, con).

    from medic.tools import tool_schemas, call
    ollama.chat(model=..., messages=..., tools=tool_schemas())
    result = call(tool_call.function.name, tool_call.function.arguments, con)   # → {"text": ..., ...}

Nowe narzędzie: plik w medic/tools/ z NAME, ARGS, run() + dopisanie modułu do _MODULES.
"""
from __future__ import annotations

from medic.db.models import tool_schema
from medic.tools import assign_specialists, classify_wound_photo, patient_guidance, register_patient

_MODULES = [register_patient, assign_specialists, patient_guidance, classify_wound_photo]
TOOLS = {m.NAME: m for m in _MODULES}


def tool_schemas() -> list[dict]:
    """Schematy wszystkich zaimplementowanych narzędzi (format Ollama / OpenAI tools)."""
    return [tool_schema(m.NAME, m.ARGS) for m in _MODULES]


def call(name: str, arguments: dict, con) -> dict:
    """Wywołuje narzędzie po nazwie z argumentami od LLM (walidacja przez model Pydantic)."""
    module = TOOLS.get(name)
    if module is None:
        return {"text": f"Nieznane narzędzie: {name}", "error": "unknown_tool"}
    try:
        args = module.ARGS.model_validate(arguments or {})
    except Exception as e:   # noqa: BLE001 — błąd walidacji wraca do LLM jako tekst, żeby poprawił argumenty
        return {"text": f"Błędne argumenty dla {name}: {e}", "error": "invalid_arguments"}
    return module.run(args, con)
