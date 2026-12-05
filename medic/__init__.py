"""Narzędzia agenta FieldMedic i ich wykonywanie.

Narzędzie ma dwie strony:
1. Schemat (to widzi model):
   Opis w json: nazwa, cel i argumenty narzędzia. Model czyta schemat
   i na jego podstawie decyduje, kiedy i z jakimi argumentami wywołać narzędzie.
2. Dispatcher (to wykonuje Python):
   Lokalna funkcja, która faktycznie wykonuje akcję (rejestracja rannego, przydział
   personelu, przydział sprzętu) i zwraca ustrukturyzowany wynik do pętli agenta.

Model musi krótko napisać, po co wywołuje narzędzie. Dzięki temu:
- planuje następny krok zamiast wywoływać narzędzia na ślepo,
- operator widzi w IDE czytelny postęp ("🔧 register_patient: rejestruję rannego"),
- powód trafia do dziennika (czarna skrzynka).

"""
import sqlite3
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

from medic.db import db as _db
from medic.tools import register as _register
from medic.tools import specialists as _specialists
from medic.tools import supplies as _supplies

from medic.tools.specialists import (  # noqa: F401
    TOOL_DEFINITION as ASSIGN_SPECIALISTS_DEFINITION,
    TOOL_SCHEMA as ASSIGN_SPECIALISTS_SCHEMA,
    apply_assignments,
    assign_specialists,
    resolve_required_competency,
)
from medic.tools.supplies import (  # noqa: F401
    TOOL_SCHEMA as ALLOCATE_SUPPLIES_SCHEMA,
    allocate_supplies,
    apply_allocation,
    infer_required_items,
    load_supply_rules,
)

PUBLIC_REASON_ARG = "reason"

PUBLIC_REASON_PROPERTY: dict[str, str] = {
    "type": "string",
    "description": "Jedno krótkie zdanie po polsku: po co wywołujesz teraz to narzędzie.",
}

UNKNOWN_WORDS = {"", "null", "none", "nieznane", "nieznany", "brak", "wszyscy", "all"}


# 0. Kontekst wywołania (to, czego narzędzie potrzebuje, a czego nie podaje model)

_connection: sqlite3.Connection | None = None


def get_connection() -> sqlite3.Connection:
    """Jedno połączenie z bazą na cały proces agenta."""
    global _connection
    if _connection is None:
        _connection = _db.connect()
    return _connection


@dataclass(frozen=True)
class ToolContext:
    con: sqlite3.Connection
    # Oryginalna wiadomość operatora. agent.py jeszcze jej nie przekazuje, więc na razie
    # pusta: register_patient działa, ale bez kontroli słowami kluczowymi.
    raw_report: str = ""


def default_context() -> ToolContext:
    return ToolContext(con=get_connection())


# 1. Schematy narzędzi (to widzi model)

def _to_responses_format(definition: dict[str, Any], *, hide: tuple[str, ...] = ()) -> dict[str, Any]:
    """Schemat z pliku narzędzia -> płaski format OpenAI Responses API (używa go llm_client.py).

    {"type": "function", "function": {...}}  ->  {"type": "function", "name": ..., "parameters": ...}
    Dodatkowo: rozwija $ref, upraszcza anyOf/null, ukrywa pola z `hide`, dodaje wymagane 'reason'.
    """
    d = deepcopy(definition)
    fn = d.get("function", d)
    params = _register._simplify(_register._inline_refs(fn.get("parameters") or {"type": "object"}))
    params.pop("description", None)
    props = params.setdefault("properties", {})
    required = [r for r in params.get("required", []) if r not in hide]
    for field in hide:
        props.pop(field, None)
    props[PUBLIC_REASON_ARG] = PUBLIC_REASON_PROPERTY
    if PUBLIC_REASON_ARG not in required:
        required.append(PUBLIC_REASON_ARG)
    params["required"] = required
    return {
        "type": "function",
        "name": fn["name"],
        "description": fn.get("description", ""),
        "parameters": params,
    }


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    _to_responses_format(_register.TOOL_DEFINITION),
    _to_responses_format(_specialists.TOOL_DEFINITION),
    # dry_run ukryte: model NIGDY nie wydaje sprzętu sam, tylko proponuje
    _to_responses_format(_supplies.TOOL_SCHEMA, hide=("dry_run",)),
    # self_care_procedure: dopisać, gdy będzie gotowe
]

ALL_TOOL_NAMES = tuple(d["name"] for d in TOOL_DEFINITIONS)


def get_tool_definitions(
    tool_names: tuple[str, ...] = ALL_TOOL_NAMES,
) -> list[dict[str, Any]]:
    """Zwraca kopie schematów narzędzi, przefiltrowane po dozwolonych nazwach."""
    allowed = set(tool_names)
    return [
        deepcopy(definition)
        for definition in TOOL_DEFINITIONS
        if definition["name"] in allowed
    ]


# 2. Dispatcher (kierowanie wywołań modelu do funkcji Pythona)

def dispatch_tool(
    name: str,
    args: dict[str, Any],
    context: ToolContext | None = None,
) -> dict[str, Any]:
    """Sprawdza argumenty wywołania i przekazuje je do odpowiedniej funkcji.

    context jest opcjonalny, bo obecny agent.py wywołuje dispatch_tool(name, args).
    """
    handlers: dict[str, Callable[[dict[str, Any], ToolContext], dict[str, Any]]] = {
        "register_patient": _register_patient,
        "assign_specialists": _assign_specialists,
        "allocate_supplies": _allocate_supplies,
    }

    handler = handlers.get(name)
    if handler is None:
        return {"ok": False, "error": f"Nieznane narzędzie: {name}. Dostępne: {', '.join(handlers)}."}
    if not isinstance(args, dict):
        return {"ok": False, "error": "Argumenty narzędzia muszą być obiektem JSON."}
    if PUBLIC_REASON_ARG in args and not isinstance(args[PUBLIC_REASON_ARG], str):
        return {"ok": False, "error": "Pole 'reason' musi być tekstem."}
    return handler(strip_public_reason(args), context or default_context())


def strip_public_reason(args: dict[str, Any]) -> dict[str, Any]:
    """Usuwa pole 'reason' przed wywołaniem funkcji narzędzia."""
    return {key: value for key, value in args.items() if key != PUBLIC_REASON_ARG}


# 3. Wykonanie narzędzi (wywołania kodu z register.py, specialists.py, supplies.py)


def _patient_ids(raw: Any) -> list[str] | None:
    """'P-0001, P-0002' / ['P-0001'] / 'wszyscy' / None  ->  lista ID albo None (= wszyscy)."""
    if raw is None:
        return None
    if isinstance(raw, str):
        if raw.strip().lower() in UNKNOWN_WORDS:
            return None
        raw = raw.split(",")
    if isinstance(raw, list):
        ids = [str(p).strip() for p in raw if str(p).strip().lower() not in UNKNOWN_WORDS]
        return ids or None
    return None


def _register_patient(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    """Rejestruje rannego albo aktualizuje kartę (triaż SALT liczy kod)."""
    return _register.handle(args, con=context.con, raw_report=context.raw_report)


def _assign_specialists(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    """Proponuje przydział personelu. handle() zawsze działa jako propozycja (dry_run=True)."""
    return _specialists.handle(args, con=context.con)


def _allocate_supplies(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    """Proponuje przydział sprzętu. Zawsze dry_run=True — wydanie dopiero po zgodzie operatora."""
    result = _supplies.allocate_supplies(
        patient_ids=_patient_ids(args.get("patient_ids")),
        dry_run=True,
        con=context.con,
    )
    return {"ok": True, **result}