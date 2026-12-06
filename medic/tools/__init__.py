"""
Rejestr narzędzi agenta.

Dwa sposoby użycia:

1. Pętla agenta (medic/agent.py, serwer ACP):
       from medic.tools import get_tool_definitions, dispatch_tool, PUBLIC_REASON_ARG
       tools = get_tool_definitions()                 # schematy dla LLM (każde narzędzie ma pole "reason")
       result = dispatch_tool(name, args, raw_report=tekst_operatora, evidence=pytanie_i_odpowiedz)

2. Bezpośrednio (testy, skrypty):
       from medic.tools import tool_schemas, call
       result = call(name, arguments, con)            # narzędzia w stylu NAME / ARGS / run(args, con)

Narzędzia widoczne dla LLM:
  register_patient     -> medic/tools/register.py      (walidacja, kontrola słów kluczowych, SALT, zapis)
  assign_specialists   -> medic/tools/specialists.py   (przydział personelu; pacjentów można podać po nazwisku)
  allocate_supplies    -> medic/tools/supplies.py      (przydział sprzętu)
  manage_inventory     -> medic/tools/manage_inventory.py (stan magazynu, braki, wydanie, dostawa, korekta)
  patient_guidance     -> medic/tools/patient_guidance.py (co zrobić z pacjentem + kod QR)
  classify_wound_photo -> medic/tools/classify_wound_photo.py (rodzaj rany ze zdjęcia, YOLO offline)
  release_patient      -> tutaj (koniec opieki: wypisany / przekazany / zgon, zwalnia miejsce u personelu)
"""
from __future__ import annotations

import copy
import re
from typing import Any

from medic.db import db as _db
from medic.db.models import tool_schema

# moduły w stylu NAME / ARGS / run(args, con) — importowane przed re-eksportami poniżej,
# bo funkcja assign_specialists z specialists.py przesłania nazwę modułu assign_specialists
from medic.tools import assign_specialists as _assign_specialists_mod
from medic.tools import classify_wound_photo as _classify_wound_photo_mod
from medic.tools import manage_inventory as _manage_inventory_mod
from medic.tools import patient_guidance as _patient_guidance_mod
from medic.tools import register as _register
from medic.tools import specialists as _specialists
from medic.tools import supplies as _supplies

from medic.tools.approvals import (  # noqa: F401
    commit_proposal,
    extract_proposal,
    reject_proposal,
    resolve_tool_approval,
)
from medic.tools.manage_inventory import (  # noqa: F401
    TOOL_DEFINITION as MANAGE_INVENTORY_DEFINITION,
    TOOL_SCHEMA as MANAGE_INVENTORY_SCHEMA,
    apply_inventory_change,
    manage_inventory,
)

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
_REASON_SCHEMA = {"type": "string", "description": "Jedno krótkie zdanie, po co wywołujesz narzędzie."}


# =============================================================================
# 0. Kontrola zmyślonych danych (anty-halucynacja w kodzie, nie w prompcie)
# =============================================================================

# Parametr SALT -> słowa, które muszą paść w wiadomości człowieka albo w pytaniu, na które odpowiada
# (bez polskich znaków, małe litery). Model nie może wpisać parametru, o którym nikt nic nie powiedział.
_EVIDENCE = {
    "breathing": ("oddych", "oddech"),
    "breathing_after_airway": ("oddych", "oddech"),
    "resp_rate": ("oddech", "oddych", "/min", "na minut"),
    "perfusion": ("tetn", "puls", "nawrot", "kapilar", "paznok"),
    "mental_status": ("polece", "wykonuje", "reaguje", "przytom", "odpowiada", "rozmawia", "sciska", "mowi"),
    "can_walk": ("chodz", "idzie", "stoi", "lezy", "wstac"),
    "severe_bleeding": ("krwaw", "krwot", "krew"),
    "bleeding_controlled": ("krwaw", "krwot", "krew", "staza", "opatrun", "zatamow"),
}
# Odpowiedź na listę pytań ("1 tak, 2 nie, 3: 5") - wtedy ufamy dopasowaniu odpowiedzi do pytań
_NUMBERED_ANSWERS = re.compile(r"\b\d\s*[:.)]?\s*(tak|nie|\d)")


def _drop_unconfirmed(args: dict[str, Any], evidence: str) -> list[str]:
    """Usuwa z argumentów parametry SALT, o których człowiek nic nie napisał. Zwraca listę usuniętych.

    evidence = wiadomość człowieka, a gdy agent zadał przed nią JEDNO pytanie: pytanie + odpowiedź
    (żeby krótkie "tak" na "Czy oddycha?" było potwierdzeniem oddechu)."""
    text = _db._norm(evidence)
    numbered = bool(_NUMBERED_ANSWERS.search(text))
    dropped = []
    for field, words in _EVIDENCE.items():
        if args.get(field) is None:
            continue
        has_words = any(w in text for w in words)
        if field == "resp_rate" and not re.search(r"\d", text):
            has_words = False          # liczba oddechów wymaga liczby w wiadomości
        elif numbered:
            has_words = True
        if not has_words:
            args[field] = None
            dropped.append(field)
    return dropped


# =============================================================================
# 1. Narzędzia NAME / ARGS / run(args, con)
# =============================================================================

_MODULES = [_assign_specialists_mod, _patient_guidance_mod, _classify_wound_photo_mod, _manage_inventory_mod]
TOOLS = {m.NAME: m for m in _MODULES}


def tool_schemas() -> list[dict]:
    """Schematy narzędzi NAME/ARGS/run (format Ollama / OpenAI tools)."""
    return [tool_schema(m.NAME, m.ARGS) for m in _MODULES]


def call(name: str, arguments: dict, con) -> dict:
    """Wywołuje narzędzie NAME/ARGS/run z argumentami od LLM (walidacja przez model Pydantic)."""
    module = TOOLS.get(name)
    if module is None:
        return {"text": f"Nieznane narzędzie: {name}", "error": "unknown_tool"}
    try:
        args = module.ARGS.model_validate(arguments or {})
    except Exception as e:   # noqa: BLE001 — błąd walidacji wraca do LLM jako tekst, żeby poprawił argumenty
        return {"text": f"Błędne argumenty dla {name}: {e}", "error": "invalid_arguments"}
    return module.run(args, con)


# =============================================================================
# 2. release_patient: koniec opieki -> zwolnienie miejsca u personelu
# =============================================================================

RELEASE_PATIENT_DEFINITION = {
    "type": "function",
    "function": {
        "name": "release_patient",
        "description": "Zakończ opiekę nad pacjentem: wypisany / przekazany dalej (evacuated) albo zgon (deceased). "
                       "Zwalnia miejsce u przypisanego personelu. Użyj, gdy operator pisze np. "
                       "'Kowalski opatrzony, wypisany', 'P-0002 przekazany do szpitala'.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient": {"type": "string",
                            "description": "Pacjent: imię i nazwisko, opis z etykiety albo ID (P-0002)"},
                "outcome": {"type": "string", "enum": ["evacuated", "deceased"],
                            "description": "evacuated = wypisany lub przekazany dalej; deceased = zgon"},
            },
            "required": ["patient", "outcome"],
        },
    },
}


def _release_patient(con, query: str, outcome: str) -> dict[str, Any]:
    """Kończy opiekę: status + zwolnienie miejsca u personelu + audyt."""
    if outcome not in ("evacuated", "deceased"):
        return {"ok": False, "error": "outcome musi być 'evacuated' albo 'deceased'"}
    p, cands = _db.resolve_patient(con, str(query))
    if p is None:
        who = ", ".join(_db.patient_display(c) for c in cands) if cands else "brak w rejestrze"
        return {"ok": False, "error": f"Nie rozpoznano pacjenta '{query}' ({who}). Dopytaj operatora."}
    freed = p.assigned_staff_id
    with con:
        if freed:
            con.execute("UPDATE staff SET current_load = MAX(current_load - 1, 0), "
                        "updated_at = datetime('now','localtime') WHERE id = ?", (freed,))
        con.execute("UPDATE patients SET status = ?, assigned_staff_id = NULL, "
                    "updated_at = datetime('now','localtime') WHERE id = ?", (outcome, p.id))
        _db.audit(con, "operator", "patient.release", {"patient": p.id, "outcome": outcome, "freed_staff": freed})
    waiting = con.execute("SELECT COUNT(*) FROM patients WHERE status = 'waiting' "
                          "AND triage_color IS NOT NULL").fetchone()[0]
    outcome_pl = "wypisany / przekazany dalej" if outcome == "evacuated" else "zgon"
    return {"ok": True, "patient_id": p.id, "freed_staff_id": freed, "waiting_count": waiting,
            "summary": f"{_db.patient_display(p)}: {outcome_pl}. "
                       + (f"Zwolniono miejsce u {freed}. " if freed else "")
                       + f"W kolejce czeka: {waiting}."}


# =============================================================================
# 3. API pętli agenta (medic/agent.py)
# =============================================================================

def _with_reason(definition: dict) -> dict:
    d = copy.deepcopy(definition)
    params = d["function"].setdefault("parameters", {"type": "object", "properties": {}})
    params.setdefault("properties", {})[PUBLIC_REASON_ARG] = _REASON_SCHEMA
    required = params.setdefault("required", [])
    if PUBLIC_REASON_ARG not in required:
        required.append(PUBLIC_REASON_ARG)
    return d


def get_tool_definitions() -> list[dict]:
    """Narzędzia dla LLM (bez duplikatów nazw)."""
    defs = [_register.TOOL_DEFINITION, _specialists.TOOL_DEFINITION, _supplies.TOOL_SCHEMA,
            _manage_inventory_mod.TOOL_DEFINITION,
            tool_schema(_patient_guidance_mod.NAME, _patient_guidance_mod.ARGS),
            tool_schema(_classify_wound_photo_mod.NAME, _classify_wound_photo_mod.ARGS),
            RELEASE_PATIENT_DEFINITION]
    return [_with_reason(d) for d in defs]


def _ids_from_names(con, values) -> tuple[list[str] | None, list[str]]:
    """Imiona i nazwiska / opisy / ID -> ID pacjentów. Zwraca (ids, nierozpoznane lub niejednoznaczne)."""
    if not values:
        return None, []
    if isinstance(values, str):
        values = [v.strip() for v in values.split(",") if v.strip()]
    ids, problems = [], []
    for v in values:
        p, cands = _db.resolve_patient(con, str(v))
        if p is not None:
            ids.append(p.id)
        else:
            problems.append(f"{v} ({'kilka osób: ' + ', '.join(_db.patient_display(c) for c in cands) if cands else 'brak w rejestrze'})")
    return ids or None, problems


def _dispatch(
    name: str,
    args: dict[str, Any],
    con,
    raw_report: str | None,
    dry_run_register: bool = False,
    evidence: str | None = None,
) -> dict[str, Any]:
    args = {k: v for k, v in (args or {}).items() if k != PUBLIC_REASON_ARG}
    if name == "register_patient":
        report = raw_report or args.pop("raw_report", None) or ""
        dropped = _drop_unconfirmed(args, evidence or report)
        result = _register.handle(args, con=con, raw_report=report)
        if dropped and isinstance(result, dict):
            result["dropped_unconfirmed"] = dropped
            result["note_for_agent"] = ("Pominięto pola, których operator nie podał: " + ", ".join(dropped)
                                        + ". Zapytaj o nie, nie zgaduj.")
        return result
    if name == "assign_specialists":
        names = args.pop("patients", None)
        if names:
            ids, problems = _ids_from_names(con, names)
            if problems:
                return {"ok": False, "error": "Nie rozpoznano pacjentów: " + "; ".join(problems)}
            args["patient_ids"] = (args.get("patient_ids") or []) + ids
        result = _specialists.handle(args, con=con)
        # Czekający bez personelu: instrukcję i QR generuje KOD, nie model (model ich nie wymyśli).
        if isinstance(result, dict) and result.get("waiting"):
            guidance = {}
            for w in result["waiting"]:
                g = call(_patient_guidance_mod.NAME, {"patient": w["patient_id"], "audience": "patient"}, con)
                guidance[w["patient_id"]] = g.get("text", g) if isinstance(g, dict) else g
            result["guidance_for_waiting"] = guidance
            result["note_for_agent"] = ("Pacjenci z listy waiting: pokaż instrukcję i kod QR z guidance_for_waiting "
                                        "słowo w słowo. Nie pisz własnej instrukcji.")
        return result
    if name == "allocate_supplies":
        ids = args.get("patient_ids")
        if isinstance(ids, str):
            ids = [p.strip() for p in ids.split(",") if p.strip()]
        return _supplies.allocate_supplies(patient_ids=ids or None, dry_run=True, con=con)
    if name == "manage_inventory":
        return _manage_inventory_mod.handle(args, con=con, dry_run=True)
    if name == "release_patient":
        return _release_patient(con, args.get("patient", ""), args.get("outcome", ""))
    if name in TOOLS:
        return call(name, args, con)
    return {"ok": False, "error": f"Nieznane narzędzie: {name}"}


def dispatch_tool(
    name: str,
    args: dict[str, Any],
    con=None,
    raw_report: str | None = None,
    dry_run_register: bool = False,
    evidence: str | None = None,
) -> dict[str, Any]:
    """Wywołanie narzędzia przez agenta. Zmiany w bazie są tylko propozycjami (dry_run) — zatwierdza operator."""
    if con is not None:
        return _dispatch(name, args, con, raw_report, dry_run_register=dry_run_register, evidence=evidence)
    own = _db.connect()
    try:
        return _dispatch(name, args, own, raw_report, dry_run_register=dry_run_register, evidence=evidence)
    finally:
        own.close()