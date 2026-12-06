"""
Rejestr narzędzi agenta.

Dwa sposoby użycia:

1. Pętla agenta (medic/agent.py, serwer ACP):
       from medic.tools import get_tool_definitions, dispatch_tool, PUBLIC_REASON_ARG
       tools = get_tool_definitions()                 # schematy dla LLM (każde narzędzie ma pole "reason")
       result = dispatch_tool(name, args, raw_report=tekst_operatora)   # samo otwiera bazę, jeśli nie dostanie con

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
  relieve_staff        -> medic/tools/relieve_staff.py     (odciążanie lekarzy i zmęczonego personelu)
  release_staff        -> medic/tools/release_staff.py     (koniec opieki: zwolnienie personelu od pacjenta)
"""
from __future__ import annotations

import copy
from typing import Any

from medic.db import db as _db
from medic.db.models import tool_schema

# moduły w stylu NAME / ARGS / run(args, con) — importowane przed re-eksportami poniżej,
# bo funkcja assign_specialists z specialists.py przesłania nazwę modułu assign_specialists
from medic.tools import assign_specialists as _assign_specialists_mod
from medic.tools import classify_wound_photo as _classify_wound_photo_mod
from medic.tools import manage_inventory as _manage_inventory_mod
from medic.tools import patient_guidance as _patient_guidance_mod
from medic.tools import relieve_staff as _relieve_staff_mod
from medic.tools import release_staff as _release_staff_mod
from medic.logic import care_time as _care_time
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
# 1. Narzędzia NAME / ARGS / run(args, con)
# =============================================================================

_MODULES = [_assign_specialists_mod, _patient_guidance_mod, _classify_wound_photo_mod, _manage_inventory_mod,
            _relieve_staff_mod, _release_staff_mod]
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
# 2. API pętli agenta (medic/agent.py)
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
            tool_schema(_relieve_staff_mod.NAME, _relieve_staff_mod.ARGS),
            tool_schema(_release_staff_mod.NAME, _release_staff_mod.ARGS)]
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


def _auto_assign(con, patient_id: str) -> str:
    """Propozycja przydziału personelu zaraz po rejestracji (tylko propozycja - zatwierdza operator)."""
    try:
        # cała kolejka naraz: inaczej dwóch CZERWONYCH dostałoby propozycję tego samego chirurga,
        # bo niezatwierdzone propozycje nie zwiększają obciążenia personelu
        plan = _specialists.handle({}, con=con)
    except Exception as e:   # noqa: BLE001 — przydział nie może zepsuć rejestracji
        return f"Nie udało się zaproponować przydziału: {e}"
    if not plan.get("ok", True):
        return f"Nie udało się zaproponować przydziału: {plan.get('error')}"
    p = _db.get_patient(con, patient_id)
    est = _care_time.estimate(p, con)["minutes"] if p else None
    for a in plan.get("assignments", []):
        if a["patient_id"] == patient_id:
            moved = f" (przeniesiony od {a['reassigned_from']})" if a.get("reassigned_from") else ""
            return (f"Propozycja przydziału: {a['staff_name']} ({a['staff_role']}){moved}, "
                    f"przewidywany czas opieki ~{est} min. Wymaga zatwierdzenia przez operatora.")
    if any(w.get("patient_id") == patient_id for w in plan.get("waiting", [])):
        msg = "Brak wolnego personelu z wymaganą kompetencją: pacjent czeka (samopomoc: patient_guidance)."
        try:
            req = _specialists.resolve_required_competency(p)
            eta = _care_time.staff_free_eta(con)
            fits = [(m, s) for s in _db.list_staff(con) if s.id in eta and s.on_duty
                    and _specialists.staff_matches_requirement(s, req) for m in [eta[s.id]]]
            if fits:
                m, s = min(fits, key=lambda x: x[0])
                msg += f" Najwcześniej zwolni się {s.name}: za ~{m} min."
        except Exception:   # noqa: BLE001 — szacunek to dodatek, nie może zepsuć odpowiedzi
            pass
        return msg
    return "Przydział bez zmian."


def _dispatch(
    name: str,
    args: dict[str, Any],
    con,
    raw_report: str | None,
    dry_run_register: bool = False,
) -> dict[str, Any]:
    args = {k: v for k, v in (args or {}).items() if k != PUBLIC_REASON_ARG}
    if name == "register_patient":
        report = raw_report or args.pop("raw_report", None) or ""
        result = _register.handle(args, con=con, raw_report=report, dry_run=dry_run_register)
        # przydział przelicza się sam po każdej zapisanej rejestracji / aktualizacji z oceną triażu
        # (przy dry_run karta czeka na zatwierdzenie, więc nie ma czego przydzielać)
        if (not dry_run_register and isinstance(result, dict) and result.get("ok")
                and result.get("patient_id") and result.get("triage_color")):
            result["assignment_proposal"] = _auto_assign(con, result["patient_id"])
        return result
    if name == "assign_specialists":
        names = args.pop("patients", None)
        if names:
            ids, problems = _ids_from_names(con, names)
            if problems:
                return {"ok": False, "error": "Nie rozpoznano pacjentów: " + "; ".join(problems)}
            args["patient_ids"] = (args.get("patient_ids") or []) + ids
        return _specialists.handle(args, con=con)
    if name == "allocate_supplies":
        ids = args.get("patient_ids")
        if isinstance(ids, str):
            ids = [p.strip() for p in ids.split(",") if p.strip()]
        return _supplies.allocate_supplies(patient_ids=ids or None, dry_run=True, con=con)
    if name == "manage_inventory":
        return _manage_inventory_mod.handle(args, con=con, dry_run=True)
    if name in TOOLS:
        return call(name, args, con)
    return {"ok": False, "error": f"Nieznane narzędzie: {name}"}


_REMINDED: dict[tuple, float] = {}
REMINDER_EVERY_S = 600


def _attach_reminders(result: dict, con) -> dict:
    import time
    try:
        rem = _care_time.reminders(con)
    except Exception:   # noqa: BLE001
        return result
    now = time.time()
    fresh = []
    for r in rem:
        key = (r["kind"], r["patient_id"], r.get("staff_id"))
        if now - _REMINDED.get(key, 0) >= REMINDER_EVERY_S:
            _REMINDED[key] = now
            fresh.append(r["text"])
    if fresh and isinstance(result, dict):
        result = {**result, "reminders": fresh}
    return result


def dispatch_tool(
    name: str,
    args: dict[str, Any],
    con=None,
    raw_report: str | None = None,
    dry_run_register: bool = False,
) -> dict[str, Any]:
    """Wywołanie narzędzia przez agenta. Zmiany w bazie są tylko propozycjami (dry_run) — zatwierdza operator."""
    if con is not None:
        result = _dispatch(name, args, con, raw_report, dry_run_register=dry_run_register)
        return _attach_reminders(result, con)
    own = _db.connect()
    try:
        result = _dispatch(name, args, own, raw_report, dry_run_register=dry_run_register)
        return _attach_reminders(result, own)
    finally:
        own.close()
