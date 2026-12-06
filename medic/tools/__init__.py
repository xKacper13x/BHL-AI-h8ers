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
  get_triage_status    -> medic/tools/get_triage_status.py (tablica triażowa SALT, zasoby, karta i raport MIST)
  get_resource_status  -> medic/tools/get_resource_status.py (obłożenie lekarzy/personelu, magazyn, raporty MD/CSV)
  assign_specialists   -> medic/tools/specialists.py   (przydział personelu; pacjentów można podać po nazwisku)
  allocate_supplies    -> medic/tools/supplies.py      (przydział sprzętu)
  manage_inventory     -> medic/tools/manage_inventory.py (stan magazynu, braki, wydanie, dostawa, korekta)
  patient_guidance     -> medic/tools/patient_guidance.py (co zrobić z pacjentem + kod QR)
  classify_wound_photo -> medic/tools/classify_wound_photo.py (rodzaj rany ze zdjęcia, YOLO offline)
  relieve_staff        -> medic/tools/relieve_staff.py     (odciążanie lekarzy i zmęczonego personelu)
  release_patient      -> tutaj (koniec opieki: wypisany / przekazany / zgon, zwalnia miejsce u personelu)
"""
from __future__ import annotations

import contextlib
import copy
import re
import sys
from pathlib import Path
from typing import Any

from medic.db import db as _db
from medic.db.models import tool_schema

# moduły w stylu NAME / ARGS / run(args, con) — importowane przed re-eksportami poniżej,
# bo funkcja assign_specialists z specialists.py przesłania nazwę modułu assign_specialists
from medic.tools import assign_specialists as _assign_specialists_mod
from medic.tools import classify_wound_photo as _classify_wound_photo_mod
from medic.tools import get_resource_status as _get_resource_status_mod
from medic.tools import get_triage_status as _get_triage_status_mod
from medic.tools import manage_inventory as _manage_inventory_mod
from medic.tools import patient_guidance as _patient_guidance_mod
from medic.tools import relieve_staff as _relieve_staff_mod
from medic.tools import register as _register
from medic.tools import specialists as _specialists
from medic.tools import supplies as _supplies

from medic.tools.approvals import (  # noqa: F401
    commit_proposal,
    extract_proposal,
    reject_proposal,
    resolve_tool_approval,
)
from medic.tools.get_resource_status import (  # noqa: F401
    TOOL_DEFINITION as GET_RESOURCE_STATUS_DEFINITION,
    TOOL_SCHEMA as GET_RESOURCE_STATUS_SCHEMA,
    export_report_files,
    get_resource_status,
    render_markdown_report,
)
from medic.tools.get_triage_status import (  # noqa: F401
    TOOL_DEFINITION as GET_TRIAGE_STATUS_DEFINITION,
    TOOL_SCHEMA as GET_TRIAGE_STATUS_SCHEMA,
    build_mist_report,
    get_triage_status,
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
_LIST_ITEM = re.compile(r"(\d+\s*[:.)]?\s*)?(tak|nie|\d+.*)")


def _is_list_answer(text: str) -> bool:
    """'tak, nie, 5' / '1 tak, 2 nie, 3: 5 w 15 s' - krótkie odpowiedzi na listę pytań, po przecinkach."""
    parts = [p.strip() for p in re.split(r"[,;\n]", text) if p.strip()]
    return len(parts) >= 2 and all(_LIST_ITEM.fullmatch(p) for p in parts)


def _drop_unconfirmed(args: dict[str, Any], evidence: str) -> list[str]:
    """Usuwa z argumentów parametry SALT, o których człowiek nic nie napisał. Zwraca listę usuniętych.

    evidence = wiadomość człowieka, a gdy agent zadał przed nią JEDNO pytanie: pytanie + odpowiedź
    (żeby krótkie "tak" na "Czy oddycha?" było potwierdzeniem oddechu)."""
    text = _db._norm(evidence)
    numbered = bool(_NUMBERED_ANSWERS.search(text)) or _is_list_answer(text)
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
# 0b. Deterministyczne wykrywanie i klasyfikacja zdjęć przed wywołaniem LLM
# =============================================================================

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(\s*<([^>\n]+)>\s*\)|!\[[^\]]*\]\(\s*([^)\s\n]+)\s*\)")
_AT_IMAGE_RE = re.compile(r"@(?:file:)?([^\s<>\"']+\.(?:jpg|jpeg|png|webp|bmp))", re.IGNORECASE)
_QUOTED_IMAGE_RE = re.compile(r"[\"']([^\"'\n]+\.(?:jpg|jpeg|png|webp|bmp))[\"']", re.IGNORECASE)
_PLAIN_IMAGE_RE = re.compile(r"(?:^|(?<=[\s:(]))((?:[A-Za-z]:[\\/]|[~./\\]|[A-Za-z0-9_-]+[\\/])[^\s<>\"')]*?\.(?:jpg|jpeg|png|webp|bmp))(?=$|[\s,;.!?)\]])", re.IGNORECASE)


def extract_image_paths(text: str) -> list[str]:
    """Wyciąga unikalne ścieżki do obrazów z wiadomości (linki JetBrains Air, @ścieżki, zwykłe ścieżki)."""
    if not text:
        return []
    from medic.vision.wound_classifier import resolve_image

    raw_candidates: list[str] = []
    for m in _MD_IMAGE_RE.finditer(text):
        raw_candidates.append((m.group(1) or m.group(2) or "").strip())
    for m in _AT_IMAGE_RE.finditer(text):
        raw_candidates.append(m.group(1).strip())
    for m in _QUOTED_IMAGE_RE.finditer(text):
        raw_candidates.append(m.group(1).strip())
    for m in _PLAIN_IMAGE_RE.finditer(text):
        raw_candidates.append(m.group(1).strip())

    unique: list[str] = []
    seen_keys: set[str] = set()
    for cand in raw_candidates:
        if not cand:
            continue
        resolved = resolve_image(cand)
        canonical = str(resolved) if resolved is not None else re.sub(r"^@(?:file:)?", "", cand.strip("<>\"' "))
        key = canonical.lower()
        if key not in seen_keys:
            seen_keys.add(key)
            unique.append(canonical)
    return unique


def analyze_photo_for_turn(image_path: str) -> tuple[dict[str, Any], str]:
    """Uruchamia klasyfikator YOLO offline przed LLM i zwraca (wynik_dict, notatka_do_promptu)."""
    with contextlib.redirect_stdout(sys.stderr):
        res = call(_classify_wound_photo_mod.NAME, {"image_path": image_path}, None)
    if res.get("error"):
        note = f"[ANALIZA ZDJĘCIA ({Path(image_path).name})]: {res.get('text', res['error'])}"
        return res, note
    sug = res.get("injury_suggestion") or {}
    finding_pl = (res.get("injury_pl") or {}).get("rodzaj") or res.get("label_pl") or res.get("label") or "rana"
    conf_pct = f"{res.get('confidence', 0):.0%}"
    low_txt = " (NIEPEWNE - zaznacz, że ocena zdjęcia jest niepewna i dopytaj operatora)" if res.get("low_confidence") else ""
    note = (
        f"[AUTOMATYCZNA ANALIZA ZDJĘCIA YOLO OFFLINE ({Path(image_path).name})]: "
        f"rozpoznano '{finding_pl}' (pewność {conf_pct}){low_txt}. "
        f"Przy wywołaniu register_patient przekaż w injuries: "
        f'{{"type": "{sug.get("type", "other")}", "severity": "{sug.get("severity", "umiarkowany")}"}} '
        f"(okolicę wpisz tylko jeśli operator podał ją słownie)."
    )
    return res, note

# =============================================================================
# 1. Narzędzia NAME / ARGS / run(args, con)
# =============================================================================

_MODULES = [_assign_specialists_mod, _patient_guidance_mod, _classify_wound_photo_mod, _manage_inventory_mod,
            _relieve_staff_mod, _get_triage_status_mod, _get_resource_status_mod]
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


def _guidance_for(con, patient_id: str) -> Any:
    """Instrukcja samopomocy + QR dla czekającego pacjenta - generuje KOD, nie model."""
    g = call(_patient_guidance_mod.NAME, {"patient": patient_id, "audience": "patient"}, con)
    return g.get("text", g) if isinstance(g, dict) else g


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
    """Narzędzia dla LLM (bez duplikatów nazw; classify_wound_photo działa automatycznie w agent.py)."""
    defs = [_register.TOOL_DEFINITION, _get_triage_status_mod.TOOL_DEFINITION,
            _get_resource_status_mod.TOOL_DEFINITION,
            _specialists.TOOL_DEFINITION, _supplies.TOOL_SCHEMA,
            _manage_inventory_mod.TOOL_DEFINITION,
            tool_schema(_patient_guidance_mod.NAME, _patient_guidance_mod.ARGS),
            tool_schema(_relieve_staff_mod.NAME, _relieve_staff_mod.ARGS),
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


def _auto_assign(con, patient_id: str) -> tuple[str, bool]:
    """Propozycja przydziału personelu zaraz po rejestracji (tylko propozycja - zatwierdza operator).
    Zwraca (komunikat, czy pacjent czeka bez personelu)."""
    try:
        # cała kolejka naraz: inaczej dwóch CZERWONYCH dostałoby propozycję tego samego chirurga,
        # bo niezatwierdzone propozycje nie zwiększają obciążenia personelu
        plan = _specialists.handle({}, con=con)
    except Exception as e:   # noqa: BLE001 — przydział nie może zepsuć rejestracji
        return f"Nie udało się zaproponować przydziału: {e}", False
    if not plan.get("ok", True):
        return f"Nie udało się zaproponować przydziału: {plan.get('error')}", False
    for a in plan.get("assignments", []):
        if a["patient_id"] == patient_id:
            moved = f" (przeniesiony od {a['reassigned_from']})" if a.get("reassigned_from") else ""
            return (f"Propozycja przydziału: {a['staff_name']} ({a['staff_role']}){moved}. "
                    "Wymaga zatwierdzenia przez operatora."), False
    if any(w.get("patient_id") == patient_id for w in plan.get("waiting", [])):
        return "Brak wolnego personelu z wymaganą kompetencją: pacjent czeka.", True
    return "Przydział bez zmian.", False


def _dispatch(
    name: str,
    args: dict[str, Any],
    con,
    raw_report: str | None,
    dry_run_register: bool = False,
    evidence: str | None = None,
    image_path: str | None = None,
) -> dict[str, Any]:
    args = {k: v for k, v in (args or {}).items() if k != PUBLIC_REASON_ARG}
    if name == "register_patient":
        report = raw_report or args.pop("raw_report", None) or ""
        if image_path and not args.get("image_path"):
            args["image_path"] = image_path
        dropped = _drop_unconfirmed(args, evidence or report)
        result = _register.handle(args, con=con, raw_report=report, dry_run=dry_run_register)
        if dropped and isinstance(result, dict):
            result["dropped_unconfirmed"] = dropped
            result["note_for_agent"] = ("Pominięto pola, których operator nie podał: " + ", ".join(dropped)
                                        + ". Zapytaj o nie, nie zgaduj.")
        # przydział przelicza się sam po każdej zapisanej rejestracji / aktualizacji z oceną triażu
        # (przy dry_run karta czeka na zatwierdzenie, więc nie ma czego przydzielać)
        if (not dry_run_register and isinstance(result, dict) and result.get("ok")
                and result.get("patient_id") and result.get("triage_color")):
            msg, waiting = _auto_assign(con, result["patient_id"])
            result["assignment_proposal"] = msg
            if waiting:
                result["guidance_for_patient"] = _guidance_for(con, result["patient_id"])
                result["note_for_agent"] = ((result.get("note_for_agent", "") + " ").lstrip()
                                            + "Pacjent czeka: pokaż guidance_for_patient (instrukcja + QR) "
                                              "słowo w słowo, nie pisz własnej.")
        return result
    if name == "assign_specialists":
        names = args.pop("patients", None)
        if names:
            ids, problems = _ids_from_names(con, names)
            if problems:
                return {"ok": False, "error": "Nie rozpoznano pacjentów: " + "; ".join(problems)}
            args["patient_ids"] = (args.get("patient_ids") or []) + ids
        result = _specialists.handle(args, con=con)
        # Czekający bez personelu: instrukcję i QR generuje KOD, nie model.
        if isinstance(result, dict) and result.get("waiting"):
            result["guidance_for_waiting"] = {w["patient_id"]: _guidance_for(con, w["patient_id"])
                                              for w in result["waiting"]}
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
    if name == "get_triage_status":
        return _get_triage_status_mod.handle(args, con=con)
    if name == "get_resource_status":
        return _get_resource_status_mod.handle(args, con=con)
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
    image_path: str | None = None,
) -> dict[str, Any]:
    """Wywołanie narzędzia przez agenta. Zmiany w bazie są tylko propozycjami (dry_run) — zatwierdza operator."""
    if con is not None:
        return _dispatch(
            name,
            args,
            con,
            raw_report,
            dry_run_register=dry_run_register,
            evidence=evidence,
            image_path=image_path,
        )
    own = _db.connect()
    try:
        return _dispatch(
            name,
            args,
            own,
            raw_report,
            dry_run_register=dry_run_register,
            evidence=evidence,
            image_path=image_path,
        )
    finally:
        own.close()
