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
import hashlib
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
from medic.tools import get_status as _get_status_mod
from medic.tools import get_triage_status as _get_triage_status_mod
from medic.tools import manage_inventory as _manage_inventory_mod
from medic.tools import patient_guidance as _patient_guidance_mod
from medic.tools import relieve_staff as _relieve_staff_mod
from medic.tools import register as _register
from medic.tools import specialists as _specialists
from medic.tools import supplies as _supplies
from medic.logic import care_time as _care_time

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
_REASON_SCHEMA = {"type": "string", "description": "Krótki powód."}


# =============================================================================
# 0. Kontrola zmyślonych danych (anty-halucynacja w kodzie, nie w prompcie)
# =============================================================================

# Parametr SALT -> słowa, które muszą paść w wiadomości człowieka albo w pytaniu, na które odpowiada
# (bez polskich znaków, małe litery). Model nie może wpisać parametru, o którym nikt nic nie powiedział.
_EVIDENCE = {
    "breathing": ("oddych", "oddech", "mowi", "rozmawia", "krzycz", "wola", "skarz", "odpowiada", "prosi", "pyta"),
    "breathing_after_airway": ("oddych", "oddech", "udrozn"),
    "resp_rate": ("oddech", "oddych", "/min", "na minut", "w 15"),
    "perfusion": ("tetn", "puls", "nawrot", "kapilar", "paznok", "nadgarst"),
    "mental_status": ("polece", "wykonuje", "reaguje", "przytom", "odpowiada", "rozmawia", "sciska", "mowi", "krzycz", "skarz"),
    "can_walk": ("chodz", "idzie", "przyszedl", "przyszla", "wszedl", "weszla", "stoi", "lezy", "wstac", "wstaje"),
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

_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(\s*(?:<([^>\n]+)>|([^)\s\n]+))\s*\)")
_AT_IMAGE_RE = re.compile(r"@(?:file:)?([^\s<>\"']+\.(?:jpg|jpeg|png|webp|bmp))", re.IGNORECASE)
_QUOTED_IMAGE_RE = re.compile(r"[\"']([^\"'\n]+\.(?:jpg|jpeg|png|webp|bmp))[\"']", re.IGNORECASE)
_PLAIN_IMAGE_RE = re.compile(r"(?:^|(?<=[\s:(]))((?:[A-Za-z]:[\\/]|[~./\\]|[A-Za-z0-9_-]+[\\/])[^\s<>\"')]*?\.(?:jpg|jpeg|png|webp|bmp))(?=$|[\s,;.!?)\]])", re.IGNORECASE)


def _file_sha256(p: Path) -> str | None:
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return None


def extract_image_paths(text: str) -> list[str]:
    """Wyciąga unikalne ścieżki do obrazów z wiadomości.

    Obsługuje duplikat z JetBrains Air, gdzie 1 wklejone zdjęcie przychodzi jednocześnie jako:
      @/Users/.../plik.jpg ![plik.jpg](</Users/.../air/prompt-attachments/AIR_Screenshot_...jpg>)
    """
    if not text:
        return []
    from medic.vision.wound_classifier import resolve_image

    at_paths = [m.group(1).strip() for m in _AT_IMAGE_RE.finditer(text) if m.group(1).strip()]
    at_basenames = {Path(p).name.lower() for p in at_paths}

    md_candidates: list[str] = []
    for m in _MD_IMAGE_RE.finditer(text):
        alt = (m.group(1) or "").strip().lower()
        md_path = (m.group(2) or m.group(3) or "").strip()
        if not md_path:
            continue
        # JetBrains Air tworzy kopię AIR_Screenshot_... z alt-tekstem równym nazwie oryginalnego załącznika @plik
        if alt and alt in at_basenames:
            continue
        if at_paths and "air/prompt-attachments/air_screenshot_" in md_path.replace("\\", "/").lower():
            continue
        md_candidates.append(md_path)

    raw_candidates: list[str] = [
        *at_paths,
        *md_candidates,
        *(m.group(1).strip() for m in _QUOTED_IMAGE_RE.finditer(text) if m.group(1).strip()),
        *(m.group(1).strip() for m in _PLAIN_IMAGE_RE.finditer(text) if m.group(1).strip()),
    ]

    unique: list[str] = []
    seen_keys: set[str] = set()
    seen_hashes: set[str] = set()
    for cand in raw_candidates:
        resolved = resolve_image(cand)
        canonical = str(resolved) if resolved is not None else re.sub(r"^@(?:file:)?", "", cand.strip("<>\"' "))
        key = canonical.lower()
        if key in seen_keys:
            continue
        if resolved is not None:
            digest = _file_sha256(resolved)
            if digest and digest in seen_hashes:
                continue
            if digest:
                seen_hashes.add(digest)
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
    from medic.vision.wound_classifier import CLASS_INFO
    raw_label = ((CLASS_INFO.get(res.get("label") or "") or {}).get("pl") or res.get("label_pl")
                 or (res.get("injury_pl") or {}).get("rodzaj") or res.get("label") or "rana")
    conf_pct = f"{res.get('confidence', 0):.0%}"
    if res.get("low_confidence"):
        note = (
            f"[ANALIZA ZDJĘCIA YOLO OFFLINE ({Path(image_path).name})]: wynik NIEPEWNY "
            f"('{raw_label}', pewność {conf_pct}). NIE wpisuj tego obrażenia ze zdjęcia do pola injuries — "
            "wpisz wyłącznie obrażenia podane słownie przez operatora (system sam dopyta o zdjęcie)."
        )
    else:
        note = (
            f"[ANALIZA ZDJĘCIA YOLO OFFLINE ({Path(image_path).name})]: rozpoznano '{raw_label}' "
            f"(pewność {conf_pct}). Jeśli operator potwierdził lub wskazał tę ranę, użyj w injuries: "
            f'{{"type": "{sug.get("type", "other")}", "severity": "{sug.get("severity", "umiarkowany")}"}} '
            "(region wpisz tylko z opisu słownego)."
        )
    return res, note

# =============================================================================
# 1. Narzędzia NAME / ARGS / run(args, con)
# =============================================================================

_MODULES = [_assign_specialists_mod, _patient_guidance_mod, _classify_wound_photo_mod, _manage_inventory_mod,
            _relieve_staff_mod, _get_triage_status_mod, _get_resource_status_mod, _get_status_mod]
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
        "description": "Zakończ opiekę nad pacjentem (evacuated = wypisany/przekazany, deceased = zgon) i zwolnij przypisany personel.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient": {"type": "string", "description": "Nazwisko, opis lub ID (np. 'P-0002')"},
                "outcome": {"type": "string", "enum": ["evacuated", "deceased"]},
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
    started = _care_time.assignment_start(con, p.id, freed) if freed else None
    expected = _care_time.estimate(p, con)["minutes"]
    with con:
        if freed:
            con.execute("UPDATE staff SET current_load = MAX(current_load - 1, 0), "
                        "updated_at = datetime('now','localtime') WHERE id = ?", (freed,))
        con.execute("UPDATE patients SET status = ?, assigned_staff_id = NULL, "
                    "updated_at = datetime('now','localtime') WHERE id = ?", (outcome, p.id))
        # "staff" - para patient.assign -> patient.release uczy szacowanie czasu opieki (medic/logic/care_time.py)
        _db.audit(con, "operator", "patient.release",
                  {"patient": p.id, "outcome": outcome, "freed_staff": freed, "staff": freed})
    waiting = con.execute("SELECT COUNT(*) FROM patients WHERE status = 'waiting' "
                          "AND triage_color IS NOT NULL").fetchone()[0]
    outcome_pl = "wypisany / przekazany dalej" if outcome == "evacuated" else "zgon"
    took = ""
    if started:
        from datetime import datetime as _dt
        took = f"Opieka trwała {int((_dt.now() - started).total_seconds() / 60)} min (przewidywano ~{expected} min). "
    # zwolnione miejsce -> propozycja dla następnego w kolejce (tylko propozycja, zatwierdza operator)
    nxt_txt, nxt = "", None
    if freed:
        try:
            plan = _specialists.handle({}, con=con)
            nxt = next((a for a in plan.get("assignments", []) if a.get("staff_id") == freed), None)
            if nxt:
                np_ = _db.get_patient(con, nxt["patient_id"])
                nxt_txt = (f"Następny w kolejce dla zwolnionej osoby: {_db.patient_display(np_)} "
                           f"[{nxt['triage_color']}] - propozycja do zatwierdzenia. ")
        except Exception:   # noqa: BLE001 — propozycja to dodatek
            pass
    return {"ok": True, "patient_id": p.id, "freed_staff_id": freed, "waiting_count": waiting,
            "next_assignment": nxt,
            "summary": f"{_db.patient_display(p)}: {outcome_pl}. "
                       + (f"Zwolniono miejsce u {freed}. " if freed else "") + took + nxt_txt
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


_COMPACT_WRITE_INVENTORY_DEF = {
    "type": "function",
    "function": {
        "name": "manage_inventory",
        "description": "Zmień stan magazynu (propozycja dla operatora): wydaj (use), dodaj dostawę (restock) lub ustaw stan (set).",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["use", "restock", "set"]},
                "item": {"type": "string", "description": "Nazwa lub ID sprzętu, np. 'staza', 'hydrożel', 'I10'"},
                "quantity": {"type": "integer", "description": "Liczba sztuk"},
            },
            "required": ["action", "item", "quantity"],
        },
    },
}

_COMPACT_ASSIGN_DEF = {
    "type": "function",
    "function": {
        "name": "assign_specialists",
        "description": "Zaproponuj przydział personelu dla pacjentów RED/YELLOW.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient_ids": {
                    "type": ["array", "null"],
                    "items": {"type": "string"},
                    "description": "Lista ID (np. ['P-0001']); null = wszyscy czekający",
                },
            },
            "required": [],
        },
    },
}

_COMPACT_SUPPLIES_DEF = {
    "type": "function",
    "function": {
        "name": "allocate_supplies",
        "description": "Zaproponuj przydział sprzętu z apteczki dla pacjentów.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient_ids": {
                    "type": ["array", "null"],
                    "items": {"type": "string"},
                    "description": "Lista ID (np. ['P-0001']); null = wszyscy aktywni",
                },
            },
            "required": [],
        },
    },
}

_COMPACT_GUIDANCE_DEF = {
    "type": "function",
    "function": {
        "name": "patient_guidance",
        "description": "Instrukcje pierwszej pomocy, czerwone flagi i kod QR dla pacjenta lub personelu.",
        "parameters": {
            "type": "object",
            "properties": {
                "patient": {"type": "string", "description": "Nazwisko, opis lub ID (np. 'P-0001')"},
                "audience": {"type": "string", "enum": ["auto", "specialist", "patient"]},
            },
            "required": ["patient"],
        },
    },
}

_COMPACT_RELIEVE_DEF = {
    "type": "function",
    "function": {
        "name": "relieve_staff",
        "description": "Zaproponuj odciążenie przeciążonych lekarzy i zmęczonego personelu.",
        "parameters": {
            "type": "object",
            "properties": {
                "staff": {"type": ["string", "null"], "description": "Nazwisko lub ID (np. 'S01'); null = wszyscy"},
            },
            "required": [],
        },
    },
}


def get_tool_definitions() -> list[dict]:
    """Kompaktowy zestaw narzędzi dla LLM (<2000 tokenów łącznie z promptem — mieści się w oknie 4096).
    Bez wymuszania wolnotekstowego pola 'reason' (eliminuje wtrącenia cyrylicą i oszczędza tokeny)."""
    return [
        _register.TOOL_DEFINITION,
        _get_status_mod.TOOL_DEFINITION,
        _COMPACT_ASSIGN_DEF,
        _COMPACT_SUPPLIES_DEF,
        _COMPACT_GUIDANCE_DEF,
        _COMPACT_WRITE_INVENTORY_DEF,
        _COMPACT_RELIEVE_DEF,
        RELEASE_PATIENT_DEFINITION,
    ]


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


def _wait_eta(con, p) -> str:
    """Szacowany czas oczekiwania: kiedy zwolni się najwcześniej osoba, która może przejąć pacjenta."""
    if p is None:
        return ""
    try:
        req = _specialists.resolve_required_competency(p)
        eta = _care_time.staff_free_eta(con)
        fits = [(eta[s.id], s) for s in _db.list_staff(con)
                if s.id in eta and s.on_duty and _specialists.staff_matches_requirement(s, req)
                and _specialists.staff_can_handle(s, p)]
        if p.triage_color == "RED":    # najpierw lekarze z właściwej grupy (uraz / internistyczny)
            fits.sort(key=lambda x: (_specialists.red_tier(x[1], p), x[0]))
        else:
            fits.sort(key=lambda x: x[0])
        if fits:
            m, s = fits[0]
            return f" Szacowany czas oczekiwania: ~{m} min (zwolni się {s.name})."
    except Exception:   # noqa: BLE001 — szacunek to dodatek
        pass
    return ""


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
    p = _db.get_patient(con, patient_id)
    est = _care_time.estimate(p, con)["minutes"] if p else None
    for a in plan.get("assignments", []):
        if a["patient_id"] == patient_id:
            moved = f" (przeniesiony od {a['reassigned_from']})" if a.get("reassigned_from") else ""
            return (f"Propozycja przydziału: {a['staff_name']} ({a['staff_role']}){moved}, "
                    f"przewidywany czas opieki ~{est} min. Wymaga zatwierdzenia przez operatora."), False
    if any(w.get("patient_id") == patient_id for w in plan.get("waiting", [])):
        return "Brak wolnego personelu z wymaganą kompetencją: pacjent czeka." + _wait_eta(con, p), True
    return "Przydział bez zmian.", False


def _dispatch(
    name: str,
    args: dict[str, Any],
    con,
    raw_report: str | None,
    dry_run_register: bool = False,
    evidence: str | None = None,
    image_path: str | None = None,
    auto_assign: bool = True,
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
        # przydział personelu tylko dla RED/YELLOW przy wywołaniach skryptowych poza pętlą Agent
        if (auto_assign and not dry_run_register and isinstance(result, dict) and result.get("ok")
                and result.get("patient_id") and result.get("triage_color") in ("RED", "YELLOW")):
            msg, waiting = _auto_assign(con, result["patient_id"])
            result["assignment_proposal"] = msg
            if waiting:
                result["guidance_for_patient"] = _guidance_for(con, result["patient_id"])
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
    if name == "get_status":
        return _get_status_mod.handle(args, con=con)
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
    auto_assign: bool = True,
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
            auto_assign=auto_assign,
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
            auto_assign=auto_assign,
        )
    finally:
        own.close()
