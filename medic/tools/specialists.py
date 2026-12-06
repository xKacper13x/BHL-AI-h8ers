"""
assign_specialists: zachłanny przydział personelu medycznego według priorytetu triażu SALT.

Kontrakt (zgodnie z medic/db/db.py, models.py, constants.py, register.py i supplies.py):
  - odczyt: patients (triage_color, status, required_role, conditions, injuries,
            mental_status, breathing, perfusion, assigned_staff_id, proposal, created_at),
            staff (data/seed.json: S01..S06 — competencies, role, current_load, max_load,
            fatigue, on_duty)
  - reguły:
      * pacjenci bez zakończonego triażu (triage_color IS NULL, czyli needs_info z register_patient)
        oraz BLACK / evacuated / deceased są pomijani (z ostrzeżeniem dla NULL);
      * sortowanie kolejki zgodnie z constants.TRIAGE_ORDER: RED (0) -> YELLOW (1) -> GREEN (2), FIFO;
      * dobór personelu na służbie (on_duty = 1) z wymaganą kompetencją i wolną pojemnością:
        jedna osoba prowadzi naraz 1 CZERWONEGO albo 2 ŻÓŁTYCH albo 3 ZIELONYCH (CAPACITY_UNITS),
        minimalizujący wskaźnik obciążenia z db.available_staff(): fatigue + 2 * current_load;
      * wywłaszczanie priorytetowe (preempt=True): gdy dla nowego pacjenta o wyższym priorytecie
        (np. RED) brakuje wolnego specjalisty, przejmuje on slot od już przypisanego pacjenta
        o niższym priorytecie (np. GREEN), który trafia do ponownego przydziału lub kolejki
        oczekujących (self_care_procedure);
      * GWARANCJE: (1) nikt nie dostaje pacjenta ponad pojemność ani max_load - sprawdza plan,
        siatka [LIMIT] i transakcja zapisu (rollback); (2) jeśli KTOKOLWIEK na dyżurze, komu rola
        na to pozwala, ma miejsce, pacjent zostaje przydzielony (kompetencja to preferencja,
        siatka bezpieczeństwa po pętli); (3) ŻÓŁTY / ZIELONY trafia do lekarza tylko wtedy,
        gdy żaden nie-lekarz nie może go wziąć;
      * kto się nie zmieści -> status 'waiting' + self_care_patient_ids dla toola self_care_procedure.
  - zapis:  dry_run=True  -> wyłącznie patients.proposal["specialist"] (bez nadpisywania
                             patients.proposal["supplies"]) + wpis w audit_log
            dry_run=False -> backup bazy + jedna atomowa transakcja aktualizująca
                             staff.current_load, patients.assigned_staff_id, patients.status,
                             patients.proposal i audit_log ("patient.assign")
"""
from __future__ import annotations

import copy
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

from pydantic import ValidationError

from medic.constants import TRIAGE_ALGORITHM, TRIAGE_ORDER, PatientStatus, TriageColor
from medic.db import db as _db
from medic.db.models import AssignSpecialistsArgs, Patient, Staff, tool_schema

TOOL_NAME = "assign_specialists"
TOOL_SCHEMA = tool_schema(TOOL_NAME, AssignSpecialistsArgs)

INACTIVE_STATUSES = {PatientStatus.EVACUATED.value, PatientStatus.DECEASED.value}
UNKNOWN_WORDS = {"", "null", "none", "nieznane", "nieznany", "brak", "wszyscy", "all"}

# Nadrzędność kompetencji klinicznych (np. lekarz S01 ma airway_advanced, które pokrywa też airway_basic)
COMPETENCY_IMPLIES: dict[str, set[str]] = {
    "airway_advanced": {"airway_basic"},
}

# Aliasy ról personelu (gdyby required_role zawierało nazwę roli zamiast kodu kompetencji z seed.json)
ROLE_ALIASES: dict[str, set[str]] = {
    "lekarz": {"lekarz"},
    "chirurg": {"lekarz"},
    "ratownik": {"ratownik medyczny"},
    "ratownik_medyczny": {"ratownik medyczny"},
    "ratownik medyczny": {"ratownik medyczny"},
    "pielegniarka": {"pielęgniarka"},
    "pielęgniarka": {"pielęgniarka"},
    "sanitariusz": {"sanitariusz", "kierowca-sanitariusz"},
}

# Uzupełnienie kompetencji dla stanów z conditions.json nieujętych wprost w card.CONDITION_ROLE
FALLBACK_CONDITION_COMPETENCY: list[tuple[str, str]] = [
    ("tension_pneumothorax", "chest_decompression"),
    ("airway_burn_smoke", "airway_advanced"),
    ("anaphylaxis", "drug_admin"),
    ("hemorrhagic_shock", "iv_access"),
    ("electrical_injury", "burn_care"),
    ("crush_syndrome", "iv_access"),
    ("heat_stroke", "iv_access"),
    ("dehydration", "iv_access"),
    ("traumatic_brain_injury", "triage"),
    ("blast_injury", "triage"),
    ("carbon_monoxide", "triage"),
    ("stroke", "triage"),
    ("heart_attack", "triage"),
    ("seizure", "triage"),
    ("asthma_attack", "triage"),
]


# ---------------------------------------------------------------------------
# Uproszczony schemat dla Ollamy (spójny z medic/tools/register.py)
# ---------------------------------------------------------------------------
def _simplify_schema(node: Any) -> Any:
    if isinstance(node, list):
        return [_simplify_schema(v) for v in node]
    if not isinstance(node, dict):
        return node
    defs = node.pop("$defs", None)
    if defs:
        def _inline(n: Any) -> Any:
            if isinstance(n, dict):
                if "$ref" in n:
                    return _inline(copy.deepcopy(defs[n["$ref"].split("/")[-1]]))
                return {k: _inline(v) for k, v in n.items()}
            if isinstance(n, list):
                return [_inline(v) for v in n]
            return n
        node = _inline(node)

    node = {k: _simplify_schema(v) for k, v in node.items() if k not in ("title", "default")}
    options = node.get("anyOf")
    if options and any(o.get("type") == "null" for o in options):
        rest = [o for o in options if o.get("type") != "null"]
        if len(rest) == 1 and "type" in rest[0]:
            node.pop("anyOf")
            merged = dict(rest[0])
            merged["type"] = [rest[0]["type"], "null"]
            node.update(merged)
    return node


def _build_tool_definition() -> dict[str, Any]:
    params = _simplify_schema(AssignSpecialistsArgs.model_json_schema())
    params.pop("description", None)
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                (AssignSpecialistsArgs.__doc__ or "").strip()
                + " Zwraca propozycję przydziału personelu oraz listę oczekujących pacjentów "
                "kwalifikujących się do instrukcji pierwszej pomocy (self_care_procedure)."
            ),
            "parameters": params,
        },
    }


TOOL_DEFINITION = _build_tool_definition()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _val(x: Any) -> str:
    """Safely extract Enum .value or scalar string (Python 3.11+ str(Enum) safe)."""
    if x is None:
        return ""
    return str(x.value if isinstance(x, Enum) else x)


@contextmanager
def _connection(con: sqlite3.Connection | None) -> Iterator[sqlite3.Connection]:
    """Use caller's SQLite connection or open and close our own."""
    if con is not None:
        yield con
        return
    own = _db.connect()
    try:
        yield own
    finally:
        own.close()


def is_treated(patient: Patient) -> bool:
    """Opieka zakończona (release_staff) i od tego czasu nie było nowej oceny -> nie wraca do kolejki."""
    t = getattr(patient, "treated_at", None)
    if not t or patient.assigned_staff_id:
        return False
    return not patient.reassessed_at or patient.reassessed_at <= t


def _parse_color(patient: Patient) -> TriageColor | None:
    if patient.triage_color is None:
        return None
    try:
        return TriageColor(_val(patient.triage_color).upper())
    except ValueError:
        return None


def resolve_required_competency(patient: Patient) -> str:
    """Return required competency ID (or role alias) for a patient, inferring fallback if missing."""
    explicit = _val(patient.required_role).strip()
    if explicit:
        return explicit

    conds = {_val(c) for c in patient.conditions if c}
    if "choking" in conds:
        if patient.breathing is False or _val(patient.mental_status) in ("P", "U"):
            return "airway_advanced"
        return "airway_basic"

    for cond_id, comp in FALLBACK_CONDITION_COMPETENCY:
        if cond_id in conds:
            return comp

    if patient.breathing is False or _val(patient.mental_status) in ("P", "U"):
        return "airway_basic"
    if _val(patient.perfusion) == "poor":
        return "iv_access"

    return "tccc"


def _effective_competencies(staff: Staff) -> set[str]:
    comps = set(staff.competencies)
    for c in list(comps):
        comps |= COMPETENCY_IMPLIES.get(c, set())
    return comps


# Pojemność personelu zależy od koloru triażu: jedna osoba prowadzi naraz
# 1 CZERWONEGO albo 2 ŻÓŁTYCH albo 3 ZIELONYCH (lub mieszankę, np. 1 ŻÓŁTY + 1 ZIELONY).
# Liczymy w jednostkach: pełne obłożenie = 6.
CAPACITY_UNITS = 6
DOCTOR_ROLE_IDS = {"chirurg", "lekarz"}
DOCTOR_RESERVE_PENALTY = 20
COLOR_UNITS = {TriageColor.RED: 6, TriageColor.YELLOW: 3, TriageColor.GREEN: 2}
UNTRIAGED_UNITS = 2          # pacjent bez koloru u kogoś (szkic karty) - liczymy jak ZIELONY

_ROLES_PATH = Path(__file__).resolve().parents[2] / "data" / "roles.json"
_SEV_RANK = {"lekki": 1, "umiarkowany": 2, "ciężki": 3, "krytyczny": 4}


def _role_limits() -> dict[str, dict]:
    """Ograniczenia ról z data/roles.json: max_triage (np. YELLOW = bez CZERWONYCH) i natures (rodzaj -> max stopień)."""
    global _ROLE_LIMITS_CACHE
    try:
        return _ROLE_LIMITS_CACHE
    except NameError:
        pass
    try:
        roles = json.loads(_ROLES_PATH.read_text(encoding="utf-8"))["roles"]
        _ROLE_LIMITS_CACHE = {r["id"]: {"max_triage": r.get("max_triage"), "natures": r.get("natures") or {},
                                        "red_domains": r.get("red_domains")}
                              for r in roles}
    except (OSError, ValueError, KeyError):
        _ROLE_LIMITS_CACHE = {}
    return _ROLE_LIMITS_CACHE


# Podział CZERWONYCH między lekarzy: zabiegowi (uraz) i zachowawczy (internistyczny)
TRAUMA_CONDITIONS = {"hemorrhagic_shock", "tension_pneumothorax", "crush_syndrome", "blast_injury",
                     "traumatic_brain_injury", "airway_burn_smoke", "electrical_injury"}
TRAUMA_NATURES = {"amputation", "blood_vessel", "internal_organ", "crush"}


def red_domain(patient: Patient) -> str:
    """'uraz' (amputacje, krwotoki, ciężkie rany/oparzenia, wstrząs krwotoczny ...)
    albo 'internistyczny' (udar, zawał, hipotermia, hipoglikemia, drgawki, zatrucia ...)."""
    conds = {_val(c) for c in patient.conditions or []}
    if conds & TRAUMA_CONDITIONS:
        return "uraz"
    for inj in patient.injuries or []:
        nature = getattr(inj, "nature", None) or (inj.get("nature") if isinstance(inj, dict) else None)
        sev = _val(getattr(inj, "severity", None) or (inj.get("severity") if isinstance(inj, dict) else None))
        if nature in TRAUMA_NATURES or sev in ("ciężki", "krytyczny"):
            return "uraz"
    if conds:
        return "internistyczny"
    return "uraz" if patient.injuries else "internistyczny"


def red_tier(staff: Staff, patient: Patient) -> int:
    """Kolejność kandydatów do CZERWONEGO: 0 = lekarz z właściwej grupy, 1 = rola bez podziału
    (ratownik, pielęgniarka ...), 2 = lekarz z drugiej grupy (awaryjnie)."""
    lim = _role_limits().get(staff.role_id or "") or {}
    domains = lim.get("red_domains")
    if not domains:
        return 1
    return 0 if red_domain(patient) in domains else 2


def staff_can_handle(staff: Staff, patient: Patient) -> bool:
    """Czy rola tej osoby pozwala prowadzić pacjenta: kolor triażu nie pilniejszy niż max_triage roli,
    a każde obrażenie w zakresie rodzajów i stopni roli. Role bez max_triage (lekarz, chirurg ...) - bez ograniczeń."""
    lim = _role_limits().get(staff.role_id or "")
    if not lim or not lim.get("max_triage"):
        return True
    color = _parse_color(patient)
    if color is not None and TRIAGE_ORDER[color] < TRIAGE_ORDER[TriageColor(lim["max_triage"])]:
        return False
    for inj in patient.injuries or []:
        nature = getattr(inj, "nature", None) or (inj.get("nature") if isinstance(inj, dict) else None)
        sev = _val(getattr(inj, "severity", None) or (inj.get("severity") if isinstance(inj, dict) else None))
        if not nature:
            continue
        allowed = lim["natures"].get(nature)
        if allowed is None or _SEV_RANK.get(sev, 4) > _SEV_RANK.get(allowed, 0):
            return False
    return True


def staff_matches_requirement(staff: Staff, requirement: str) -> bool:
    """Check whether staff satisfies required competency (or Polish role alias)."""
    req = (requirement or "tccc").strip().lower()
    if req in _effective_competencies(staff):
        return True
    allowed_roles = ROLE_ALIASES.get(req)
    if allowed_roles and staff.role.strip().lower() in allowed_roles:
        return True
    return False


def _staff_score(staff: Staff, sim_load: int, color: TriageColor | None = None) -> tuple[int, int, int, str]:
    """
    Niższy wynik = lepszy kandydat.
    ŻÓŁTY / ZIELONY: fatigue + 2 * obciążenie, przy remisie mniej kompetencji (oszczędzamy specjalistów).
    CZERWONY: odwrotnie - kwalifikacje się liczą (-2 pkt za każdą kompetencję), żeby ciężko ranny
    trafiał do lekarza / ratownika, a nie do kierowcy z samym tccc.
    """
    n_comp = len(_effective_competencies(staff))
    if color is TriageColor.RED:
        return (staff.fatigue + 2 * sim_load - 2 * n_comp, sim_load, -n_comp, staff.id)
    # ŻÓŁTY / ZIELONY: lekarzy trzymamy dla CZERWONYCH - dostają lżejszego pacjenta dopiero,
    # gdy nikt inny z wymaganą kompetencją nie ma miejsca
    doctor_penalty = DOCTOR_RESERVE_PENALTY if (staff.role_id or "") in DOCTOR_ROLE_IDS else 0
    return (staff.fatigue + 2 * sim_load + doctor_penalty, sim_load, len(staff.competencies), staff.id)


# ---------------------------------------------------------------------------
# Planning (read-only on staff & status)
# ---------------------------------------------------------------------------
def _plan(
    con: sqlite3.Connection,
    patient_ids: list[str] | None,
    preempt: bool = True,
) -> dict[str, Any]:
    warnings: list[str] = []

    all_staff = _db.list_staff(con)
    staff_by_id: dict[str, Staff] = {s.id: s for s in all_staff}
    on_duty_staff = [s for s in all_staff if s.on_duty]

    active_patients = [
        p for p in _db.list_patients(con, active_only=True)
        if _val(p.status) not in INACTIVE_STATUSES and not is_treated(p)
    ]
    patient_by_id: dict[str, Patient] = {p.id: p for p in active_patients}
    target_filter: set[str] | None = set(patient_ids) if patient_ids is not None else None

    if target_filter is not None:
        missing_ids = sorted(target_filter - set(patient_by_id))
        if missing_ids:
            warnings.append(f"[!] nie znaleziono aktywnych pacjentów o ID: {', '.join(missing_ids)}")

    # Rozlicz obciążenie zewnętrzne (np. gdy w testach ustawiono staff.current_load bez wierszy w patients)
    assigned_rows_per_staff: dict[str, int] = {s.id: 0 for s in all_staff}
    for p in active_patients:
        if p.assigned_staff_id and p.assigned_staff_id in assigned_rows_per_staff:
            assigned_rows_per_staff[p.assigned_staff_id] += 1

    external_load: dict[str, int] = {
        s.id: max(0, s.current_load - assigned_rows_per_staff[s.id]) for s in all_staff
    }

    # Symulowany stan przydziałów: staff_id -> zbiór patient_id przypisanych w planie
    held_by_staff: dict[str, set[str]] = {s.id: set() for s in all_staff}
    sim_assigned_to: dict[str, str | None] = {}
    color_of: dict[str, TriageColor] = {}
    req_of: dict[str, str] = {}

    queue_ids: list[str] = []
    skipped_untriaged: list[str] = []

    black_to_release: list[Patient] = []

    for p in active_patients:
        in_scope = target_filter is None or p.id in target_filter
        color = _parse_color(p)

        if color is TriageColor.BLACK:
            # Jeśli wcześniej żył i miał przypisanego medyka, a przy ponownej ocenie dostał BLACK -> zwolnij slot
            if p.assigned_staff_id:
                sim_assigned_to[p.id] = None
                black_to_release.append(p)
            continue

        if color is None:
            # Zgodnie z register.py: niepełna karta (triage_color NULL / needs_info) jest pomijana
            if in_scope:
                skipped_untriaged.append(p.id)
            if p.assigned_staff_id and p.assigned_staff_id in held_by_staff:
                held_by_staff[p.assigned_staff_id].add(p.id)
                sim_assigned_to[p.id] = p.assigned_staff_id
            continue

        color_of[p.id] = color
        req = resolve_required_competency(p)
        req_of[p.id] = req

        # Już przypisany pacjent: zachowaj obecnego specjalistę, o ile jest na służbie i ma wymaganą kompetencję
        if p.assigned_staff_id:
            cur_staff = staff_by_id.get(p.assigned_staff_id)
            if (cur_staff is not None and cur_staff.on_duty and staff_matches_requirement(cur_staff, req)
                    and staff_can_handle(cur_staff, p)):
                held_by_staff[cur_staff.id].add(p.id)
                sim_assigned_to[p.id] = cur_staff.id
                continue
            # Przypisany medyk zszedł z dyżuru albo po pogorszeniu stanu nie ma już wymaganej kompetencji
            sim_assigned_to[p.id] = None
            if in_scope or target_filter is None:
                warnings.append(
                    f"[REASSIGN] {p.id}: dotychczasowy personel ({p.assigned_staff_id}) "
                    f"nie spełnia już wymagań ('{req}' / dyżur) — ponowny przydział"
                )
                queue_ids.append(p.id)
            continue

        sim_assigned_to[p.id] = None
        if in_scope:
            queue_ids.append(p.id)

    if skipped_untriaged:
        warnings.append(
            f"[!] pominięto pacjentów bez zakończonego triażu (needs_info): {', '.join(skipped_untriaged)}"
        )

    def _sim_load(sid: str) -> int:
        return external_load[sid] + len(held_by_staff[sid])

    def _units(sid: str) -> int:
        """Zajęte jednostki pojemności (CZERWONY 6, ŻÓŁTY 3, ZIELONY 2; pełne obłożenie = 6)."""
        st = staff_by_id[sid]
        ext = 0
        if external_load[sid]:                 # obciążenie spoza tabeli pacjentów (np. demo w seed.json)
            ext = round(CAPACITY_UNITS * external_load[sid] / max(1, st.max_load))
        held = sum(COLOR_UNITS.get(color_of.get(x), UNTRIAGED_UNITS) for x in held_by_staff[sid])
        return ext + held

    def _fits(sid: str, color: TriageColor) -> bool:
        return _units(sid) + COLOR_UNITS[color] <= CAPACITY_UNITS

    def _is_doctor(st: Staff) -> bool:
        return (st.role_id or "") in DOCTOR_ROLE_IDS

    def _fits_hard(sid: str, color: TriageColor) -> bool:
        """TWARDY limit: nigdy ponad pojemność (1 CZERWONY / 2 ŻÓŁTYCH / 3 ZIELONYCH) ani ponad max_load."""
        st = staff_by_id[sid]
        if not st.on_duty:
            return False
        if _units(sid) + COLOR_UNITS[color] > CAPACITY_UNITS:
            return False
        return _sim_load(sid) + 1 <= max(1, st.max_load or CAPACITY_UNITS)

    def _tiers(pid: str) -> list[list[Staff]]:
        """Kandydaci w kolejności preferencji. Twardy warunek: dyżur + zakres roli (staff_can_handle).
        Kompetencja to preferencja, nie blokada: jeśli nikt kompetentny nie ma miejsca, bierze ktoś,
        komu rola na to pozwala - pacjent nie zostaje bez opieki tylko dlatego, że brakuje kodu kompetencji.
        CZERWONY: właściwa grupa lekarzy -> rola bez podziału -> druga grupa lekarzy.
        ŻÓŁTY / ZIELONY: najpierw nie-lekarze; lekarz bierze lżejszego pacjenta tylko, gdy nikt inny nie może."""
        pt = patient_by_id[pid]
        req = req_of[pid]
        assignable = [st for st in on_duty_staff if staff_can_handle(st, pt)]
        competent = [st for st in assignable if staff_matches_requirement(st, req)]
        others = [st for st in assignable if not staff_matches_requirement(st, req)]
        if color_of[pid] is TriageColor.RED:
            return [[st for st in grp if red_tier(st, pt) == t] for grp in (competent, others) for t in (0, 1, 2)]
        return [[st for st in competent if not _is_doctor(st)], [st for st in others if not _is_doctor(st)],
                [st for st in competent if _is_doctor(st)], [st for st in others if _is_doctor(st)]]

    def _try_free(pid: str, grp: list[Staff]) -> str | None:
        color = color_of[pid]
        free = [st for st in grp if _fits_hard(st.id, color)]
        if not free:
            return None
        chosen = min(free, key=lambda st: _staff_score(st, _sim_load(st.id), color))
        held_by_staff[chosen.id].add(pid)
        sim_assigned_to[pid] = chosen.id
        return chosen.id

    def _try_preempt(pid: str, grp: list[Staff]) -> str | None:
        """Zwalnia miejsce, odbierając pacjentów o NIŻSZYM priorytecie (wracają do kolejki)."""
        color = color_of[pid]
        need = COLOR_UNITS[color]
        best: tuple[tuple, Staff, list[str]] | None = None
        for st in grp:
            free = CAPACITY_UNITS - _units(st.id)
            lower = sorted(
                [x for x in held_by_staff[st.id]
                 if color_of.get(x) is not None and TRIAGE_ORDER[color_of[x]] > TRIAGE_ORDER[color]],
                key=lambda x: (-TRIAGE_ORDER[color_of[x]], patient_by_id[x].created_at or "", x),
            )
            victims: list[str] = []
            for v in lower:
                if free >= need:
                    break
                victims.append(v)
                free += COLOR_UNITS[color_of[v]]
            if free < need or not victims:
                continue
            if _sim_load(st.id) - len(victims) + 1 > max(1, st.max_load or CAPACITY_UNITS):
                continue
            cost = (len(victims), -sum(TRIAGE_ORDER[color_of[v]] for v in victims),
                    _staff_score(st, _sim_load(st.id) - len(victims), color))
            if best is None or cost < best[0]:
                best = (cost, st, victims)
        if best is None:
            return None
        _, chosen, victims = best
        for v in victims:
            held_by_staff[chosen.id].remove(v)
            sim_assigned_to[v] = None
            preempted_by[v] = (pid, color)
            if v not in queue_ids[idx_ref[0]:]:
                queue_ids.append(v)
        held_by_staff[chosen.id].add(pid)
        sim_assigned_to[pid] = chosen.id
        queue_ids[idx_ref[0]:] = sorted(queue_ids[idx_ref[0]:], key=_queue_sort_key)
        return chosen.id

    def _place(pid: str, allow_preempt: bool) -> str | None:
        tiers = [g for g in _tiers(pid) if g]
        if color_of[pid] is TriageColor.RED:
            # właściwy lekarz ma pierwszeństwo nawet kosztem wywłaszczenia lżejszych pacjentów
            for grp in tiers:
                sid = _try_free(pid, grp) or (allow_preempt and _try_preempt(pid, grp)) or None
                if sid:
                    return sid
            return None
        # ŻÓŁTY / ZIELONY: najpierw ktokolwiek wolny (w kolejności preferencji), dopiero potem wywłaszczenie
        for grp in tiers:
            sid = _try_free(pid, grp)
            if sid:
                return sid
        if allow_preempt:
            for grp in tiers:
                sid = _try_preempt(pid, grp)
                if sid:
                    return sid
        return None

    def _note_choice(pid: str, sid: str) -> None:
        st, pt = staff_by_id[sid], patient_by_id[pid]
        if not staff_matches_requirement(st, req_of[pid]):
            warnings.append(f"[KOMPETENCJA] {pid}: nikt z kompetencją '{req_of[pid]}' nie ma miejsca - "
                            f"przydział do {st.name} (zakres roli pozwala)")
        if color_of[pid] is TriageColor.RED and red_tier(st, pt) == 2:
            warnings.append(f"[GRUPA] {pid} (RED, {red_domain(pt)}): brak dostępnego lekarza "
                            f"z właściwej grupy - przydział awaryjny do {sid}")

    def _queue_sort_key(pid: str) -> tuple[int, str, str]:
        pt = patient_by_id[pid]
        return (TRIAGE_ORDER[color_of[pid]], pt.created_at or "", pt.id)

    queue_ids.sort(key=_queue_sort_key)

    preempted_by: dict[str, tuple[str, TriageColor]] = {}
    unmatched_ids: list[str] = []

    idx_ref = [0]
    while idx_ref[0] < len(queue_ids):
        pid = queue_ids[idx_ref[0]]
        idx_ref[0] += 1
        p_color = color_of[pid]
        req = req_of[pid]

        pt = patient_by_id[pid]
        placed_sid = _place(pid, allow_preempt=preempt)
        if placed_sid is not None:
            _note_choice(pid, placed_sid)
            continue
        unmatched_ids.append(pid)

    # Pętla poprawek: zachłanny przydział robi jeden przebieg, więc wcześniejsze wybory mogą być
    # gorsze po późniejszych przydziałach. Przesuwamy NOWO przydzielonych pacjentów (nie zmieniamy
    # opiekuna komuś, kto już go ma) do lepszego wolnego kandydata, dopóki cokolwiek się poprawia.
    moved_ids = [pid for pid in color_of
                 if sim_assigned_to.get(pid) and sim_assigned_to[pid] != patient_by_id[pid].assigned_staff_id]
    improvement_rounds = 0
    improved = True
    while improved and improvement_rounds < 50:
        improved = False
        improvement_rounds += 1
        for pid in sorted(moved_ids, key=_queue_sort_key):
            cur_sid = sim_assigned_to.get(pid)
            if cur_sid is None:
                continue
            p_color, req = color_of[pid], req_of[pid]
            cur_cost = _staff_score(staff_by_id[cur_sid], _sim_load(cur_sid) - 1, p_color)[0]
            better = [
                s for s in on_duty_staff
                if s.id != cur_sid and staff_matches_requirement(s, req) and _fits_hard(s.id, p_color)
                and not (p_color is not TriageColor.RED and _is_doctor(s) and not _is_doctor(staff_by_id[cur_sid]))
                and staff_can_handle(s, patient_by_id[pid])
                and (p_color is not TriageColor.RED
                     or red_tier(s, patient_by_id[pid]) <= red_tier(staff_by_id[cur_sid], patient_by_id[pid]))
                and _staff_score(s, _sim_load(s.id), p_color)[0] < cur_cost
            ]
            if better:
                target = min(better, key=lambda s: _staff_score(s, _sim_load(s.id), p_color))
                held_by_staff[cur_sid].remove(pid)
                held_by_staff[target.id].add(pid)
                sim_assigned_to[pid] = target.id
                improved = True
    if improvement_rounds > 1:
        warnings.append(f"[OPT] pętla poprawek: {improvement_rounds - 1} przebieg(i) z przesunięciami")

    # Siatka bezpieczeństwa 1: nikt, kogo KTOKOLWIEK może wziąć, nie zostaje w kolejce.
    # Powtarzamy, aż nic się nie zmienia (bez wywłaszczania - tylko wolne miejsca).
    in_queue = set(queue_ids)
    for _ in range(len(in_queue) + 1):
        changed = False
        for pid in sorted((x for x in in_queue if sim_assigned_to.get(x) is None), key=_queue_sort_key):
            sid = _place(pid, allow_preempt=False)
            if sid:
                _note_choice(pid, sid)
                changed = True
        if not changed:
            break

    # Siatka bezpieczeństwa 2: twarda kontrola pojemności. Nowy przydział, który przepełniłby osobę,
    # jest cofany (najpierw najniższy priorytet) - nigdy nie proponujemy pracy obłożonemu personelowi.
    for st in all_staff:
        new_here = sorted([x for x in held_by_staff[st.id] if x in color_of
                           and patient_by_id[x].assigned_staff_id != st.id],
                          key=_queue_sort_key, reverse=True)
        while new_here and (_units(st.id) > CAPACITY_UNITS or not st.on_duty
                            or _sim_load(st.id) > max(1, st.max_load or CAPACITY_UNITS)):
            x = new_here.pop(0)
            held_by_staff[st.id].remove(x)
            sim_assigned_to[x] = None
            warnings.append(f"[LIMIT] {x}: cofnięto przydział do {st.name} - przekroczyłby pojemność")

    # Zbuduj wynik: nowe/zmienione przypisania, wywłaszczenia do kolejki i lista oczekujących
    assignments: list[dict[str, Any]] = []
    unassigned_preempted: list[dict[str, Any]] = []
    waiting: list[dict[str, Any]] = []
    unchanged_count = 0

    ordered_pids = sorted(color_of, key=_queue_sort_key)
    shortage_counts: dict[tuple[TriageColor, str], int] = {}

    for p_black in black_to_release:
        unassigned_preempted.append(
            {
                "patient_id": p_black.id,
                "label": p_black.label or p_black.description or p_black.id,
                "triage_color": TriageColor.BLACK.value,
                "required_competency": _val(p_black.required_role) or "none",
                "previous_staff_id": p_black.assigned_staff_id,
                "target_status": PatientStatus.DECEASED.value,
                "reason": "zmiana kategorii triażu na BLACK — zwolnienie personelu",
            }
        )
        warnings.append(
            f"[RELEASE] {p_black.id} (BLACK): zwolniono personel {p_black.assigned_staff_id}"
        )

    for pid in ordered_pids:
        p = patient_by_id[pid]
        color = color_of[pid]
        req = req_of[pid]
        old_sid = p.assigned_staff_id
        new_sid = sim_assigned_to.get(pid)

        if new_sid is not None:
            if old_sid == new_sid:
                unchanged_count += 1
                continue
            st = staff_by_id[new_sid]
            if pid in preempted_by:
                by_pid, by_color = preempted_by[pid]
                warnings.append(
                    f"[PREEMPT] {pid} ({color.value}) przeniesiony z {old_sid} do {new_sid} "
                    f"na rzecz {by_pid} ({by_color.value})"
                )
            assignments.append(
                {
                    "patient_id": p.id,
                    "label": p.label or p.description or p.id,
                    "triage_color": color.value,
                    "required_competency": req,
                    "staff_id": st.id,
                    "staff_name": st.name,
                    "staff_role": st.role,
                    "reassigned_from": old_sid,
                }
            )
        else:
            in_scope = target_filter is None or pid in target_filter or old_sid is not None
            if not in_scope:
                continue

            has_any_capable = any(staff_can_handle(s, p) for s in on_duty_staff)
            reason = (
                "brak personelu na dyżurze, którego rola obejmuje ten przypadek"
                if not has_any_capable
                else "cały uprawniony personel ma pełne obłożenie"
            )
            if old_sid is not None:
                by_info = preempted_by.get(pid)
                evict_reason = (
                    f"zwolniono miejsce u {old_sid} dla pilniejszego pacjenta {by_info[0]} ({by_info[1].value})"
                    if by_info
                    else reason
                )
                unassigned_preempted.append(
                    {
                        "patient_id": p.id,
                        "label": p.label or p.description or p.id,
                        "triage_color": color.value,
                        "required_competency": req,
                        "previous_staff_id": old_sid,
                        "reason": evict_reason,
                    }
                )
                warnings.append(f"[PREEMPT] {p.id} ({color.value}): {evict_reason} -> status 'waiting'")

            self_care_ok = color in (TriageColor.GREEN, TriageColor.YELLOW)
            waiting.append(
                {
                    "patient_id": p.id,
                    "label": p.label or p.description or p.id,
                    "triage_color": color.value,
                    "required_competency": req,
                    "status": PatientStatus.WAITING.value,
                    "reason": reason,
                    "self_care_eligible": self_care_ok,
                }
            )
            shortage_counts[(color, req)] = shortage_counts.get((color, req), 0) + 1

    for (color, req), count in sorted(shortage_counts.items(), key=lambda x: (TRIAGE_ORDER[x[0][0]], x[0][1])):
        prefix = "[!!!] ALARM" if color is TriageColor.RED else "[!!!]"
        warnings.append(
            f"{prefix} brak wolnego specjalisty ({req}) dla {count} pacjentów ({color.value}) -> oczekuje"
        )

    staff_load = [
        {
            "staff_id": s.id,
            "name": s.name,
            "role": s.role,
            "current_load": _sim_load(s.id),
            "max_load": s.max_load,
            "fatigue": s.fatigue,
            "score": s.fatigue + 2 * _sim_load(s.id),
        }
        for s in on_duty_staff
    ]

    self_care_ids = [w["patient_id"] for w in waiting if w["self_care_eligible"]]

    return {
        "triage_algorithm": TRIAGE_ALGORITHM,
        "assignments": assignments,
        "unassigned_preempted": unassigned_preempted,
        "unchanged_assignments": unchanged_count,
        "waiting": waiting,
        "self_care_patient_ids": self_care_ids,
        "staff_load": staff_load,
        "warnings": warnings,
    }


def _save_proposals(
    con: sqlite3.Connection,
    plan: dict[str, Any],
    actor: str,
    patient_ids: list[str] | None = None,
) -> None:
    """Save proposed specialist changes in patients.proposal['specialist'] without touching supplies."""
    proposed_by_pid: dict[str, dict[str, Any]] = {}
    for a in plan["assignments"]:
        proposed_by_pid[a["patient_id"]] = {
            "action": "assign",
            "staff_id": a["staff_id"],
            "staff_name": a["staff_name"],
            "staff_role": a["staff_role"],
            "required_competency": a["required_competency"],
            "reassigned_from": a["reassigned_from"],
        }
    for u in plan["unassigned_preempted"]:
        proposed_by_pid[u["patient_id"]] = {
            "action": "unassign",
            "staff_id": None,
            "previous_staff_id": u["previous_staff_id"],
            "reason": u["reason"],
        }

    with con:
        if patient_ids is None:
            rows = con.execute("SELECT id, proposal FROM patients WHERE proposal IS NOT NULL").fetchall()
        else:
            target_ids = sorted(set(patient_ids) | set(proposed_by_pid))
            rows = (
                con.execute(
                    f"SELECT id, proposal FROM patients WHERE id IN ({','.join('?' * len(target_ids))})",
                    target_ids,
                ).fetchall()
                if target_ids
                else []
            )

        existing_props = {r["id"]: r["proposal"] for r in rows}
        for pid in set(existing_props) | set(proposed_by_pid):
            raw_prop = existing_props.get(pid)
            prop = json.loads(raw_prop) if raw_prop else {}
            new_spec = proposed_by_pid.get(pid)
            if new_spec is not None:
                prop["specialist"] = new_spec
            elif "specialist" in prop:
                prop.pop("specialist", None)
            else:
                continue

            prop_json = json.dumps(prop, ensure_ascii=False) if prop else None
            con.execute(
                "UPDATE patients SET proposal = ?, updated_at = datetime('now','localtime') WHERE id = ?",
                (prop_json, pid),
            )

        _db.audit(
            con,
            actor,
            "specialists.propose",
            {
                "assignments": [
                    {"patient": a["patient_id"], "staff": a["staff_id"]} for a in plan["assignments"]
                ],
                "unassigned": [u["patient_id"] for u in plan["unassigned_preempted"]],
                "waiting": [w["patient_id"] for w in plan["waiting"]],
                "warnings": plan["warnings"],
            },
        )


def _backup_before_write(con: sqlite3.Connection) -> str | None:
    """Create a SQLite backup before mutating staff/patients (skips :memory: DBs)."""
    db_row = con.execute("PRAGMA database_list").fetchone()
    db_file = db_row[2] if db_row and len(db_row) > 2 else ""
    if not db_file:
        return None

    version = con.execute("PRAGMA user_version").fetchone()[0]
    src_path = Path(db_file).resolve()
    if src_path == _db.DB_PATH.resolve():
        return str(_db._backup(con, version))

    backup_dir = src_path.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = backup_dir / f"medic_v{version}_{stamp}.db"
    dst = sqlite3.connect(target)
    try:
        con.backup(dst)
    finally:
        dst.close()
    return str(target)


def staff_units_db(con: sqlite3.Connection, staff_id: str) -> int:
    """Zajęte jednostki pojemności osoby wg bazy (aktywni pacjenci z assigned_staff_id)."""
    rows = con.execute(
        "SELECT triage_color FROM patients WHERE assigned_staff_id = ? AND status NOT IN (?, ?)",
        (staff_id, PatientStatus.EVACUATED.value, PatientStatus.DECEASED.value),
    ).fetchall()
    units = 0
    for r in rows:
        try:
            units += COLOR_UNITS.get(TriageColor(str(r[0]).upper()), UNTRIAGED_UNITS) if r[0] else UNTRIAGED_UNITS
        except ValueError:
            units += UNTRIAGED_UNITS
    return units


def capacity_violation(con: sqlite3.Connection, staff_id: str) -> str | None:
    """Opis naruszenia limitu (pojemność 6 jednostek, max_load, dyżur) albo None, gdy wszystko w normie."""
    st = con.execute("SELECT name, on_duty, max_load FROM staff WHERE id = ?", (staff_id,)).fetchone()
    if st is None:
        return f"nie ma personelu {staff_id}"
    if not st["on_duty"]:
        return f"{st['name']} nie jest na dyżurze"
    units = staff_units_db(con, staff_id)
    if units > CAPACITY_UNITS:
        return f"{st['name']} miałby obłożenie {round(100 * units / CAPACITY_UNITS)}% (limit 100%)"
    count = con.execute(
        "SELECT COUNT(*) FROM patients WHERE assigned_staff_id = ? AND status NOT IN (?, ?)",
        (staff_id, PatientStatus.EVACUATED.value, PatientStatus.DECEASED.value),
    ).fetchone()[0]
    if count > max(1, st["max_load"] or CAPACITY_UNITS):
        return f"{st['name']} miałby {count} pacjentów (limit {st['max_load']})"
    return None


# ---------------------------------------------------------------------------
# Commit (after operator approval via session/request_permission)
# ---------------------------------------------------------------------------
def apply_assignments(
    plan: dict[str, Any],
    con: sqlite3.Connection | None = None,
    actor: str = "operator",
) -> str | None:
    """
    Commit approved specialist assignments in one atomic SQLite transaction after backup.
    Frees preempted/reassigned slots first so capacity swaps on full staff succeed cleanly.
    Raises ValueError (rolling back everything) if patient/staff state changed concurrently.
    """
    assignments = plan.get("assignments", [])
    unassigned = plan.get("unassigned_preempted", [])
    has_changes = bool(assignments or unassigned)

    with _connection(con) as c:
        backup = _backup_before_write(c) if has_changes else None
        if not has_changes:
            return None

        with c:  # single atomic transaction
            # Krok 1: zweryfikuj stan pacjentów i zwolnij dotychczasowe sloty (wywłaszczenia + przeniesienia)
            current_proposals: dict[str, str | None] = {}

            for u in unassigned:
                pid = u["patient_id"]
                expected_prev = u["previous_staff_id"]
                row = c.execute(
                    "SELECT assigned_staff_id, proposal FROM patients WHERE id = ?", (pid,)
                ).fetchone()
                if row is None:
                    raise ValueError(f"Nie ma pacjenta {pid}")
                if row["assigned_staff_id"] != expected_prev:
                    raise ValueError(
                        f"Stan pacjenta {pid} zmienił się (oczekiwano {expected_prev}, jest {row['assigned_staff_id']})"
                    )
                current_proposals[pid] = row["proposal"]
                if expected_prev:
                    c.execute(
                        "UPDATE staff SET current_load = MAX(current_load - 1, 0), "
                        "updated_at = datetime('now','localtime') WHERE id = ?",
                        (expected_prev,),
                    )

            for a in assignments:
                pid = a["patient_id"]
                expected_prev = a.get("reassigned_from")
                row = c.execute(
                    "SELECT assigned_staff_id, proposal FROM patients WHERE id = ?", (pid,)
                ).fetchone()
                if row is None:
                    raise ValueError(f"Nie ma pacjenta {pid}")
                if row["assigned_staff_id"] != expected_prev:
                    raise ValueError(
                        f"Stan pacjenta {pid} zmienił się (oczekiwano {expected_prev}, jest {row['assigned_staff_id']})"
                    )
                current_proposals[pid] = row["proposal"]
                if expected_prev:
                    c.execute(
                        "UPDATE staff SET current_load = MAX(current_load - 1, 0), "
                        "updated_at = datetime('now','localtime') WHERE id = ?",
                        (expected_prev,),
                    )

            # Krok 2: zapisz wywłaszczonych / zwolnionych pacjentów i wyczyść ich proposal['specialist']
            for u in unassigned:
                pid = u["patient_id"]
                target_status = u.get("target_status") or PatientStatus.WAITING.value
                prop = json.loads(current_proposals[pid]) if current_proposals[pid] else {}
                prop.pop("specialist", None)
                prop_json = json.dumps(prop, ensure_ascii=False) if prop else None
                c.execute(
                    "UPDATE patients SET assigned_staff_id = NULL, status = ?, proposal = ?, "
                    "updated_at = datetime('now','localtime') WHERE id = ?",
                    (target_status, prop_json, pid),
                )
                _db.audit(
                    c,
                    actor,
                    "patient.unassign",
                    {
                        "patient": pid,
                        "previous_staff": u["previous_staff_id"],
                        "reason": u["reason"],
                        "backup": backup,
                    },
                )

            # Krok 3: przydziel nowych specjalistów (z kontrolą on_duty) + audyt 'patient.assign'.
            # Limit obciążenia sprawdza plan (_plan): 1 CZERWONY / 2 ŻÓŁTYCH / 3 ZIELONYCH na osobę,
            # więc current_load (liczba pacjentów) może przekroczyć max_load przy lekkich przypadkach.
            for a in assignments:
                pid = a["patient_id"]
                sid = a["staff_id"]
                cur = c.execute(
                    "UPDATE staff SET current_load = current_load + 1, "
                    "updated_at = datetime('now','localtime') "
                    "WHERE id = ? AND on_duty = 1",
                    (sid,),
                )
                if cur.rowcount == 0:
                    raise ValueError(f"Personel {sid} nie jest dostępny (poza dyżurem)")

                prop = json.loads(current_proposals[pid]) if current_proposals[pid] else {}
                prop.pop("specialist", None)
                prop_json = json.dumps(prop, ensure_ascii=False) if prop else None
                c.execute(
                    "UPDATE patients SET assigned_staff_id = ?, status = ?, proposal = ?, "
                    "updated_at = datetime('now','localtime') WHERE id = ?",
                    (sid, PatientStatus.ASSIGNED.value, prop_json, pid),
                )
                _db.audit(
                    c,
                    actor,
                    "patient.assign",
                    {"patient": pid, "staff": sid, "backup": backup},
                )

            # Krok 4: twarda kontrola po zapisie - jeśli ktokolwiek byłby przeładowany
            # (np. stan bazy zmienił się od propozycji), cała transakcja jest wycofywana.
            for sid in sorted({a["staff_id"] for a in assignments}):
                problem = capacity_violation(c, sid)
                if problem:
                    raise ValueError(f"Przydział odrzucony: {problem}. Uruchom assign_specialists ponownie.")

    return backup


# ---------------------------------------------------------------------------
# Tool entry points
# ---------------------------------------------------------------------------
def assign_specialists(
    patient_ids: list[str] | None = None,
    dry_run: bool = True,
    preempt: bool = True,
    con: sqlite3.Connection | None = None,
    actor: str = "agent",
) -> dict[str, Any]:
    """dry_run=True: plan + save patients.proposal['specialist']. dry_run=False: backup + apply."""
    with _connection(con) as c:
        plan = _plan(c, patient_ids=patient_ids, preempt=preempt)
        result: dict[str, Any] = {"ok": True, "dry_run": dry_run, "backup_path": None, **plan}
        if dry_run:
            _save_proposals(c, plan, actor, patient_ids=patient_ids)
        else:
            commit_actor = "operator" if actor == "agent" else actor
            result["backup_path"] = apply_assignments(plan, c, actor=commit_actor)
        return result


def handle(
    args: dict[str, Any] | None = None,
    *,
    con: sqlite3.Connection | None = None,
    dry_run: bool = True,
    actor: str = "agent",
) -> dict[str, Any]:
    """LLM-facing handler compatible with medic/tools/register.py conventions."""
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return {"ok": False, "error": "Argumenty muszą być obiektem JSON."}

    cleaned = dict(args)
    cleaned.pop("reason", None)
    raw_pids = cleaned.get("patient_ids")
    if isinstance(raw_pids, str):
        if raw_pids.strip().lower() in UNKNOWN_WORDS:
            cleaned["patient_ids"] = None
        else:
            cleaned["patient_ids"] = [p.strip() for p in raw_pids.split(",") if p.strip()]
    elif isinstance(raw_pids, list):
        filtered = [str(p).strip() for p in raw_pids if str(p).strip().lower() not in UNKNOWN_WORDS]
        cleaned["patient_ids"] = filtered or None

    try:
        parsed = AssignSpecialistsArgs(**{k: v for k, v in cleaned.items() if k in AssignSpecialistsArgs.model_fields})
    except ValidationError as err:
        parts = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in err.errors()]
        return {"ok": False, "error": "Błędne pola: " + "; ".join(parts)}

    return assign_specialists(
        patient_ids=parsed.patient_ids,
        dry_run=dry_run,
        con=con,
        actor=actor,
    )
