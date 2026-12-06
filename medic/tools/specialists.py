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
      * dobór personelu na służbie (on_duty = 1, current_load < max_load) z wymaganą kompetencją
        minimalizujący wskaźnik obciążenia z db.available_staff(): fatigue + 2 * current_load;
      * wywłaszczanie priorytetowe (preempt=True): gdy dla nowego pacjenta o wyższym priorytecie
        (np. RED) brakuje wolnego specjalisty, przejmuje on slot od już przypisanego pacjenta
        o niższym priorytecie (np. GREEN), który trafia do ponownego przydziału lub kolejki
        oczekujących (self_care_procedure);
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
    return (staff.fatigue + 2 * sim_load, sim_load, len(staff.competencies), staff.id)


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
            if cur_staff is not None and cur_staff.on_duty and staff_matches_requirement(cur_staff, req):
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

    def _queue_sort_key(pid: str) -> tuple[int, str, str]:
        pt = patient_by_id[pid]
        return (TRIAGE_ORDER[color_of[pid]], pt.created_at or "", pt.id)

    queue_ids.sort(key=_queue_sort_key)

    preempted_by: dict[str, tuple[str, TriageColor]] = {}
    unmatched_ids: list[str] = []

    idx = 0
    while idx < len(queue_ids):
        pid = queue_ids[idx]
        idx += 1
        p_color = color_of[pid]
        req = req_of[pid]

        matching_on_duty = [s for s in on_duty_staff if staff_matches_requirement(s, req)]
        free_candidates = [s for s in matching_on_duty if _sim_load(s.id) < s.max_load]

        if free_candidates:
            chosen = min(free_candidates, key=lambda s: _staff_score(s, _sim_load(s.id), p_color))
            held_by_staff[chosen.id].add(pid)
            sim_assigned_to[pid] = chosen.id
            continue

        # Brak wolnych miejsc — sprawdź, czy można wywłaszczyć pacjenta o niższym priorytecie
        evicted_pair: tuple[Staff, str] | None = None
        if preempt and matching_on_duty:
            candidates_to_evict: list[tuple[tuple[int, tuple[int, int, int, str]], Staff, str]] = []
            for s in matching_on_duty:
                for inc_id in held_by_staff[s.id]:
                    inc_color = color_of.get(inc_id)
                    if inc_color is None:
                        continue
                    # Wywłaszczamy wyłącznie ściśle niższy priorytet (np. GREEN/YELLOW dla RED, GREEN dla YELLOW)
                    if TRIAGE_ORDER[inc_color] > TRIAGE_ORDER[p_color]:
                        candidates_to_evict.append(
                            ((-TRIAGE_ORDER[inc_color], _staff_score(s, _sim_load(s.id) - 1, p_color)), s, inc_id)
                        )
            if candidates_to_evict:
                # Najniższy priorytet wywłaszczanego (GREEN -> -2 < YELLOW -> -1),
                # najmniej obciążony specjalista, a przy remisie najpóźniej zarejestrowany pacjent (zachowanie FIFO)
                candidates_to_evict.sort(
                    key=lambda item: item[0],
                )
                best_key = candidates_to_evict[0][0]
                tied = [item for item in candidates_to_evict if item[0] == best_key]
                _, chosen_staff, victim_id = max(
                    tied,
                    key=lambda item: (patient_by_id[item[2]].created_at or "", item[2]),
                )
                evicted_pair = (chosen_staff, victim_id)

        if evicted_pair is not None:
            chosen_staff, victim_id = evicted_pair
            held_by_staff[chosen_staff.id].remove(victim_id)
            sim_assigned_to[victim_id] = None
            held_by_staff[chosen_staff.id].add(pid)
            sim_assigned_to[pid] = chosen_staff.id
            preempted_by[victim_id] = (pid, p_color)
            # Wywłaszczony pacjent wraca do kolejki — może trafić do innego wolnego medyka (np. z tccc)
            queue_ids.append(victim_id)
            queue_ids[idx:] = sorted(queue_ids[idx:], key=_queue_sort_key)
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
                if s.id != cur_sid and staff_matches_requirement(s, req) and _sim_load(s.id) < s.max_load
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

            has_any_capable = any(staff_matches_requirement(s, req) for s in on_duty_staff)
            reason = (
                f"brak personelu na dyżurze z kompetencją '{req}'"
                if not has_any_capable
                else f"brak wolnych miejsc u personelu z kompetencją '{req}'"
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

            # Krok 3: przydziel nowych specjalistów (z kontrolą on_duty i max_load) + audyt 'patient.assign'
            for a in assignments:
                pid = a["patient_id"]
                sid = a["staff_id"]
                cur = c.execute(
                    "UPDATE staff SET current_load = current_load + 1, "
                    "updated_at = datetime('now','localtime') "
                    "WHERE id = ? AND on_duty = 1 AND current_load < max_load",
                    (sid,),
                )
                if cur.rowcount == 0:
                    raise ValueError(
                        f"Personel {sid} nie jest dostępny lub przekroczył limit obciążenia (max_load)"
                    )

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
