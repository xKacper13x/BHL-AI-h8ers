"""
assign_specialists — kto trafia do kogo.

Algorytm:
  1. Pacjenci bez opieki (status waiting, bez assigned_staff_id), kolejność: RED → nieocenieni →
     YELLOW → GREEN (TRIAGE_ORDER), a w tym samym kolorze — kto dłużej czeka (created_at).
     BLACK nie dostaje przydziału.
  2. Każdy do najlepiej pasującej osoby (capabilities.candidates): rola pokrywa wszystkie
     obrażenia i stany, osoba ma wymaganą kompetencję, wolne miejsce; najmniej obciążona,
     najmniej zmęczona, bez marnowania wyżej wykwalifikowanych.
  3. Kto się nie zmieści → zostaje "waiting" z planem samopomocy (dla self_care_procedure).
  4. Dla każdego przydziału kod QR dla specjalisty, dla każdego czekającego — kod QR dla pacjenta.

Wynik to PROPOZYCJA zapisana w patients.proposal. Przydział (assigned_staff_id, status 'assigned',
obciążenie personelu) wykonuje dopiero apply_proposal() po zgodzie operatora (warstwa ACP).

    from medic.logic.assignment import plan_assignments, apply_proposal
    result = plan_assignments(con)          # propozycje + kody QR
    apply_proposal(con, "P-0003")           # po akceptacji w IDE
"""
from __future__ import annotations

import json

from medic.constants import TRIAGE_ORDER, PatientStatus, TriageColor
from medic.logic.capabilities import candidates, load_roles
from medic.logic.qr_card import file_stem, patient_text, save_qr, specialist_text
from medic.logic.self_care import self_care_plan


def _queue_key(p):
    color = p.triage_color
    order = TRIAGE_ORDER[TriageColor(color)] if color else 0.5   # nieoceniony zaraz po RED
    return (order, p.created_at or "")


def plan_assignments(con, patient_ids: list[str] | None = None, make_qr: bool = True) -> dict:
    from medic.db.db import list_patients
    roles = load_roles(con)
    extra_load: dict[str, int] = {}
    assigned, waiting, skipped = [], [], []

    queue = [p for p in list_patients(con)
             if p.status == PatientStatus.WAITING.value and not p.assigned_staff_id
             and (patient_ids is None or p.id in patient_ids)]
    for p in sorted(queue, key=_queue_key):
        if p.triage_color == TriageColor.BLACK.value:
            skipped.append({"patient_id": p.id, "patient_name": p.name or p.label,
                            "reason": "BLACK — bez przydziału"})
            continue

        cands = candidates(con, p, roles, extra_load)
        if cands:
            best = cands[0]
            staff, role = best["staff"], best["role"]
            extra_load[staff.id] = extra_load.get(staff.id, 0) + 1
            text = specialist_text(p, staff, con, role.name_pl)
            qr = save_qr(text, f"{file_stem(p)}_dla_{staff.id}") if make_qr else None
            proposal = {"type": "assign", "staff_id": staff.id, "staff_name": staff.name,
                        "role": role.id, "why": best["why"],
                        "alternatives": [c["staff"].id for c in cands[1:3]],
                        "qr_text": text, "qr_png": str(qr) if qr else None}
            assigned.append({"patient_id": p.id, "patient_name": p.name or p.label, "color": p.triage_color,
                             **proposal})
        else:
            plan = self_care_plan(p)
            text = patient_text(p, plan)
            qr = save_qr(text, f"{file_stem(p)}_pacjent") if make_qr else None
            proposal = {"type": "self_care", "level": plan["level"], "actions": plan["actions"],
                        "red_flags": plan["red_flags"], "sources": plan["sources"],
                        "reason": "brak wolnej osoby z odpowiednimi kompetencjami",
                        "qr_text": text, "qr_png": str(qr) if qr else None}
            waiting.append({"patient_id": p.id, "patient_name": p.name or p.label, "color": p.triage_color,
                            **proposal})
        with con:
            con.execute("UPDATE patients SET proposal = ?, updated_at = datetime('now','localtime') "
                        "WHERE id = ?", (json.dumps(proposal, ensure_ascii=False), p.id))

    summary = (f"Propozycje: {len(assigned)} przydziałów, {len(waiting)} czeka "
               f"(samopomoc), {len(skipped)} bez przydziału.")
    if waiting and any(w["color"] == TriageColor.RED.value for w in waiting):
        summary += " [!!!] Są pacjenci RED bez wolnego specjalisty."
    return {"assigned": assigned, "waiting": waiting, "skipped": skipped, "summary": summary}


def apply_proposal(con, patient_id: str, actor: str = "operator") -> dict:
    """Wykonuje zatwierdzoną propozycję przydziału (po zgodzie operatora)."""
    from medic.db.db import assign_patient, audit
    row = con.execute("SELECT proposal FROM patients WHERE id = ?", (patient_id,)).fetchone()
    if not row or not row["proposal"]:
        raise ValueError(f"Brak propozycji dla {patient_id}")
    prop = json.loads(row["proposal"])
    if prop["type"] != "assign":
        raise ValueError(f"Propozycja dla {patient_id} to samopomoc, nie przydział")
    from medic.tools.specialists import capacity_violation
    assign_patient(con, patient_id, prop["staff_id"], actor=actor)
    problem = capacity_violation(con, prop["staff_id"])
    if problem:   # twardy limit: cofnij przydział, nigdy nie przeładowujemy personelu
        with con:
            con.execute("UPDATE patients SET assigned_staff_id = NULL, status = ? WHERE id = ?",
                        (PatientStatus.WAITING.value, patient_id))
            con.execute("UPDATE staff SET current_load = MAX(current_load - 1, 0) WHERE id = ?",
                        (prop["staff_id"],))
            audit(con, actor, "patient.unassign", {"patient": patient_id, "reason": problem})
        raise ValueError(f"Przydział odrzucony: {problem}")
    with con:
        con.execute("UPDATE patients SET proposal = NULL WHERE id = ?", (patient_id,))
        audit(con, actor, "proposal.accept", {"patient": patient_id, "staff": prop["staff_id"]})
    return prop
