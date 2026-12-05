"""
Narzędzie assign_specialists (tool nr 3) — warstwa dla agenta.
Logika: medic/logic/assignment.py, dopasowanie ról: medic/logic/capabilities.py.

Zwraca tekst dla operatora + listę propozycji. Przydział wykonuje się dopiero po zgodzie
operatora (ACP session/request_permission) przez accept(con, patient_id).
"""
from __future__ import annotations

from medic.db.models import AssignSpecialistsArgs
from medic.logic.assignment import apply_proposal, plan_assignments

NAME = "assign_specialists"
ARGS = AssignSpecialistsArgs


def _who(x: dict) -> str:
    return f"{x.get('patient_name') or 'NN'} ({x['patient_id']})"


def run(args: AssignSpecialistsArgs, con) -> dict:
    from medic.db.db import patient_display, resolve_patient
    ids, notes = None, []
    if args.patients:                       # pacjenci podani po nazwisku / opisie / ID
        ids = []
        for q in args.patients:
            p, cands = resolve_patient(con, q)
            if p:
                ids.append(p.id)
            elif cands:
                notes.append(f"'{q}' — kilku pasujących, doprecyzuj: "
                             + ", ".join(patient_display(c) for c in cands))
            else:
                notes.append(f"'{q}' — nie ma takiego pacjenta")
    result = plan_assignments(con, ids)
    lines = [result["summary"], *notes, ""]
    for a in result["assigned"]:
        lines.append(f"• {_who(a)} [{a['color']}] → {a['staff_name']} — {a['why']}")
        if a["qr_png"]:
            lines.append(f"  kod QR dla specjalisty: {a['qr_png']}")
    for w in result["waiting"]:
        lines.append(f"• {_who(w)} [{w['color']}] → czeka, samopomoc: {w['level']}")
        if w["qr_png"]:
            lines.append(f"  kod QR dla pacjenta: {w['qr_png']}")
    for s in result["skipped"]:
        lines.append(f"• {_who(s)} — {s['reason']}")
    lines.append("")
    lines.append("Przydziały wymagają akceptacji operatora.")
    return {"text": "\n".join(lines), **result}


def accept(con, patient: str, actor: str = "operator") -> dict:
    """Zatwierdza propozycję przydziału; pacjent po nazwisku albo ID."""
    from medic.db.db import resolve_patient
    p, cands = resolve_patient(con, patient)
    if p is None:
        raise ValueError(f"Nie znaleziono jednoznacznie pacjenta '{patient}' ({len(cands)} pasujących)")
    return apply_proposal(con, p.id, actor)
