"""
Narzędzie patient_guidance — "co zrobić z pacjentem".

Agent wywołuje je przy pytaniach o konkretnego pacjenta — przede wszystkim po nazwisku
("co zrobić z Kowalskim", "instrukcje dla Anny Nowak", "daj QR dla tego w niebieskiej kurtce"), ewentualnie po ID.
Przy kilku pasujących osobach zwraca listę do wyboru zamiast zgadywać. Zwraca instrukcje z AKTUALNEJ karty i od razu generuje świeży kod QR:
  - dla personelu: profil, działania wg najcięższych obrażeń, czerwone flagi,
  - dla czekającego pacjenta: samopomoc (self / bridge / none) i kiedy wołać personel.
Instrukcje pochodzą z data/injury_cells.json i data/conditions.json (źródła w polu "sources").
"""
from __future__ import annotations

from medic.db.db import patient_display, resolve_patient
from medic.db.models import PatientGuidanceArgs
from medic.logic.qr_card import qr_for_patient
from medic.logic.self_care import self_care_plan

NAME = "patient_guidance"
ARGS = PatientGuidanceArgs


def run(args: PatientGuidanceArgs, con) -> dict:
    p, cands = resolve_patient(con, args.patient)
    if p is None and cands:
        lines = [f"Pasuje kilku pacjentów do '{args.patient}' — o którego chodzi?"]
        lines += [f"  - {patient_display(c)}: {c.triage_color or 'nieoceniony'}, "
                  f"{', '.join(i.type for i in c.injuries) or 'bez opisanych obrażeń'}" for c in cands]
        return {"text": "\n".join(lines), "error": "ambiguous", "candidates": [c.id for c in cands]}
    if p is None:
        return {"text": f"Nie ma w rejestrze pacjenta pasującego do '{args.patient}'.", "error": "not_found"}
    audience = args.audience
    if audience == "auto":
        audience = "specialist" if (p.assigned_staff_id or (p.proposal or {}).get("staff_id")) else "patient"
    qr_text, qr_png = qr_for_patient(con, p.id, audience)
    sources = [f"data/injury_cells.json#{i.cell_id}" for i in p.injuries if i.cell_id]
    sources += [f"data/conditions.json#{c}" for c in p.conditions]
    if audience == "patient":
        sources = self_care_plan(p)["sources"] or sources
    header = ("Instrukcje dla personelu" if audience == "specialist" else "Instrukcje dla pacjenta (samopomoc)")
    text = f"{header} — {patient_display(p)}\n\n{qr_text}\n\nKod QR: {qr_png or 'brak biblioteki segno'}"
    if sources:
        text += "\nŹródła: " + ", ".join(dict.fromkeys(sources))
    return {"text": text, "patient_id": p.id, "patient_name": p.name, "audience": audience, "qr_text": qr_text,
            "qr_png": str(qr_png) if qr_png else None, "sources": sources}
