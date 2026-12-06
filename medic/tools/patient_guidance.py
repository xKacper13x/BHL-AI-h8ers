"""
Narzędzie patient_guidance — "co zrobić z pacjentem".

Agent wywołuje je przy pytaniach o konkretnego pacjenta — przede wszystkim po nazwisku
("co zrobić z Kowalskim", "instrukcje dla Anny Nowak", "daj QR dla tego w niebieskiej kurtce"), ewentualnie po ID.
Przy kilku pasujących osobach zwraca listę do wyboru zamiast zgadywać. Zwraca instrukcje z AKTUALNEJ karty i od razu generuje świeży kod QR:
  - dla personelu: profil, działania wg najcięższych obrażeń, czerwone flagi,
  - dla czekającego pacjenta: samopomoc (self / bridge / none) i kiedy wołać personel,
  - dla pacjenta z przydziałem: ta sama samopomoc, ale ze statusem "przypisano: <osoba>".
Instrukcje pochodzą z data/injury_cells.json i data/conditions.json (źródła w polu "sources").
"""
from __future__ import annotations

from medic.db.db import patient_display, resolve_patient
from medic.db.models import PatientGuidanceArgs
from medic.logic.qr_card import MAX_CHARS, _make, qr_for_patient
from medic.logic.self_care import self_care_plan

NAME = "patient_guidance"
ARGS = PatientGuidanceArgs

WAITING_PHRASE = "czekasz na personel"


def _staff_label(con, staff_id: str) -> str:
    row = con.execute("SELECT name, role FROM staff WHERE id = ?", (staff_id,)).fetchone()
    return f"{row[0]} ({row[1]})" if row else staff_id


def _proposed_or_assigned_staff_id(p) -> str | None:
    prop = p.proposal if isinstance(p.proposal, dict) else {}
    return p.assigned_staff_id or prop.get("staff_id") or (prop.get("specialist") or {}).get("staff_id")


def _mark_assigned(qr_text: str, qr_png, staff: str) -> str:
    """Pacjent ma już przydział: zamień status w treści karty i wygeneruj obrazek QR od nowa (UTF-8 ECI)."""
    new_text = qr_text.replace(WAITING_PHRASE, f"przypisano: {staff} – zostań na miejscu, personel jest w drodze")
    if len(new_text) > MAX_CHARS:
        new_text = new_text[: MAX_CHARS - 1] + "…"
    if new_text != qr_text and qr_png:
        try:
            _make(new_text).save(str(qr_png), scale=6, border=3)
        except Exception:   # noqa: BLE001 — brak segno albo błąd zapisu: zostaje zaktualizowany tekst
            pass
    return new_text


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
        audience = "specialist" if _proposed_or_assigned_staff_id(p) else "patient"
    qr_text, qr_png = qr_for_patient(con, p.id, audience)
    if audience == "patient" and p.assigned_staff_id:
        qr_text = _mark_assigned(qr_text, qr_png, _staff_label(con, p.assigned_staff_id))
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
