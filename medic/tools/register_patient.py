"""
Narzędzie register_patient (tool nr 1) — warstwa dla agenta.

Kolejność: argumenty od LLM (RegisterPatientArgs) → karta (medic/logic/card.py: SALT, komórki macierzy,
ICD-10, kompetencja) → zapis w bazie → OD RAZU kod QR z instrukcją dla pacjenta (samopomoc + czerwone flagi).
Po przydziale (assign_specialists) powstaje osobny kod dla specjalisty.
"""
from __future__ import annotations

from medic.db.db import find_patients, next_patient_id, patient_display, save_patient
from medic.db.models import RegisterPatientArgs
from medic.db.db import get_cell
from medic.logic.card import build_card
from medic.logic.qr_card import qr_for_patient

NAME = "register_patient"
ARGS = RegisterPatientArgs

FIELD_QUESTIONS = {
    "can_walk": "Czy poszkodowany chodzi o własnych siłach?",
    "breathing": "Czy oddycha samodzielnie?",
    "breathing_after_airway": "Czy zaczął oddychać po udrożnieniu dróg oddechowych?",
    "resp_rate": "Ile oddechów na minutę?",
    "perfusion": "Czy wyczuwalne jest tętno na nadgarstku (albo nawrót kapilarny ≤ 2 s)?",
    "mental_status": "Czy reaguje na głos i wykonuje proste polecenia (AVPU)?",
    "injury_types": "Jakie ma obrażenia?",
}


def run(args: RegisterPatientArgs, con, patient_id: str | None = None) -> dict:
    same_name = [p for p in find_patients(con, args.name, active_only=True)
                 if args.name and p.name and p.name.lower() == args.name.lower()] if args.name else []
    patient, missing = build_card(args, patient_id or next_patient_id(con),
                              cell_lookup=lambda region, nature: get_cell(con, region, nature))
    save_patient(con, patient)
    qr_text, qr_png = qr_for_patient(con, patient.id, "patient")

    lines = [f"Zarejestrowano {patient_display(patient)}: {patient.triage_color or 'NIEOCENIONY'}"
             + (f" (ewakuacja: {patient.evac_priority})" if patient.evac_priority else "")]
    if patient.triage_reason:
        lines.append(f"Uzasadnienie: {patient.triage_reason}")
    if patient.icd10:
        lines.append(f"ICD-10: {', '.join(patient.icd10)}")
    if patient.required_role:
        lines.append(f"Wymagana kompetencja: {patient.required_role}")
    if same_name:
        lines.append("Uwaga: w rejestrze jest już aktywny pacjent o tym nazwisku: "
                     + ", ".join(patient_display(p) for p in same_name) + " — czy to ta sama osoba?")
    if not patient.name:
        lines.append("Brak imienia i nazwiska — zapytaj o nie, jeśli to możliwe (personel szuka pacjentów po nazwisku).")
    if missing:
        lines.append("Brakuje danych do triażu — dopytaj:")
        lines += [f"  - {FIELD_QUESTIONS.get(m, m)}" for m in missing]
    lines.append(f"Kod QR dla pacjenta: {qr_png}" if qr_png else "Kod QR: brak biblioteki segno (treść poniżej)")
    return {"text": "\n".join(lines), "patient_id": patient.id, "patient_name": patient.name,
            "triage_color": patient.triage_color,
            "missing": missing, "qr_text": qr_text, "qr_png": str(qr_png) if qr_png else None}
