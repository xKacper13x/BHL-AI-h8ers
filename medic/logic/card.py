"""
Uzupełnianie karty pacjenta przez KOD (nie LLM) — część register_patient.

    from medic.logic.card import build_card
    patient, missing = build_card(args, patient_id, con)

Co robi:
  1. Przepisuje pola wypełnione przez LLM (RegisterPatientArgs) do karty Patient.
  2. Każde obrażenie przypina do komórki macierzy (region:nature) → cell_id + kody ICD-10.
  3. Dokleja do injury_tags rodzaje urazów z obrażeń (żeby allocate_supplies widział wszystko).
  4. Liczy START → triage_color, triage_reason, evac_priority (albo zwraca brakujące pola).
  5. Podnosi kolor, gdy obrażenie / stan jest krytyczny mimo "łagodnego" START
     (np. krwotok masywny u chodzącego) — i zapisuje to w triage_reason.
  6. Wyznacza required_role (kompetencję z seed.json) z najcięższej komórki i stanów.
"""
from __future__ import annotations

from datetime import datetime

from medic.db.models import Injury, Patient, RegisterPatientArgs, Treatment
from medic.logic.injury_cells import get_cell as get_cell_from_json
from medic.logic.start_triage import EVAC_PRIORITY, start_triage

SEVERITY_RANK = {"lekki": 1, "umiarkowany": 2, "ciężki": 3, "krytyczny": 4}
COLOR_RANK = {"unknown": 0, "green": 1, "yellow": 2, "red": 3, "black": 4}

# Stany, które same z siebie wymagają konkretnej kompetencji (kolejność = priorytet)
CONDITION_ROLE = [
    ("tension_pneumothorax", "chest_decompression"),
    ("airway_burn_smoke", "airway_advanced"),
    ("anaphylaxis", "drug_admin"),
    ("hemorrhagic_shock", "iv_access"),
    ("traumatic_brain_injury", "triage"),
]
# Stany krytyczne — wymuszają co najmniej czerwony
CRITICAL_CONDITIONS = {"hemorrhagic_shock", "tension_pneumothorax", "anaphylaxis",
                       "heat_stroke", "airway_burn_smoke", "carbon_monoxide"}


def _cell(region, nature, con=None):
    if con is not None:
        from medic.db.db import get_cell
        c = get_cell(con, region, nature)
        if c:
            return c
    return get_cell_from_json(region, nature)


def build_card(args: RegisterPatientArgs, patient_id: str, con=None,
               existing: Patient | None = None) -> tuple[Patient, list[str]]:
    now = datetime.now().isoformat(timespec="seconds")

    # 1-2. obrażenia → komórki macierzy
    injuries, worst_cell, worst_rank = [], None, 0
    for inj in args.injuries:
        d = inj.model_dump()
        cell = _cell(d.get("region"), d["nature"], con)
        if cell:
            d["cell_id"] = cell["id"]
            d["icd10"] = cell["icd10_categories"]
            sev = d.get("severity") or cell["default_severity"]
            d["severity"] = sev
            if SEVERITY_RANK.get(sev, 0) > worst_rank:
                worst_rank, worst_cell = SEVERITY_RANK[sev], cell
        injuries.append(Injury(**d))

    # 3. tagi: stany od LLM + rodzaje z obrażeń
    tags = list(dict.fromkeys(list(args.injury_tags) + [i.nature for i in injuries]))

    # 4. START
    vitals = args.model_dump(include={"age", "can_walk", "breathing", "breathing_after_airway",
                                      "resp_rate", "perfusion", "mental_status"})
    tri = start_triage(vitals)
    color = tri["color"] or "unknown"
    reason = list(tri["path"])

    # 5. podniesienie koloru przy krytycznych obrażeniach/stanach
    if color not in ("black",):
        crit = []
        if args.severe_bleeding:
            crit.append("krwotok zagrażający życiu")
        if worst_rank >= SEVERITY_RANK["krytyczny"] and worst_cell:
            crit.append(f"obrażenie krytyczne: {worst_cell['name_pl']}")
        crit += [f"stan: {t}" for t in args.injury_tags if t in CRITICAL_CONDITIONS]
        if crit and COLOR_RANK[color] < COLOR_RANK["red"]:
            reason.append(f"podniesiono do czerwonego ({'; '.join(crit)})")
            color = "red"
    reason += tri["warnings"]

    # 6. wymagana kompetencja
    role = next((r for c, r in CONDITION_ROLE if c in args.injury_tags), None)
    if role is None and worst_cell:
        role = worst_cell["required_competency"]

    treatments = [Treatment(time=now, action=t) for t in args.treatment_given]

    base = existing.model_dump() if existing else {}
    base.update(
        id=patient_id,
        raw_report=args.raw_report, description=args.description, label=args.label,
        mechanism=args.mechanism, age=args.age,
        injuries=[i.model_dump() for i in injuries], injury_tags=tags,
        treatment_given=(base.get("treatment_given") or []) + [t.model_dump() for t in treatments],
        can_walk=args.can_walk, breathing=args.breathing, resp_rate=args.resp_rate,
        perfusion=args.perfusion, mental_status=args.mental_status,
        severe_bleeding=args.severe_bleeding, bleeding_site=args.bleeding_site,
        tourniquet_time=args.tourniquet_time, location=args.location,
        triage_color=color,
        triage_reason="; ".join(reason) if reason else None,
        evac_priority=EVAC_PRIORITY.get(color),
        required_role=role,
        reassessed_at=now if existing else None,
    )
    return Patient(**base), tri["missing"]
