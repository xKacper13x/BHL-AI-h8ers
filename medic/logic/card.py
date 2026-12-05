"""
Uzupełnianie karty pacjenta przez KOD (nie LLM) — część register_patient.

    from medic.logic.card import build_card
    patient, missing = build_card(args, patient_id, con)

Co robi:
  1. Przepisuje pola wypełnione przez LLM (RegisterPatientArgs) do karty Patient.
  2. Każde obrażenie (InjuryType + okolica) przypina do komórki macierzy
     → nature, cell_id, kody ICD-10, domyślny stopień.
  3. injury_tags = unikalne typy obrażeń (dla allocate_supplies / self_care_procedure).
  4. Liczy SALT → triage_color, triage_reason, evac_priority (albo zwraca brakujące pola).
     Siatka bezpieczeństwa z constants.SERIOUS_INJURIES: poważne obrażenie nigdy nie daje GREEN.
  5. Podnosi kolor do RED przy krytycznych stanach (wstrząs, odma prężna, anafilaksja...)
     albo obrażeniu oznaczonym w meldunku jako krytyczne,
     nawet jeśli SALT dał łagodniejszy wynik — i zapisuje powód w triage_reason.
  6. Wyznacza required_role (kompetencję z seed.json) ze stanów i najcięższej komórki.
"""
from __future__ import annotations

from datetime import datetime

from medic.constants import TRIAGE_ALGORITHM, TRIAGE_ORDER, TriageColor
from medic.db.models import Injury, Patient, RegisterPatientArgs, Treatment
from medic.logic.injury_cells import get_cell as get_cell_from_json, nature_for_type
from medic.logic.salt_triage import EVAC_PRIORITY, salt_triage

SEVERITY_RANK = {"lekki": 1, "umiarkowany": 2, "ciężki": 3, "krytyczny": 4}

# Stany, które same wymagają konkretnej kompetencji (kolejność = priorytet)
CONDITION_ROLE = [
    ("tension_pneumothorax", "chest_decompression"),
    ("airway_burn_smoke", "airway_advanced"),
    ("anaphylaxis", "drug_admin"),
    ("hemorrhagic_shock", "iv_access"),
    ("traumatic_brain_injury", "triage"),
]
# Stany krytyczne — wymuszają RED
CRITICAL_CONDITIONS = {"hemorrhagic_shock", "tension_pneumothorax", "anaphylaxis",
                       "heat_stroke", "airway_burn_smoke", "carbon_monoxide"}


def _cell(region, nature, con=None):
    if nature is None:
        return None
    if con is not None:
        from medic.db.db import get_cell
        c = get_cell(con, region, nature)
        if c:
            return c
    return get_cell_from_json(region, nature)


def _more_urgent(a: str | None, b: str) -> bool:
    """Czy kolor b jest pilniejszy niż a (wg TRIAGE_ORDER, BLACK pomijamy)."""
    if a is None:
        return True
    return TRIAGE_ORDER[TriageColor(b)] < TRIAGE_ORDER[TriageColor(a)]


def build_card(args: RegisterPatientArgs, patient_id: str, con=None,
               existing: Patient | None = None) -> tuple[Patient, list[str]]:
    now = datetime.now().isoformat(timespec="seconds")

    # 1-2. obrażenia → komórki macierzy
    injuries, worst_cell, worst_rank, explicit_critical = [], None, 0, []
    for inj in args.injuries:
        d = inj.model_dump()
        if d.get("severity") == "krytyczny":          # stopień podany wprost w meldunku
            explicit_critical.append(d["type"])
        nature, region = nature_for_type(d["type"], d.get("region"), bool(args.severe_bleeding))
        d["nature"], d["region"] = nature, region
        cell = _cell(region, nature, con)
        if cell:
            d["cell_id"] = cell["id"]
            d["icd10"] = cell["icd10_categories"]
            d["severity"] = d.get("severity") or cell["default_severity"]
            rank = SEVERITY_RANK.get(d["severity"], 0)
            if rank > worst_rank:
                worst_rank, worst_cell = rank, cell
        injuries.append(Injury(**d))

    # 3. injury_tags = typy obrażeń
    tags = list(dict.fromkeys(i.type for i in injuries))

    # 4. SALT
    vitals = args.model_dump(include={"age", "can_walk", "breathing", "breathing_after_airway",
                                      "resp_rate", "perfusion", "mental_status", "severe_bleeding",
                                      "bleeding_controlled", "tourniquet_time", "minor_injuries_only"})
    vitals["injury_types"] = tags
    vitals["has_conditions"] = bool(args.conditions)
    tri = salt_triage(vitals)
    color = tri["color"]
    reason = list(tri["path"])

    # 5. podniesienie do RED przy krytycznych stanach / obrażeniach
    if color != TriageColor.BLACK.value:
        # Domyślny stopień komórki NIE podnosi koloru (opanowany krwotok = YELLOW wg SALT);
        # podnoszą tylko stany krytyczne i stopień "krytyczny" podany wprost w meldunku.
        crit = [f"stan: {c}" for c in args.conditions if c in CRITICAL_CONDITIONS]
        crit += [f"obrażenie oznaczone jako krytyczne: {t}" for t in explicit_critical]
        if crit and _more_urgent(color, TriageColor.RED.value):
            reason.append(f"podniesiono do RED ({'; '.join(crit)})")
            color = TriageColor.RED.value
    reason += tri["warnings"]

    # 6. wymagana kompetencja
    role = next((r for c, r in CONDITION_ROLE if c in args.conditions), None)
    if role is None and worst_cell:
        role = worst_cell["required_competency"]

    treatments = [Treatment(time=now, action=t) for t in args.treatment_given]

    base = existing.model_dump() if existing else {}
    base.update(
        id=patient_id,
        name=args.name or base.get("name"),
        raw_report=args.raw_report, description=args.description, label=args.label,
        mechanism=args.mechanism, age=args.age,
        injuries=[i.model_dump() for i in injuries], injury_tags=tags, conditions=list(args.conditions),
        treatment_given=(base.get("treatment_given") or []) + [t.model_dump() for t in treatments],
        can_walk=args.can_walk, breathing=args.breathing, resp_rate=args.resp_rate,
        perfusion=args.perfusion, mental_status=args.mental_status,
        severe_bleeding=args.severe_bleeding, bleeding_site=args.bleeding_site,
        tourniquet_time=args.tourniquet_time, location=args.location,
        triage_color=color,
        triage_algorithm=TRIAGE_ALGORITHM,
        triage_reason="; ".join(reason) if reason else None,
        evac_priority=EVAC_PRIORITY.get(color) if color else None,
        required_role=role,
        reassessed_at=now if existing else None,
    )
    return Patient(**base), tri["missing"]
