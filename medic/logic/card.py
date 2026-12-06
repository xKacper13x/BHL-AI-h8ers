from collections.abc import Callable
from datetime import datetime

from medic.constants import TRIAGE_ALGORITHM, TRIAGE_ORDER, TriageColor
from medic.db.models import Injury, Patient, RegisterPatientArgs, Treatment
from medic.logic.injury_cells import get_cell as get_cell_from_json, nature_for_type
from medic.logic.salt_triage import EVAC_PRIORITY, salt_triage

CellLookup = Callable[[str | None, str | None], dict | None]

SEVERITY_RANK = {"lekki": 1, "umiarkowany": 2, "ciężki": 3, "krytyczny": 4}

# Stany, które same wymagają konkretnej kompetencji (kolejność = priorytet)
CONDITION_ROLE = [
    ("tension_pneumothorax", "chest_decompression"),
    ("airway_burn_smoke", "airway_advanced"),
    ("anaphylaxis", "drug_admin"),
    ("hemorrhagic_shock", "iv_access"),
    ("traumatic_brain_injury", "triage"),
]
# Stany krytyczne - wymuszają RED
CRITICAL_CONDITIONS = {"hemorrhagic_shock", "tension_pneumothorax", "anaphylaxis",
                       "heat_stroke", "airway_burn_smoke", "carbon_monoxide"}

# Pola SALT przekazywane do salt_triage
VITAL_FIELDS = ("age", "can_walk", "breathing", "breathing_after_airway", "resp_rate", "perfusion",
                "mental_status", "severe_bleeding", "bleeding_controlled", "tourniquet_time",
                "minor_injuries_only")
# Pola pojedyncze łączone zasadą "nowa wartość, jeśli nie None"
SCALAR_FIELDS = ("description", "label", "mechanism", "location", "bleeding_site") + VITAL_FIELDS


def _pick(new, old):
    """Nowa wartość wygrywa tylko wtedy, gdy faktycznie coś niesie."""
    return old if new is None or new == "" else new


def _cell(region, nature, lookup: CellLookup | None):
    if nature is None:
        return None
    if lookup is not None:
        c = lookup(region, nature)
        if c:
            return c
    return get_cell_from_json(region, nature)


def _process_injury(d: dict, from_report: bool, severe_bleeding: bool,
                    lookup: CellLookup | None) -> tuple[dict, dict | None]:
    """Obrażenie → komórka macierzy. Zwraca (obrażenie, komórka)."""
    d = dict(d)
    d["severity_from_report"] = from_report
    if not from_report:
        d["severity"] = None            # domyślny stopień liczymy od nowa z komórki
    nature, region = nature_for_type(d["type"], d.get("region"), severe_bleeding)
    d["nature"], d["region"] = nature, region
    cell = _cell(region, nature, lookup)
    if cell:
        d["cell_id"] = cell["id"]
        d["icd10"] = cell["icd10_categories"]
        d["severity"] = d.get("severity") or cell["default_severity"]
    return d, cell


def _more_urgent(a: str | None, b: str) -> bool:
    """Czy kolor b jest pilniejszy niż a (wg TRIAGE_ORDER)."""
    if a is None:
        return True
    return TRIAGE_ORDER[TriageColor(b)] < TRIAGE_ORDER[TriageColor(a)]


def build_card(args: RegisterPatientArgs, patient_id: str, *,
               existing: Patient | None = None,
               cell_lookup: CellLookup | None = None) -> tuple[Patient, list[str]]:
    now = datetime.now().isoformat(timespec="seconds")
    old = existing.model_dump() if existing else {}

    # 1. połączenie pól pojedynczych (ponowna ocena nie kasuje znanych danych)
    merged = {f: _pick(getattr(args, f, None), old.get(f)) for f in SCALAR_FIELDS}
    severe_bleeding = bool(merged["severe_bleeding"])

    raw_reports = [r for r in (old.get("raw_report"), args.raw_report) if r]
    raw_report = "\n---\n".join(dict.fromkeys(raw_reports)) or None   # bez powtórzeń

    # 2. obrażenia: stare (przeliczone, bo mógł się zmienić krwotok) + nowe; nowe nadpisują
    #    obrażenie tego samego typu w tej samej okolicy
    by_key: dict[tuple, tuple[dict, dict | None]] = {}
    for d in old.get("injuries") or []:
        inj, cell = _process_injury(d, bool(d.get("severity_from_report")), severe_bleeding, cell_lookup)
        by_key[(inj["type"], inj["region"])] = (inj, cell)
    for inj_arg in args.injuries:
        d = inj_arg.model_dump()
        inj, cell = _process_injury(d, d.get("severity") is not None, severe_bleeding, cell_lookup)
        by_key[(inj["type"], inj["region"])] = (inj, cell)

    # "other" to tylko zaślepka ("boli palec"). Gdy operator doprecyzuje uraz w tej samej okolicy
    # (np. otarcie, skręcenie), zaślepka znika - inaczej "other" blokowałby zielony kolor na zawsze.
    specific_regions = {r for (t, r) in by_key if t != "other"}
    for key in [k for k in by_key if k[0] == "other" and k[1] in specific_regions]:
        del by_key[key]

    injuries, worst_cell, worst_rank, explicit_critical = [], None, 0, []
    for inj, cell in by_key.values():
        if inj["severity_from_report"] and inj["severity"] == "krytyczny":
            explicit_critical.append(inj["type"])
        if cell:
            rank = SEVERITY_RANK.get(inj["severity"], 0)
            if rank > worst_rank:
                worst_rank, worst_cell = rank, cell
        injuries.append(Injury(**inj))

    # 3. injury_tags = typy obrażeń
    tags = list(dict.fromkeys(i.type for i in injuries))

    # 4. SALT na połączonych danych
    vitals = {f: merged[f] for f in VITAL_FIELDS}
    vitals["injury_types"] = tags
    vitals["has_conditions"] = bool(args.conditions)
    # oparzenie I stopnia (stopień "lekki", z meldunku albo z pewnego zdjęcia) to drobny uraz jak otarcie:
    # chodzący ranny z samym takim oparzeniem może być ZIELONY (domyślny stopień oparzenia to umiarkowany)
    if vitals.get("minor_injuries_only") is None and injuries and all(
            i.type in ("minor_wound", "sprain") or (i.type == "burn" and i.severity == "lekki") for i in injuries):
        vitals["minor_injuries_only"] = True
    tri = salt_triage(vitals)
    color = tri["color"]
    reason = list(tri["path"])
    missing = list(tri["missing"])

    # 5. podniesienie do RED przy krytycznych stanach / obrażeniach
    conditions = list(dict.fromkeys([*(old.get("conditions") or []), *args.conditions]))
    if color != TriageColor.BLACK.value:
        # Domyślny stopień komórki NIE podnosi koloru (opanowany krwotok = YELLOW wg SALT);
        # podnoszą tylko stany krytyczne i stopień "krytyczny" podany wprost w meldunku.
        crit = [f"stan: {c}" for c in conditions if c in CRITICAL_CONDITIONS]
        crit += [f"obrażenie oznaczone jako krytyczne: {t}" for t in explicit_critical]
        if crit and _more_urgent(color, TriageColor.RED.value):
            reason.append(f"podniesiono do RED ({'; '.join(crit)})")
            if color is None and missing:
                # RED już przesądzony - braki nie blokują zapisu, ale operator ma je widzieć
                reason.append(f"do ustalenia przy ponownej ocenie: {', '.join(missing)}")
                missing = []
            color = TriageColor.RED.value
    reason += tri["warnings"]

    # 6. wymagana kompetencja
    role = next((r for c, r in CONDITION_ROLE if c in conditions), None)
    if role is None and worst_cell:
        role = worst_cell["required_competency"]

    # leczenie: dopisujemy tylko czynności, których jeszcze nie ma w karcie
    treatments = list(old.get("treatment_given") or [])
    known = {t["action"].strip().lower() for t in treatments}
    for action in args.treatment_given:
        if action.strip().lower() not in known:
            treatments.append(Treatment(time=now, action=action).model_dump())
            known.add(action.strip().lower())

    base = dict(old)
    base.update(merged)
    base.update(
        id=patient_id,
        name=args.name or base.get("name"),
        raw_report=raw_report,
        injuries=[i.model_dump() for i in injuries], injury_tags=tags, conditions=conditions,
        treatment_given=treatments,
        triage_color=color,
        triage_algorithm=TRIAGE_ALGORITHM,
        triage_reason="; ".join(reason) if reason else None,
        evac_priority=EVAC_PRIORITY.get(color) if color else None,
        required_role=role,
        reassessed_at=now if existing else None,
    )
    return Patient(**base), missing