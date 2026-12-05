"""
allocate_supplies: zachłanny przydział zasobów z magazynu według priorytetu triażu SALT.

Kontrakt (zgodnie z tabelą "Podział odpowiedzialności", medic/db/db.py, models.py i constants.py):
  - odczyt: patients (triage_color, status, injuries, injury_tags, conditions, treatment_given,
            severe_bleeding, bleeding_site, tourniquet_time, breathing, mental_status,
            perfusion, allocated_supplies), inventory (data/seed.json: I01..I16)
  - zapis:  dry_run=True  -> wyłącznie patients.proposal["supplies"] + wpis w audit_log
                             (stany magazynowe pozostają nietknięte)
            dry_run=False -> backup bazy + transakcyjny zapis inventory.quantity,
                             patients.allocated_supplies i audit_log (wywoływane po akceptacji
                             operatora przez session/request_permission w serwerze ACP)

Deterministyczne reguły oparte na ustrukturyzowanej karcie pacjenta:
  - InjuryType i SERIOUS_INJURIES z medic/constants.py (z siatką bezpieczeństwa dla GREEN)
  - ConditionId, Nature i Region z medic/db/models.py (injury_taxonomy.json, conditions.json)
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

from medic.constants import (
    SERIOUS_INJURIES,
    TRIAGE_ALGORITHM,
    TRIAGE_ORDER,
    InjuryType,
    PatientStatus,
    TriageColor,
)
from medic.db import db as _db
from medic.db.models import (
    AllocateSuppliesArgs,
    ConditionId,
    InventoryItem,
    Nature,
    Patient,
    SupplyAllocation,
    tool_schema,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RULES_PATH = PROJECT_ROOT / "data" / "supply_rules.json"
TOOL_SCHEMA = tool_schema("allocate_supplies", AllocateSuppliesArgs)

INACTIVE_STATUSES = {PatientStatus.EVACUATED.value, PatientStatus.DECEASED.value}
FALLBACK_ITEM = "I02"  # Opatrunek osobisty (izraelski) 6" — gdy zgłoszono uraz bez trafienia w regułę

JUNCTIONAL_REGIONS = {"junctional", "neck"}
LIMB_REGIONS = {"upper_limb", "lower_limb"}
CRITICAL_CONDITIONS = {
    "hemorrhagic_shock",
    "tension_pneumothorax",
    "anaphylaxis",
    "heat_stroke",
    "airway_burn_smoke",
    "carbon_monoxide",
}
KNOWN_FLAGS = {
    "limb_tourniquet_needed",
    "junctional_bleeding",
    "severe_bleeding",
    "airway_risk",
    "respiratory_distress",
    "poor_perfusion",
    "spinal_immobilization",
}

# Aliasy nazw pozycji (np. z zewnętrznego supply_rules.json lub testów) -> ID z data/seed.json
ITEM_ALIASES: dict[str, str] = {
    "opaska_uciskowa": "I01",
    "staza": "I01",
    "staza_taktyczna": "I01",
    "staza_taktyczna_cat": "I01",
    "bandaz_uciskowy": "I02",
    "opatrunek_osobisty": "I02",
    "opatrunek_izraelski": "I02",
    "opatrunek_hemostatyczny": "I03",
    "gaza_hemostatyczna": "I03",
    "rurka_nosowo_gardlowa": "I04",
    "npa": "I04",
    "opatrunek_okluzyjny": "I05",
    "opatrunek_wentylowy": "I05",
    "chest_seal": "I05",
    "igla_odbarczajaca": "I06",
    "igla_do_odbarczenia_odmy": "I06",
    "zestaw_iv": "I07",
    "zestaw_do_dostepu_dozylnego": "I07",
    "nacl": "I08",
    "sol_fizjologiczna": "I08",
    "koc_termiczny": "I09",
    "koc_termiczny_nrc": "I09",
    "opatrunek_hydrozelowy": "I10",
    "szyna_stabilizujaca": "I11",
    "szyna_sam": "I11",
    "nozyce_ratownicze": "I12",
    "nozyczki_ratownicze": "I12",
    "rekawiczki_nitrylowe": "I13",
    "pulsoksymetr": "I14",
    "nosze": "I15",
    "nosze_skladane": "I15",
    "karta_tccc": "I16",
}

# ---------------------------------------------------------------------------
# Reguły przydziału wg protokołu MARCH (TCCC) dopasowane do data/seed.json:
#   types      -> wartości InjuryType (medic/constants.py)
#   natures    -> wartości Nature (data/injury_taxonomy.json)
#   conditions -> wartości ConditionId (data/conditions.json)
#   flags      -> flagi wyliczane z parametrów życiowych i okolicy, zob. _signals()
# ---------------------------------------------------------------------------
DEFAULT_RULES: list[dict[str, Any]] = [
    {
        "id": "massive_hemorrhage_tourniquet",
        "source": "built-in/tccc-march-M-limb",
        "flags": ["limb_tourniquet_needed"],
        "items": [
            {"item": "I01", "quantity": 1},  # Staza taktyczna CAT
            {"item": "I03", "quantity": 1},  # Gaza hemostatyczna
            {"item": "I02", "quantity": 1},  # Opatrunek osobisty (izraelski) 6"
        ],
    },
    {
        "id": "massive_hemorrhage_junctional",
        "source": "built-in/tccc-march-M-junctional",
        "flags": ["junctional_bleeding"],
        "items": [
            {"item": "I03", "quantity": 1},  # Gaza hemostatyczna (tamponada okolicy węzłowej)
            {"item": "I02", "quantity": 1},  # Opatrunek osobisty (izraelski) 6"
        ],
    },
    {
        "id": "penetrating_hemostatic",
        "source": "built-in/tccc-march-M-penetrating",
        "types": [
            InjuryType.AMPUTATION.value,
            InjuryType.GUNSHOT_WOUND.value,
            InjuryType.PENETRATING_WOUND.value,
            InjuryType.OPEN_FRACTURE.value,
        ],
        "natures": ["blood_vessel"],
        "flags": ["severe_bleeding"],
        "items": [
            {"item": "I03", "quantity": 1},  # Gaza hemostatyczna
            {"item": "I02", "quantity": 1},  # Opatrunek osobisty (izraelski) 6"
        ],
    },
    {
        "id": "airway",
        "source": "built-in/tccc-march-A",
        "conditions": ["airway_burn_smoke", "anaphylaxis"],
        "flags": ["airway_risk"],
        "items": [
            {"item": "I04", "quantity": 1},  # Rurka nosowo-gardłowa NPA 28Fr
        ],
    },
    {
        "id": "chest_seal",
        "source": "built-in/tccc-march-R-seal",
        "types": [InjuryType.CHEST_INJURY.value],
        "conditions": ["tension_pneumothorax"],
        "items": [
            {"item": "I05", "quantity": 1},  # Opatrunek wentylowy (chest seal)
        ],
    },
    {
        "id": "chest_decompression",
        "source": "built-in/tccc-march-R-needle",
        "conditions": ["tension_pneumothorax"],
        "items": [
            {"item": "I06", "quantity": 1},  # Igła do odbarczenia odmy 14G
        ],
    },
    {
        "id": "respiratory_monitoring",
        "source": "built-in/tccc-march-R-spo2",
        "conditions": ["tension_pneumothorax", "asthma_attack", "airway_burn_smoke"],
        "flags": ["respiratory_distress"],
        "items": [
            {"item": "I14", "quantity": 1},  # Pulsoksymetr napalcowy (pomijany przy CO wg conditions.json)
        ],
    },
    {
        "id": "bleeding_wound_dressing",
        "source": "built-in/tccc-march-C-dressing",
        "types": [
            InjuryType.BLEEDING_WOUND.value,
            InjuryType.HEAD_INJURY.value,
            InjuryType.ABDOMINAL_INJURY.value,
            InjuryType.MINOR_WOUND.value,
        ],
        "natures": ["open_wound", "superficial"],
        "items": [
            {"item": "I02", "quantity": 1},  # Opatrunek osobisty (izraelski) 6"
        ],
    },
    {
        "id": "circulation_iv_fluid",
        "source": "built-in/tccc-march-C-iv",
        "types": [InjuryType.AMPUTATION.value],
        "natures": ["crush"],
        "conditions": [
            "hemorrhagic_shock",
            "crush_syndrome",
            "dehydration",
            "heat_stroke",
            "anaphylaxis",
        ],
        "flags": ["poor_perfusion"],
        "items": [
            {"item": "I07", "quantity": 1},  # Zestaw do dostępu dożylnego
            {"item": "I08", "quantity": 1},  # NaCl 0,9% 500 ml
        ],
    },
    {
        "id": "burns",
        "source": "built-in/tccc-burns",
        "types": [InjuryType.BURN.value],
        "natures": ["burn"],
        "conditions": ["airway_burn_smoke", "electrical_injury"],
        "items": [
            {"item": "I10", "quantity": 1},  # Opatrunek hydrożelowy na oparzenia
        ],
    },
    {
        "id": "fracture_immobilization",
        "source": "built-in/tccc-splint",
        "types": [
            InjuryType.OPEN_FRACTURE.value,
            InjuryType.CLOSED_FRACTURE.value,
            InjuryType.SPRAIN.value,
        ],
        "natures": ["fracture", "dislocation_sprain", "crush"],
        "flags": ["spinal_immobilization"],
        "items": [
            {"item": "I11", "quantity": 1},  # Szyna SAM
        ],
    },
    {
        "id": "hypothermia_prevention",
        "source": "built-in/tccc-march-H",
        "types": [InjuryType.AMPUTATION.value, InjuryType.ABDOMINAL_INJURY.value],
        "natures": ["cold_injury", "crush"],
        "conditions": [
            "hypothermia",
            "frostbite",
            "hemorrhagic_shock",
            "crush_syndrome",
            "traumatic_brain_injury",
            "blast_injury",
        ],
        "flags": ["severe_bleeding", "poor_perfusion"],
        "items": [
            {"item": "I09", "quantity": 1},  # Koc termiczny NRC
        ],
    },
    {
        "id": "spinal_stretcher",
        "source": "built-in/tccc-evac",
        "flags": ["spinal_immobilization"],
        "items": [
            {"item": "I15", "quantity": 1},  # Nosze składane
        ],
    },
]

_vocab_checked = False
_PL = str.maketrans("ąćęłńóśźż", "acelnoszz")


# Wzorce rozpoznawania sprzętu z opisowych wpisów w patient.treatment_given (card.py zapisuje tr.action bez item_id)
_TREATMENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("I01", re.compile(r"\b(?:staz\w*|cat|tourniquet\w*|opask\w*\s+ucisk\w*)\b")),
    ("I03", re.compile(r"\b(?:hemostat\w*|tamponad\w*|celox\w*|quikclot\w*)\b")),
    ("I04", re.compile(r"\b(?:npa|nosowo[\s_-]*gardl\w*|rurk\w*\s+nosow\w*)\b")),
    ("I05", re.compile(r"\b(?:wentylow\w*|okluzyjn\w*|chest[\s_-]*seal\w*)\b")),
    ("I06", re.compile(r"\b(?:odbarcz\w*|igl\w*\s+14g)\b")),
    ("I07", re.compile(r"\b(?:wkluci\w*|wenflon\w*|dostep\w*\s+dozyln\w*|kani\w*|iv)\b")),
    ("I08", re.compile(r"\b(?:nacl|sol\w*\s+fizjolog\w*|kroplowk\w*|plyn\w*\s+dozyln\w*|wlew\w*)\b")),
    ("I09", re.compile(r"\b(?:nrc|koc\w*(?:\s+termiczn\w*)?|foli\w*\s+(?:nrc|termiczn\w*|zycia))\b")),
    ("I10", re.compile(r"\b(?:hydrozel\w*|zel\w*\s+na\s+oparz\w*)\b")),
    ("I11", re.compile(r"\b(?:szyn\w*|unieruchomi\w*)\b")),
    ("I14", re.compile(r"\b(?:pulsoksymetr\w*)\b")),
    ("I15", re.compile(r"\b(?:nosz\w*)\b")),
    (
        "I02",
        re.compile(
            r"\b(?:izraelsk\w*|bandaz\w*|opatrun(?:ek|k\w*)(?!\s+(?:wentylow|okluzyjn|hemostat|hydrozel)))\b"
        ),
    ),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _val(x: Any) -> str:
    """Safely extract Enum .value or scalar string (Python 3.11+ str(Enum) safe)."""
    if x is None:
        return ""
    return str(x.value if isinstance(x, Enum) else x)


def _norm_pl(text: str) -> str:
    """Lowercase, strip Polish diacritics, collapse whitespace."""
    return re.sub(r"\s+", " ", (text or "").lower().translate(_PL)).strip()


def _key(text: str) -> str:
    """Normalise an item id/name: lowercase, no diacritics, spaces/dashes/quotes -> underscore."""
    return re.sub(r"[^a-z0-9]+", "_", _norm_pl(text)).strip("_")


@contextmanager
def _connection(con: sqlite3.Connection | None) -> Iterator[sqlite3.Connection]:
    """Use the caller's connection (ACP layer / test) or open and close our own."""
    if con is not None:
        yield con
        return
    own = _db.connect()
    try:
        yield own
    finally:
        own.close()


def load_supply_rules(path: Path = RULES_PATH) -> list[dict[str, Any]]:
    """Load rules from data/supply_rules.json; fall back to DEFAULT_RULES on any problem."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rules = payload.get("rules", payload) if isinstance(payload, dict) else payload
        if isinstance(rules, list) and rules:
            return rules
    except (OSError, json.JSONDecodeError, TypeError):
        pass
    return DEFAULT_RULES


def _check_vocabulary(rules: list[dict[str, Any]]) -> list[str]:
    """Warn (stderr + result) about rule ids unknown to constants.py / taxonomy / conditions."""
    global _vocab_checked
    known_types = {e.value for e in InjuryType}
    known_natures = {e.value for e in Nature}
    known_conditions = {e.value for e in ConditionId}

    out: list[str] = []
    for r in rules:
        rid = r.get("id", "?")
        for t in r.get("types", []):
            if t not in known_types:
                out.append(f"[CONFIG] rule '{rid}': type '{t}' not in medic.constants.InjuryType")
        for n in r.get("natures", []):
            # Tolerate InjuryType in 'natures' if loaded from custom external supply_rules.json
            if n not in known_natures and n not in known_types:
                out.append(f"[CONFIG] rule '{rid}': nature '{n}' not in injury_taxonomy.json")
        for c in r.get("conditions", []):
            if c not in known_conditions:
                out.append(f"[CONFIG] rule '{rid}': condition '{c}' not in conditions.json")
        for f in r.get("flags", []):
            if f not in KNOWN_FLAGS:
                out.append(f"[CONFIG] rule '{rid}': unknown flag '{f}'")

    if out and not _vocab_checked:
        print("\n".join(out), file=sys.stderr)
    _vocab_checked = True
    return out


def _build_inventory_lookup(inventory: list[InventoryItem]) -> dict[str, InventoryItem]:
    """Index inventory items by ID, normalized Polish name, and legacy aliases."""
    by_ref: dict[str, InventoryItem] = {}
    by_id_upper: dict[str, InventoryItem] = {it.id.upper(): it for it in inventory}
    for it in inventory:
        by_ref[_key(it.id)] = it
        by_ref.setdefault(_key(it.name), it)
    for alias, target_id in ITEM_ALIASES.items():
        alias_key = _key(alias)
        target_key = _key(target_id)
        if target_id.upper() in by_id_upper:
            by_ref.setdefault(alias_key, by_id_upper[target_id.upper()])
        elif alias_key in by_ref:
            by_ref.setdefault(target_key, by_ref[alias_key])
    return by_ref


def _patient_injury_types(patient: Patient) -> set[InjuryType]:
    """Collect validated constants.InjuryType enums from both patient.injuries and patient.injury_tags."""
    found: set[InjuryType] = set()
    for inj in patient.injuries:
        if inj.type:
            try:
                found.add(InjuryType(_val(inj.type)))
            except ValueError:
                pass
    for tag in patient.injury_tags:
        try:
            found.add(InjuryType(_val(tag)))
        except ValueError:
            pass
    return found


def _effective_color(patient: Patient) -> tuple[TriageColor | None, str | None]:
    """
    Resolve constants.TriageColor for queue sorting, enforcing the SERIOUS_INJURIES safety net
    from constants.py (serious injury cannot be treated as GREEN) and aligning untriaged cards
    with db.triage_board() / salt_triage.py.
    """
    raw = patient.triage_color
    color: TriageColor | None = None
    if raw is not None:
        try:
            color = TriageColor(_val(raw).upper())
        except ValueError:
            color = None

    if color is TriageColor.BLACK:
        return TriageColor.BLACK, None

    inj_types = _patient_injury_types(patient)
    serious_hits = inj_types & SERIOUS_INJURIES
    conds = {_val(c) for c in patient.conditions if c}

    # Siatka bezpieczeństwa (constants.SERIOUS_INJURIES): poważne obrażenie nie może mieć GREEN
    if color is TriageColor.GREEN and serious_hits:
        names = ", ".join(sorted(t.value for t in serious_hits))
        return (
            TriageColor.YELLOW,
            f"[SAFETY NET] {patient.id}: podniesiono priorytet z GREEN do YELLOW (poważny uraz: {names})",
        )

    # Nieoceniony (triage_color is None): ocena parametrów życiowych wg SALT + zgodność z db.triage_board()
    if color is None:
        vital_threat = (
            patient.severe_bleeding is True
            or patient.breathing is False
            or _val(patient.mental_status) in ("P", "U")
            or _val(patient.perfusion) == "poor"
            or (patient.resp_rate is not None and patient.resp_rate > 30)
            or InjuryType.AMPUTATION in inj_types
            or bool(conds & CRITICAL_CONDITIONS)
        )
        if vital_threat:
            return (
                TriageColor.RED,
                f"[SAFETY NET] {patient.id}: brak pełnego triażu, ale stan zagrażający życiu -> RED",
            )
        if serious_hits:
            names = ", ".join(sorted(t.value for t in serious_hits))
            return (
                TriageColor.YELLOW,
                f"[SAFETY NET] {patient.id}: brak pełnego triażu, poważny uraz ({names}) -> YELLOW",
            )
        if patient.injuries or patient.injury_tags or conds:
            return (
                TriageColor.YELLOW,
                f"[SAFETY NET] {patient.id}: brak pełnego triażu -> YELLOW (zgodnie z triage_board)",
            )

    return color, None


def _field_tourniquet_count(patient: Patient) -> int:
    """Count tourniquets already placed before supply allocation (tourniquet_time / treatment_given)."""
    tourniquet_re = _TREATMENT_PATTERNS[0][1]
    count = 0
    for tr in patient.treatment_given:
        if tr.item_id and _key(tr.item_id) in ("i01", "staza", "opaska_uciskowa", "staza_taktyczna", "staza_taktyczna_cat"):
            count += 1
        elif tr.action and tourniquet_re.search(_norm_pl(tr.action)):
            count += 1
    if count == 0 and patient.tourniquet_time:
        count = 1
    return count


def _bleeding_controlled_or_tourniquet(patient: Patient) -> bool:
    """True when a tourniquet was already placed or bleeding was marked controlled in SALT triage."""
    reason_norm = _norm_pl(patient.triage_reason or "")
    if "krwotok opanowany" in reason_norm:
        return True
    if "krwotok masywny nieopanowany" in reason_norm:
        return False
    return _field_tourniquet_count(patient) > 0


def _signals(patient: Patient) -> tuple[set[str], set[str], set[str], set[str]]:
    """Extract (types, natures, conditions, flags) from structured Patient card."""
    types = {t.value for t in _patient_injury_types(patient)}
    natures = {_val(i.nature) for i in patient.injuries if i.nature}
    conditions = {_val(c) for c in patient.conditions if c}

    regions = {_val(i.region) for i in patient.injuries if i.region}
    if patient.bleeding_site:
        regions.add(_val(patient.bleeding_site))

    flags: set[str] = set()
    if patient.severe_bleeding is True:
        flags.add("severe_bleeding")

    # Rozróżnienie TCCC: okolica węzłowa (pachwina/pacha/szyja -> gaza hemostatyczna) vs kończyna (-> staza CAT)
    has_major_bleed = (
        patient.severe_bleeding is True
        or (InjuryType.AMPUTATION.value in types and patient.severe_bleeding is not False)
        or "blood_vessel" in natures
    )
    if has_major_bleed:
        bleed_regions = {
            _val(i.region)
            for i in patient.injuries
            if i.region
            and (
                _val(i.type)
                in (
                    InjuryType.AMPUTATION.value,
                    InjuryType.GUNSHOT_WOUND.value,
                    InjuryType.PENETRATING_WOUND.value,
                    InjuryType.BLEEDING_WOUND.value,
                    InjuryType.OPEN_FRACTURE.value,
                )
                or _val(i.nature) == "blood_vessel"
            )
        }
        if patient.bleeding_site:
            bleed_regions.add(_val(patient.bleeding_site))
        if not bleed_regions:
            bleed_regions = {r for r in regions if r != "multiple"}

        if bleed_regions & JUNCTIONAL_REGIONS:
            flags.add("junctional_bleeding")

        has_limb_bleed = bool(bleed_regions & LIMB_REGIONS) or not bleed_regions
        if has_limb_bleed and not _bleeding_controlled_or_tourniquet(patient):
            flags.add("limb_tourniquet_needed")

    if patient.breathing is False or _val(patient.mental_status) in ("P", "U"):
        flags.add("airway_risk")
    if (
        patient.resp_rate is not None
        and patient.resp_rate > 30
        and "carbon_monoxide" not in conditions
    ):
        flags.add("respiratory_distress")
    if _val(patient.perfusion) == "poor":
        flags.add("poor_perfusion")
    if ("spine" in regions or "nerve" in natures) and patient.can_walk is not True:
        flags.add("spinal_immobilization")

    return types, natures, conditions, flags


def infer_required_items(
    patient: Patient,
    rules: list[dict[str, Any]] | None = None,
) -> dict[str, int]:
    """Required items {item_ref: qty} for one patient. Same item from several rules -> max, not sum."""
    types, natures, conditions, flags = _signals(patient)
    all_natures_and_types = natures | types
    needed: dict[str, int] = {}

    for rule in rules if rules is not None else load_supply_rules():
        hit = (
            types & set(rule.get("types", []))
            or all_natures_and_types & set(rule.get("natures", []))
            or conditions & set(rule.get("conditions", []))
            or flags & set(rule.get("flags", []))
        )
        if not hit:
            continue
        for it in rule.get("items", []):
            ref = str(it.get("item") or it.get("item_id") or it.get("item_name") or "").strip()
            qty = int(it.get("quantity") or it.get("qty") or 1)
            if ref and qty > 0:
                needed[ref] = max(needed.get(ref, 0), qty)

    # TCCC MARCH-M: krwawienie mimo założonej stazy ("krwotok masywny nieopanowany") -> druga staza obok pierwszej
    if "limb_tourniquet_needed" in flags:
        prior_tq = _field_tourniquet_count(patient)
        if prior_tq > 0:
            for ref in list(needed):
                if _key(ref) in ("i01", "staza", "opaska_uciskowa", "staza_taktyczna", "staza_taktyczna_cat"):
                    needed[ref] = max(needed[ref], prior_tq + 1)

    # Fallback opatrunkowy wyłącznie dla urazów fizycznych bez dopasowanej reguły (nie dla samych conditions)
    if not needed and (patient.injuries or patient.injury_tags):
        needed[FALLBACK_ITEM] = 1

    return needed


def _match_treatment_items(action: str, by_ref: dict[str, InventoryItem]) -> list[str]:
    """Resolve free-text treatment descriptions (from card.py / RegisterPatientArgs) to inventory IDs."""
    direct = by_ref.get(_key(action))
    if direct is not None:
        return [direct.id]
    norm = _norm_pl(action)
    if not norm:
        return []
    matched: list[str] = []
    for target_id, pattern in _TREATMENT_PATTERNS:
        if pattern.search(norm):
            item = by_ref.get(_key(target_id))
            resolved = item.id if item else target_id
            if resolved not in matched:
                matched.append(resolved)
    return matched


def _already_supplied_counts(patient: Patient, by_ref: dict[str, InventoryItem]) -> dict[str, int]:
    """Count items already allocated or administered on patient card to avoid duplicate dispensing."""
    have: dict[str, int] = {}
    for sa in patient.allocated_supplies:
        item = by_ref.get(_key(sa.item_id))
        key_id = item.id if item else sa.item_id
        have[key_id] = have.get(key_id, 0) + sa.qty
    for tr in patient.treatment_given:
        if tr.item_id:
            item = by_ref.get(_key(tr.item_id))
            key_id = item.id if item else tr.item_id
            have[key_id] = have.get(key_id, 0) + 1
        elif tr.action:
            for key_id in _match_treatment_items(tr.action, by_ref):
                have[key_id] = have.get(key_id, 0) + 1
    if patient.tourniquet_time and have.get("I01", 0) == 0:
        tourniquet_item = by_ref.get("i01")
        key_id = tourniquet_item.id if tourniquet_item else "I01"
        have[key_id] = have.get(key_id, 0) + 1
    return have


# ---------------------------------------------------------------------------
# Planning (read-only on inventory)
# ---------------------------------------------------------------------------
def _plan(con: sqlite3.Connection, patient_ids: list[str] | None) -> dict[str, Any]:
    rules = load_supply_rules()
    warnings = _check_vocabulary(rules)

    inventory = _db.list_inventory(con)
    by_ref = _build_inventory_lookup(inventory)
    stock = {it.id: it.quantity for it in inventory}

    queue: list[tuple[Patient, TriageColor]] = []
    skipped: list[str] = []

    for p in _db.list_patients(con, active_only=True):
        if patient_ids is not None and p.id not in patient_ids:
            continue
        if _val(p.status) in INACTIVE_STATUSES:
            continue
        color, safety_warn = _effective_color(p)
        if color is TriageColor.BLACK:
            continue
        if color is None:
            skipped.append(p.id)
            continue
        if safety_warn:
            warnings.append(safety_warn)
        queue.append((p, color))

    if skipped:
        warnings.append(f"[!] pominięto pacjentów bez triażu: {', '.join(skipped)}")

    # Sortowanie zgodnie z constants.TRIAGE_ORDER: RED (0) -> YELLOW (1) -> GREEN (2), potem FIFO
    queue.sort(key=lambda pc: (TRIAGE_ORDER[pc[1]], pc[0].created_at or "", pc[0].id))

    allocations: list[dict[str, Any]] = []
    shortages: dict[tuple[TriageColor, str], int] = {}
    unknown_refs: set[str] = set()

    for p, color in queue:
        raw_reqs = infer_required_items(p, rules)
        if not raw_reqs:
            continue

        already_have = _already_supplied_counts(p, by_ref)

        # Jeśli pacjent był już w pełni zaopatrzony (w magazynie lub w terenie) i nic nowego nie potrzebuje — pomiń
        net_reqs: list[tuple[InventoryItem, int]] = []
        for ref, qty in raw_reqs.items():
            item = by_ref.get(_key(ref))
            if item is None:
                unknown_refs.add(ref)
                continue
            rem_needed = qty - already_have.get(item.id, 0)
            if rem_needed > 0:
                net_reqs.append((item, rem_needed))

        if not net_reqs and (p.allocated_supplies or already_have):
            continue

        granted: list[dict[str, Any]] = []
        missing: list[dict[str, Any]] = []
        for item, req_qty in net_reqs:
            take = min(stock[item.id], req_qty)
            if take:
                stock[item.id] -= take
                granted.append({"item_id": item.id, "name": item.name, "qty": take})
            if take < req_qty:
                missing.append({"item_id": item.id, "name": item.name, "qty": req_qty - take})
                shortages[(color, item.name)] = shortages.get((color, item.name), 0) + 1

        allocations.append(
            {
                "patient_id": p.id,
                "label": p.label or p.description or p.id,
                "triage_color": color.value,
                "granted": granted,
                "missing": missing,
            }
        )

    for ref in sorted(unknown_refs):
        warnings.append(f"[CONFIG] pozycja '{ref}' z reguł nie istnieje w magazynie (id/name)")
    for (color, name), n in sorted(shortages.items(), key=lambda x: (TRIAGE_ORDER[x[0][0]], x[0][1])):
        warnings.append(f"[!!!] brak {name} dla {n} pacjentów ({color.value})")

    low = [
        {
            "item_id": it.id,
            "name": it.name,
            "quantity": stock[it.id],
            "min_quantity": it.min_quantity,
            "unit": it.unit,
        }
        for it in inventory
        if stock[it.id] < it.min_quantity
    ]
    for it in low:
        warnings.append(
            f"[LOW STOCK] {it['name']}: {it['quantity']}/{it['min_quantity']} {it['unit']}"
        )

    return {
        "triage_algorithm": TRIAGE_ALGORITHM,
        "allocations": allocations,
        "remaining_inventory": stock,
        "low_stock_items": low,
        "warnings": warnings,
    }


def _save_proposals(
    con: sqlite3.Connection,
    plan: dict[str, Any],
    actor: str,
    patient_ids: list[str] | None = None,
) -> None:
    """Store the plan in patients.proposal['supplies'] (merged with specialists' proposal)."""
    granted_by_pid = {
        a["patient_id"]: [
            SupplyAllocation(item_id=g["item_id"], qty=g["qty"]).model_dump()
            for g in a["granted"]
        ]
        for a in plan["allocations"]
    }
    with con:
        if patient_ids is None:
            rows = con.execute("SELECT id, proposal FROM patients WHERE proposal IS NOT NULL").fetchall()
        else:
            target_ids = sorted(set(patient_ids) | set(granted_by_pid))
            rows = (
                con.execute(
                    f"SELECT id, proposal FROM patients WHERE id IN ({','.join('?' * len(target_ids))})",
                    target_ids,
                ).fetchall()
                if target_ids
                else []
            )

        existing_props = {r["id"]: r["proposal"] for r in rows}
        for pid in set(existing_props) | set(granted_by_pid):
            raw_prop = existing_props.get(pid)
            prop = json.loads(raw_prop) if raw_prop else {}
            new_supplies = granted_by_pid.get(pid)
            if new_supplies:
                prop["supplies"] = new_supplies
            elif "supplies" in prop:
                prop.pop("supplies", None)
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
            "supplies.propose",
            {
                "patients": [a["patient_id"] for a in plan["allocations"]],
                "warnings": plan["warnings"],
            },
        )


def _backup_before_write(con: sqlite3.Connection) -> str | None:
    """Create a SQLite backup before mutating inventory (skips disk write for :memory: DBs)."""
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
# Commit (after operator approval)
# ---------------------------------------------------------------------------
def apply_allocation(
    plan: dict[str, Any],
    con: sqlite3.Connection | None = None,
    actor: str = "operator",
) -> str | None:
    """Write an approved plan: backup -> one transaction (inventory, cards, audit). Returns backup path.
    Raises ValueError (and rolls back everything) if stock changed since the plan was made."""
    has_grants = any(a.get("granted") for a in plan.get("allocations", []))
    with _connection(con) as c:
        backup = _backup_before_write(c) if has_grants else None
        with c:  # single atomic transaction
            for a in plan["allocations"]:
                row = c.execute(
                    "SELECT allocated_supplies, proposal FROM patients WHERE id = ?",
                    (a["patient_id"],),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Nie ma pacjenta {a['patient_id']}")

                prop = json.loads(row["proposal"]) if row["proposal"] else {}
                prop.pop("supplies", None)
                prop_json = json.dumps(prop, ensure_ascii=False) if prop else None

                if not a["granted"]:
                    if row["proposal"]:
                        c.execute(
                            "UPDATE patients SET proposal = ?, updated_at = datetime('now','localtime') WHERE id = ?",
                            (prop_json, a["patient_id"]),
                        )
                    continue

                for g in a["granted"]:
                    cur = c.execute(
                        "UPDATE inventory SET quantity = quantity - ?, "
                        "updated_at = datetime('now','localtime') WHERE id = ? AND quantity >= ?",
                        (g["qty"], g["item_id"], g["qty"]),
                    )
                    if cur.rowcount == 0:
                        raise ValueError(f"Stan magazynu zmienił się: brak {g['item_id']} x{g['qty']}")

                merged: dict[str, int] = {}
                existing_supplies = json.loads(row["allocated_supplies"] or "[]")
                for s in existing_supplies + [
                    {"item_id": g["item_id"], "qty": g["qty"]} for g in a["granted"]
                ]:
                    merged[s["item_id"]] = merged.get(s["item_id"], 0) + int(s["qty"])

                validated_supplies = [
                    SupplyAllocation(item_id=k, qty=v).model_dump() for k, v in merged.items()
                ]
                c.execute(
                    "UPDATE patients SET allocated_supplies = ?, proposal = ?, "
                    "updated_at = datetime('now','localtime') WHERE id = ?",
                    (
                        json.dumps(validated_supplies, ensure_ascii=False),
                        prop_json,
                        a["patient_id"],
                    ),
                )
                _db.audit(
                    c,
                    actor,
                    "supplies.allocate",
                    {"patient": a["patient_id"], "granted": a["granted"], "backup": backup},
                )
    return backup


# ---------------------------------------------------------------------------
# Tool entry point (args = AllocateSuppliesArgs)
# ---------------------------------------------------------------------------
def allocate_supplies(
    patient_ids: list[str] | None = None,
    dry_run: bool = True,
    con: sqlite3.Connection | None = None,
    actor: str = "agent",
) -> dict[str, Any]:
    """dry_run=True: plan + save as patients.proposal['supplies']. dry_run=False: backup + apply."""
    with _connection(con) as c:
        plan = _plan(c, patient_ids)
        result: dict[str, Any] = {"dry_run": dry_run, "backup_path": None, **plan}
        if dry_run:
            _save_proposals(c, plan, actor, patient_ids=patient_ids)
        else:
            result["backup_path"] = apply_allocation(plan, c, actor="operator" if actor == "agent" else actor)
        return result

