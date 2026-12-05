"""
Tool register_patient - warstwa między LLM-em a logiką.

LLM czyta chaotyczny meldunek i wypełnia argumenty (schemat = formularz).
Plik robi:
  1. walidację i zamianę typów ("34" -> 34, "tak" -> True, "nieznane" -> None),
  2. kontrolę słowami kluczowymi (medic.logic.consistency) — tylko przy nowym pacjencie,
  3. wywołanie medic.logic.card.build_card (SALT, macierz urazów, kompetencja),
  4. zapis do bazy (db.save_patient) i wpis do dziennika audytowego,
  5. odpowiedź w umówionym formacie: ok / needs_info / error.

Meldunek (raw_report) NIE pochodzi od LLM-a - agent przekazuje oryginalny tekst operatora,
żeby model nie mógł go sparafrazować.

Użycie w agencie:
    from medic.tools import register
    tools = [register.TOOL_DEFINITION, ...]
    wynik = register.handle(arguments, con=con, raw_report=ostatnia_wiadomosc_operatora)
"""
import copy
from typing import Any

from pydantic import ValidationError

from medic.db import db
from medic.db.models import Patient, RegisterPatientArgs
from medic.logic.card import build_card
from medic.logic.consistency import find_discrepancies
from medic.logic.salt_triage import question_for

TOOL_NAME = "register_patient"
REASON_ARG = "reason"

# =============================================================================
# BAZA — jedyne miejsce, które dotyka medic/db/db.py
# =============================================================================


def _db_patient_ids(con) -> list[str]:
    return [p.id for p in db.list_patients(con, active_only=False)]


def _db_audit(con, payload: dict[str, Any]) -> None:
    with con:                                # db.audit sam nie zatwierdza transakcji
        db.audit(con, "agent", TOOL_NAME, payload)


def _cell_lookup(con):
    return lambda region, nature: db.get_cell(con, region, nature)


# =============================================================================
# 1. SCHEMAT (to widzi model)
# =============================================================================

DESCRIPTION = (
    (RegisterPatientArgs.__doc__ or "").strip() + " "
    "Jeden ranny = jedno wywołanie; kilku rannych w meldunku = kilka wywołań. "
    "Pola, którego meldunek nie podaje, NIE wpisuj — nigdy nie zgaduj. "
    "Gdy narzędzie zwróci status needs_info, zadaj operatorowi pytanie z pola question, "
    "a jego odpowiedź przekaż w kolejnym wywołaniu z tym samym patient_id."
)

# Opisy pól są w medic/db/models.py (RegisterPatientArgs) — tam je poprawiajcie.
PATIENT_ID_HINT = "Podaj TYLKO przy aktualizacji istniejącego rannego (np. 'P-0003'). Nowy ranny: pomiń."

# Pola, których model nie wypełnia — dokłada je kod.
HIDDEN_FIELDS = {"raw_report"}


def _inline_refs(schema: dict) -> dict:
    """Rozwija $ref/$defs z Pydantic do płaskiego schematu (małe modele i Ollama gubią się na $ref)."""
    defs = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)


def _simplify(node):
    """Upraszcza schemat: usuwa 'title'/'default', zamienia anyOf[X, null] na type: [X, 'null']."""
    if isinstance(node, list):
        return [_simplify(v) for v in node]
    if not isinstance(node, dict):
        return node
    node = {k: _simplify(v) for k, v in node.items() if k not in ("title", "default")}
    options = node.get("anyOf")
    if options and any(o.get("type") == "null" for o in options):
        rest = [o for o in options if o.get("type") != "null"]
        if len(rest) == 1 and "type" in rest[0]:
            node.pop("anyOf")
            merged = dict(rest[0])
            merged["type"] = [rest[0]["type"], "null"]
            node.update(merged)
    return node


def _build_parameters() -> dict:
    schema = _simplify(_inline_refs(RegisterPatientArgs.model_json_schema()))
    schema.pop("description", None)          # opis toola jest wyżej, nie dublujemy
    props = schema.get("properties", {})
    for field in HIDDEN_FIELDS:
        props.pop(field, None)
    props["patient_id"] = {"type": ["string", "null"], "description": PATIENT_ID_HINT}
    props[REASON_ARG] = {
        "type": "string",
        "description": "Jedno krótkie zdanie, po co wywołujesz narzędzie.",
    }
    schema["required"] = [REASON_ARG]       # reszta opcjonalna: brak = nieznane
    return schema


TOOL_DEFINITION = {                          # format Ollamy (zagnieżdżony "function")
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": DESCRIPTION,
        "parameters": _build_parameters(),
    },
}


# =============================================================================
# 2. NORMALIZACJA ARGUMENTÓW (małe modele lubią pisać "tak", "34", "nieznane")
# =============================================================================

UNKNOWN_WORDS = {"", "null", "none", "nieznane", "nieznany", "nie wiadomo", "brak danych", "unknown", "?"}
YES_WORDS = {"tak", "true", "yes", "1"}
NO_WORDS = {"nie", "false", "no", "0"}


def _bool_fields() -> set[str]:
    fields = set()
    for name, info in RegisterPatientArgs.model_fields.items():
        if "bool" in str(info.annotation):
            fields.add(name)
    return fields


BOOL_FIELDS = _bool_fields()


def _normalize(args: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in args.items():
        if isinstance(value, str):
            low = value.strip().lower()
            if low in UNKNOWN_WORDS:
                continue                     # brak pola = nieznane
            if key in BOOL_FIELDS:
                if low in YES_WORDS:
                    value = True
                elif low in NO_WORDS:
                    value = False
        if value is None:
            continue
        if key in ("injuries", "conditions", "treatment_given") and not isinstance(value, list):
            value = [value]                  # model podał pojedynczy element zamiast listy
        out[key] = value
    return out


def _validation_message(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        field = ".".join(str(p) for p in e["loc"])
        parts.append(f"{field}: {e['msg']}")
    return "Błędne pola: " + "; ".join(parts) + ". Popraw te pola i wywołaj narzędzie ponownie."


# =============================================================================
# 3. HANDLER
# =============================================================================


def _summary(p: Patient) -> str:
    color = p.color_pl
    label = f" ({p.label})" if p.label else ""
    role = f", potrzebna kompetencja: {p.required_role}" if p.required_role else ""
    return f"{p.id}{label}: {color.upper()}{role}. Powód: {p.triage_reason}"


def handle(args: dict[str, Any], *, con, raw_report: str) -> dict[str, Any]:
    if not isinstance(args, dict):
        return {"ok": False, "error": "Argumenty muszą być obiektem JSON."}
    args = dict(args)
    args.pop(REASON_ARG, None)
    patient_id = args.pop("patient_id", None)
    if isinstance(patient_id, str) and patient_id.strip().lower() in UNKNOWN_WORDS:
        patient_id = None

    # 1. walidacja
    try:
        parsed = RegisterPatientArgs(**_normalize(args), raw_report=raw_report)
    except ValidationError as err:
        return {"ok": False, "error": _validation_message(err)}

    # 2. nowy pacjent czy aktualizacja
    existing = None
    if patient_id:
        existing = db.get_patient(con, patient_id)
        if existing is None:
            ids = ", ".join(_db_patient_ids(con)) or "brak"
            return {"ok": False, "error": f"Brak rannego o id {patient_id}. Dostępni ranni: {ids}."}
    else:
        patient_id = db.next_patient_id(con)

    # 3. kontrola słowami kluczowymi — tylko przy pierwszym meldunku
    #    (aktualizacja to zwykle odpowiedź operatora, np. "nie, nie ma krwotoku" — nie pytamy w kółko)
    discrepancies = [] if existing else find_discrepancies(raw_report, parsed)

    # 4. logika
    patient, missing = build_card(parsed, patient_id, existing=existing, cell_lookup=_cell_lookup(con))

    needs_info = bool(missing or discrepancies)

    # 5. zapis (zawsze — także niepełna karta, żeby nic nie przepadło).
    #    Niepełna karta = triage_color NULL ("nieoceniony"); assign_specialists ma takie pomijać.
    #    db.save_patient sam zapisuje wpis "patient.save" w dzienniku audytowym.
    db.save_patient(con, patient)
    _db_audit(con, {
        "action": "update" if existing else "create",
        "patient_id": patient_id,
        "triage_color": patient.triage_color,
        "missing": missing,
        "discrepancies": [d["field"] for d in discrepancies],
        "raw_report": raw_report,
    })

    # 6. odpowiedź
    if needs_info:
        question = discrepancies[0]["question"] if discrepancies else question_for(missing)
        return {
            "ok": False,
            "status": "needs_info",
            "patient_id": patient_id,
            "missing": missing + [d["field"] for d in discrepancies],
            "question": question,
            "note": f"Karta {patient_id} zapisana, ale wymaga uzupełnienia. Zadaj operatorowi pytanie, "
                    f"a odpowiedź przekaż z patient_id='{patient_id}'.",
        }
    return {
        "ok": True,
        "status": "registered" if not existing else "updated",
        "patient_id": patient_id,
        "triage_color": patient.triage_color,
        "evac_priority": patient.evac_priority,
        "summary": _summary(patient),
    }