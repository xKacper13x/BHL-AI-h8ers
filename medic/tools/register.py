"""
Tool register_patient - warstwa między LLM-em a logiką.

LLM czyta chaotyczny meldunek i wypełnia argumenty (schemat = formularz).
Plik robi:
  1. walidację i zamianę typów ("34" -> 34, "tak" -> True, "nieznane" -> None),
  2. kontrolę słowami kluczowymi (medic.logic.consistency) — tylko przy nowym pacjencie,
  3. wywołanie medic.logic.card.build_card (SALT, macierz urazów, kompetencja),
  4. zapis do bazy (db.save_patient) i wpis do dziennika audytowego,
  5. odpowiedź w umówionym formacie: ok / needs_info / error.
  Opcjonalnie: zdjęcie rany (image_path) -> klasyfikator YOLO (medic.vision.wound_classifier).
  Zdjęcie niczego nie wpisuje samo do karty: wynik trafia do notatek, a niezgodność
  z meldunkiem kończy się pytaniem do operatora. Błąd zdjęcia nie blokuje rejestracji.

Meldunek (raw_report) NIE pochodzi od LLM-a - agent przekazuje oryginalny tekst operatora,
żeby model nie mógł go sparafrazować.

Użycie w agencie:
    from medic.tools import register
    tools = [register.TOOL_DEFINITION, ...]
    wynik = register.handle(arguments, con=con, raw_report=ostatnia_wiadomosc_operatora)
zwracam słownik {
  "ok": true,
  "status": "registered",
  "patient_id": "P-0003",
  "triage_color": "YELLOW",
  "evac_priority": "priority",
  "summary": "P-0003 (mężczyzna ~70): ŻÓŁTY, potrzebna kompetencja: triage. Powód: SORT: chodzi; brak bezpośredniego zagrożenia życia; poważne obrażenia: head_injury (nigdy zielony)",
  "image": {"finding": "rana szarpana", "confidence": 0.86, "low_confidence": false}
}
"""
import contextlib
import copy
import re
import sys
from typing import Any

from pydantic import ValidationError

from medic.db import db
from medic.db.models import Patient, RegisterPatientArgs
from medic.logic.card import build_card
from medic.logic.consistency import find_discrepancies, find_image_discrepancies
from medic.logic.salt_triage import question_for

TOOL_NAME = "register_patient"
REASON_ARG = "reason"

# BAZA - jedyne miejsce, które dotyka medic/db/db.py


def _db_patient_ids(con) -> list[str]:
    return [p.id for p in db.list_patients(con, active_only=False)]


def _db_audit(con, payload: dict[str, Any]) -> None:
    with con:                                # db.audit sam nie zatwierdza transakcji
        db.audit(con, "agent", TOOL_NAME, payload)


def _cell_lookup(con):
    return lambda region, nature: db.get_cell(con, region, nature)


# 1. SCHEMAT (to widzi model)

DESCRIPTION = (
    (RegisterPatientArgs.__doc__ or "").strip() + " "
    "Jeden ranny = jedno wywołanie; kilku rannych w meldunku = kilka wywołań. "
    "Pola, którego meldunek nie podaje, NIE wpisuj — nigdy nie zgaduj. "
    "Gdy narzędzie zwróci status needs_info, zadaj operatorowi pytanie z pola question, "
    "a jego odpowiedź przekaż w kolejnym wywołaniu z tym samym patient_id."
)

# Opisy pól są w medic/db/models.py (RegisterPatientArgs) — tam je poprawiajcie.
PATIENT_ID_HINT = "Podaj TYLKO przy aktualizacji istniejącego rannego (np. 'P-0003'). Nowy ranny: pomiń."

IMAGE_PATH_HINT = (
    "Ścieżka do zdjęcia rany, np. 'data/zdjecia/rana1.jpg'. Podaj TYLKO, jeśli operator "
    "wpisał ją w wiadomości. Nigdy nie wymyślaj ścieżki. Brak zdjęcia: pomiń."
)

# Pola ukryte przed schematem LLM (dokłada je kod albo są nadmiarowe i prowokują halucynacje małych modeli;
# w Pythonie i bazie nadal działają, jeśli zostaną przekazane programowo).
HIDDEN_FIELDS = {
    "raw_report",
    "description",
    "mechanism",
    "location",
    "bleeding_site",
    "tourniquet_time",
}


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
    # Odchudzenie zagnieżdżonego InjuryInput: bez wolnotekstowego 'note' (zostaje type, region, severity)
    inj_items = (props.get("injuries") or {}).get("items")
    if isinstance(inj_items, dict) and isinstance(inj_items.get("properties"), dict):
        inj_items["properties"].pop("note", None)
    props["patient_id"] = {"type": ["string", "null"], "description": PATIENT_ID_HINT}
    props["image_path"] = {"type": ["string", "null"], "description": IMAGE_PATH_HINT}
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


# 2. NORMALIZACJA ARGUMENTÓW (małe modele lubią pisać "tak", "34", "nieznane")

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


PERFUSION_ALIASES = {
    "ok": "ok",
    "tak": "ok",
    "true": "ok",
    "yes": "ok",
    "obecne": "ok",
    "wyczuwalne": "ok",
    "prawidlowe": "ok",
    "prawidłowe": "ok",
    "dobre": "ok",
    "poor": "poor",
    "nie": "poor",
    "false": "poor",
    "no": "poor",
    "brak": "poor",
    "slabe": "poor",
    "słabe": "poor",
    "niewyczuwalne": "poor",
}
MENTAL_ALIASES = {
    "a": "A",
    "przytomny": "A",
    "przytomna": "A",
    "alert": "A",
    "v": "V",
    "glos": "V",
    "głos": "V",
    "reaguje na glos": "V",
    "reaguje na głos": "V",
    "wykonuje polecenia": "V",
    "tak": "V",
    "p": "P",
    "bol": "P",
    "ból": "P",
    "reaguje na bol": "P",
    "reaguje na ból": "P",
    "u": "U",
    "nieprzytomny": "U",
    "nieprzytomna": "U",
    "nie reaguje": "U",
    "brak reakcji": "U",
    "nie": "U",
}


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
            elif key == "perfusion":
                value = PERFUSION_ALIASES.get(low, low)
            elif key == "mental_status":
                value = MENTAL_ALIASES.get(low, value.strip().upper())
            elif key in ("age", "resp_rate"):
                m = re.search(r"\d+", low)
                if m:
                    value = int(m.group(0))
        elif isinstance(value, bool) and key == "perfusion":
            value = "ok" if value else "poor"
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


# 3. ZDJĘCIE RANY (opcjonalne)


def _analyze_image(image_path: str) -> dict[str, Any]:
    """Uruchamia klasyfikator. Nigdy nie rzuca wyjątku: błąd wraca jako {"error": ...}."""
    try:
        from medic.vision.wound_classifier import VisionUnavailable, classify
    except ImportError as exc:
        return {"error": f"Moduł analizy zdjęć niedostępny: {exc}"}
    try:
        # biblioteki ML potrafią pisać na stdout, a stdout jest zarezerwowany dla protokołu ACP
        with contextlib.redirect_stdout(sys.stderr):
            return classify(image_path)
    except FileNotFoundError:
        return {"error": f"Nie znaleziono zdjęcia: {image_path}. Sprawdź ścieżkę."}
    except VisionUnavailable as exc:
        return {"error": f"Analiza zdjęć niedostępna: {exc}"}
    except Exception as exc:                 # uszkodzony plik, zły format itp.
        print(f"[medic] image analysis failed: {exc!r}", file=sys.stderr)
        return {"error": f"Nie udało się przeanalizować zdjęcia: {exc}"}


def _image_note(image: dict[str, Any]) -> str:
    top = ", ".join(f"{t['label_pl']} {t['confidence']:.0%}" for t in image.get("top", []))
    flag = " (wynik niepewny)" if image.get("low_confidence") else ""
    return f"Zdjęcie {image['image']}: {image['label_pl']}{flag}. Top: {top}."


def _image_summary(image: dict[str, Any]) -> dict[str, Any]:
    """Krótka wersja wyniku dla modelu."""
    if "error" in image:
        return {"error": image["error"]}
    return {
        "finding": image["label_pl"],
        "confidence": image["confidence"],
        "low_confidence": image["low_confidence"],
    }


# 4. HANDLER

def _summary(p: Patient) -> str:
    color = p.color_pl
    label = f" ({p.label})" if p.label else ""
    role = f", potrzebna kompetencja: {p.required_role}" if p.required_role else ""
    return f"{p.id}{label}: {color.upper()}{role}. Powód: {p.triage_reason}"


def handle(
    args: dict[str, Any],
    *,
    con,
    raw_report: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not isinstance(args, dict):
        return {"ok": False, "error": "Argumenty muszą być obiektem JSON."}
    args = dict(args)
    args.pop(REASON_ARG, None)
    patient_id = args.pop("patient_id", None)
    if isinstance(patient_id, str) and patient_id.strip().lower() in UNKNOWN_WORDS:
        patient_id = None
    image_path = args.pop("image_path", None)
    if not isinstance(image_path, str) or image_path.strip().lower() in UNKNOWN_WORDS:
        image_path = None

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

    # 3b. zdjęcie rany (opcjonalne) — sprawdzamy też przy aktualizacji, bo zdjęcie może dojść później
    image = _analyze_image(image_path) if image_path else None
    if image and "error" not in image:
        discrepancies += find_image_discrepancies(image, parsed)

    # 3c. stany niepasujące do meldunku (differential) czekają na potwierdzenie operatora
    drop = {d["drop_condition"] for d in discrepancies if d.get("drop_condition")}
    if drop:
        parsed = parsed.model_copy(update={"conditions": [c for c in parsed.conditions if c not in drop]})

    # 4. logika
    patient, missing = build_card(parsed, patient_id, existing=existing, cell_lookup=_cell_lookup(con))

    needs_info = bool(missing or discrepancies)

    if image and "error" not in image:
        note = _image_note(image)
        old_notes = patient.notes or ""
        if note not in old_notes:
            patient = patient.model_copy(update={"notes": f"{old_notes}\n{note}".strip()})

    # 5. zapis:
    #    - dla niepełnej karty (needs_info, triage_color NULL) zapisujemy roboczy szkic,
    #      żeby kolejna odpowiedź operatora trafiła pod to samo patient_id;
    #    - dla gotowej karty: przy dry_run=True zwracamy propozycję do zatwierdzenia przez
    #      operatora (session/request_permission w ACP / potwierdzenie w chat.py);
    #      przy dry_run=False zapisujemy od razu (np. wywołania skryptowe / smoke_test).
    audit_payload = {
        "action": "update" if existing else "create",
        "patient_id": patient_id,
        "triage_color": patient.triage_color,
        "missing": missing,
        "discrepancies": [d["field"] for d in discrepancies],
        "raw_report": raw_report,
        "image": image,
    }

    image_info = {"image": _image_summary(image)} if image else {}
    if needs_info:
        db.save_patient(con, patient)
        _db_audit(con, audit_payload)
        question = discrepancies[0]["question"] if discrepancies else question_for(missing)
        return {
            "ok": False,
            "status": "needs_info",
            "patient_id": patient_id,
            "missing": missing + [d["field"] for d in discrepancies],
            "question": question,
            "note": f"Karta {patient_id} zapisana jako szkic, wymaga uzupełnienia. Zadaj operatorowi pytanie, "
                    f"a odpowiedź przekaż z patient_id='{patient_id}'.",
            **image_info,
        }

    is_first_finalization = existing is None or existing.triage_color is None
    if dry_run:
        with con:
            db.audit(
                con,
                "agent",
                "patient.propose",
                {
                    "patient_id": patient_id,
                    "is_new": is_first_finalization,
                    "triage_color": patient.triage_color,
                    "previous_triage_color": existing.triage_color if existing else None,
                    "evac_priority": patient.evac_priority,
                },
            )
        return {
            "ok": True,
            "dry_run": True,
            "pending_approval": True,
            "status": "registered" if is_first_finalization else "updated",
            "patient_id": patient_id,
            "triage_color": patient.triage_color,
            "evac_priority": patient.evac_priority,
            "summary": _summary(patient),
            "pending_registration": {
                "patient": patient.model_dump(mode="json"),
                "audit_payload": audit_payload,
                "is_new": is_first_finalization,
                "had_draft": existing is not None and existing.triage_color is None,
                "previous_triage_color": existing.triage_color if existing else None,
            },
            **image_info,
        }

    db.save_patient(con, patient)
    _db_audit(con, audit_payload)

    return {
        "ok": True,
        "status": "registered" if is_first_finalization else "updated",
        "patient_id": patient_id,
        "triage_color": patient.triage_color,
        "evac_priority": patient.evac_priority,
        "summary": _summary(patient),
        **image_info,
    }