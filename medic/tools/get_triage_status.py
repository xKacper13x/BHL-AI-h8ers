"""
get_triage_status: odczyt aktualnej kolejki triażowej (SALT), priorytetów ewakuacji,
oczekujących propozycji (sprzęt + specjaliści), stanu zasobów oraz raportu MIST.

Narzędzie wyłącznie do odczytu (read-only) — nie modyfikuje kart pacjentów,
stanu personelu ani magazynu.

Obsługuje dwa tryby:
  1. patient=None (domyślnie): pełna tablica triażowa posortowana wg pilności
     (RED -> nieocenieni -> YELLOW -> GREEN -> BLACK, potem FIFO created_at),
     liczniki kolorów/statusów/ewakuacji, alarmy (np. RED bez opieki, braki magazynowe)
     oraz obciążenie personelu na służbie.
  2. patient="<imię/nazwisko/etykieta/ID>": szczegółowa karta poszkodowanego
     wraz z deterministycznym raportem MIST (Mechanism, Injuries, Signs, Treatment)
     i brakującymi polami SALT, jeśli karta jest jeszcze niepełna.
"""
from __future__ import annotations

import copy
import sqlite3
from contextlib import contextmanager
from enum import Enum
from typing import Any, Iterator

from pydantic import ValidationError

from medic.constants import (
    INJURY_TYPE_PL,
    TRIAGE_ALGORITHM,
    TRIAGE_ORDER,
    PatientStatus,
    TriageColor,
)
from medic.db import db as _db
from medic.db.models import TRIAGE_PL, GetTriageStatusArgs, InventoryItem, Patient, Staff, tool_schema
from medic.logic import taxonomy as _taxonomy
from medic.logic.salt_triage import salt_triage

NAME = "get_triage_status"
TOOL_NAME = NAME
ARGS = GetTriageStatusArgs
TOOL_SCHEMA = tool_schema(NAME, GetTriageStatusArgs)

INACTIVE_STATUSES = {PatientStatus.EVACUATED.value, PatientStatus.DECEASED.value}
UNKNOWN_WORDS = {"", "null", "none", "brak", "wszyscy", "wszystkie", "all", "calosc", "całość"}

STATUS_PL = {
    "waiting": "oczekuje",
    "assigned": "w opiece",
    "evacuated": "ewakuowany",
    "deceased": "zmarły",
}
EVAC_PL = {
    "urgent": "URGENT (pilny)",
    "priority": "PRIORITY (priorytetowy)",
    "routine": "ROUTINE (rutynowy)",
    "none": "NONE (brak)",
}
COLOR_ALIASES = {
    "red": "RED",
    "czerwony": "RED",
    "czerwoni": "RED",
    "czerwone": "RED",
    "yellow": "YELLOW",
    "żółty": "YELLOW",
    "zolty": "YELLOW",
    "żółci": "YELLOW",
    "zolci": "YELLOW",
    "green": "GREEN",
    "zielony": "GREEN",
    "zieloni": "GREEN",
    "black": "BLACK",
    "czarny": "BLACK",
    "czarni": "BLACK",
}
STATUS_ALIASES = {
    "waiting": "waiting",
    "oczekuje": "waiting",
    "oczekujacy": "waiting",
    "oczekujący": "waiting",
    "bez opieki": "waiting",
    "assigned": "assigned",
    "przypisany": "assigned",
    "przypisani": "assigned",
    "w opiece": "assigned",
    "evacuated": "evacuated",
    "ewakuowany": "evacuated",
    "ewakuowani": "evacuated",
    "deceased": "deceased",
    "zmarly": "deceased",
    "zmarły": "deceased",
    "zmarli": "deceased",
}
YES_WORDS = {"tak", "true", "yes", "1"}
NO_WORDS = {"nie", "false", "no", "0"}


# ---------------------------------------------------------------------------
# Uproszczony schemat dla lokalnego LLM (bez $defs/$ref/anyOf)
# ---------------------------------------------------------------------------
def _simplify_schema(node: Any) -> Any:
    if isinstance(node, list):
        return [_simplify_schema(v) for v in node]
    if not isinstance(node, dict):
        return node
    defs = node.pop("$defs", None)
    if defs:
        def _inline(n: Any) -> Any:
            if isinstance(n, dict):
                if "$ref" in n:
                    return _inline(copy.deepcopy(defs[n["$ref"].split("/")[-1]]))
                return {k: _inline(v) for k, v in n.items()}
            if isinstance(n, list):
                return [_inline(v) for v in n]
            return n
        node = _inline(node)

    node = {k: _simplify_schema(v) for k, v in node.items() if k not in ("title", "default")}
    options = node.get("anyOf")
    if options and any(o.get("type") == "null" for o in options):
        rest = [o for o in options if o.get("type") != "null"]
        if len(rest) == 1 and "type" in rest[0]:
            node.pop("anyOf")
            merged = dict(rest[0])
            merged["type"] = [rest[0]["type"], "null"]
            node.update(merged)
    return node


def _build_tool_definition() -> dict[str, Any]:
    params = _simplify_schema(GetTriageStatusArgs.model_json_schema())
    params.pop("description", None)
    return {
        "type": "function",
        "function": {
            "name": NAME,
            "description": (GetTriageStatusArgs.__doc__ or "").strip(),
            "parameters": params,
        },
    }


TOOL_DEFINITION = _build_tool_definition()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _val(x: Any) -> str:
    if x is None:
        return ""
    return str(x.value if isinstance(x, Enum) else x)


@contextmanager
def _connection(con: sqlite3.Connection | None) -> Iterator[sqlite3.Connection]:
    if con is not None:
        yield con
        return
    own = _db.connect()
    try:
        yield own
    finally:
        own.close()


def _queue_sort_key(p: Patient) -> tuple[float, str, str]:
    """Zgodne z db.triage_board() i assignment.py: RED (0) -> nieocenieni (0.5) -> YELLOW (1) -> GREEN (2) -> BLACK (3)."""
    raw = _val(p.triage_color).upper() if p.triage_color else ""
    try:
        order: float = float(TRIAGE_ORDER[TriageColor(raw)])
    except (ValueError, KeyError):
        order = 0.5
    return (order, p.created_at or "", p.id)


def _regions_pl() -> dict[str, str]:
    return {r["id"]: r["name_pl"] for r in _taxonomy.load().get("regions", [])}


def _conditions_pl() -> dict[str, str]:
    return {c["id"]: c["name_pl"] for c in _taxonomy.load().get("conditions", [])}


def _missing_salt_fields(p: Patient) -> list[str]:
    if p.triage_color is not None:
        return []
    res = salt_triage(
        {
            "age": p.age,
            "can_walk": p.can_walk,
            "breathing": p.breathing,
            "resp_rate": p.resp_rate,
            "perfusion": _val(p.perfusion) or None,
            "mental_status": _val(p.mental_status) or None,
            "severe_bleeding": p.severe_bleeding,
            "tourniquet_time": p.tourniquet_time,
            "injury_types": [_val(t) for t in p.injury_tags] or [_val(i.type) for i in p.injuries],
        }
    )
    return list(res.get("missing") or [])


def _format_proposal_summary(
    proposal: dict[str, Any] | None,
    inv_by_id: dict[str, InventoryItem],
) -> dict[str, Any] | None:
    """Obsługuje zarówno format słownikowy {'specialist': ..., 'supplies': ...}, jak i {'type': 'assign'/'self_care'}."""
    if not proposal or not isinstance(proposal, dict):
        return None

    summary: dict[str, Any] = {}
    parts: list[str] = []

    spec = proposal.get("specialist")
    if isinstance(spec, dict):
        if spec.get("action") == "assign" and spec.get("staff_id"):
            summary["specialist"] = {
                "staff_id": spec["staff_id"],
                "staff_name": spec.get("staff_name"),
            }
            parts.append(f"specjalista → {spec.get('staff_name') or spec['staff_id']} ({spec['staff_id']})")
        elif spec.get("action") == "unassign":
            summary["specialist"] = {"action": "unassign", "previous_staff_id": spec.get("previous_staff_id")}
            parts.append(f"zwolnienie specjalisty {spec.get('previous_staff_id')}")
    elif proposal.get("type") == "assign" and proposal.get("staff_id"):
        summary["specialist"] = {
            "staff_id": proposal["staff_id"],
            "staff_name": proposal.get("staff_name"),
        }
        parts.append(f"specjalista → {proposal.get('staff_name') or proposal['staff_id']} ({proposal['staff_id']})")
    elif proposal.get("type") == "self_care":
        summary["self_care"] = {"level": proposal.get("level")}
        parts.append(f"samopomoc ({proposal.get('level') or 'instrukcja'})")

    sup = proposal.get("supplies")
    if isinstance(sup, list) and sup:
        items_desc = []
        resolved_sup = []
        for s in sup:
            iid = s.get("item_id", "?")
            qty = int(s.get("qty", 1))
            inv_item = inv_by_id.get(iid)
            name = inv_item.name if inv_item else iid
            resolved_sup.append({"item_id": iid, "name": name, "qty": qty})
            items_desc.append(f"{name} x{qty}")
        summary["supplies"] = resolved_sup
        parts.append("sprzęt → " + ", ".join(items_desc))

    if not summary:
        return None
    summary["text"] = "; ".join(parts)
    return summary


def build_mist_report(
    p: Patient,
    staff_by_id: dict[str, Staff],
    inv_by_id: dict[str, InventoryItem],
) -> dict[str, str]:
    """Deterministyczny raport MIST (Mechanism, Injuries, Signs, Treatment) z karty pacjenta."""
    reg_pl = _regions_pl()
    cond_pl = _conditions_pl()

    # M — Mechanism
    mech_parts: list[str] = []
    if p.mechanism:
        mech_parts.append(p.mechanism)
    if p.age is not None:
        mech_parts.append(f"wiek ~{p.age} lat")
    if p.location:
        mech_parts.append(f"miejsce: {p.location}")
    mechanism = ", ".join(mech_parts) if mech_parts else "brak danych w meldunku"

    # I — Injuries (+ rozpoznane stany nagłe i ICD-10)
    inj_parts: list[str] = []
    for inj in p.injuries:
        t_pl = INJURY_TYPE_PL.get(_val(inj.type), _val(inj.type))
        r_pl = reg_pl.get(_val(inj.region), _val(inj.region)) if inj.region else None
        piece = f"{t_pl} ({r_pl.lower()})" if r_pl else t_pl
        if inj.severity:
            piece += f" [{_val(inj.severity)}]"
        if inj.note:
            piece += f" — {inj.note}"
        inj_parts.append(piece)
    for cid in p.conditions:
        c_key = _val(cid)
        inj_parts.append(f"stan: {cond_pl.get(c_key, c_key)}")
    if p.icd10:
        inj_parts.append(f"ICD-10: {', '.join(p.icd10)}")
    injuries = "; ".join(inj_parts) if inj_parts else "brak opisanych obrażeń"

    # S — Signs (parametry życiowe)
    sign_parts: list[str] = []
    if p.severe_bleeding is True:
        b_site = reg_pl.get(_val(p.bleeding_site), _val(p.bleeding_site)) if p.bleeding_site else None
        sign_parts.append(f"masywny krwotok ({b_site.lower()})" if b_site else "masywny krwotok")
    elif p.severe_bleeding is False:
        sign_parts.append("brak masywnego krwotoku")

    if p.breathing is True:
        sign_parts.append(f"oddech {p.resp_rate}/min" if p.resp_rate is not None else "oddycha samodzielnie")
    elif p.breathing is False:
        sign_parts.append("BRAK ODDECHU")

    if p.perfusion:
        perf_val = _val(p.perfusion)
        sign_parts.append("tętno obwodowe obecne (ok)" if perf_val == "ok" else "brak tętna obwodowego (poor)")

    if p.mental_status:
        sign_parts.append(f"AVPU: {_val(p.mental_status)}")

    if p.can_walk is True:
        sign_parts.append("chodzi samodzielnie")
    elif p.can_walk is False:
        sign_parts.append("leżący / nie chodzi")

    signs = ", ".join(sign_parts) if sign_parts else "brak zmierzonych parametrów życiowych"

    # T — Treatment (udzielona pomoc, staza, wydany sprzęt, przypisany personel)
    treat_parts: list[str] = []
    if p.tourniquet_time:
        treat_parts.append(f"staza założona o {p.tourniquet_time}")
    for tr in p.treatment_given:
        treat_parts.append(tr.action)
    for sa in p.allocated_supplies:
        item = inv_by_id.get(sa.item_id)
        treat_parts.append(f"{item.name if item else sa.item_id} x{sa.qty}")
    if p.assigned_staff_id:
        st = staff_by_id.get(p.assigned_staff_id)
        treat_parts.append(f"opieka: {st.name} ({st.role})" if st else f"opieka: {p.assigned_staff_id}")
    treatment = "; ".join(treat_parts) if treat_parts else "brak udokumentowanych zabiegów"

    return {
        "M_mechanism": mechanism,
        "I_injuries": injuries,
        "S_signs": signs,
        "T_treatment": treatment,
    }


def _patient_entry(
    p: Patient,
    staff_by_id: dict[str, Staff],
    inv_by_id: dict[str, InventoryItem],
    include_mist: bool = False,
) -> dict[str, Any]:
    reg_pl = _regions_pl()
    cond_pl = _conditions_pl()
    color = _val(p.triage_color) or None
    status_val = _val(p.status) or "waiting"
    evac = _val(p.evac_priority) or None
    staff_obj = staff_by_id.get(p.assigned_staff_id) if p.assigned_staff_id else None

    short_injuries = [
        (
            f"{INJURY_TYPE_PL.get(_val(i.type), _val(i.type))}"
            + (f" ({reg_pl.get(_val(i.region), _val(i.region)).lower()})" if i.region else "")
        )
        for i in p.injuries
    ]
    short_injuries += [cond_pl.get(_val(c), _val(c)) for c in p.conditions]

    supplies_list = [
        {
            "item_id": sa.item_id,
            "name": inv_by_id[sa.item_id].name if sa.item_id in inv_by_id else sa.item_id,
            "qty": sa.qty,
        }
        for sa in p.allocated_supplies
    ]
    prop_summary = _format_proposal_summary(p.proposal, inv_by_id)
    missing_fields = _missing_salt_fields(p)

    entry: dict[str, Any] = {
        "patient_id": p.id,
        "display": _db.patient_display(p),
        "name": p.name,
        "label": p.label,
        "triage_color": color,
        "triage_color_pl": TRIAGE_PL.get(color, "nieoceniony"),
        "evac_priority": evac,
        "status": status_val,
        "status_pl": STATUS_PL.get(status_val, status_val),
        "required_role": p.required_role,
        "assigned_staff_id": p.assigned_staff_id,
        "assigned_staff_name": staff_obj.name if staff_obj else None,
        "injuries_summary": short_injuries,
        "allocated_supplies": supplies_list,
        "pending_proposal": prop_summary,
        "missing_triage_fields": missing_fields,
        "location": p.location,
        "created_at": p.created_at,
    }
    if include_mist:
        entry["triage_reason"] = p.triage_reason
        entry["mist"] = build_mist_report(p, staff_by_id, inv_by_id)
    return entry


def _resources_summary(con: sqlite3.Connection) -> dict[str, Any]:
    all_staff = _db.list_staff(con)
    on_duty = [s for s in all_staff if s.on_duty]
    used_slots = sum(s.current_load for s in on_duty)
    total_slots = sum(s.max_load for s in on_duty)
    free_slots = sum(max(0, s.max_load - s.current_load) for s in on_duty)

    low_items = _db.low_stock(con)
    depleted = [it["name"] for it in low_items if it["quantity"] == 0]

    return {
        "staff": {
            "on_duty_count": len(on_duty),
            "off_duty_count": len(all_staff) - len(on_duty),
            "used_slots": used_slots,
            "total_slots": total_slots,
            "free_slots": free_slots,
            "members": [
                {
                    "id": s.id,
                    "name": s.name,
                    "role": s.role,
                    "load": f"{s.current_load}/{s.max_load}",
                    "current_load": s.current_load,
                    "max_load": s.max_load,
                    "fatigue": s.fatigue,
                    "has_capacity": s.has_capacity,
                }
                for s in on_duty
            ],
        },
        "inventory_alerts": {
            "low_stock_count": len(low_items),
            "depleted_items": depleted,
            "low_stock_items": [
                {
                    "id": it["id"],
                    "name": it["name"],
                    "quantity": it["quantity"],
                    "min_quantity": it["min_quantity"],
                    "unit": it["unit"],
                }
                for it in low_items
            ],
        },
    }


# ---------------------------------------------------------------------------
# Główna logika narzędzia
# ---------------------------------------------------------------------------
def get_triage_status(
    patient: str | None = None,
    triage_color: str | None = None,
    status: str | None = None,
    include_inactive: bool = False,
    include_resources: bool = True,
    con: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    """Zwraca pełny status kolejki triażowej albo szczegółową kartę i raport MIST pojedynczego pacjenta."""
    with _connection(con) as c:
        staff_by_id = {s.id: s for s in _db.list_staff(c)}
        inv_by_id = {it.id: it for it in _db.list_inventory(c)}

        # Tryb 1: szczegółowy status i raport MIST konkretnego pacjenta
        if patient and patient.strip().lower() not in UNKNOWN_WORDS:
            p, cands = _db.resolve_patient(c, patient.strip())
            if p is None and cands:
                lines = [f"Pasuje kilku pacjentów do '{patient}' — doprecyzuj:"]
                for cand in cands:
                    c_col = (cand.triage_color or "NIEOCENIONY")
                    lines.append(f"  - {_db.patient_display(cand)} [{c_col}, status: {STATUS_PL.get(_val(cand.status), _val(cand.status))}]")
                return {
                    "ok": False,
                    "error": "ambiguous",
                    "text": "\n".join(lines),
                    "candidates": [cand.id for cand in cands],
                }
            if p is None:
                active = _db.list_patients(c, active_only=True)
                avail = ", ".join(_db.patient_display(x) for x in active) or "brak zarejestrowanych pacjentów"
                return {
                    "ok": False,
                    "error": "not_found",
                    "text": f"Nie znaleziono pacjenta '{patient}'. Aktywni pacjenci: {avail}.",
                }

            card = _patient_entry(p, staff_by_id, inv_by_id, include_mist=True)
            mist = card["mist"]
            color_tag = card["triage_color"] or "NIEOCENIONY"
            evac_str = EVAC_PL.get(card["evac_priority"] or "", "do ustalenia")

            lines = [
                f"Karta pacjenta: {card['display']} | Triaż ({TRIAGE_ALGORITHM}): {color_tag} ({card['triage_color_pl']}) | Ewakuacja: {evac_str}",
                f"Status: {card['status_pl']}"
                + (f" — {card['assigned_staff_name']} ({card['assigned_staff_id']})" if card["assigned_staff_name"] else " — bez przypisanego specjalisty"),
            ]
            if card.get("triage_reason"):
                lines.append(f"Uzasadnienie triażu: {card['triage_reason']}")
            if card["missing_triage_fields"]:
                lines.append(f"[!] Karta niepełna — brakuje pól SALT: {', '.join(card['missing_triage_fields'])}")
            if card["pending_proposal"]:
                lines.append(f"[PROPOZYCJA DO ZATWIERDZENIA] {card['pending_proposal']['text']}")
            lines += [
                "",
                "Raport MIST:",
                f"  M (Mechanizm): {mist['M_mechanism']}",
                f"  I (Obrażenia): {mist['I_injuries']}",
                f"  S (Parametry): {mist['S_signs']}",
                f"  T (Leczenie):  {mist['T_treatment']}",
            ]
            return {
                "ok": True,
                "mode": "single_patient",
                "triage_algorithm": TRIAGE_ALGORITHM,
                "patient": card,
                "mist": mist,
                "text": "\n".join(lines),
            }

        # Tryb 2: cała kolejka triażowa + opcjonalne filtry + zasoby
        effective_include_inactive = include_inactive or (status in INACTIVE_STATUSES)
        all_patients = _db.list_patients(c, active_only=not effective_include_inactive)
        all_patients.sort(key=_queue_sort_key)

        color_filter = triage_color.upper() if triage_color else None
        status_filter = status.lower() if status else None

        filtered: list[Patient] = []
        for p in all_patients:
            if color_filter and (_val(p.triage_color).upper() != color_filter):
                continue
            if status_filter and (_val(p.status).lower() != status_filter):
                continue
            filtered.append(p)

        # Liczniki globalne dla wszystkich aktywnych pacjentów (niezależnie od filtra widoku)
        active_all = [p for p in _db.list_patients(c, active_only=True) if _val(p.status) not in INACTIVE_STATUSES]
        by_color = {"RED": 0, "YELLOW": 0, "GREEN": 0, "BLACK": 0, "UNTRIAGED": 0}
        by_status = {"waiting": 0, "assigned": 0, "evacuated": 0, "deceased": 0}
        by_evac = {"urgent": 0, "priority": 0, "routine": 0, "none": 0}

        for p in _db.list_patients(c, active_only=False):
            st = _val(p.status) or "waiting"
            if st in by_status:
                by_status[st] += 1

        unassigned_red: list[str] = []
        untriaged_ids: list[str] = []
        pending_proposals: list[dict[str, Any]] = []

        for p in active_all:
            col = _val(p.triage_color).upper() if p.triage_color else "UNTRIAGED"
            by_color[col] = by_color.get(col, 0) + 1
            ev = _val(p.evac_priority)
            if ev in by_evac:
                by_evac[ev] += 1
            if col == "RED" and not p.assigned_staff_id:
                unassigned_red.append(_db.patient_display(p))
            if col == "UNTRIAGED":
                untriaged_ids.append(_db.patient_display(p))
            prop_info = _format_proposal_summary(p.proposal, inv_by_id)
            if prop_info:
                pending_proposals.append(
                    {"patient_id": p.id, "display": _db.patient_display(p), **prop_info}
                )

        entries = [_patient_entry(p, staff_by_id, inv_by_id, include_mist=False) for p in filtered]
        alerts: list[str] = []
        if unassigned_red:
            alerts.append(f"[!!!] ALARM: pacjenci RED bez przypisanego specjalisty: {', '.join(unassigned_red)}")
        if untriaged_ids:
            alerts.append(f"[!] Niepełny triaż (wymaga dopytania): {', '.join(untriaged_ids)}")
        if pending_proposals:
            alerts.append(
                f"[PROPOZYCJE] {len(pending_proposals)} pacjentów czeka na zatwierdzenie przydziału przez operatora"
            )

        resources: dict[str, Any] | None = None
        if include_resources:
            resources = _resources_summary(c)
            inv_alerts = resources["inventory_alerts"]
            if inv_alerts["depleted_items"]:
                alerts.append(f"[!!!] Wyczerpane zapasy (0 szt.): {', '.join(inv_alerts['depleted_items'])}")
            elif inv_alerts["low_stock_count"] > 0:
                low_str = ", ".join(
                    f"{i['name']} ({i['quantity']}/{i['min_quantity']} {i['unit']})"
                    for i in inv_alerts["low_stock_items"]
                )
                alerts.append(f"[LOW STOCK] Poniżej stanu minimalnego: {low_str}")

        # Zwięzłe podsumowanie tekstowe dla operatora i modelu
        lines = [
            f"Tablica triażowa ({TRIAGE_ALGORITHM}) — aktywni: {len(active_all)} "
            f"(RED: {by_color['RED']}, YELLOW: {by_color['YELLOW']}, GREEN: {by_color['GREEN']}, "
            f"BLACK: {by_color['BLACK']}, nieocenieni: {by_color['UNTRIAGED']}) | "
            f"oczekuje: {by_status['waiting']}, w opiece: {by_status['assigned']}"
        ]
        if color_filter or status_filter:
            lines.append(
                f"Filtr widoku: kolor={color_filter or 'wszystkie'}, status={status_filter or 'aktywni'} "
                f"(wyników: {len(entries)})"
            )

        if not entries:
            lines.append("Brak pacjentów spełniających kryteria.")
        else:
            for idx, e in enumerate(entries, start=1):
                col_tag = e["triage_color"] or "NIEOCENIONY"
                inj_txt = ", ".join(e["injuries_summary"]) or "brak opisanych obrażeń"
                care_txt = (
                    f"opieka: {e['assigned_staff_name']}"
                    if e["assigned_staff_name"]
                    else f"status: {e['status_pl']}"
                )
                prop_txt = f" | propozycja: {e['pending_proposal']['text']}" if e["pending_proposal"] else ""
                lines.append(f"{idx}. [{col_tag}] {e['display']} — {inj_txt} | {care_txt}{prop_txt}")

        if resources is not None:
            st_sum = resources["staff"]
            staff_brief = ", ".join(f"{m['id']} {m['load']}" for m in st_sum["members"])
            lines.append(
                f"Personel na dyżurze: {st_sum['on_duty_count']} os., wolne miejsca: "
                f"{st_sum['free_slots']}/{st_sum['total_slots']} ({staff_brief})"
            )

        if alerts:
            lines.append("Alerty: " + " | ".join(alerts))

        result: dict[str, Any] = {
            "ok": True,
            "mode": "board",
            "triage_algorithm": TRIAGE_ALGORITHM,
            "counts": {
                "active_total": len(active_all),
                "by_color": by_color,
                "by_status": by_status,
                "by_evac_priority": by_evac,
            },
            "patients": entries,
            "pending_proposals": pending_proposals,
            "alerts": alerts,
            "text": "\n".join(lines),
        }
        if resources is not None:
            result["resources"] = resources
        return result


# ---------------------------------------------------------------------------
# Interfejsy wywołania (NAME/ARGS/run oraz handle dla pętli agenta)
# ---------------------------------------------------------------------------
def run(args: GetTriageStatusArgs, con: sqlite3.Connection) -> dict[str, Any]:
    return get_triage_status(
        patient=args.patient,
        triage_color=_val(args.triage_color) or None,
        status=_val(args.status) or None,
        include_inactive=args.include_inactive,
        include_resources=args.include_resources,
        con=con,
    )


def _normalize_args(raw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if v is None:
            continue
        if isinstance(v, str):
            low = v.strip().lower()
            if low in UNKNOWN_WORDS:
                continue
            if k == "triage_color":
                v = COLOR_ALIASES.get(low, v.strip().upper())
            elif k == "status":
                v = STATUS_ALIASES.get(low, low)
            elif k in ("include_inactive", "include_resources"):
                if low in YES_WORDS:
                    v = True
                elif low in NO_WORDS:
                    v = False
        out[k] = v
    return out


def handle(
    args: dict[str, Any] | None = None,
    *,
    con: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return {"ok": False, "error": "Argumenty muszą być obiektem JSON."}

    cleaned = {k: v for k, v in args.items() if k in GetTriageStatusArgs.model_fields}
    try:
        parsed = GetTriageStatusArgs(**_normalize_args(cleaned))
    except ValidationError as err:
        parts = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in err.errors()]
        return {"ok": False, "error": "Błędne pola: " + "; ".join(parts)}

    with _connection(con) as c:
        return run(parsed, c)
