"""
get_resource_status: status obłożenia lekarzy/personelu (wolni, zajęci, poza dyżurem),
bieżący stan magazynowy oraz eksport raportów do Markdown (.md) i CSV pod Excela (.csv).

Narzędzie wyłącznie do odczytu bazy (read-only na SQLite) — opcjonalnie zapisuje
gotowe pliki raportowe w data/reports/ (100% offline, bez zewnętrznych bibliotek).
"""
from __future__ import annotations

import copy
import csv
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from pydantic import ValidationError

from medic.constants import PatientStatus
from medic.db import db as _db
from medic.db.models import GetResourceStatusArgs, InventoryItem, Patient, Staff, tool_schema

NAME = "get_resource_status"
TOOL_NAME = NAME
ARGS = GetResourceStatusArgs
TOOL_SCHEMA = tool_schema(NAME, GetResourceStatusArgs)

REPORTS_DIR = _db.DATA_DIR / "reports"
INACTIVE_STATUSES = {PatientStatus.EVACUATED.value, PatientStatus.DECEASED.value}
UNKNOWN_WORDS = {"", "null", "none", "brak", "wszyscy", "wszystkie", "all"}

AVAILABILITY_ALIASES = {
    "all": "all",
    "wszyscy": "all",
    "wszystkie": "all",
    "free": "free",
    "wolni": "free",
    "wolny": "free",
    "dostepni": "free",
    "dostępni": "free",
    "busy": "busy",
    "zajeci": "busy",
    "zajęci": "busy",
    "pelni": "busy",
    "pełni": "busy",
    "przeciazeni": "busy",
    "przeciążeni": "busy",
    "off_duty": "off_duty",
    "poza_dyzurem": "off_duty",
    "poza dyzurem": "off_duty",
    "poza dyżurem": "off_duty",
    "odpoczywajacy": "off_duty",
    "odpoczywający": "off_duty",
}
EXPORT_ALIASES = {
    "none": "none",
    "brak": "none",
    "nie": "none",
    "md": "markdown",
    "markdown": "markdown",
    "csv": "csv",
    "excel": "csv",
    "xlsx": "csv",
    "arkusz": "csv",
    "both": "both",
    "oba": "both",
    "wszystkie": "both",
}
ROLE_FILTER_ALIASES = {
    "lekarz": {"lekarz", "chirurg"},
    "lekarze": {"lekarz", "chirurg"},
    "doktor": {"lekarz", "chirurg"},
    "chirurg": {"chirurg"},
    "chirurdzy": {"chirurg"},
    "pielegniarka": {"pielęgniarka", "pielegniarka"},
    "pielegniarki": {"pielęgniarka", "pielegniarka"},
    "ratownik": {"ratownik", "ratownik medyczny"},
    "ratownicy": {"ratownik", "ratownik medyczny"},
    "sanitariusz": {"sanitariusz", "kierowca-sanitariusz"},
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
    params = _simplify_schema(GetResourceStatusArgs.model_json_schema())
    params.pop("description", None)
    return {
        "type": "function",
        "function": {
            "name": NAME,
            "description": (GetResourceStatusArgs.__doc__ or "").strip(),
            "parameters": params,
        },
    }


TOOL_DEFINITION = _build_tool_definition()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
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


def _val(x: Any) -> str:
    return "" if x is None else str(getattr(x, "value", x))


def _matches_role_filter(staff: Staff, role_query: str) -> bool:
    q = _db._norm(role_query)
    if not q:
        return True
    role_norm = _db._norm(staff.role)
    role_id_norm = _db._norm(staff.role_id or "")
    name_norm = _db._norm(staff.name)
    targets = ROLE_FILTER_ALIASES.get(q)
    if targets:
        return any(_db._norm(t) in (role_id_norm, role_norm) or _db._norm(t) in role_norm for t in targets)
    return q in role_norm or q == role_id_norm or q in name_norm


def _collect_staff_data(
    con: sqlite3.Connection,
    role_filter: str | None = None,
    availability: str = "all",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    all_staff = _db.list_staff(con)
    active_patients = [
        p for p in _db.list_patients(con, active_only=True) if _val(p.status) not in INACTIVE_STATUSES
    ]

    assigned_by_staff: dict[str, list[str]] = {s.id: [] for s in all_staff}
    proposed_by_staff: dict[str, list[str]] = {s.id: [] for s in all_staff}
    waiting_unassigned = 0

    for p in active_patients:
        col = _val(p.triage_color) or "NIEOCENIONY"
        tag = f"{_db.patient_display(p)} [{col}]"
        if p.assigned_staff_id and p.assigned_staff_id in assigned_by_staff:
            assigned_by_staff[p.assigned_staff_id].append(tag)
        else:
            if _val(p.status) == PatientStatus.WAITING.value:
                waiting_unassigned += 1
            prop = p.proposal or {}
            spec = prop.get("specialist") if isinstance(prop, dict) else None
            if isinstance(spec, dict) and spec.get("action") == "assign" and spec.get("staff_id") in proposed_by_staff:
                proposed_by_staff[spec["staff_id"]].append(tag)
            elif isinstance(prop, dict) and prop.get("type") == "assign" and prop.get("staff_id") in proposed_by_staff:
                proposed_by_staff[prop["staff_id"]].append(tag)

    rows: list[dict[str, Any]] = []
    free_cnt = busy_cnt = off_cnt = 0
    used_slots = total_slots = 0

    for s in all_staff:
        if role_filter and not _matches_role_filter(s, role_filter):
            continue

        assigned_list = assigned_by_staff[s.id]
        proposed_list = proposed_by_staff[s.id]
        eff_load = max(s.current_load, len(assigned_list))
        free_slots = max(0, s.max_load - eff_load) if s.on_duty else 0

        if not s.on_duty:
            state = "off_duty"
            state_pl = "poza dyżurem"
            off_cnt += 1
        elif free_slots > 0:
            state = "free"
            state_pl = f"wolny ({free_slots} woln.)"
            free_cnt += 1
            used_slots += eff_load
            total_slots += s.max_load
        else:
            state = "busy"
            state_pl = "zajęty (pełny)"
            busy_cnt += 1
            used_slots += eff_load
            total_slots += s.max_load

        row = {
            "id": s.id,
            "name": s.name,
            "role": s.role,
            "role_id": s.role_id,
            "on_duty": s.on_duty,
            "availability": state,
            "availability_pl": state_pl,
            "current_load": eff_load,
            "max_load": s.max_load,
            "free_slots": free_slots,
            "fatigue": s.fatigue,
            "overloaded": bool(s.on_duty and (eff_load >= s.max_load or s.fatigue >= 7)),
            "assigned_patients": assigned_list,
            "proposed_patients": proposed_list,
            "competencies": list(s.competencies),
        }
        if availability == "all" or state == availability:
            rows.append(row)

    order_map = {"free": 0, "busy": 1, "off_duty": 2}
    rows.sort(key=lambda r: (order_map[r["availability"]], r["fatigue"] + 2 * r["current_load"], r["id"]))

    summary = {
        "total_matched": free_cnt + busy_cnt + off_cnt,
        "free_count": free_cnt,
        "busy_count": busy_cnt,
        "off_duty_count": off_cnt,
        "used_slots": used_slots,
        "total_slots": total_slots,
        "free_slots": max(0, total_slots - used_slots),
        "waiting_patients_unassigned": waiting_unassigned,
    }
    return rows, summary


def _collect_inventory_data(con: sqlite3.Connection) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reserved: dict[str, int] = {}
    for r in con.execute(
        "SELECT proposal FROM patients WHERE status NOT IN ('evacuated','deceased') AND proposal IS NOT NULL"
    ).fetchall():
        try:
            prop = json.loads(r["proposal"])
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(prop, dict):
            for s in prop.get("supplies") or []:
                iid = s.get("item_id")
                qty = int(s.get("qty", 0))
                if iid and qty > 0:
                    reserved[iid] = reserved.get(iid, 0) + qty

    items: list[InventoryItem] = _db.list_inventory(con)
    rows: list[dict[str, Any]] = []
    low_cnt = depleted_cnt = 0

    for it in items:
        res_qty = reserved.get(it.id, 0)
        avail = max(0, it.quantity - res_qty)
        if it.quantity == 0:
            status = "WYCZERPANE"
            depleted_cnt += 1
            low_cnt += 1
        elif it.is_low:
            status = "LOW STOCK"
            low_cnt += 1
        elif avail < it.min_quantity:
            status = "LOW PO PROPOZYCJACH"
        else:
            status = "OK"

        rows.append(
            {
                "id": it.id,
                "name": it.name,
                "category": it.category,
                "quantity": it.quantity,
                "reserved_in_proposals": res_qty,
                "available_after_proposals": avail,
                "min_quantity": it.min_quantity,
                "unit": it.unit,
                "status": status,
            }
        )

    summary = {
        "total_items": len(rows),
        "low_stock_count": low_cnt,
        "depleted_count": depleted_cnt,
        "reserved_total_units": sum(reserved.values()),
    }
    return rows, summary


def render_markdown_report(
    staff_rows: list[dict[str, Any]],
    staff_summary: dict[str, Any],
    inv_rows: list[dict[str, Any]] | None,
    inv_summary: dict[str, Any] | None,
    audit_ok: bool,
    generated_at: str,
) -> str:
    """Buduje kompletny, czytelny raport Markdown gotowy do wyświetlenia w IDE lub zapisu jako .md."""
    lines = [
        f"# Raport obłożenia personelu i stanu magazynu ({generated_at})",
        "",
        "## 1. Podsumowanie operacyjne",
        f"- **Personel na dyżurze:** wolni: **{staff_summary['free_count']}**, zajęci (pełni): **{staff_summary['busy_count']}**, poza dyżurem: **{staff_summary['off_duty_count']}**",
        f"- **Miejsca opieki:** wolne **{staff_summary['free_slots']} / {staff_summary['total_slots']}** (zajęte: {staff_summary['used_slots']})",
        f"- **Pacjenci oczekujący bez przypisanego personelu:** {staff_summary['waiting_patients_unassigned']}",
    ]
    if inv_summary is not None:
        lines.append(
            f"- **Magazyn:** pozycji: {inv_summary['total_items']} | poniżej minimum: **{inv_summary['low_stock_count']}** | wyczerpane: **{inv_summary['depleted_count']}** | w propozycjach: {inv_summary['reserved_total_units']} szt."
        )
    lines.append(f"- **Integralność dziennika audytowego (SHA-256):** {'OK' if audit_ok else 'WYKRYTO NIEZGODNOŚĆ!'}")

    lines += [
        "",
        "## 2. Obłożenie lekarzy i personelu",
        "| ID | Osoba | Rola | Status | Obłożenie | Zmęczenie | Przypisani pacjenci | Propozycje |",
        "|---|---|---|---|---|---|---|---|",
    ]
    if not staff_rows:
        lines.append("| - | Brak personelu spełniającego filtr | - | - | - | - | - | - |")
    else:
        for s in staff_rows:
            assigned_txt = ", ".join(s["assigned_patients"]) or "—"
            proposed_txt = ", ".join(s["proposed_patients"]) or "—"
            lines.append(
                f"| {s['id']} | {s['name']} | {s['role']} | {s['availability_pl']} | "
                f"{s['current_load']}/{s['max_load']} | {s['fatigue']}/10 | {assigned_txt} | {proposed_txt} |"
            )

    if inv_rows is not None:
        lines += [
            "",
            "## 3. Aktualny stan magazynowy",
            "| ID | Przedmiot | Kategoria | Stan | W propozycjach | Dostępne po zatw. | Min | Status |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for it in inv_rows:
            lines.append(
                f"| {it['id']} | {it['name']} | {it['category']} | {it['quantity']} {it['unit']} | "
                f"{it['reserved_in_proposals']} | {it['available_after_proposals']} {it['unit']} | "
                f"{it['min_quantity']} | {it['status']} |"
            )

    return "\n".join(lines) + "\n"


def export_report_files(
    export_format: str,
    markdown_text: str,
    staff_rows: list[dict[str, Any]],
    inv_rows: list[dict[str, Any]] | None,
    reports_dir: Path = REPORTS_DIR,
) -> list[str]:
    """Zapisuje raport Markdown (.md) i/lub arkusze CSV (UTF-8 BOM, separator ';') dla Excela."""
    if export_format == "none":
        return []

    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    saved: list[str] = []

    if export_format in ("markdown", "both"):
        md_path = reports_dir / f"raport_zasobow_{stamp}.md"
        md_path.write_text(markdown_text, encoding="utf-8")
        saved.append(str(md_path))

    if export_format in ("csv", "both"):
        staff_csv = reports_dir / f"raport_personel_{stamp}.csv"
        with staff_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(
                ["ID", "Osoba", "Rola", "Status", "Obłożenie", "Maks", "Wolne miejsca", "Zmęczenie (0-10)", "Przypisani pacjenci", "Propozycje"]
            )
            for s in staff_rows:
                writer.writerow(
                    [
                        s["id"],
                        s["name"],
                        s["role"],
                        s["availability_pl"],
                        s["current_load"],
                        s["max_load"],
                        s["free_slots"],
                        s["fatigue"],
                        ", ".join(s["assigned_patients"]),
                        ", ".join(s["proposed_patients"]),
                    ]
                )
        saved.append(str(staff_csv))

        if inv_rows is not None:
            inv_csv = reports_dir / f"raport_magazyn_{stamp}.csv"
            with inv_csv.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f, delimiter=";")
                writer.writerow(
                    ["ID", "Przedmiot", "Kategoria", "Stan", "Jednostka", "W propozycjach", "Dostępne po zatwierdzeniu", "Minimum", "Status"]
                )
                for it in inv_rows:
                    writer.writerow(
                        [
                            it["id"],
                            it["name"],
                            it["category"],
                            it["quantity"],
                            it["unit"],
                            it["reserved_in_proposals"],
                            it["available_after_proposals"],
                            it["min_quantity"],
                            it["status"],
                        ]
                    )
            saved.append(str(inv_csv))

    return saved


# ---------------------------------------------------------------------------
# Główna funkcja narzędzia
# ---------------------------------------------------------------------------
def get_resource_status(
    role: str | None = None,
    availability: str = "all",
    include_inventory: bool = True,
    export_format: str = "none",
    con: sqlite3.Connection | None = None,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    avail = AVAILABILITY_ALIASES.get((availability or "all").strip().lower(), "all")
    exp = EXPORT_ALIASES.get((export_format or "none").strip().lower(), "none")
    role_clean = None if (not role or role.strip().lower() in UNKNOWN_WORDS) else role.strip()

    with _connection(con) as c:
        staff_rows, staff_summary = _collect_staff_data(c, role_filter=role_clean, availability=avail)
        inv_rows, inv_summary = _collect_inventory_data(c) if include_inventory else (None, None)
        audit_ok, bad_id = _db.verify_audit(c)

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    markdown = render_markdown_report(staff_rows, staff_summary, inv_rows, inv_summary, audit_ok, generated_at)
    report_files = export_report_files(exp, markdown, staff_rows, inv_rows, reports_dir=reports_dir)

    # Zwięzłe podsumowanie tekstowe dla czatu (krótkie i czytelne, bez zalewania kontekstu)
    free_names = [f"{s['id']} {s['name']} ({s['current_load']}/{s['max_load']}, zmęcz. {s['fatigue']}/10)" for s in staff_rows if s["availability"] == "free"]
    busy_names = [f"{s['id']} {s['name']} ({s['current_load']}/{s['max_load']}, zmęcz. {s['fatigue']}/10)" for s in staff_rows if s["availability"] == "busy"]
    off_names = [f"{s['id']} {s['name']} (zmęcz. {s['fatigue']}/10)" for s in staff_rows if s["availability"] == "off_duty"]

    chat_lines = [
        f"Status zasobów ({generated_at}) — wolne miejsca: {staff_summary['free_slots']}/{staff_summary['total_slots']} | "
        f"wolni: {staff_summary['free_count']}, zajęci: {staff_summary['busy_count']}, poza dyżurem: {staff_summary['off_duty_count']}"
    ]
    if free_names:
        chat_lines.append("Wolni na dyżurze:\n" + "\n".join(f"- {x}" for x in free_names))
    if busy_names:
        chat_lines.append("Zajęci (pełne obłożenie):\n" + "\n".join(f"- {x}" for x in busy_names))
    if off_names:
        chat_lines.append("Poza dyżurem (możliwe zastępstwo):\n" + "\n".join(f"- {x}" for x in off_names))
    if inv_rows is not None and inv_summary is not None:
        low_list = [f"{i['id']} {i['name']}: {i['quantity']}/{i['min_quantity']} {i['unit']} ({i['status']})" for i in inv_rows if i["status"] != "OK"]
        chat_lines.append(
            f"Magazyn: {inv_summary['total_items']} poz. (braki/alerty: {inv_summary['low_stock_count']}, wyczerpane: {inv_summary['depleted_count']})"
        )
        if low_list:
            chat_lines.append("Alerty magazynowe:\n" + "\n".join(f"- {x}" for x in low_list))
    if report_files:
        chat_lines.append("Zapisane pliki raportu:\n" + "\n".join(f"- {p}" for p in report_files))

    result: dict[str, Any] = {
        "ok": True,
        "generated_at": generated_at,
        "staff_summary": staff_summary,
        "staff": staff_rows,
        "audit_integrity": {"ok": audit_ok, "first_bad_id": bad_id},
        "report_files": report_files,
        "markdown_report": markdown,
        "text": "\n".join(chat_lines),
    }
    if inv_rows is not None:
        result["inventory_summary"] = inv_summary
        result["inventory"] = inv_rows
    return result


# ---------------------------------------------------------------------------
# Interfejsy NAME / ARGS / run oraz handle
# ---------------------------------------------------------------------------
def run(args: GetResourceStatusArgs, con: sqlite3.Connection) -> dict[str, Any]:
    return get_resource_status(
        role=args.role,
        availability=args.availability,
        include_inventory=args.include_inventory,
        export_format=args.export_format,
        con=con,
    )


def _normalize_args(raw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if v is None:
            continue
        if isinstance(v, str):
            low = v.strip().lower()
            if low in UNKNOWN_WORDS and k == "role":
                continue
            if k == "availability":
                v = AVAILABILITY_ALIASES.get(low, low)
            elif k == "export_format":
                v = EXPORT_ALIASES.get(low, low)
            elif k == "include_inventory":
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

    cleaned = {k: v for k, v in args.items() if k in GetResourceStatusArgs.model_fields}
    try:
        parsed = GetResourceStatusArgs(**_normalize_args(cleaned))
    except ValidationError as err:
        parts = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in err.errors()]
        return {"ok": False, "error": "Błędne pola: " + "; ".join(parts)}

    with _connection(con) as c:
        return run(parsed, c)
