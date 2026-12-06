"""
Obsługa zatwierdzania propozycji operatora (Human-in-the-loop) dla:
  - register_patient   (utworzenie karty poszkodowanego lub aktualizacja triażu / priorytetu ewakuacji)
  - allocate_supplies  (wydanie zasobów z magazynu wg triażu SALT)
  - manage_inventory   (ręczne wydanie / dostawa / korekta stanu magazynu)
  - assign_specialists (przydział i wywłaszczenia personelu medycznego)
  - release_staff      (zwolnienie personelu od pacjenta po zakończeniu opieki)

Używane przez medic/agent.py z callbackiem confirm_proposal dostarczanym przez:
  - medic/acp_server.py (protokół ACP: session/request_permission w JetBrains Air)
  - scripts/chat.py     (interaktywne potwierdzenie T/n w terminalu)
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

from medic.constants import INJURY_TYPE_PL
from medic.db import db as _db
from medic.db.models import TRIAGE_PL, Patient
from medic.tools.manage_inventory import apply_inventory_change
from medic.tools.specialists import apply_assignments
from medic.tools.supplies import apply_allocation

ApprovalCallback = Callable[[str, str, str], bool]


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


def _backup_before_write(con: sqlite3.Connection) -> str | None:
    """Kopia zapasowa bazy przed zapisem zatwierdzonej karty pacjenta (pomija :memory:)."""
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


def extract_proposal(tool_name: str, result: dict[str, Any]) -> tuple[str, str] | None:
    """
    Jeśli wynik narzędzia zawiera niezatwierdzoną propozycję zmian w bazie,
    zwraca (tytuł_dla_operatora, czytelny_opis_propozycji); w przeciwnym razie None.
    """
    if not isinstance(result, dict) or result.get("ok") is False:
        return None

    if tool_name == "register_patient" and result.get("pending_approval") is True:
        reg = result.get("pending_registration") or {}
        pdata = reg.get("patient") or {}
        pid = result.get("patient_id") or pdata.get("id") or "?"
        who = pdata.get("name") or pdata.get("label") or "nieznany"
        color = result.get("triage_color") or pdata.get("triage_color") or "?"
        color_pl = TRIAGE_PL.get(color, str(color))
        prev_color = reg.get("previous_triage_color")
        is_new = bool(reg.get("is_new", True))

        injuries = pdata.get("injuries") or []
        inj_parts = [
            f"{INJURY_TYPE_PL.get(i.get('type', ''), i.get('type', ''))}"
            + (f" ({i['region']})" if i.get("region") else "")
            for i in injuries
        ]
        inj_parts += [f"stan: {c}" for c in (pdata.get("conditions") or [])]
        inj_txt = ", ".join(inj_parts) if inj_parts else "brak opisanych obrażeń"

        if is_new:
            title = f"Zatwierdź utworzenie karty pacjenta {pid} [{color}]"
            header = "Nowa karta poszkodowanego:"
        else:
            transition = f"{prev_color} -> {color}" if prev_color and prev_color != color else str(color)
            title = f"Zatwierdź aktualizację karty pacjenta {pid} [{transition}]"
            header = "Aktualizacja karty poszkodowanego:"

        lines = [
            header,
            f"• Pacjent: {who} ({pid})",
            f"• Triaż SALT: {color} ({color_pl}) | Ewakuacja: {pdata.get('evac_priority') or '-'} | Kompetencja: {pdata.get('required_role') or '-'}",
            f"• Obrażenia/stany: {inj_txt}",
        ]
        if pdata.get("triage_reason"):
            lines.append(f"• Powód: {pdata['triage_reason']}")
        if pdata.get("raw_report"):
            snippet = str(pdata["raw_report"]).replace("\n---\n", " / ")
            lines.append(f"• Meldunek: {snippet[:200]}")
        return (title, "\n".join(lines))

    if tool_name == "allocate_supplies" and result.get("dry_run") is True:
        granted_rows = [a for a in result.get("allocations", []) if a.get("granted")]
        if not granted_rows:
            return None
        lines = ["Propozycja wydania sprzętu z magazynu:"]
        for a in granted_rows:
            items = ", ".join(f"{g['name']} x{g['qty']}" for g in a["granted"])
            lines.append(f"• {a['patient_id']} ({a['label']}) [{a['triage_color']}]: {items}")
        for w in result.get("warnings", []):
            lines.append(f"  {w}")
        return ("Zatwierdź wydanie sprzętu z magazynu", "\n".join(lines))

    if tool_name == "manage_inventory" and result.get("pending_approval") is True:
        prop = result.get("proposal") or {}
        summary = prop.get("summary") or result.get("text") or "Zmiana stanu magazynu"
        lines = [f"Propozycja zmiany w magazynie:\n• {summary}"]
        if prop.get("will_be_low"):
            lines.append(
                f"  [UWAGA] Po operacji stan spadnie poniżej minimum ({prop.get('min_quantity')} {prop.get('unit')})!"
            )
        return ("Zatwierdź zmianę stanu magazynu", "\n".join(lines))

    if tool_name == "assign_specialists" and result.get("dry_run") is True:
        assignments = result.get("assignments") or []
        preempted = result.get("unassigned_preempted") or []
        if not assignments and not preempted:
            return None
        lines = ["Propozycja przydziału personelu medycznego:"]
        for a in assignments:
            moved = f" (przeniesienie z {a['reassigned_from']})" if a.get("reassigned_from") else ""
            lines.append(
                f"• {a['patient_id']} ({a['label']}) [{a['triage_color']}] -> "
                f"{a['staff_name']} ({a['staff_id']}, {a['staff_role']}){moved}"
            )
        for u in preempted:
            lines.append(
                f"• {u['patient_id']} ({u['label']}) [{u['triage_color']}]: "
                f"zwolnienie {u['previous_staff_id']} ({u['reason']})"
            )
        for w in result.get("warnings", []):
            lines.append(f"  {w}")
        return ("Zatwierdź przydział personelu", "\n".join(lines))

    if tool_name == "release_staff" and result.get("pending_approval") is True:
        r = result.get("release") or {}
        from medic.tools.release_staff import OUTCOME_PL
        return (f"Zatwierdź zwolnienie {r.get('staff', '?')} od pacjenta {r.get('patient_id', '?')}",
                f"• Personel: {r.get('staff')} ({r.get('staff_id')})\n"
                f"• Pacjent: {r.get('patient')}\n"
                f"• Wynik opieki: {OUTCOME_PL.get(r.get('outcome'), r.get('outcome'))}")

    return None


def _clear_proposal_key(con: sqlite3.Connection, patient_ids: list[str], key: str) -> None:
    if not patient_ids:
        return
    rows = con.execute(
        f"SELECT id, proposal FROM patients WHERE id IN ({','.join('?' * len(patient_ids))})",
        patient_ids,
    ).fetchall()
    for r in rows:
        if not r["proposal"]:
            continue
        try:
            prop = json.loads(r["proposal"])
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(prop, dict) and key in prop:
            prop.pop(key, None)
            prop_json = json.dumps(prop, ensure_ascii=False) if prop else None
            con.execute(
                "UPDATE patients SET proposal = ?, updated_at = datetime('now','localtime') WHERE id = ?",
                (prop_json, r["id"]),
            )


def commit_proposal(
    tool_name: str,
    result: dict[str, Any],
    con: sqlite3.Connection | None = None,
    actor: str = "operator",
) -> dict[str, Any]:
    """Zapisuje zatwierdzoną przez operatora propozycję w bazie (backup + transakcja + audyt)."""
    out = dict(result)
    if tool_name == "register_patient":
        reg = out.pop("pending_registration", None) or {}
        out.pop("pending_approval", None)
        pdata = reg.get("patient")
        if not pdata:
            raise ValueError("Brak danych karty pacjenta do zatwierdzenia")
        patient = Patient.model_validate(pdata)
        audit_payload = dict(reg.get("audit_payload") or {})
        with _connection(con) as c:
            backup = _backup_before_write(c)
            _db.save_patient(c, patient, actor=actor)
            with c:
                _db.audit(c, actor, "register_patient", {**audit_payload, "backup": backup})
        out["dry_run"] = False
        out["approved"] = True
        out["backup_path"] = backup
        out["approval_note"] = "Zatwierdzone przez operatora — karta pacjenta została zapisana w bazie."
        return out

    if tool_name == "allocate_supplies":
        backup = apply_allocation(out, con=con, actor=actor)
        out["dry_run"] = False
        out["approved"] = True
        out["backup_path"] = backup
        out["approval_note"] = "Zatwierdzone przez operatora — sprzęt wydany z magazynu i zapisany w kartach pacjentów."
        return out

    if tool_name == "manage_inventory":
        applied = apply_inventory_change(out["proposal"], con=con, actor=actor)
        return {
            **out,
            **applied,
            "dry_run": False,
            "pending_approval": False,
            "approved": True,
            "approval_note": "Zatwierdzone przez operatora — stan magazynu został zaktualizowany.",
        }

    if tool_name == "assign_specialists":
        backup = apply_assignments(out, con=con, actor=actor)
        refreshed_qr: dict[str, dict[str, str | None]] = {}
        assigned_ids = [a["patient_id"] for a in (out.get("assignments") or []) if a.get("patient_id")]
        unassigned_ids = [u["patient_id"] for u in (out.get("unassigned_preempted") or []) if u.get("patient_id")]
        if assigned_ids or unassigned_ids:
            from medic.db.models import PatientGuidanceArgs
            from medic.tools import patient_guidance as _pg
            with _connection(con) as c:
                for pid in assigned_ids:
                    g_spec = _pg.run(PatientGuidanceArgs(patient=pid, audience="specialist"), c)
                    g_pat = _pg.run(PatientGuidanceArgs(patient=pid, audience="patient"), c)
                    refreshed_qr[pid] = {
                        "specialist_qr": g_spec.get("qr_png"),
                        "specialist_text": g_spec.get("qr_text"),
                        "patient_qr": g_pat.get("qr_png"),
                        "patient_text": g_pat.get("qr_text"),
                    }
                for pid in unassigned_ids:
                    g_wait = _pg.run(PatientGuidanceArgs(patient=pid, audience="patient"), c)
                    refreshed_qr[pid] = {
                        "patient_qr": g_wait.get("qr_png"),
                        "patient_text": g_wait.get("qr_text"),
                        "preempted": "true",
                    }
        out["dry_run"] = False
        out["approved"] = True
        out["backup_path"] = backup
        out["refreshed_qr"] = refreshed_qr
        out["approval_note"] = "Zatwierdzone przez operatora — personel przypisany, obciążenie i kody QR zaktualizowane."
        return out

    if tool_name == "release_staff":
        from medic.tools.release_staff import apply_release
        with _connection(con) as c:
            res = apply_release(out["release"], c, actor=actor)
        return {**out, **res, "pending_approval": False, "approved": True}

    return out


def reject_proposal(
    tool_name: str,
    result: dict[str, Any],
    con: sqlite3.Connection | None = None,
    actor: str = "operator",
) -> dict[str, Any]:
    """Czyści odrzuconą propozycję z bazy i zapisuje ślad w audit_log."""
    out = dict(result)
    with _connection(con) as c:
        with c:
            if tool_name == "register_patient":
                reg = out.pop("pending_registration", None) or {}
                out.pop("pending_approval", None)
                pid = out.get("patient_id")
                is_new = bool(reg.get("is_new", True))
                # Jeśli wcześniej powstał roboczy szkic needs_info (triage_color IS NULL), usuwamy go przy odrzuceniu nowej karty
                if pid and reg.get("had_draft"):
                    c.execute("DELETE FROM patients WHERE id = ? AND triage_color IS NULL", (pid,))
                _db.audit(
                    c,
                    actor,
                    "patient.reject",
                    {
                        "patient_id": pid,
                        "is_new": is_new,
                        "proposed_triage_color": out.get("triage_color"),
                    },
                )
                return {
                    "ok": False,
                    "approved": False,
                    "status": "rejected",
                    "patient_id": pid,
                    "approval_note": (
                        f"Odrzucone przez operatora — {'nowa karta' if is_new else 'aktualizacja karty'} "
                        f"pacjenta {pid} nie została zapisana w bazie."
                    ),
                }
            if tool_name == "allocate_supplies":
                pids = [a["patient_id"] for a in out.get("allocations", [])]
                _clear_proposal_key(c, pids, "supplies")
                _db.audit(c, actor, "supplies.reject", {"patients": pids})
                out["approved"] = False
                out["approval_note"] = "Odrzucone przez operatora — stany magazynowe pozostały bez zmian."
            elif tool_name == "manage_inventory":
                prop = out.get("proposal") or {}
                _db.audit(c, actor, "inventory.reject", prop)
                out["approved"] = False
                out["pending_approval"] = False
                out["approval_note"] = "Odrzucone przez operatora — stan magazynu pozostał bez zmian."
                out["text"] = f"Operacja magazynowa odrzucona przez operatora ({prop.get('summary', '')}) — brak zmian w magazynie."
            elif tool_name == "assign_specialists":
                pids = [a["patient_id"] for a in out.get("assignments", [])] + [
                    u["patient_id"] for u in out.get("unassigned_preempted", [])
                ]
                _clear_proposal_key(c, pids, "specialist")
                _db.audit(c, actor, "specialists.reject", {"patients": pids})
                out["approved"] = False
                out["approval_note"] = "Odrzucone przez operatora — przypisania personelu pozostały bez zmian."
            elif tool_name == "release_staff":
                _db.audit(c, actor, "patient.release.reject", out.get("release") or {})
                out["approved"] = False
                out["pending_approval"] = False
                out["text"] = "Zwolnienie odrzucone przez operatora — opieka trwa bez zmian."
    return out


def resolve_tool_approval(
    tool_name: str,
    result: dict[str, Any],
    confirm_fn: Callable[[str, str, str], bool] | None,
    con: sqlite3.Connection | None = None,
) -> dict[str, Any]:
    """
    Jeśli podano confirm_fn i narzędzie wygenerowało propozycję zmian,
    pyta operatora o zgodę i wykonuje commit_proposal() albo reject_proposal().
    """
    if confirm_fn is None:
        return result
    extracted = extract_proposal(tool_name, result)
    if extracted is None:
        return result
    title, summary = extracted
    approved = bool(confirm_fn(tool_name, title, summary))
    if approved:
        return commit_proposal(tool_name, result, con=con)
    return reject_proposal(tool_name, result, con=con)
