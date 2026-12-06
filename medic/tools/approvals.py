"""
Obsługa zatwierdzania propozycji operatora (Human-in-the-loop) dla:
  - allocate_supplies  (wydanie zasobów z magazynu wg triażu SALT)
  - manage_inventory   (ręczne wydanie / dostawa / korekta stanu magazynu)
  - assign_specialists (przydział i wywłaszczenia personelu medycznego)

Używane przez medic/agent.py z callbackiem confirm_proposal dostarczanym przez:
  - medic/acp_server.py (protokół ACP: session/request_permission w JetBrains Air)
  - scripts/chat.py     (interaktywne potwierdzenie T/n w terminalu)
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from medic.db import db as _db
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


def extract_proposal(tool_name: str, result: dict[str, Any]) -> tuple[str, str] | None:
    """
    Jeśli wynik narzędzia zawiera niezatwierdzoną propozycję zmian w bazie,
    zwraca (tytuł_dla_operatora, czytelny_opis_propozycji); w przeciwnym razie None.
    """
    if not isinstance(result, dict) or result.get("ok") is False:
        return None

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
        out["dry_run"] = False
        out["approved"] = True
        out["backup_path"] = backup
        out["approval_note"] = "Zatwierdzone przez operatora — personel przypisany i obciążenie zaktualizowane."
        return out

    return out


def reject_proposal(
    tool_name: str,
    result: dict[str, Any],
    con: sqlite3.Connection | None = None,
    actor: str = "operator",
) -> dict[str, Any]:
    """Czyści odrzuconą propozycję z patients.proposal i zapisuje ślad w audit_log."""
    out = dict(result)
    with _connection(con) as c:
        with c:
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
