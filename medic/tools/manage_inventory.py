"""
manage_inventory: obsługa magazynu medycznego (odczyt zapasów i braków, ręczne wydanie,
uzupełnianie dostaw oraz korekta inwentaryzacyjna).

Kontrakt (zgodnie z medic/db/db.py, models.py i supplies.py):
  - action in ("status", "low_stock") -> wyłącznie odczyt tabeli inventory + podgląd
                                         rezerwacji w niezatwierdzonych propozycjach pacjentów.
  - action in ("use", "restock", "set"):
      * dry_run=True  (domyślnie dla LLM) -> waliduje pozycję i ilość, zapisuje wpis
                                             "inventory.propose" w audit_log i zwraca
                                             słownik "proposal" do zatwierdzenia przez
                                             operatora (session/request_permission w ACP).
      * dry_run=False / apply_inventory_change() -> auto-backup SQLite + atomowy zapis
                                             przez db.use_item / db.restock_item /
                                             db.set_item_quantity z wpisem w audit_log.
"""
from __future__ import annotations

import copy
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from pydantic import ValidationError

from medic.db import db as _db
from medic.db.models import InventoryItem, ManageInventoryArgs, tool_schema

NAME = "manage_inventory"
TOOL_NAME = NAME
ARGS = ManageInventoryArgs
TOOL_SCHEMA = tool_schema(NAME, ManageInventoryArgs)

READ_ACTIONS = {"status", "low_stock"}
WRITE_ACTIONS = {"use", "restock", "set"}
UNKNOWN_WORDS = {"", "null", "none", "brak", "wszystko", "wszystkie", "all"}

ACTION_ALIASES = {
    "status": "status",
    "stan": "status",
    "pokaz": "status",
    "pokaż": "status",
    "lista": "status",
    "list": "status",
    "low_stock": "low_stock",
    "braki": "low_stock",
    "alarmy": "low_stock",
    "konczace": "low_stock",
    "kończące": "low_stock",
    "use": "use",
    "wydaj": "use",
    "zuzyj": "use",
    "zużyj": "use",
    "pobierz": "use",
    "odejmij": "use",
    "restock": "restock",
    "uzupelnij": "restock",
    "uzupełnij": "restock",
    "dodaj": "restock",
    "dostawa": "restock",
    "set": "set",
    "ustaw": "set",
    "korekta": "set",
}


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
    params = _simplify_schema(ManageInventoryArgs.model_json_schema())
    params.pop("description", None)
    return {
        "type": "function",
        "function": {
            "name": NAME,
            "description": (ManageInventoryArgs.__doc__ or "").strip(),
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


def _reserved_in_proposals(con: sqlite3.Connection) -> dict[str, int]:
    """Sumuje sztuki zarezerwowane w aktywnych propozycjach pacjentów (patients.proposal['supplies'])."""
    reserved: dict[str, int] = {}
    rows = con.execute(
        "SELECT proposal FROM patients WHERE status NOT IN ('evacuated','deceased') AND proposal IS NOT NULL"
    ).fetchall()
    for r in rows:
        try:
            prop = json.loads(r["proposal"])
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(prop, dict):
            continue
        for s in prop.get("supplies") or []:
            iid = s.get("item_id")
            qty = int(s.get("qty", 0))
            if iid and qty > 0:
                reserved[iid] = reserved.get(iid, 0) + qty
    return reserved


def _backup_before_write(con: sqlite3.Connection) -> str | None:
    """Kopia zapasowa bazy przed modyfikacją stanów magazynowych (pomija :memory:)."""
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


def _format_item_row(it: InventoryItem, reserved_qty: int = 0) -> dict[str, Any]:
    after_reserved = max(0, it.quantity - reserved_qty)
    return {
        "id": it.id,
        "name": it.name,
        "category": it.category,
        "quantity": it.quantity,
        "reserved_in_proposals": reserved_qty,
        "available_after_proposals": after_reserved,
        "min_quantity": it.min_quantity,
        "unit": it.unit,
        "is_low": it.is_low,
        "is_low_after_proposals": after_reserved < it.min_quantity,
    }


# ---------------------------------------------------------------------------
# Zatwierdzenie propozycji zmiany w magazynie (wywoływane po zgodzie operatora)
# ---------------------------------------------------------------------------
def apply_inventory_change(
    proposal: dict[str, Any],
    con: sqlite3.Connection | None = None,
    actor: str = "operator",
) -> dict[str, Any]:
    """Wykonuje zatwierdzoną operację magazynową (use / restock / set) po utworzeniu backupu bazy."""
    action = proposal.get("action")
    item_id = proposal.get("item_id")
    qty = proposal.get("quantity")
    if action not in WRITE_ACTIONS or not item_id or qty is None:
        raise ValueError(f"Nieprawidłowa propozycja operacji magazynowej: {proposal}")

    qty = int(qty)
    with _connection(con) as c:
        backup = _backup_before_write(c)
        if action == "use":
            updated = _db.use_item(c, item_id, qty, actor=actor)
        elif action == "restock":
            updated = _db.restock_item(c, item_id, qty, actor=actor)
        else:  # "set"
            updated = _db.set_item_quantity(c, item_id, qty, actor=actor)

        is_low = updated["quantity"] < updated["min_quantity"]
        warn = (
            f" [LOW STOCK: {updated['quantity']}/{updated['min_quantity']} {updated['unit']}]"
            if is_low
            else ""
        )
        return {
            "ok": True,
            "applied": True,
            "action": action,
            "backup_path": backup,
            "item": updated,
            "is_low": is_low,
            "text": (
                f"Zaktualizowano magazyn: {updated['name']} ({updated['id']}) -> "
                f"{updated['quantity']} {updated['unit']} (min: {updated['min_quantity']}){warn}."
            ),
        }


# ---------------------------------------------------------------------------
# Główna funkcja narzędzia
# ---------------------------------------------------------------------------
def manage_inventory(
    action: str = "status",
    item: str | None = None,
    quantity: int | None = None,
    category: str | None = None,
    dry_run: bool = True,
    con: sqlite3.Connection | None = None,
    actor: str = "agent",
) -> dict[str, Any]:
    act = ACTION_ALIASES.get((action or "status").strip().lower(), (action or "status").strip().lower())
    if act not in READ_ACTIONS | WRITE_ACTIONS:
        return {
            "ok": False,
            "error": f"Nieznana akcja '{action}'. Dozwolone: status, low_stock, use, restock, set.",
        }

    with _connection(con) as c:
        reserved = _reserved_in_proposals(c)

        # 1. Odczyt stanu magazynu lub samych braków
        if act in READ_ACTIONS:
            items = _db.list_inventory(c)
            if item and item.strip().lower() not in UNKNOWN_WORDS:
                items = _db.find_inventory(c, item.strip())
                if not items:
                    return {
                        "ok": False,
                        "error": "not_found",
                        "text": f"Nie znaleziono w magazynie pozycji pasującej do '{item}'.",
                    }
            if category and category.strip().lower() not in UNKNOWN_WORDS:
                cat_norm = _db._norm(category)
                items = [it for it in items if cat_norm in _db._norm(it.category)]

            if act == "low_stock":
                items = [it for it in items if it.is_low or max(0, it.quantity - reserved.get(it.id, 0)) < it.min_quantity]

            rows = [_format_item_row(it, reserved.get(it.id, 0)) for it in items]
            low_rows = [r for r in rows if r["is_low"]]
            depleted_rows = [r for r in rows if r["quantity"] == 0]

            header = (
                f"Braki magazynowe (poniżej minimum): {len(rows)} poz."
                if act == "low_stock"
                else f"Stan magazynu: {len(rows)} poz. (poniżej minimum: {len(low_rows)}, wyczerpane: {len(depleted_rows)})"
            )
            lines = [header]
            if not rows:
                lines.append("Brak pozycji spełniających kryteria (wszystkie stany powyżej minimum)." if act == "low_stock" else "Brak pozycji spełniających kryteria.")
            else:
                for r in rows:
                    res_txt = f", w propozycjach: {r['reserved_in_proposals']}" if r["reserved_in_proposals"] else ""
                    flag = " [WYCZERPANE!]" if r["quantity"] == 0 else (" [LOW STOCK]" if r["is_low"] else "")
                    lines.append(
                        f"- {r['id']} {r['name']} ({r['category']}): {r['quantity']} {r['unit']} "
                        f"(min: {r['min_quantity']}{res_txt}){flag}"
                    )

            return {
                "ok": True,
                "action": act,
                "items": rows,
                "low_stock_count": len(low_rows),
                "depleted_count": len(depleted_rows),
                "text": "\n".join(lines),
            }

        # 2. Operacje zmieniające stan magazynu (use / restock / set)
        if not item or item.strip().lower() in UNKNOWN_WORDS:
            return {
                "ok": False,
                "error": "missing_item",
                "text": f"Podaj nazwę lub ID pozycji z magazynu dla akcji '{act}'.",
            }
        if quantity is None:
            return {
                "ok": False,
                "error": "missing_quantity",
                "text": f"Podaj liczbę sztuk (quantity) dla akcji '{act}'.",
            }
        if act in ("use", "restock") and quantity <= 0:
            return {
                "ok": False,
                "error": "invalid_quantity",
                "text": f"Dla akcji '{act}' liczba sztuk musi wynosić co najmniej 1.",
            }
        if act == "set" and quantity < 0:
            return {
                "ok": False,
                "error": "invalid_quantity",
                "text": "Stan magazynowy nie może być ujemny.",
            }

        resolved, cands = _db.resolve_inventory_item(c, item.strip())
        if resolved is None and cands:
            opts = ", ".join(f"{it.name} ({it.id}: {it.quantity} {it.unit})" for it in cands)
            return {
                "ok": False,
                "error": "ambiguous",
                "candidates": [it.id for it in cands],
                "text": f"Do '{item}' pasuje kilka pozycji w magazynie — doprecyzuj: {opts}.",
            }
        if resolved is None:
            avail = ", ".join(f"{it.id} ({it.name})" for it in _db.list_inventory(c))
            return {
                "ok": False,
                "error": "not_found",
                "text": f"Nie ma w magazynie pozycji '{item}'. Dostępne pozycje: {avail}.",
            }

        if act == "use" and resolved.quantity < quantity:
            return {
                "ok": False,
                "error": "insufficient_stock",
                "item_id": resolved.id,
                "available": resolved.quantity,
                "requested": quantity,
                "text": (
                    f"[!!!] Za mało w magazynie: {resolved.name} ({resolved.id}) — "
                    f"dostępne {resolved.quantity} {resolved.unit}, żądano {quantity} {resolved.unit}."
                ),
            }

        after_qty = (
            resolved.quantity - quantity
            if act == "use"
            else (resolved.quantity + quantity if act == "restock" else quantity)
        )
        op_label = {
            "use": f"wydanie {quantity} {resolved.unit}",
            "restock": f"uzupełnienie +{quantity} {resolved.unit}",
            "set": f"ustawienie stanu na {quantity} {resolved.unit}",
        }[act]

        proposal = {
            "type": "inventory_change",
            "action": act,
            "item_id": resolved.id,
            "item_name": resolved.name,
            "unit": resolved.unit,
            "quantity": quantity,
            "before_quantity": resolved.quantity,
            "after_quantity": after_qty,
            "min_quantity": resolved.min_quantity,
            "will_be_low": after_qty < resolved.min_quantity,
            "summary": (
                f"{resolved.name} ({resolved.id}): {op_label} "
                f"({resolved.quantity} -> {after_qty} {resolved.unit}, min: {resolved.min_quantity})"
            ),
        }

        if not dry_run:
            commit_actor = "operator" if actor == "agent" else actor
            return apply_inventory_change(proposal, con=c, actor=commit_actor)

        with c:
            _db.audit(c, actor, "inventory.propose", proposal)

        low_warn = (
            f" [UWAGA: spadnie poniżej minimum {resolved.min_quantity} {resolved.unit}!]"
            if proposal["will_be_low"]
            else ""
        )
        return {
            "ok": True,
            "dry_run": True,
            "pending_approval": True,
            "action": act,
            "proposal": proposal,
            "text": (
                f"Propozycja zmiany w magazynie (czeka na zatwierdzenie operatora): "
                f"{proposal['summary']}{low_warn}."
            ),
        }


# ---------------------------------------------------------------------------
# Interfejsy NAME / ARGS / run oraz handle
# ---------------------------------------------------------------------------
def run(args: ManageInventoryArgs, con: sqlite3.Connection) -> dict[str, Any]:
    return manage_inventory(
        action=args.action,
        item=args.item,
        quantity=args.quantity,
        category=args.category,
        dry_run=True,
        con=con,
    )


def _normalize_args(raw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if v is None:
            continue
        if isinstance(v, str):
            low = v.strip().lower()
            if low in UNKNOWN_WORDS and k != "action":
                continue
            if k == "action":
                v = ACTION_ALIASES.get(low, low)
            elif k == "quantity":
                try:
                    v = int(low)
                except ValueError:
                    pass
        out[k] = v
    return out


def handle(
    args: dict[str, Any] | None = None,
    *,
    con: sqlite3.Connection | None = None,
    dry_run: bool = True,
    actor: str = "agent",
) -> dict[str, Any]:
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return {"ok": False, "error": "Argumenty muszą być obiektem JSON."}

    cleaned = {k: v for k, v in args.items() if k in ManageInventoryArgs.model_fields}
    try:
        parsed = ManageInventoryArgs(**_normalize_args(cleaned))
    except ValidationError as err:
        parts = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in err.errors()]
        return {"ok": False, "error": "Błędne pola: " + "; ".join(parts)}

    return manage_inventory(
        action=parsed.action,
        item=parsed.item,
        quantity=parsed.quantity,
        category=parsed.category,
        dry_run=dry_run,
        con=con,
        actor=actor,
    )
