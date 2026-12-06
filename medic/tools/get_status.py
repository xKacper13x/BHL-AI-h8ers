"""
get_status: zunifikowane, lekkie narzędzie odczytowe dla LLM (łączy kolejkę SALT, MIST,
obłożenie lekarzy/personelu, stan magazynu oraz eksport raportów Markdown / CSV pod Excela).
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Any, Iterator, Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from medic.db import db as _db
from medic.tools import get_resource_status as _res_mod
from medic.tools import get_triage_status as _tri_mod
from medic.tools import manage_inventory as _inv_mod

NAME = "get_status"
TOOL_NAME = NAME


class GetStatusArgs(BaseModel):
    """Sprawdź stan szpitala: kolejkę rannych (overview), kartę i MIST pacjenta (patient),
    wolnych/zajętych lekarzy (staff), stan magazynu (inventory) albo zapisz raport (.md / .csv do Excela)."""

    view: Literal["overview", "patient", "staff", "inventory"] = Field(
        "overview",
        description="overview=kolejka triażu, patient=karta+MIST osoby, staff=lekarze/personel, inventory=magazyn",
    )
    query: Optional[str] = Field(
        None,
        description="Opcjonalny filtr: nazwisko/ID pacjenta, rola lub dostępność ('lekarze','wolni','zajęci'), nazwa sprzętu lub 'braki'",
    )
    export: Literal["none", "markdown", "csv"] = Field(
        "none",
        description="Zapis raportu do data/reports/: none, markdown (.md) lub csv (Excel)",
    )


ARGS = GetStatusArgs

TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": NAME,
        "description": (GetStatusArgs.__doc__ or "").strip(),
        "parameters": {
            "type": "object",
            "properties": {
                "view": {
                    "type": "string",
                    "enum": ["overview", "patient", "staff", "inventory"],
                    "description": "overview=kolejka, patient=osoba+MIST, staff=personel, inventory=magazyn",
                },
                "query": {
                    "type": ["string", "null"],
                    "description": "Nazwisko/ID pacjenta, rola ('lekarze','wolni','zajęci') lub sprzęt/'braki'",
                },
                "export": {
                    "type": "string",
                    "enum": ["none", "markdown", "csv"],
                    "description": "Eksport raportu: none, markdown (.md), csv (Excel)",
                },
            },
            "required": [],
        },
    },
}

_VIEW_ALIASES = {
    "overview": "overview",
    "triage": "overview",
    "kolejka": "overview",
    "tablica": "overview",
    "all": "overview",
    "patient": "patient",
    "pacjent": "patient",
    "mist": "patient",
    "osoba": "patient",
    "staff": "staff",
    "personel": "staff",
    "lekarze": "staff",
    "doctors": "staff",
    "inventory": "inventory",
    "magazyn": "inventory",
    "apteczka": "inventory",
    "supplies": "inventory",
}
_STAFF_AVAIL_WORDS = {"wolni", "wolny", "free", "dostepni", "dostępni", "zajeci", "zajęci", "busy", "pelni", "pełni", "poza dyzurem", "poza dyżurem", "off_duty", "odpoczywajacy", "odpoczywający"}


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


def _slim_resource_result(res: dict[str, Any]) -> dict[str, Any]:
    """Usuwa zduplikowany markdown_report (identyczny z polem text), zachowując pełne dane strukturalne."""
    if isinstance(res, dict) and "text" in res and "markdown_report" in res:
        res = {k: v for k, v in res.items() if k != "markdown_report"}
    return res


def run(args: GetStatusArgs, con: sqlite3.Connection) -> dict[str, Any]:
    q = (args.query or "").strip() or None
    exp = args.export or "none"

    if exp != "none":
        role = q if (args.view == "staff" and q and q.lower() not in _STAFF_AVAIL_WORDS) else None
        avail = q if (args.view == "staff" and q and q.lower() in _STAFF_AVAIL_WORDS) else "all"
        return _slim_resource_result(_res_mod.get_resource_status(
            role=role,
            availability=avail,
            include_inventory=True,
            export_format=exp,
            con=con,
        ))

    if args.view == "patient":
        if not q:
            return _tri_mod.get_triage_status(con=con)
        return _tri_mod.get_triage_status(patient=q, con=con)

    if args.view == "staff":
        avail = "all"
        role = None
        if q:
            q_low = q.lower()
            if q_low in _STAFF_AVAIL_WORDS:
                avail = q_low
            else:
                # np. "wolni lekarze"
                for w in _STAFF_AVAIL_WORDS:
                    if w in q_low:
                        avail = w
                        q_low = q_low.replace(w, "").strip()
                        break
                role = q_low or None
        return _slim_resource_result(_res_mod.get_resource_status(
            role=role,
            availability=avail,
            include_inventory=False,
            export_format="none",
            con=con,
        ))

    if args.view == "inventory":
        if q and q.lower() in ("braki", "low", "low_stock", "alarmy", "kończące", "konczace"):
            return _inv_mod.manage_inventory(action="low_stock", con=con)
        if q and _db._norm(q) in {"krwotok", "drogi oddechowe", "oddychanie", "krazenie", "hipotermia", "oparzenia", "unieruchomienie", "narzedzia", "ochrona", "monitoring", "transport", "dokumentacja"}:
            return _inv_mod.manage_inventory(action="status", category=q, con=con)
        return _inv_mod.manage_inventory(action="status", item=q, con=con)

    # overview
    if q and q.lower() in ("red", "czerwoni", "czerwony", "yellow", "żółci", "zolci", "żółty", "green", "zieloni", "zielony", "black", "czarni", "czarny"):
        return _tri_mod.handle({"triage_color": q}, con=con)
    if q:
        return _tri_mod.get_triage_status(patient=q, con=con)
    return _tri_mod.get_triage_status(con=con)


def handle(args: dict[str, Any] | None = None, *, con: sqlite3.Connection | None = None) -> dict[str, Any]:
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return {"ok": False, "error": "Argumenty muszą być obiektem JSON."}
    cleaned = dict(args)
    if isinstance(cleaned.get("view"), str):
        v = cleaned["view"].strip().lower()
        cleaned["view"] = _VIEW_ALIASES.get(v, v)
    if isinstance(cleaned.get("export"), str):
        e = cleaned["export"].strip().lower()
        cleaned["export"] = {"md": "markdown", "excel": "csv", "xlsx": "csv", "brak": "none"}.get(e, e)
    cleaned = {k: v for k, v in cleaned.items() if k in GetStatusArgs.model_fields and v is not None}
    try:
        parsed = GetStatusArgs(**cleaned)
    except ValidationError as err:
        return {"ok": False, "error": str(err)}
    with _connection(con) as c:
        return run(parsed, c)
