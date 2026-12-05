"""
Plan samopomocy dla pacjenta czekającego w kolejce (dane dla self_care_procedure i kodu QR).

Poziom całego planu = najostrożniejszy z poziomów obrażeń i stanów:
    "none"   — pacjent nie powinien nic robić sam, tylko czekać pod obserwacją,
    "bridge" — pierwsze kroki do czasu przejęcia przez personel,
    "self"   — pacjent poradzi sobie sam.
Instrukcje pochodzą z komórek macierzy (injury_cells) i stanów (conditions.json) — bez leków.
"""
from __future__ import annotations

from medic.logic import taxonomy
from medic.logic.injury_cells import get_cell, self_care_for

LEVEL_ORDER = {"none": 0, "bridge": 1, "self": 2}
LEVEL_PL = {"none": "czekaj pod obserwacją — nic nie rób sam",
            "bridge": "pierwsze kroki do czasu przyjścia personelu",
            "self": "możesz zająć się tym sam"}


def self_care_plan(patient) -> dict:
    level, actions, red_flags, sources = "self", [], [], []

    for inj in patient.injuries:
        cell = get_cell(inj.region, inj.nature)
        if not cell:
            continue
        lvl = self_care_for(cell, inj.severity)
        level = min(level, lvl, key=LEVEL_ORDER.get)
        actions += cell.get("self_care_actions", [])
        red_flags += cell.get("red_flags", [])
        sources.append(f"data/injury_cells.json#{cell['id']}")

    for cid in patient.conditions:
        cond = taxonomy.get_condition(cid)
        if not cond:
            continue
        sc = cond.get("self_care", {"level": "none", "actions": []})
        level = min(level, sc["level"], key=LEVEL_ORDER.get)
        actions += sc["actions"]
        red_flags += cond.get("red_flags", [])
        sources.append(f"data/conditions.json#{cid}")

    if not patient.injuries and not patient.conditions:
        level = "none"
    # zawsze obowiązujące czerwone flagi dla czekających
    red_flags += ["utrata przytomności lub narastająca senność", "narastająca duszność",
                  "krwawienie, które przesiąka opatrunek"]
    return {
        "level": level,
        "level_pl": LEVEL_PL[level],
        "actions": list(dict.fromkeys(actions)),
        "red_flags": list(dict.fromkeys(red_flags)),
        "sources": sources,
    }
