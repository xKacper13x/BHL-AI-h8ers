"""
Kto może zająć się którym pacjentem — na podstawie ról z data/roles.json (tabele roles, role_capability).

Pacjent "potrzebuje":
  - każdego swojego obrażenia: rodzaj urazu (nature) do danego stopnia (severity),
  - każdego stanu nagłego (conditions),
  - wymaganej kompetencji (required_role, np. chest_decompression).
Osoba może przejąć pacjenta, jeśli jej rola pokrywa WSZYSTKIE potrzeby, a ona sama ma
wymaganą kompetencję, jest na służbie i ma wolne miejsce.

Wybór spośród pasujących (niższy wynik = lepszy):
    3 × obecne obciążenie  +  zmęczenie  +  2 × nadmiar kwalifikacji (nie dotyczy RED)
    −  3 (jeśli rola jest "pierwszym wyborem" dla obrażenia pacjenta RED)
Nadmiar kwalifikacji = o ile rola jest wyżej od najniższej roli, która wystarcza — dzięki temu
chirurg zostaje wolny dla ciężkich przypadków, a otarcie trafia do sanitariusza.
Przy RED kwalifikacji nie oszczędzamy: liczy się obciążenie, zmęczenie i "pierwszy wybór".
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

SEVERITY_RANK = {"lekki": 1, "umiarkowany": 2, "ciężki": 3, "krytyczny": 4}
DEFAULT_SEVERITY = "umiarkowany"
MAX_FATIGUE = 9          # od tego poziomu zmęczenia osoba dostaje pacjenta tylko, gdy nikt inny nie może


@dataclass
class Role:
    id: str
    name_pl: str
    rank: int
    preferred_for: list[str]
    natures: dict[str, str] = field(default_factory=dict)   # nature → max_severity
    conditions: set[str] = field(default_factory=set)


def load_roles(con) -> dict[str, Role]:
    roles = {r["id"]: Role(r["id"], r["name_pl"], r["rank"], json.loads(r["preferred_for"]))
             for r in con.execute("SELECT * FROM roles")}
    for c in con.execute("SELECT * FROM role_capability"):
        role = roles.get(c["role_id"])
        if not role:
            continue
        if c["kind"] == "nature":
            role.natures[c["target"]] = c["max_severity"]
        else:
            role.conditions.add(c["target"])
    return roles


def needs(patient) -> dict:
    """Czego wymaga pacjent (z karty Patient)."""
    injuries = [(i.nature, i.severity or DEFAULT_SEVERITY) for i in patient.injuries if i.nature]
    # nieoceniony pacjent (brak danych do triażu) → najpierw ocena przez osobę z kompetencją triage
    competency = patient.required_role if patient.triage_color else "triage"
    return {"injuries": injuries, "conditions": list(patient.conditions), "competency": competency}


def role_gaps(role: Role, need: dict) -> list[str]:
    """Czego rola NIE pokrywa (pusta lista = pokrywa wszystko)."""
    gaps = []
    for nature, sev in need["injuries"]:
        max_sev = role.natures.get(nature)
        if max_sev is None:
            gaps.append(f"{nature}")
        elif SEVERITY_RANK.get(sev, 2) > SEVERITY_RANK[max_sev]:
            gaps.append(f"{nature} ({sev} > {max_sev})")
    gaps += [f"stan: {c}" for c in need["conditions"] if c not in role.conditions]
    return gaps


def candidates(con, patient, roles: dict[str, Role] | None = None,
               extra_load: dict[str, int] | None = None) -> list[dict]:
    """Osoby, które mogą przejąć pacjenta, posortowane od najlepszej.
    extra_load — obciążenie dodane w trakcie planowania (zanim operator zatwierdzi przydziały)."""
    from medic.db.db import list_staff
    roles = roles or load_roles(con)
    extra_load = extra_load or {}
    need = needs(patient)
    capable = []
    for s in list_staff(con):
        role = roles.get(s.role_id)
        if role is None or not s.on_duty:
            continue
        load = s.current_load + extra_load.get(s.id, 0)
        if load >= s.max_load:
            continue
        if role_gaps(role, need):
            continue
        if need["competency"] and need["competency"] not in s.competencies:
            continue
        capable.append((s, role, load))
    if not capable:
        return []
    min_rank = min(r.rank for _, r, _ in capable)
    red = patient.triage_color == "RED"
    out = []
    for s, role, load in capable:
        preferred = red and any(n in role.preferred_for for n, _ in need["injuries"])
        overqual = 0 if red else role.rank - min_rank
        score = 3 * load + s.fatigue + 2 * overqual - (3 if preferred else 0)
        if s.fatigue >= MAX_FATIGUE:
            score += 100
        out.append({
            "staff": s, "role": role, "score": score,
            "why": (f"{role.name_pl}; obciążenie {load}/{s.max_load}; zmęczenie {s.fatigue}/10"
                    + ("; pierwszy wybór dla tego urazu" if preferred else "")
                    + (f"; nadmiar kwalifikacji +{overqual}" if overqual else "")),
        })
    return sorted(out, key=lambda c: (c["score"], c["staff"].id))


def who_can_treat(con, nature: str, severity: str = DEFAULT_SEVERITY) -> list[str]:
    """Role, które mogą prowadzić dany rodzaj urazu w danym stopniu (pomocnicze, np. do raportów)."""
    return [r.name_pl for r in load_roles(con).values()
            if nature in r.natures and SEVERITY_RANK.get(severity, 2) <= SEVERITY_RANK[r.natures[nature]]]
