"""
Narzędzie relieve_staff - odciążanie lekarzy i zmęczonego personelu.

Agent wywołuje je, gdy operator pyta "kto jest przeciążony", "odciąż lekarzy", "kogo zmienić",
albo gdy ktoś z personelu jest wyczerpany. Liczy obciążenie każdej osoby (pacjenci przypisani
+ zaproponowani przez assign_specialists) i proponuje:
  1. przekazanie lżejszych pacjentów (ŻÓŁTY / ZIELONY) od lekarza albo zmęczonej osoby
     do najmniej wykwalifikowanej wolnej osoby, która ma wymaganą kompetencję,
  2. przy dużym zmęczeniu - zejście z dyżuru i wezwanie zastępstwa z tej samej roli spośród odpoczywających.
CZERWONI zostają u obecnego opiekuna (zmiana lekarza w trakcie ratowania życia to ryzyko).
Niczego nie zapisuje: wynik to propozycja, którą zatwierdza operator.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from medic.constants import PatientStatus, TriageColor
from medic.db import db as _db
from medic.logic import capacity as _cap
from medic.tools.specialists import (_effective_competencies,
                                    resolve_required_competency, staff_can_handle, staff_matches_requirement)

NAME = "relieve_staff"
DOCTOR_ROLES = {"chirurg", "lekarz"}
REST_FATIGUE = 9          # od tego zmęczenia proponujemy zejście z dyżuru
INACTIVE = {PatientStatus.EVACUATED.value, PatientStatus.DECEASED.value}


class RelieveStaffArgs(BaseModel):
    """Odciąż lekarzy i zmęczony personel: zaproponuj przekazanie lżejszych pacjentów (ŻÓŁTY/ZIELONY)
    osobom o niższych kwalifikacjach i zastępstwa dla wyczerpanych. Użyj, gdy operator pyta, kto jest
    przeciążony, prosi o odciążenie lekarzy albo ktoś z personelu jest zmęczony."""
    staff: Optional[str] = Field(None, description="Konkretna osoba (imię, nazwisko lub ID, np. S02); null = cały personel")
    fatigue_threshold: int = Field(7, ge=0, le=10, description="Od jakiego zmęczenia (0-10) odciążać; domyślnie 7")


ARGS = RelieveStaffArgs


def _holder(p) -> str | None:
    """Kto opiekuje się pacjentem: faktyczny przydział albo propozycja assign_specialists."""
    if p.assigned_staff_id:
        return p.assigned_staff_id
    spec = (p.proposal or {}).get("specialist") or {}
    return spec.get("staff_id") if spec.get("action") == "assign" else None


def _color(p) -> str:
    return str(getattr(p.triage_color, "value", p.triage_color) or "")


def run(args: RelieveStaffArgs, con) -> dict:
    staff = _db.list_staff(con)
    by_id = {s.id: s for s in staff}
    patients = [p for p in _db.list_patients(con, active_only=True)
                if str(getattr(p.status, "value", p.status)) not in INACTIVE]
    held: dict[str, list] = {s.id: [] for s in staff}
    for p in patients:
        h = _holder(p)
        if h in held:
            held[h].append(p)
    load = {s.id: max(s.current_load, len(held[s.id])) for s in staff}

    def _u(p) -> int:
        return _cap.patient_weight(p)

    # pojemność: wagi pacjentów i pojemność osób z data/capacity.json
    units = {s.id: sum(_u(p) for p in held[s.id]) for s in staff}
    cap = {s.id: _cap.staff_capacity(s) for s in staff}

    def is_doctor(s) -> bool:
        return (s.role_id or "") in DOCTOR_ROLES

    targets = staff
    if args.staff:
        q = args.staff.strip().lower()
        targets = [s for s in staff if q == s.id.lower() or q in s.name.lower()]
        if not targets:
            return {"text": f"Nie ma w personelu osoby pasującej do '{args.staff}'.", "error": "not_found"}

    overloaded = [s for s in targets if s.on_duty and (
        s.fatigue >= args.fatigue_threshold
        or (units[s.id] >= cap[s.id] and any(_color(p) in ("YELLOW", "GREEN") for p in held[s.id]))
        or (is_doctor(s) and any(_color(p) in ("YELLOW", "GREEN") for p in held[s.id])))]

    handovers, rest, lines = [], [], []
    for s in sorted(overloaded, key=lambda x: (-x.fatigue, -load[x.id])):
        light = sorted([p for p in held[s.id] if _color(p) in ("GREEN", "YELLOW")],
                       key=lambda p: 0 if _color(p) == "GREEN" else 1)
        for p in light:
            req = resolve_required_competency(p)
            cands = [c for c in staff if c.on_duty and c.id != s.id and _cap.fits(units[c.id], _u(p), cap[c.id])
                     and c.fatigue < args.fatigue_threshold and staff_can_handle(c, p)
                     and len(_effective_competencies(c)) <= len(_effective_competencies(s))]
            if not cands:
                continue
            # najmniej wykwalifikowana wystarczająca osoba, potem najmniej obciążona i najmniej zmęczona
            # kompetencja to preferencja (jak w assign_specialists): twardy warunek to zakres roli
            c = min(cands, key=lambda c: (is_doctor(c), not staff_matches_requirement(c, req),
                                          len(_effective_competencies(c)),
                                          c.fatigue + 2 * load[c.id], c.id))
            load[s.id] -= 1
            load[c.id] += 1
            units[s.id] -= _u(p)
            units[c.id] += _u(p)
            handovers.append({"patient_id": p.id, "patient": _db.patient_display(p), "triage_color": _color(p),
                              "required_competency": req, "from_staff_id": s.id, "from_staff": s.name,
                              "to_staff_id": c.id, "to_staff": c.name})
        if s.fatigue >= REST_FATIGUE:
            resting = [r for r in staff if not r.on_duty and r.fatigue < 5]
            subs = sorted([r for r in resting if r.role_id == s.role_id], key=lambda r: r.fatigue)
            other_spec = False
            if not subs and is_doctor(s):       # brak wypoczętego z tej roli -> inny lekarz
                subs = sorted([r for r in resting if is_doctor(r)], key=lambda r: r.fatigue)
                other_spec = bool(subs)
            rest.append({"staff_id": s.id, "staff": s.name, "fatigue": s.fatigue,
                         "substitute_id": subs[0].id if subs else None,
                         "substitute": (subs[0].name + (" – inna specjalizacja" if other_spec else "")) if subs else None})

    for h in handovers:
        lines.append(f"- {h['patient']} ({h['triage_color']}): {h['from_staff']} → {h['to_staff']}")
    for r in rest:
        sub = f", zastępstwo: {r['substitute']} (odpoczywa)" if r["substitute"] else ", brak wypoczętego zastępstwa w tej roli"
        lines.append(f"- {r['staff']} – zmęczenie {r['fatigue']}/10: zejście z dyżuru{sub}")
    status = [f"{s.name}: {load[s.id]} pacj. (obłożenie {round(100 * units[s.id] / cap[s.id])}%), zmęczenie {s.fatigue}/10"
              for s in sorted(overloaded, key=lambda x: -x.fatigue)]

    if not lines:
        text = ("Nikogo nie trzeba odciążać." if not overloaded else
                "Przeciążeni:\n" + "\n".join(f"- {x}" for x in status) +
                "\nBrak wolnych osób z wymaganymi kompetencjami, którym można przekazać pacjentów.")
    else:
        text = ("Propozycja odciążenia (wymaga zatwierdzenia przez operatora):\n" + "\n".join(lines) +
                "\nCZERWONI zostają u obecnych opiekunów.")
    return {"text": text, "handovers": handovers, "rest": rest, "overloaded": status}
