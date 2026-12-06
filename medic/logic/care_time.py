"""
Przewidywany czas opieki i przypomnienia.

1. estimate(patient): ile minut potrwa opieka nad pacjentem.
   - wartość wyjściowa z rodzaju i stopnia obrażeń (macierz urazów) oraz stanów (wstrząs, odma ...),
   - uczenie z dziennika audytowego: pary patient.assign -> patient.release dają faktyczne czasy;
     od 3 przypadków dla danego koloru triażu wynik to średnia z wartością wyjściową.
2. active_care(con): kto się kim zajmuje, od kiedy, kiedy przewidywany koniec.
3. reminders(con): opieka po przewidywanym czasie ("czy X skończył z Y?") i zaopatrzeni pacjenci,
   którym należy się ponowna ocena SALT.
4. staff_free_eta(con): za ile minut zwolni się każda zajęta osoba.
Czasy w audit_log i treated_at są lokalne (datetime.now().isoformat), więc porównujemy z datetime.now().
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from statistics import median

# minuty opieki dla obrażenia o stopniu "umiarkowany" (rodzaj z macierzy urazów)
NATURE_MIN = {
    "amputation": 60, "internal_organ": 60, "blood_vessel": 45, "crush": 45, "fracture": 30,
    "burn": 30, "cold_injury": 25, "open_wound": 20, "nerve": 20, "dislocation_sprain": 15, "superficial": 10,
}
CONDITION_MIN = {
    "hemorrhagic_shock": 45, "tension_pneumothorax": 30, "airway_burn_smoke": 40, "anaphylaxis": 30,
    "crush_syndrome": 45, "heat_stroke": 40, "hypothermia": 40, "traumatic_brain_injury": 40, "stroke": 30,
    "heart_attack": 40, "carbon_monoxide": 30, "seizure": 20, "hypoglycemia": 15, "frostbite": 25,
    "dehydration": 20, "asthma_attack": 20, "choking": 15, "electrical_injury": 30, "blast_injury": 40,
    "heat_exhaustion": 20, "acute_stress_reaction": 15,
}
SEVERITY_FACTOR = {"lekki": 0.7, "umiarkowany": 1.0, "ciężki": 1.4, "krytyczny": 1.8}
EXTRA_INJURY_MIN = 10        # każde kolejne obrażenie dokłada tyle minut
DEFAULT_MIN = 20
MIN_SAMPLES = 3              # od ilu faktycznych przypadków uczymy się z dziennika
OVERDUE_GRACE = 1.2          # przypomnienie, gdy minie 120% przewidywanego czasu
REASSESS_MIN = {"RED": 15, "YELLOW": 15, "GREEN": 60}   # ponowna ocena zaopatrzonego pacjenta


def _val(x) -> str:
    return str(getattr(x, "value", x) or "")


def _parse(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace(" ", "T"))
    except ValueError:
        return None


def prior_minutes(patient) -> tuple[int, str]:
    """Wartość wyjściowa z obrażeń i stanów. Zwraca (minuty, uzasadnienie)."""
    parts = []
    for inj in patient.injuries or []:
        nature = getattr(inj, "nature", None) or (inj.get("nature") if isinstance(inj, dict) else None)
        sev = getattr(inj, "severity", None) or (inj.get("severity") if isinstance(inj, dict) else None)
        if nature:
            parts.append((NATURE_MIN.get(nature, DEFAULT_MIN) * SEVERITY_FACTOR.get(_val(sev), 1.0),
                          f"{nature}/{_val(sev) or '?'}"))
    for c in patient.conditions or []:
        parts.append((CONDITION_MIN.get(_val(c), DEFAULT_MIN), f"stan {_val(c)}"))
    if not parts:
        return DEFAULT_MIN, "brak opisanych obrażeń"
    parts.sort(reverse=True)
    minutes = parts[0][0] + EXTRA_INJURY_MIN * (len(parts) - 1)
    return int(round(minutes / 5) * 5) or 5, ", ".join(p[1] for p in parts)


def _audit_rows(con, actions: tuple[str, ...]):
    q = f"SELECT ts, action, payload FROM audit_log WHERE action IN ({','.join('?' * len(actions))}) ORDER BY id"
    for r in con.execute(q, actions):
        yield r["ts"], r["action"], json.loads(r["payload"] or "{}")


def learned_durations(con) -> dict[str, list[float]]:
    """Faktyczne czasy opieki z dziennika: kolor triażu -> lista minut."""
    starts: dict[tuple[str, str], datetime] = {}
    out: dict[str, list[float]] = {}
    colors = {r["id"]: r["triage_color"] for r in con.execute("SELECT id, triage_color FROM patients")}
    for ts, action, p in _audit_rows(con, ("patient.assign", "patient.release")):
        key = (p.get("patient"), p.get("staff"))
        t = _parse(ts)
        if action == "patient.assign" and t:
            starts[key] = t
        elif action == "patient.release" and t and key in starts:
            mins = (t - starts.pop(key)).total_seconds() / 60
            if 1 <= mins <= 12 * 60:          # odrzucamy oczywiste błędy (np. test w sekundę)
                out.setdefault(colors.get(key[0]) or "?", []).append(mins)
    return out


def estimate(patient, con=None, learned: dict | None = None) -> dict:
    """Przewidywany czas opieki: {minutes, prior, basis, learned_n}."""
    prior, basis = prior_minutes(patient)
    minutes, n = prior, 0
    if con is not None:
        learned = learned if learned is not None else learned_durations(con)
        samples = learned.get(_val(patient.triage_color), [])
        n = len(samples)
        if n >= MIN_SAMPLES:
            minutes = int(round((prior + median(samples)) / 2 / 5) * 5) or 5
            basis += f"; średnio z {n} zakończonych przypadków"
    return {"minutes": minutes, "prior": prior, "basis": basis, "learned_n": n}


def assignment_start(con, patient_id: str, staff_id: str) -> datetime | None:
    row = None
    for ts, _, p in _audit_rows(con, ("patient.assign",)):
        if p.get("patient") == patient_id and p.get("staff") == staff_id:
            row = ts
    return _parse(row)


def active_care(con, now: datetime | None = None) -> list[dict]:
    """Trwające opieki (faktyczne przydziały): kto, komu, od kiedy, przewidywany koniec."""
    from medic.db import db as _db
    now = now or datetime.now()
    staff = {s.id: s for s in _db.list_staff(con)}
    learned = learned_durations(con)
    out = []
    for p in _db.list_patients(con, active_only=True):
        if not p.assigned_staff_id:
            continue
        start = assignment_start(con, p.id, p.assigned_staff_id) or _parse(p.updated_at) or now
        est = estimate(p, con, learned)
        end = start + timedelta(minutes=est["minutes"])
        elapsed = (now - start).total_seconds() / 60
        s = staff.get(p.assigned_staff_id)
        out.append({"patient_id": p.id, "patient": _db.patient_display(p), "triage_color": _val(p.triage_color),
                    "staff_id": p.assigned_staff_id, "staff": s.name if s else p.assigned_staff_id,
                    "start": start.isoformat(timespec="minutes"), "elapsed_min": int(elapsed),
                    "expected_min": est["minutes"], "remaining_min": int((end - now).total_seconds() / 60),
                    "overdue": elapsed > est["minutes"] * OVERDUE_GRACE, "basis": est["basis"]})
    return sorted(out, key=lambda a: a["remaining_min"])


def staff_free_eta(con, now: datetime | None = None) -> dict[str, int]:
    """Za ile minut (szacunkowo) zwolni się każda osoba, która ma pacjentów. 0 = już po czasie."""
    eta: dict[str, int] = {}
    for a in active_care(con, now):
        eta[a["staff_id"]] = max(eta.get(a["staff_id"], 0), max(0, a["remaining_min"]))
    return eta


def reminders(con, now: datetime | None = None) -> list[dict]:
    """Przypomnienia: opieka po czasie i zaległa ponowna ocena zaopatrzonych pacjentów."""
    from medic.db import db as _db
    now = now or datetime.now()
    out = []
    for a in active_care(con, now):
        if a["overdue"]:
            out.append({"kind": "overdue", "patient_id": a["patient_id"], "staff_id": a["staff_id"],
                        "text": f"{a['staff']} zajmuje się pacjentem {a['patient']} od {a['elapsed_min']} min "
                                f"(przewidywane ~{a['expected_min']} min). Czy już skończył(a)? "
                                "Jeśli tak — release_staff."})
    for p in _db.list_patients(con, active_only=True):
        t = _parse(getattr(p, "treated_at", None))
        if not t or p.assigned_staff_id:
            continue
        reassessed = _parse(p.reassessed_at)
        if reassessed and reassessed > t:
            continue
        due = REASSESS_MIN.get(_val(p.triage_color), 60)
        mins = (now - t).total_seconds() / 60
        if mins >= due:
            out.append({"kind": "reassess", "patient_id": p.id, "staff_id": None,
                        "text": f"{_db.patient_display(p)} ({_val(p.triage_color)}) zaopatrzony {int(mins)} min temu - "
                                f"czas na ponowną ocenę (co {due} min). Zbierz oddech, tętno, przytomność "
                                "i zaktualizuj kartę (register_patient)."})
    return out
