"""
Demo: kolejka personelu, sugerowany czas oczekiwania i zwalnianie miejsca.

    python scripts/demo_kolejka.py

Działa na bazie w pamięci (Twoja data/medic.db zostaje nietknięta) i bez LLM - wywołuje te same
narzędzia, których używa agent. Czas "mija" w symulacji: przesuwamy znaczniki w dzienniku audytowym.
Personel z data/seed.json: 2 lekarzy (chirurg urazowy, internista) i 3 pielęgniarki od lżejszych przypadków.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medic.db import db  # noqa: E402
from medic.logic import care_time  # noqa: E402
from medic.tools import dispatch_tool, resolve_tool_approval  # noqa: E402

con = db.connect(":memory:")


def zgoda(tool, title, summary):
    print(f"   [OPERATOR ZATWIERDZA] {title}")
    return True


def krok(tytul):
    print(f"\n{'=' * 78}\n{tytul}\n{'=' * 78}")


def rejestruj(meldunek, **pola):
    print(f"Meldunek: „{meldunek}”")
    r = dispatch_tool("register_patient", {"reason": "demo", **pola}, con=con, raw_report=meldunek)
    print(f"   → {r.get('triage_color') or r.get('status')}: {r.get('assignment_proposal') or r.get('question')}")
    return r


def zatwierdz_przydzial():
    r = dispatch_tool("assign_specialists", {"reason": "demo"}, con=con)
    resolve_tool_approval("assign_specialists", r, zgoda, con=con)


def minelo(minuty):
    """Symulacja upływu czasu: cofamy znaczniki przydziałów w dzienniku."""
    for row in con.execute("SELECT id, ts FROM audit_log WHERE action = 'patient.assign'").fetchall():
        t = datetime.fromisoformat(row["ts"]) - timedelta(minutes=minuty)
        con.execute("UPDATE audit_log SET ts = ? WHERE id = ?", (t.isoformat(timespec="seconds"), row["id"]))
    con.commit()
    print(f"\n⏱  mija {minuty} min ...")


def stan():
    for a in care_time.active_care(con):
        kiedy = f"za ~{a['remaining_min']} min" if a["remaining_min"] > 0 else f"po czasie o {-a['remaining_min']} min"
        print(f"   {a['staff']:52} → {a['patient']:22} [{a['triage_color']}] {a['elapsed_min']}/{a['expected_min']} min, koniec {kiedy}")
    czeka = [p for p in db.list_patients(con) if p.status == "waiting" and p.triage_color]
    for p in czeka:
        print(f"   CZEKA: {db.patient_display(p)} [{p.triage_color}]")


krok("1. Ranny z amputacją → chirurg urazowy (z przewidywanym czasem opieki)")
rejestruj("Jan Kowalski, urwana noga po wybuchu, opaska założona, nie chodzi, oddycha 24 na minutę, "
          "tętno na nadgarstku słabe, reaguje na głos",
          name="Jan Kowalski", injuries=[{"type": "amputation", "region": "lower_limb"}], can_walk=False,
          breathing=True, resp_rate=24, perfusion="poor", mental_status="V", severe_bleeding=True,
          bleeding_controlled=True)
zatwierdz_przydzial()

krok("2. Udar → internista (inna grupa lekarzy)")
rejestruj("Halina Wiśniewska, opadł jej kącik ust, nie rusza prawą ręką, nie chodzi, oddycha 18 na minutę, "
          "tętno na nadgarstku słabe, reaguje tylko na ból",
          name="Halina Wiśniewska", conditions=["stroke"], can_walk=False, breathing=True, resp_rate=18,
          perfusion="poor", mental_status="P")
zatwierdz_przydzial()
stan()

krok("3. Kolejny ciężki uraz - obaj lekarze zajęci → pacjent CZEKA, system podaje czas oczekiwania")
rejestruj("Adam Nowak, rana postrzałowa uda, krew tryska, nie chodzi, oddycha 26 na minutę, "
          "tętno na nadgarstku słabe, reaguje na głos",
          name="Adam Nowak", injuries=[{"type": "gunshot_wound", "region": "lower_limb"}], can_walk=False,
          breathing=True, resp_rate=26, perfusion="poor", mental_status="V", severe_bleeding=True,
          bleeding_controlled=False)
stan()

krok("4. Mija czas - szacunek się aktualizuje")
minelo(45)
stan()

krok("5. Kowalski ewakuowany → chirurg zwolniony, system proponuje następnego z kolejki")
r = dispatch_tool("release_patient", {"reason": "demo", "patient": "Kowalski", "outcome": "evacuated"}, con=con)
print("   →", r.get("summary"))
zatwierdz_przydzial()
stan()
