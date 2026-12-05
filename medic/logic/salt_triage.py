"""
Triaż SALT (Sort – Assess – Lifesaving interventions – Treatment/Transport).

Dwa etapy:
  1. SORT (kolejność oceny, nie kategoria):
       nie rusza się / oczywiste zagrożenie życia → oceniaj 1.
       macha / celowe ruchy                        → oceniaj 2.
       chodzi                                      → oceniaj 3.
  2. ASSESS (kategoria):
       nie oddycha (po udrożnieniu dróg oddechowych)         → BLACK
       którekolwiek NIE:
         - wykonuje polecenia / celowe ruchy (AVPU A lub V)
         - ma tętno obwodowe (perfusion = ok)
         - brak niewydolności oddechowej (oddech ≤ 30/min)
         - krwotok masywny opanowany
                                                             → RED
       wszystkie TAK i tylko drobne obrażenia               → GREEN
       wszystkie TAK, obrażenia nie tylko drobne            → YELLOW

Kategoria EXPECTANT (szara: żyje, ale małe szanse przy obecnych zasobach) jest decyzją
lekarza, a nie algorytmu — dlatego nie ma jej w TriageColor; agent zwraca RED.

Siatka bezpieczeństwa: obrażenie z SERIOUS_INJURIES nigdy nie daje GREEN.
Funkcja zwraca kolor ALBO listę brakujących pól — agent dopytuje tylko o to, czego brakuje.
"""
from medic.constants import SERIOUS_INJURIES, TRIAGE_ALGORITHM, InjuryType, TriageColor

COLOR_PL = {"RED": "czerwony", "YELLOW": "żółty", "GREEN": "zielony", "BLACK": "czarny"}
EVAC_PRIORITY = {"RED": "urgent", "YELLOW": "priority", "GREEN": "routine", "BLACK": "none"}
MINOR_TYPES = {InjuryType.MINOR_WOUND.value, InjuryType.SPRAIN.value}


def sort_priority(p: dict) -> int:
    """Etap SORT: 1 = oceniaj najpierw, 3 = na końcu."""
    if p.get("can_walk"):
        return 3
    if p.get("mental_status") in ("A", "V"):
        return 2
    return 1


def salt_triage(p: dict) -> dict:
    """
    p — pola karty:
      can_walk, breathing, breathing_after_airway, resp_rate, perfusion ('ok'/'poor'),
      mental_status (AVPU), severe_bleeding, tourniquet_time / bleeding_controlled,
      injury_types (lista wartości InjuryType), minor_injuries_only (ocena LLM, opcjonalna),
      has_conditions (czy rozpoznano stan nagły), age
    """
    path, warnings = [], []
    sort = sort_priority(p)
    path.append({1: "SORT: bez ruchu / zagrożenie życia", 2: "SORT: celowe ruchy",
                 3: "SORT: chodzi"}[sort])

    def need(*fields):
        return {"color": None, "missing": list(fields), "path": path, "warnings": warnings,
                "sort_priority": sort}

    if p.get("age") is not None and p["age"] < 8:
        warnings.append("Dziecko — SALT zaleca 2 oddechy ratownicze przed uznaniem za zmarłe.")

    # --- oddech ---
    if p.get("breathing") is None:
        if not p.get("can_walk"):
            return need("breathing")
        breathing = True        # chodzi = oddycha
    else:
        breathing = p["breathing"]
    if not breathing:
        if p.get("breathing_after_airway") is None:
            return need("breathing_after_airway")
        if not p["breathing_after_airway"]:
            path.append("nie oddycha po udrożnieniu dróg oddechowych")
            return _result("BLACK", path, warnings, sort)
        path.append("oddech po udrożnieniu dróg oddechowych")

    # --- cztery pytania o zagrożenie życia ---
    threats, missing = [], []

    ms = p.get("mental_status")
    if ms is None and not p.get("can_walk"):
        missing.append("mental_status")
    elif ms in ("P", "U"):
        threats.append(f"nie wykonuje poleceń (AVPU {ms})")

    perf = p.get("perfusion")
    if perf is None and not p.get("can_walk"):
        missing.append("perfusion")
    elif perf == "poor":
        threats.append("brak tętna obwodowego")

    rr = p.get("resp_rate")
    if rr is not None and rr > 30:
        threats.append(f"niewydolność oddechowa (oddech {rr}/min)")
    elif rr is None and not p.get("can_walk"):
        missing.append("resp_rate")

    if p.get("severe_bleeding"):
        controlled = p.get("bleeding_controlled")
        if controlled is None:
            controlled = bool(p.get("tourniquet_time"))
        if not controlled:
            threats.append("krwotok masywny nieopanowany")
        else:
            path.append("krwotok opanowany")

    if threats:                      # wystarczy jedno NIE → RED, braki już nie zmienią wyniku
        path += threats
        return _result("RED", path, warnings, sort)
    if missing:
        return need(*missing)
    path.append("brak bezpośredniego zagrożenia życia")

    # --- tylko drobne obrażenia? ---
    types = set(p.get("injury_types") or [])
    serious = sorted(t for t in types if t in {s.value for s in SERIOUS_INJURIES})
    if serious:
        path.append(f"poważne obrażenia: {', '.join(serious)} (nigdy zielony)")
        return _result("YELLOW", path, warnings, sort)
    minor = p.get("minor_injuries_only")
    if minor is None:
        if not types:
            if p.get("has_conditions"):      # bez obrażeń, ale ze stanem nagłym (np. hipotermia)
                path.append("stan nagły bez obrażeń mechanicznych")
                return _result("YELLOW", path, warnings, sort)
            return need("injury_types")
        minor = types <= MINOR_TYPES
    if minor:
        path.append("tylko drobne obrażenia")
        return _result("GREEN", path, warnings, sort)
    path.append("obrażenia nie tylko drobne")
    return _result("YELLOW", path, warnings, sort)


def _result(color, path, warnings, sort):
    return {
        "color": TriageColor(color).value,    # → triage_color
        "color_pl": COLOR_PL[color],
        "evac_priority": EVAC_PRIORITY[color],
        "sort_priority": sort,
        "missing": [],
        "path": path,                         # → triage_reason
        "warnings": warnings,
        "source": f"{TRIAGE_ALGORITHM} triage",
    }


if __name__ == "__main__":
    cases = [
        ("starszy pan, krew z głowy, chodzi (uraz głowy)",
         {"age": 75, "can_walk": True, "injury_types": ["head_injury"]}),
        ("chodzi, otarcie kolana", {"can_walk": True, "injury_types": ["minor_wound"]}),
        ("leży, oddycha 34/min", {"can_walk": False, "breathing": True, "resp_rate": 34}),
        ("leży, staza założona, reszta ok, złamanie",
         {"can_walk": False, "breathing": True, "resp_rate": 20, "perfusion": "ok", "mental_status": "V",
          "severe_bleeding": True, "tourniquet_time": "15:10", "injury_types": ["closed_fracture"]}),
        ("leży, oddycha 20 — nic więcej", {"can_walk": False, "breathing": True, "resp_rate": 20}),
        ("nie oddycha, po udrożnieniu dalej nie", {"can_walk": False, "breathing": False,
                                                   "breathing_after_airway": False}),
    ]
    for desc, p in cases:
        r = salt_triage(p)
        print(f"{desc:48} → {r['color'] or 'DOPYTAJ: ' + ', '.join(r['missing'])}")
