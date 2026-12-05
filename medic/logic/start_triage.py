"""
Triaż START (Simple Triage And Rapid Treatment) — dorośli.
Dla dzieci (< ~8 lat) istnieje wariant JumpSTART; tu tylko sygnalizujemy, że trzeba go użyć.

Funkcja zwraca kolor ALBO listę brakujących pól potrzebnych w danej gałęzi algorytmu.
Dzięki temu agent dopytuje tylko o to, co naprawdę jest potrzebne:
pacjent chodzący → zielony od razu, bez pytania o oddech i tętno.

Pola wejściowe = pola karty pacjenta (tabela podziału odpowiedzialności):
  can_walk, breathing, resp_rate, perfusion ('ok'/'poor'), mental_status (AVPU)
  + breathing_after_airway (tylko gdy nie oddycha; nie jest zapisywane w karcie)
"""

COLOR_PL = {"red": "czerwony", "yellow": "żółty", "green": "zielony", "black": "czarny"}
EVAC_PRIORITY = {"red": "urgent", "yellow": "priority", "green": "routine", "black": "none"}


def start_triage(p: dict) -> dict:
    path = []
    warnings = []

    def need(*fields):
        return {"color": None, "missing": list(fields), "path": path, "warnings": warnings}

    if p.get("age") is not None and p["age"] < 8:
        warnings.append("Dziecko — właściwy jest JumpSTART, wynik START orientacyjny.")

    # 1. Chodzi?
    if p.get("can_walk") is None:
        return need("can_walk")
    if p["can_walk"]:
        path.append("chodzi samodzielnie")
        return _result("green", path, warnings)

    # 2. Oddycha?
    if p.get("breathing") is None:
        return need("breathing")
    if not p["breathing"]:
        path.append("nie oddycha")
        if p.get("breathing_after_airway") is None:
            return need("breathing_after_airway")
        if not p["breathing_after_airway"]:
            path.append("brak oddechu po udrożnieniu dróg oddechowych")
            return _result("black", path, warnings)
        path.append("oddech po udrożnieniu dróg oddechowych")
        return _result("red", path, warnings)

    # 3. Częstość oddechów
    if p.get("resp_rate") is None:
        return need("resp_rate")
    if p["resp_rate"] > 30:
        path.append(f"oddech {p['resp_rate']}/min > 30")
        return _result("red", path, warnings)
    path.append(f"oddech {p['resp_rate']}/min ≤ 30")

    # 4. Krążenie: tętno promieniowe / nawrót kapilarny
    if p.get("perfusion") is None:
        return need("perfusion")
    if p["perfusion"] == "poor":
        path.append("brak tętna na nadgarstku / nawrót kapilarny > 2 s")
        return _result("red", path, warnings)
    path.append("krążenie wydolne")

    # 5. Stan świadomości (AVPU: A/V = wykonuje polecenia)
    if p.get("mental_status") is None:
        return need("mental_status")
    if p["mental_status"] in ("P", "U"):
        path.append(f"nie wykonuje poleceń (AVPU: {p['mental_status']})")
        return _result("red", path, warnings)
    path.append("wykonuje polecenia")
    return _result("yellow", path, warnings)


def _result(color, path, warnings):
    return {
        "color": color,                       # red / yellow / green / black → triage_color
        "color_pl": COLOR_PL[color],
        "evac_priority": EVAC_PRIORITY[color],
        "missing": [],
        "path": path,                         # → triage_reason (DLACZEGO taka kategoria)
        "warnings": warnings,
        "source": "START triage algorithm",
    }


if __name__ == "__main__":
    cases = [
        ("starszy pan, krew z głowy, kręci mu się, chodzi", {"age": 75, "can_walk": True}),
        ("leży, oddycha 34/min", {"can_walk": False, "breathing": True, "resp_rate": 34}),
        ("leży, oddycha 20, tętno jest, wykonuje polecenia",
         {"can_walk": False, "breathing": True, "resp_rate": 20, "perfusion": "ok", "mental_status": "V"}),
        ("leży, oddycha 20 — nic więcej", {"can_walk": False, "breathing": True, "resp_rate": 20}),
        ("nie oddycha, po udrożnieniu dalej nie", {"can_walk": False, "breathing": False,
                                                   "breathing_after_airway": False}),
    ]
    for desc, p in cases:
        r = start_triage(p)
        print(f"{desc:55} → {r['color'] or 'DOPYTAJ: ' + ', '.join(r['missing'])}")
