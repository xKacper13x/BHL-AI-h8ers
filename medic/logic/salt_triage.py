from medic.constants import SERIOUS_INJURIES, TRIAGE_ALGORITHM, InjuryType, TriageColor

COLOR_PL = {"RED": "czerwony", "YELLOW": "żółty", "GREEN": "zielony", "BLACK": "czarny"}
EVAC_PRIORITY = {"RED": "urgent", "YELLOW": "priority", "GREEN": "routine", "BLACK": "none"}
MINOR_TYPES = {InjuryType.MINOR_WOUND.value, InjuryType.SPRAIN.value}

# Obrażenia, przy których brak informacji o masywnym krwotoku = trzeba dopytać.
BLEEDING_PRONE_TYPES = {
    InjuryType.AMPUTATION.value,
    InjuryType.GUNSHOT_WOUND.value,
    InjuryType.PENETRATING_WOUND.value,
    InjuryType.BLEEDING_WOUND.value,
}

# Pytania do operatora dla pól z listy "missing" (jedno pytanie naraz).
QUESTIONS = {
    "severe_bleeding": "Czy ranny ma masywny krwotok (krew tryska, kałuża krwi, opatrunek przesiąka)?",
    "breathing": "Czy ranny oddycha?",
    "breathing_after_airway": "Ranny nie oddycha. Czy oddech wrócił po udrożnieniu dróg oddechowych?",
    "mental_status": "Czy ranny wykonuje proste polecenia (np. 'ściśnij moją dłoń')?",
    "perfusion": "Czy wyczuwalne jest tętno na nadgarstku (tętno promieniowe)?",
    "resp_rate": "Ile oddechów na minutę ma ranny (albo: czy oddycha szybciej niż 30/min)?",
    "injury_types": "Jakie obrażenia ma ranny?",
    "minor_injuries_only": "Czy to drobny uraz (otarcie, stłuczenie, skręcenie), czy coś poważniejszego "
                           "(rana, która mocno krwawi, palec/kończyna wygięta albo podejrzenie złamania)?",
}

# Obrażenie "other" = model nie umiał go nazwać (np. "boli palec"). Samo w sobie nie mówi,
# czy uraz jest drobny, więc przy braku minor_injuries_only trzeba dopytać, a nie dawać od razu YELLOW.
UNSPECIFIED_TYPES = {InjuryType.OTHER.value}


def question_for(missing: list[str]) -> str | None:
    """Pytanie do operatora o pierwsze brakujące pole."""
    for field in missing:
        if field in QUESTIONS:
            return QUESTIONS[field]
    return None


def sort_priority(p: dict) -> int:
    """Etap SORT: 1 = oceniaj najpierw, 3 = na końcu."""
    if p.get("can_walk"):
        return 3
    if p.get("mental_status") in ("A", "V"):
        return 2
    return 1


def salt_triage(p: dict) -> dict:
    """
    p - pola karty:
      can_walk, breathing, breathing_after_airway, resp_rate, perfusion ('ok'/'poor'),
      mental_status (AVPU), severe_bleeding, tourniquet_time / bleeding_controlled,
      injury_types (lista wartości InjuryType), minor_injuries_only (ocena LLM, opcjonalna),
      has_conditions (czy rozpoznano stan nagły), age
    """
    path, warnings = [], []
    sort = sort_priority(p)
    path.append({1: "SORT: bez ruchu / zagrożenie życia", 2: "SORT: celowe ruchy",
                 3: "SORT: chodzi"}[sort])

    types = set(p.get("injury_types") or [])
    serious_types = {s.value for s in SERIOUS_INJURIES}
    # nieokreślony uraz bez poważnych obrażeń obok: o drobność pytamy od razu w pierwszej rundzie
    unclear_injury = (p.get("minor_injuries_only") is None and bool(types & UNSPECIFIED_TYPES)
                      and not (types & serious_types))

    def need(*fields):
        fields = list(fields)
        if unclear_injury and "minor_injuries_only" not in fields:
            fields.append("minor_injuries_only")
        return {"color": None, "missing": fields, "path": path, "warnings": warnings,
                "sort_priority": sort}

    # dziecko
    if p.get("age") is not None and p["age"] < 8:
        warnings.append("Dziecko - SALT zaleca 2 oddechy ratownicze przed uznaniem za zmarłe.")

    # oddech
    if p.get("breathing") is None:
        if not p.get("can_walk"):
            return need("breathing")
        breathing = True        # jeśli chodzi, to wiadomo, że oddycha
    else:
        breathing = p["breathing"]
    if not breathing:
        if p.get("breathing_after_airway") is None:
            return need("breathing_after_airway")
        if not p["breathing_after_airway"]:
            path.append("nie oddycha po udrożnieniu dróg oddechowych")
            return _result("BLACK", path, warnings, sort)
        path.append("oddech po udrożnieniu dróg oddechowych")

    # cztery pytania o zagrożenie życia
    threats, missing = [], []
    walks = bool(p.get("can_walk"))
    assumed = []  # co założono tylko dlatego, że ranny chodzi - pokazujemy operatorowi

    ms = p.get("mental_status")
    if ms is None:
        if walks:
            assumed.append("wykonuje polecenia")
        else:
            missing.append("mental_status")
    elif ms in ("P", "U"):  # w schemacie SALT P (pain), U (unresponsive), A (Alert), V (voice)
        threats.append(f"nie wykonuje poleceń (AVPU {ms})")

    perf = p.get("perfusion")
    if perf is None:
        if walks:
            assumed.append("tętno obwodowe obecne")
        else:
            missing.append("perfusion")
    elif perf == "poor":
        threats.append("brak tętna obwodowego")

    rr = p.get("resp_rate")
    if rr is not None and rr > 30:
        threats.append(f"niewydolność oddechowa (oddech {rr}/min)")
    elif rr is None:
        if walks:
            assumed.append("oddech <= 30/min")
        else:
            missing.append("resp_rate")

    bleeding = p.get("severe_bleeding")
    if bleeding is None and types & BLEEDING_PRONE_TYPES:
        # Rana, która może krwawić masywnie, a meldunek o tym milczy - dopytaj (MARCH: M - massive bleeding)
        missing.insert(0, "severe_bleeding")
    elif bleeding:
        controlled = p.get("bleeding_controlled")
        if controlled is None:
            controlled = bool(p.get("tourniquet_time"))
            if not controlled:
                warnings.append("Brak informacji o zatamowaniu krwotoku - przyjęto, że nieopanowany.")
        if not controlled:
            threats.append("krwotok masywny nieopanowany")
        else:
            path.append("krwotok opanowany")

    if assumed and not threats and not missing:
        warnings.append(f"Ranny chodzi, więc założono: {', '.join(assumed)}. Zweryfikuj przy ponownej ocenie.")

    if threats:                      # wystarczy jedno NIE - RED, braki już nie zmienią wyniku
        path += threats
        return _result("RED", path, warnings, sort)
    if missing:
        return need(*missing)
    path.append("brak bezpośredniego zagrożenia życia")

    # czy tylko drobne obrażenia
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
        if unclear_injury:
            return need("minor_injuries_only")
        minor = types <= MINOR_TYPES
    if minor:
        path.append("tylko drobne obrażenia")
        return _result("GREEN", path, warnings, sort)
    path.append("obrażenia nie tylko drobne")
    return _result("YELLOW", path, warnings, sort)


def _result(color, path, warnings, sort):
    return {
        "color": TriageColor(color).value,    # triage_color
        "color_pl": COLOR_PL[color],
        "evac_priority": EVAC_PRIORITY[color],
        "sort_priority": sort,
        "missing": [],
        "path": path,                         # triage_reason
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
        ("chodzi, rana postrzałowa ręki, o krwotoku nic", {"can_walk": True,
                                                         "injury_types": ["gunshot_wound"]}),
        ("chodzi, boli palec (obrażenie: inne)", {"can_walk": True, "injury_types": ["other"]}),
        ("chodzi, boli palec, drobne", {"can_walk": True, "injury_types": ["other"], "minor_injuries_only": True}),
        ("chodzi, urwana ręka, krwotok, brak info o stazie",
         {"can_walk": True, "severe_bleeding": True, "injury_types": ["amputation"]}),
    ]
    for desc, p in cases:
        r = salt_triage(p)
        print(f"{desc:48} → {r['color'] or 'DOPYTAJ: ' + ', '.join(r['missing'])}")