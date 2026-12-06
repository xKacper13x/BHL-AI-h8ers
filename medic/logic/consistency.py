"""
Kontrola LLM-a słowami kluczowymi: porównuje meldunek z tym, co model wpisał w argumenty.

Rozbieżność NIE poprawia danych automatycznie — zwraca pytanie do operatora.
Sprawdzamy tylko rzeczy krytyczne (krwotok, amputacja, stany krytyczne), żeby nie
zasypywać operatora pytaniami o drobiazgi, w których słowa kluczowe są mało precyzyjne.
"""
from medic.db.models import RegisterPatientArgs
from medic.logic.card import CRITICAL_CONDITIONS
from medic.logic.injury_cells import nature_for_type
import re

from medic.logic.taxonomy import _norm, _phrase_regex, get_condition, keyword_hints
from medic.logic import differential

# Frazy ze słownika zbyt niejednoznaczne, żeby na ich podstawie pytać operatora:
#   "mina"  — dopasowanie po rdzeniu łapie też "minut" ("staza 5 minut temu"),
#             a sama mina nie oznacza amputacji;
#   "spuchł" — łapie zwykły obrzęk po skręceniu, a nie tylko anafilaksję.
AMBIGUOUS_PHRASES = {"mina", "spuchł"}

# Zaprzeczenie tuż przed frazą: "bez krwotoku", "brak krwotoku", "nie ma krwotoku"
_NEGATION_BEFORE = re.compile(r"\b(?:bez|brak|nie ma|nie)\s+(?:\w+\s+)?$")


def _confirmed(phrases: list[str], text: str) -> list[str]:
    """Zostawia frazy jednoznaczne i niezaprzeczone w tekście."""
    txt = _norm(text)
    out = []
    for phrase in phrases:
        if phrase in AMBIGUOUS_PHRASES:
            continue
        m = _phrase_regex(phrase).search(txt)
        if m and _NEGATION_BEFORE.search(txt[: m.start()]):
            continue
        out.append(phrase)
    # najpierw frazy występujące w meldunku dosłownie — ładniej wyglądają w pytaniu
    return sorted(out, key=lambda ph: _norm(ph) not in txt)


def find_discrepancies(raw_report: str, args: RegisterPatientArgs) -> list[dict]:
    """Zwraca listę rozbieżności: {"field", "phrases", "question"}."""
    if not raw_report:
        return []
    hints = keyword_hints(raw_report)
    natures = {nature_for_type(i.type, i.region, bool(args.severe_bleeding))[0] for i in args.injuries}
    found = []

    # masywny krwotok: meldunek mówi "tryska krew", a LLM nie zaznaczył krwotoku
    phrases = _confirmed(hints["natures"].get("blood_vessel", []), raw_report)
    if phrases and args.severe_bleeding is not True:
        found.append({
            "field": "severe_bleeding",
            "phrases": phrases,
            "question": f"W meldunku jest „{phrases[0]}”. Czy ranny ma masywny krwotok?",
        })

    # amputacja: meldunek mówi "urwana noga", a w obrażeniach nie ma amputacji
    phrases = _confirmed(hints["natures"].get("amputation", []), raw_report)
    if phrases and "amputation" not in natures:
        found.append({
            "field": "injuries",
            "phrases": phrases,
            "question": f"W meldunku jest „{phrases[0]}”. Czy to amputacja urazowa?",
        })

    # stany krytyczne rozpoznane ze słów kluczowych, a pominięte przez LLM.
    # Dla stanów z danymi "differential" pytamy tylko, gdy w meldunku jest ich objaw kluczowy
    # ("dziwnie się zachowuje" u cukrzyka to nie powód, żeby pytać o udar cieplny).
    likely = {r["id"] for r in differential.score(raw_report) if r["status"] == "likely"}
    with_diff = differential.conditions_with_differential()
    for cid, phrases in hints["conditions"].items():
        phrases = _confirmed(phrases, raw_report)
        if cid in with_diff and cid not in likely:
            continue
        if phrases and cid in CRITICAL_CONDITIONS and cid not in args.conditions:
            found.append({
                "field": "conditions",
                "phrases": phrases,
                "question": f"W meldunku jest „{phrases[0]}”. Czy podejrzewasz: "
                            f"{(get_condition(cid) or {}).get('name_pl', cid).lower()}?",
            })

    # stany o podobnych objawach: LLM wybrał np. hipoglikemię, a meldunek mówi o zimnie
    # (medic/logic/differential.py; taki stan nie trafia do karty, dopóki operator nie potwierdzi)
    found += differential.check(raw_report, list(args.conditions))
    return found


# =============================================================================
# Zdjęcie rany (klasyfikator YOLO, medic/vision/wound_classifier.py)
# =============================================================================

MINOR_IMAGE_TYPES = {"minor_wound", "sprain"}
SERIOUS_IMAGE_SEVERITIES = {"umiarkowany", "ciężki", "krytyczny"}


def find_image_discrepancies(image: dict, args: RegisterPatientArgs) -> list[dict]:
    """Porównuje wynik klasyfikatora zdjęcia z tym, co wpisał LLM.

    Zdjęcie NIE zmienia karty samo — przy niezgodności zwraca pytanie do operatora.
    `image` to wynik classify(): label_pl, confidence, low_confidence, injury{type, severity}.
    """
    injury = image.get("injury") or {}
    img_type, img_sev = injury.get("type"), injury.get("severity")
    if not img_type or img_type == "other":
        return []

    certainty = f"pewność {image['confidence']:.0%}" + (", wynik niepewny" if image.get("low_confidence") else "")
    seen = f"Na zdjęciu model rozpoznał: {image['label_pl']} ({certainty})."
    llm_types = {i.type for i in args.injuries}
    found = []

    # 1. zdjęcie pokazuje obrażenie, którego nie ma w meldunku
    #    (drobne pomijamy, jeśli meldunek ma już inne obrażenia — zdjęcie mogło dotyczyć innej rany)
    if img_type not in llm_types and not (img_type in MINOR_IMAGE_TYPES and llm_types):
        if image.get("low_confidence"):
            q = (
                f"{seen} Jakie faktycznie obrażenie widać u rannego "
                "(np. oparzenie, rana krwawiąca, złamanie, stłuczenie) i w której okolicy ciała?"
            )
        else:
            q = f"{seen} Czy potwierdzasz to obrażenie i w której jest okolicy ciała?"
        found.append({
            "field": "injuries",
            "phrases": [image["label_pl"]],
            "question": q,
        })

    # 2. meldunek mówi "tylko drobne", a zdjęcie pokazuje coś poważniejszego
    if args.minor_injuries_only is True and img_sev in SERIOUS_IMAGE_SEVERITIES:
        found.append({
            "field": "minor_injuries_only",
            "phrases": [image["label_pl"]],
            "question": f"{seen} Czy obrażenia na pewno są tylko drobne?",
        })
    return found