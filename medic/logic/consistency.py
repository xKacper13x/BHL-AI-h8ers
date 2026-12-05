"""
Kontrola LLM-a słowami kluczowymi: porównuje meldunek z tym, co model wpisał w argumenty.

Rozbieżność NIE poprawia danych automatycznie - zwraca pytanie do operatora.
Sprawdzamy tylko rzeczy krytyczne (krwotok, amputacja, stany krytyczne), żeby nie
zasypywać operatora pytaniami o drobiazgi, w których słowa kluczowe są mało precyzyjne.
"""
from medic.db.models import RegisterPatientArgs
from medic.logic.card import CRITICAL_CONDITIONS
from medic.logic.injury_cells import nature_for_type
from medic.logic.taxonomy import keyword_hints


def find_discrepancies(raw_report: str, args: RegisterPatientArgs) -> list[dict]:
    """Zwraca listę rozbieżności: {"field", "phrases", "question"}."""
    if not raw_report:
        return []
    hints = keyword_hints(raw_report)
    natures = {nature_for_type(i.type, i.region, bool(args.severe_bleeding))[0] for i in args.injuries}
    found = []

    # masywny krwotok: meldunek mówi "tryska krew", a LLM nie zaznaczył krwotoku
    phrases = hints["natures"].get("blood_vessel")
    if phrases and args.severe_bleeding is not True:
        found.append({
            "field": "severe_bleeding",
            "phrases": phrases,
            "question": f"W meldunku jest „{phrases[0]}”. Czy ranny ma masywny krwotok?",
        })

    # amputacja: meldunek mówi "urwana noga", a w obrażeniach nie ma amputacji
    phrases = hints["natures"].get("amputation")
    if phrases and "amputation" not in natures:
        found.append({
            "field": "injuries",
            "phrases": phrases,
            "question": f"W meldunku jest „{phrases[0]}”. Czy to amputacja urazowa?",
        })

    # stany krytyczne rozpoznane ze słów kluczowych, a pominięte przez LLM
    for cid, phrases in hints["conditions"].items():
        if cid in CRITICAL_CONDITIONS and cid not in args.conditions:
            found.append({
                "field": "conditions",
                "phrases": phrases,
                "question": f"W meldunku jest „{phrases[0]}”. Czy podejrzewasz stan: {cid}?",
            })
    return found