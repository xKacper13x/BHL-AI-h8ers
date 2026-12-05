"""
Słownik klasyfikacji obrażeń (data/injury_taxonomy.json).

Dwa zastosowania:
  1. prompt_block() — zwięzły opis enumów wklejany do system promptu / opisu toola,
     żeby LLM wiedział, czym różni się np. 'open_wound' od 'blood_vessel'.
  2. keyword_hints(text) — deterministyczne podpowiedzi ze słów kluczowych
     (np. 'tryska krew' → blood_vessel). Kod porównuje je z wyborem LLM;
     rozbieżność = agent dopytuje operatora zamiast zgadywać.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TAXONOMY_PATH = DATA_DIR / "injury_taxonomy.json"
CONDITIONS_PATH = DATA_DIR / "conditions.json"


@lru_cache
def load() -> dict:
    t = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))
    t["conditions"] = (json.loads(CONDITIONS_PATH.read_text(encoding="utf-8"))["conditions"]
                       if CONDITIONS_PATH.exists() else [])
    return t


def condition_ids() -> list[str]:
    return [c["id"] for c in load()["conditions"]]


def get_condition(cid: str) -> dict | None:
    return next((c for c in load()["conditions"] if c["id"] == cid), None)


def nature_ids() -> list[str]:
    return [n["id"] for n in load()["natures"]]


def region_ids() -> list[str]:
    return [r["id"] for r in load()["regions"]]


def severity_ids() -> list[str]:
    return [s["id"] for s in load()["severity_levels"]]


def prompt_block() -> str:
    t = load()
    lines = ["RODZAJE URAZÓW (pole nature):"]
    for n in t["natures"]:
        lines.append(f"- {n['id']}: {n['name_pl']}. Rozpoznasz po: {'; '.join(n['recognize_by'])}. "
                     f"Nie myl: {n['distinguish_from']}")
    lines.append("\nOKOLICE CIAŁA (pole region):")
    for r in t["regions"]:
        lines.append(f"- {r['id']}: {r['name_pl']} ({', '.join(r['lay_phrases'][:6])})")
    lines.append("\nSTANY NAGŁE (pole conditions) — rozpoznawaj po objawach i okolicznościach:")
    for c in t["conditions"]:
        lines.append(f"- {c['id']}: {c['name_pl']}. Objawy: {'; '.join(c['signs'][:4])}. "
                     f"Okoliczności: {'; '.join(c['context'][:2])}. Nie myl: {c['distinguish_from']}")
    lines.append("\nSTOPIEŃ (pole severity):")
    for s in t["severity_levels"]:
        lines.append(f"- {s['id']}: {'; '.join(s['criteria'])}")
    return "\n".join(lines)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower())


def _phrase_regex(phrase: str) -> re.Pattern:
    """Dopasowanie odporne na odmianę: każde słowo frazy → rdzeń (bez końcówki, min. 3–4 litery)
    + dowolna końcówka. 'głowa' łapie 'głowy', 'urwało' łapie 'urwana'."""
    parts = []
    for w in _norm(phrase).split():
        if len(w) <= 3:
            stem = w
        elif len(w) == 4:
            stem = w[:3]                      # noga → nog (nogi, nogą)
        else:
            stem = w[: max(4, len(w) - 2)]    # kręgi → kręg (nie łapie 'kręci')
        parts.append(rf"\b{re.escape(stem)}\w*")
    return re.compile(r"\s+(?:\w+\s+)?".join(parts))   # dopuszcza 1 słowo przerwy


def keyword_hints(text: str) -> dict:
    """Zwraca dopasowane natures/regions z frazami, które je wywołały."""
    t = load()
    txt = _norm(text)
    hits = {"natures": {}, "regions": {}, "conditions": {}}
    for group, key in (("natures", "natures"), ("regions", "regions"), ("conditions", "conditions")):
        for item in t[key]:
            found = [p for p in item["lay_phrases"] if _phrase_regex(p).search(txt)]
            if found:
                hits[group][item["id"]] = found
    return hits


if __name__ == "__main__":
    for d in ["starszy pan, krew z głowy, kręci mu się, chodzi",
              "żołnierz, noga urwana poniżej kolana, tryska krew",
              "przysypany pod gruzami, nie czuje nogi",
              "płonął w pojeździe, pęcherze na rękach, chrypka",
              "cukrzyk, nie jadł cały dzień, dziwnie się zachowuje",
              "użądliła go osa, puchnie mu twarz",
              "kilku zasłabło naraz w schronie z agregatem"]:
        print(d, "→", keyword_hints(d))
    print(len(prompt_block()), "znaków w prompt_block")
