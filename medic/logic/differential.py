"""
Rozróżnianie stanów o podobnych objawach (hipotermia / odmrożenie / hipoglikemia / wstrząs / udar cieplny ...).

Dane: data/conditions.json, pole "differential" przy każdym stanie:
  key          objawy lub okoliczności kluczowe - bez żadnego z nich stan nie wygrywa,
  supporting   objawy pomocnicze (same dają najwyżej "możliwe"),
  excluded_by  okoliczności wykluczające,
  ask          pytanie rozstrzygające dla operatora.

Zasady:
  - frazy dopasowujemy od najdłuższej i każdy fragment meldunku liczy się raz
    ("zimny pot" nie liczy się jako "zimno"),
  - zaprzeczenie tuż przed frazą ("nie ma cukrzycy", "bez gorączki") ją unieważnia,
  - key = 3 pkt, supporting = 1 pkt, excluded_by = stan wykluczony.

    from medic.logic.differential import score, check
    score("ziomkowi zimno, nie czuje palców")        # ranking stanów
    check(meldunek, ["hypoglycemia"])                 # pytania, gdy LLM wybrał stan, który nie pasuje
"""
from __future__ import annotations

import re
from functools import lru_cache

from medic.logic.taxonomy import _norm, _phrase_regex, get_condition, load

KEY_POINTS, SUPPORT_POINTS = 3, 1
_NEGATION_BEFORE = re.compile(r"\b(?:bez|brak|nie ma|nie)\s+(?:\w+\s+)?$")


@lru_cache(maxsize=1)
def _phrases() -> list[tuple[str, re.Pattern, list[tuple[str, str]]]]:
    """[(fraza, regex, [(id_stanu, rodzaj)])], od najdłuższej frazy."""
    owners: dict[str, list[tuple[str, str]]] = {}
    for cond in load()["conditions"]:
        diff = cond.get("differential")
        if not diff:
            continue
        for kind in ("key", "supporting", "excluded_by"):
            for phrase in diff.get(kind, []):
                owners.setdefault(_norm(phrase), []).append((cond["id"], kind))
    ordered = sorted(owners, key=lambda ph: (-len(ph.split()), -len(ph)))
    return [(ph, _phrase_regex(ph), owners[ph]) for ph in ordered]


def conditions_with_differential() -> set[str]:
    return {c["id"] for c in load()["conditions"] if c.get("differential")}


def score(text: str) -> list[dict]:
    """Ranking stanów dla meldunku: [{id, name_pl, score, status, key, supporting, excluded}].
    status: likely (jest objaw kluczowy), possible (tylko pomocnicze), excluded."""
    txt = _norm(text or "")
    taken = [False] * len(txt)
    hits: dict[str, dict[str, list[str]]] = {}
    for phrase, rx, owners in _phrases():
        for m in rx.finditer(txt):
            if any(taken[m.start():m.end()]):
                continue
            # zaprzeczenie przed frazą (fraza zaczynająca się od "nie" sama w sobie nie jest zaprzeczeniem)
            if not phrase.startswith("nie ") and _NEGATION_BEFORE.search(txt[: m.start()]):
                continue
            for i in range(m.start(), m.end()):
                taken[i] = True
            for cid, kind in owners:
                hits.setdefault(cid, {"key": [], "supporting": [], "excluded_by": []})[kind].append(m.group(0))
    out = []
    for cid, h in hits.items():
        pts = KEY_POINTS * len(h["key"]) + SUPPORT_POINTS * len(h["supporting"])
        status = "excluded" if h["excluded_by"] else ("likely" if h["key"] else "possible")
        out.append({"id": cid, "name_pl": (get_condition(cid) or {}).get("name_pl", cid), "score": pts,
                    "status": status, "key": h["key"], "supporting": h["supporting"], "excluded": h["excluded_by"]})
    rank = {"likely": 0, "possible": 1, "excluded": 2}
    return sorted(out, key=lambda r: (rank[r["status"]], -r["score"]))


def check(raw_report: str, chosen: list[str]) -> list[dict]:
    """Stany wybrane przez LLM, które nie pasują do meldunku -> pytania dla operatora.
    Każda pozycja ma drop_condition: tego stanu nie zapisujemy, dopóki operator nie potwierdzi."""
    if not raw_report:
        return []
    ranking = score(raw_report)
    by_id = {r["id"]: r for r in ranking}
    likely = [r for r in ranking if r["status"] == "likely" and r["id"] not in chosen]
    out = []
    for cid in chosen:
        if cid not in conditions_with_differential():
            continue
        cond = get_condition(cid) or {}
        name = cond.get("name_pl", cid).lower()
        ask = (cond.get("differential") or {}).get("ask", "")
        r = by_id.get(cid)
        if r and r["status"] == "excluded":
            out.append({"field": "conditions", "phrases": r["excluded"], "drop_condition": cid,
                        "question": f"W meldunku jest „{r['excluded'][0]}”, co nie pasuje do: {name}. {ask}"})
        elif (r is None or not r["key"]) and likely:
            best = likely[0]
            best_ask = (get_condition(best["id"]) or {}).get("differential", {}).get("ask", "")
            out.append({"field": "conditions", "phrases": best["key"], "drop_condition": cid,
                        "suggested_condition": best["id"],
                        "question": f"Meldunek („{best['key'][0]}”) bardziej pasuje do: {best['name_pl'].lower()} "
                                    f"niż do: {name}. {best_ask}"})
        elif r is None or not r["key"]:
            out.append({"field": "conditions", "phrases": [], "drop_condition": cid,
                        "question": f"Meldunek nie zawiera objawów typowych dla: {name}. {ask}"})
    return out


if __name__ == "__main__":
    for t in ["ziomeczkowi jest zimno i nie czuje palców",
              "cukrzyk, nie jadł od rana, trzęsie się, dziwnie się zachowuje",
              "leżał trzy godziny w śniegu, mokry, bełkocze",
              "upał, przestał się pocić, gorący jak piec, majaczy",
              "kilku zasłabło naraz w schronie z agregatem, boli ich głowa",
              "opadł mu kącik ust, nie rusza prawą ręką",
              "blady, zimny pot, dużo krwi stracił z nogi",
              "trzęsie się i ma zimny pot, nie ma cukrzycy"]:
        top = [(r["id"], r["status"], r["score"]) for r in score(t)[:3]]
        print(f"{t}\n   -> {top}")
