"""
Narzędzie classify_wound_photo — rozpoznanie rodzaju rany ze zdjęcia (lokalny model YOLO11s-cls, offline).

Agent wywołuje je, gdy operator poda zdjęcie rany ("co to za rana: rany/kowalski.jpg").
Zwraca typ rany z pewnością i gotową propozycję obrażenia (InjuryInput) do przekazania w register_patient.
Niczego nie zapisuje w bazie: wynik modelu to podpowiedź, decyzję potwierdza człowiek.
Model nie rozpoznaje złamań, urazów wewnętrznych ani ran postrzałowych — to ocenia się z objawów.
"""
from __future__ import annotations

from medic.constants import INJURY_TYPE_PL
from medic.db.models import ClassifyWoundPhotoArgs
from medic.logic import taxonomy
from medic.vision.wound_classifier import VisionUnavailable, classify

NAME = "classify_wound_photo"
ARGS = ClassifyWoundPhotoArgs


def run(args: ClassifyWoundPhotoArgs, con) -> dict:
    try:
        res = classify(args.image_path)
    except FileNotFoundError as e:
        return {"text": f"{e}. Poproś operatora o poprawną ścieżkę do pliku.", "error": "not_found"}
    except VisionUnavailable as e:
        return {"text": f"Rozpoznawanie ze zdjęcia niedostępne: {e}. Oceń ranę z opisu słownego.",
                "error": "vision_unavailable"}

    injury = dict(res["injury"])
    if args.region:
        injury["region"] = args.region
    alts = ", ".join(f"{t['label_pl']} {t['confidence']:.0%}" for t in res["top"][1:])
    lines = [f"Zdjęcie: najpewniej {res['label_pl']} (pewność {res['confidence']:.0%}). Inne możliwości: {alts}."]
    if res["low_confidence"]:
        lines.append("Pewność niska — potraktuj to jako podpowiedź i dopytaj operatora o wygląd rany.")
    regions_pl = {r["id"]: r["name_pl"] for r in taxonomy.load()["regions"]}
    type_pl = INJURY_TYPE_PL.get(injury["type"], injury["type"])
    region_pl = regions_pl.get(injury.get("region"), "nieznana (dopytaj)")
    lines.append(f"Propozycja do karty: {type_pl}, stopień: {injury['severity']}, okolica: {region_pl.lower()}. "
                 "Potwierdź z operatorem i przekaż w register_patient.injuries "
                 f"(identyfikatory: type={injury['type']}"
                 + (f", region={injury['region']}" if injury.get("region") else "") + ").")
    injury_pl = {"rodzaj": type_pl, "stopień": injury["severity"], "okolica": region_pl}
    lines.append("Model widzi tylko powierzchnię skóry: nie wyklucza złamania, krwotoku wewnętrznego ani rany postrzałowej.")
    return {"text": "\n".join(lines), "label": res["label"], "confidence": res["confidence"],
            "low_confidence": res["low_confidence"], "top": res["top"], "injury_suggestion": injury, "injury_pl": injury_pl,
            "patient": args.patient, "sources": ["data/vision/wound_cls_yolo11s.pt", "docs/wound_model/"]}
