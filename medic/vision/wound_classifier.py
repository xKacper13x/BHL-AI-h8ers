"""
Klasyfikator ran ze zdjęcia — YOLO11s-cls wytrenowany lokalnie, działa offline.

Model: data/vision/wound_cls_yolo11s.pt (8 klas, ok. 11 MB). Trening i zbiory danych: docs/wound_model/.
Biblioteka ultralytics jest opcjonalna: bez niej narzędzie zwraca czytelny komunikat zamiast wywalać agenta.

    from medic.vision.wound_classifier import classify
    classify("zdjecie.jpg")  # -> {"label": "rana_kluta", "confidence": 0.81, "top": [...], "injury": {...}}
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "data" / "vision" / "wound_cls_yolo11s.pt"
LOW_CONFIDENCE = 0.55   # poniżej: wynik tylko jako podpowiedź, agent ma dopytać

# Klasa modelu -> nazwa po polsku + propozycja obrażenia w słowniku zespołu (InjuryType + stopień)
CLASS_INFO = {
    "otarcie":       {"pl": "otarcie naskórka",         "type": "minor_wound",       "severity": "lekki"},
    "siniak":        {"pl": "siniak / stłuczenie",      "type": "sprain",            "severity": "lekki"},
    "skaleczenie":   {"pl": "skaleczenie (rana cięta)", "type": "minor_wound",       "severity": "lekki"},
    "rana_szarpana": {"pl": "rana szarpana",            "type": "bleeding_wound",    "severity": "umiarkowany"},
    "rana_kluta":    {"pl": "rana kłuta / penetrująca", "type": "penetrating_wound", "severity": "ciężki"},
    "oparzenie_1":   {"pl": "oparzenie I stopnia",      "type": "burn",              "severity": "lekki"},
    "oparzenie_2":   {"pl": "oparzenie II stopnia",     "type": "burn",              "severity": "umiarkowany"},
    "oparzenie_3":   {"pl": "oparzenie III stopnia",    "type": "burn",              "severity": "ciężki"},
}


class VisionUnavailable(RuntimeError):
    """Brak biblioteki ultralytics albo pliku modelu."""


@lru_cache(maxsize=1)
def _model():
    if not MODEL_PATH.exists():
        raise VisionUnavailable(f"Brak modelu {MODEL_PATH.relative_to(ROOT)}")
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise VisionUnavailable("Brak biblioteki ultralytics (pip install ultralytics)") from e
    return YOLO(str(MODEL_PATH))


def resolve_image(path: str) -> Path | None:
    p = Path(path.strip().strip('"').strip("'")).expanduser()
    for cand in (p, Path.cwd() / p, ROOT / p):
        if cand.is_file():
            return cand.resolve()
    return None


def classify(image_path: str, top_k: int = 3) -> dict:
    img = resolve_image(image_path)
    if img is None:
        raise FileNotFoundError(f"Nie znaleziono zdjęcia: {image_path}")
    r = _model()(str(img), verbose=False)[0]
    top = []
    for i in r.probs.top5[:top_k]:
        name = r.names[int(i)]
        info = CLASS_INFO.get(name, {"pl": name})
        top.append({"label": name, "label_pl": info["pl"], "confidence": round(float(r.probs.data[int(i)]), 3)})
    best = top[0]
    info = CLASS_INFO.get(best["label"], {})
    injury = {"type": info.get("type", "other"), "severity": info.get("severity"),
              "note": f"ze zdjęcia: {best['label_pl']} (pewność {best['confidence']:.0%})"}
    return {"image": str(img), "label": best["label"], "label_pl": best["label_pl"],
            "confidence": best["confidence"], "low_confidence": best["confidence"] < LOW_CONFIDENCE,
            "top": top, "injury": injury}
