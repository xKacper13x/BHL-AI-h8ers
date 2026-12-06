"""
Klasyfikator ran ze zdjęcia — YOLO11s-cls wytrenowany lokalnie, działa offline.

Model: data/vision/wound_cls_yolo11s.pt (8 klas, ok. 11 MB). Trening i zbiory danych: docs/wound_model/.
Dwa sposoby uruchomienia (wybierany automatycznie):
  1. wound_cls_yolo11s.onnx + onnxruntime (lekko: bez PyTorcha i ultralytics, ok. 50 MB zależności),
  2. wound_cls_yolo11s.pt + ultralytics.
Bez żadnego z nich narzędzie zwraca czytelny komunikat zamiast wywalać agenta.

    from medic.vision.wound_classifier import classify
    classify("zdjecie.jpg")  # -> {"label": "rana_kluta", "confidence": 0.81, "top": [...], "injury": {...}}
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "data" / "vision" / "wound_cls_yolo11s.pt"
ONNX_PATH = MODEL_PATH.with_suffix(".onnx")    # yolo export model=<.pt> format=onnx imgsz=224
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


def _onnx_names(session) -> dict[int, str]:
    """Nazwy klas zapisane przez ultralytics w metadanych pliku ONNX ("{0: 'oparzenie_1', ...}")."""
    import ast
    raw = session.get_modelmeta().custom_metadata_map.get("names")
    return {int(k): v for k, v in ast.literal_eval(raw).items()} if raw else {}


def _onnx_backend():
    """Lekka ścieżka: onnxruntime + numpy + Pillow, bez PyTorcha i ultralytics."""
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 224
    names = _onnx_names(session)

    def predict(path: Path) -> tuple[list[float], dict[int, str]]:
        # to samo przygotowanie co w ultralytics (klasyfikacja): krótszy bok -> size, środek size x size, /255
        img = Image.open(path).convert("RGB")
        w, h = img.size
        scale = size / min(w, h)
        img = img.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BILINEAR)
        w, h = img.size
        left, top = (w - size) // 2, (h - size) // 2
        img = img.crop((left, top, left + size, top + size))
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        out = session.run(None, {inp.name: x})[0][0]
        if out.min() < 0 or abs(float(out.sum()) - 1.0) > 1e-3:   # surowe logity -> softmax
            e = np.exp(out - out.max())
            out = e / e.sum()
        return [float(v) for v in out], names

    return predict


def _ultralytics_backend():
    from ultralytics import YOLO
    model = YOLO(str(MODEL_PATH))

    def predict(path: Path) -> tuple[list[float], dict[int, str]]:
        r = model(str(path), verbose=False)[0]
        return [float(v) for v in r.probs.data], r.names

    return predict


@lru_cache(maxsize=1)
def _backend():
    """Najpierw ONNX (lekko, offline), potem ultralytics (.pt)."""
    errors = []
    if ONNX_PATH.exists():
        try:
            return _onnx_backend()
        except ImportError as e:
            errors.append(f"ONNX: brak {e.name} (pip install onnxruntime numpy pillow)")
    else:
        errors.append(f"brak {ONNX_PATH.relative_to(ROOT)}")
    if MODEL_PATH.exists():
        try:
            return _ultralytics_backend()
        except ImportError:
            errors.append("brak ultralytics")
    else:
        errors.append(f"brak {MODEL_PATH.relative_to(ROOT)}")
    raise VisionUnavailable("; ".join(errors))


def resolve_image(path: str) -> Path | None:
    """'@data/x.jpg', '@file:data/x.jpg', '<...>', ścieżka względna lub pełna -> istniejący plik albo None."""
    s = path.strip().strip('"').strip("'").strip("<>").strip()
    s = re.sub(r"^@(file:)?", "", s)
    p = Path(s).expanduser()
    for cand in (p, ROOT / p, Path.cwd() / p):
        if cand.is_file():
            return cand.resolve()
    return None


def classify(image_path: str, top_k: int = 3) -> dict:
    img = resolve_image(image_path)
    if img is None:
        raise FileNotFoundError(f"Nie znaleziono zdjęcia: {image_path}")
    probs, names = _backend()(img)
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:top_k]
    top = []
    for i in order:
        name = names.get(i, str(i))
        info = CLASS_INFO.get(name, {"pl": name})
        top.append({"label": name, "label_pl": info["pl"], "confidence": round(probs[i], 3)})
    best = top[0]
    info = CLASS_INFO.get(best["label"], {})
    injury = {"type": info.get("type", "other"), "severity": info.get("severity"),
              "note": f"ze zdjęcia: {best['label_pl']} (pewność {best['confidence']:.0%})"}
    return {"image": str(img), "label": best["label"], "label_pl": best["label_pl"],
            "confidence": best["confidence"], "low_confidence": best["confidence"] < LOW_CONFIDENCE,
            "top": top, "injury": injury}
