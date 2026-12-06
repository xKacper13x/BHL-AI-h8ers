"""
Rozpoznawanie ze zdjęcia — dwa modele YOLO (klasyfikacja), wytrenowane lokalnie, działają offline.

  rana:    data/vision/wound_cls_yolo11s_v2   (YOLO11s-cls, 8 klas: otarcie ... oparzenie_3)
  okolica: data/vision/body_region_yolo11n    (YOLO11n-cls, 5 regionów z taksonomii: head, chest, ...)
Trening i zbiory danych: docs/wound_model/.

Każdy model można uruchomić na dwa sposoby (wybierany automatycznie):
  1. <model>.onnx + onnxruntime (lekko: bez PyTorcha i ultralytics),
  2. <model>.pt + ultralytics.
Bez żadnego z nich rana -> VisionUnavailable (narzędzie zwraca komunikat), a okolica jest po prostu pomijana.

    from medic.vision.wound_classifier import classify
    classify("zdjecie.jpg")
    # -> {"label": "rana_kluta", "confidence": 0.81, "top": [...], "injury": {...},
    #     "body_region": {"region": "upper_limb", "region_pl": "Kończyna górna", "confidence": 0.7, ...}}
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
VISION_DIR = ROOT / "data" / "vision"
WOUND_MODEL = "wound_cls_yolo11s_v2"
BODY_MODEL = "body_region_yolo11n"
# zgodność wstecz: ścieżki modelu ran (inne moduły mogą ich używać)
MODEL_PATH = VISION_DIR / f"{WOUND_MODEL}.pt"
ONNX_PATH = VISION_DIR / f"{WOUND_MODEL}.onnx"
LOW_CONFIDENCE = 0.55        # poniżej: wynik rany tylko jako podpowiedź, agent ma dopytać
BODY_LOW_CONFIDENCE = 0.6    # poniżej: okolicy nie podpowiadamy jako pewnej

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
    """Brak biblioteki (onnxruntime / ultralytics) albo pliku modelu."""


def _onnx_names(session) -> dict[int, str]:
    """Nazwy klas zapisane przez ultralytics w metadanych pliku ONNX ("{0: 'oparzenie_1', ...}")."""
    import ast
    raw = session.get_modelmeta().custom_metadata_map.get("names")
    return {int(k): v for k, v in ast.literal_eval(raw).items()} if raw else {}


def _onnx_backend(onnx_path: Path):
    """Lekka ścieżka: onnxruntime + numpy + Pillow."""
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 224
    names = _onnx_names(session)

    def predict(path: Path) -> tuple[list[float], dict[int, str]]:
        # przygotowanie jak w ultralytics (klasyfikacja): krótszy bok -> size, środek size x size, /255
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


def _ultralytics_backend(pt_path: Path):
    from ultralytics import YOLO
    model = YOLO(str(pt_path))

    def predict(path: Path) -> tuple[list[float], dict[int, str]]:
        r = model(str(path), verbose=False)[0]
        return [float(v) for v in r.probs.data], r.names

    return predict


@lru_cache(maxsize=4)
def _backend(model_name: str = WOUND_MODEL):
    """Najpierw ONNX (lekko, offline), potem ultralytics (.pt)."""
    onnx_path, pt_path = VISION_DIR / f"{model_name}.onnx", VISION_DIR / f"{model_name}.pt"
    errors = []
    if onnx_path.exists():
        try:
            return _onnx_backend(onnx_path)
        except ImportError as e:
            errors.append(f"ONNX: brak {e.name} (pip install onnxruntime numpy pillow)")
    else:
        errors.append(f"brak {onnx_path.relative_to(ROOT)}")
    if pt_path.exists():
        try:
            return _ultralytics_backend(pt_path)
        except ImportError:
            errors.append("brak ultralytics")
    else:
        errors.append(f"brak {pt_path.relative_to(ROOT)}")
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


def classify_body_region(img: Path) -> dict | None:
    """Okolica ciała na zdjęciu (podpowiedź). None, gdy model okolic jest niedostępny."""
    try:
        probs, names = _backend(BODY_MODEL)(img)
    except VisionUnavailable:
        return None
    from medic.logic import taxonomy
    regions_pl = {r["id"]: r["name_pl"] for r in taxonomy.load()["regions"]}
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    best = order[0]
    region = names.get(best, str(best))
    return {"region": region, "region_pl": regions_pl.get(region, region),
            "confidence": round(probs[best], 3), "low_confidence": probs[best] < BODY_LOW_CONFIDENCE,
            "top": [{"region": names.get(i, str(i)), "region_pl": regions_pl.get(names.get(i, str(i)), names.get(i, str(i))),
                     "confidence": round(probs[i], 3)} for i in order[:3]]}


def classify(image_path: str, top_k: int = 3) -> dict:
    img = resolve_image(image_path)
    if img is None:
        raise FileNotFoundError(f"Nie znaleziono zdjęcia: {image_path}")
    probs, names = _backend(WOUND_MODEL)(img)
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
            "top": top, "injury": injury, "body_region": classify_body_region(img)}
