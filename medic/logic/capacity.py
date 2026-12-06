"""
Wagi obłożenia personelu (data/capacity.json).

Pacjent zajmuje patient_weight() punktów: waga koloru triażu + modyfikatory (kolejne obrażenia,
stany nagłe, słaba perfuzja, zaburzona przytomność), najwyżej max_weight. Osoba ma staff_capacity()
punktów. Plik czytany ponownie po każdej zmianie, więc wagi można stroić bez restartu agenta.
"""
from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any

CONFIG_PATH = Path(__file__).resolve().parents[2] / "data" / "capacity.json"

DEFAULTS: dict[str, Any] = {
    "staff_capacity": 100,
    "role_capacity": {},
    "weights": {"RED": 100, "YELLOW": 50, "GREEN": 30, "UNTRIAGED": 30},
    "modifiers": {"per_extra_injury": 5, "per_condition": 5, "poor_perfusion": 10,
                  "altered_mental_status": 10, "max_weight": 100},
    "use_max_load": False,
}

_cache: tuple[float, dict[str, Any]] | None = None


def config() -> dict[str, Any]:
    """Konfiguracja z data/capacity.json scalona z wartościami domyślnymi (błędny plik -> domyślne)."""
    global _cache
    try:
        mtime = CONFIG_PATH.stat().st_mtime
    except OSError:
        return DEFAULTS
    if _cache and _cache[0] == mtime:
        return _cache[1]
    cfg = json.loads(json.dumps(DEFAULTS))
    try:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        for key in ("staff_capacity", "use_max_load"):
            if key in raw:
                cfg[key] = raw[key]
        for key in ("role_capacity", "weights", "modifiers"):
            if isinstance(raw.get(key), dict):
                cfg[key].update(raw[key])
    except (OSError, ValueError):
        pass
    _cache = (mtime, cfg)
    return cfg


def _v(x: Any) -> str:
    return str(x.value if isinstance(x, Enum) else x or "")


def color_weight(color: Any) -> int:
    w = config()["weights"]
    c = _v(color).upper()
    return int(w.get(c, w["UNTRIAGED"])) if c in ("RED", "YELLOW", "GREEN") else int(w["UNTRIAGED"])


def patient_weight(patient: Any) -> int:
    """Ile punktów pojemności zajmuje pacjent (BLACK i nieaktywni: 0)."""
    color = _v(getattr(patient, "triage_color", None)).upper()
    if color == "BLACK":
        return 0
    m = config()["modifiers"]
    w = color_weight(color)
    injuries = getattr(patient, "injuries", None) or []
    conditions = getattr(patient, "conditions", None) or []
    w += int(m.get("per_extra_injury", 0)) * max(0, len(injuries) - 1)
    w += int(m.get("per_condition", 0)) * len(conditions)
    if _v(getattr(patient, "perfusion", None)) == "poor":
        w += int(m.get("poor_perfusion", 0))
    if _v(getattr(patient, "mental_status", None)).upper() in ("V", "P", "U"):
        w += int(m.get("altered_mental_status", 0))
    return max(1, min(w, int(m.get("max_weight", 100))))


def staff_capacity(staff: Any) -> int:
    cfg = config()
    return int(cfg["role_capacity"].get(getattr(staff, "role_id", None) or "", cfg["staff_capacity"]))


def use_max_load() -> bool:
    return bool(config().get("use_max_load"))


def fits(used: int, weight: int, capacity: int) -> bool:
    """TWARDA reguła: osoba pełna (used >= capacity) nie dostaje nikogo; pusta może wziąć jednego
    pacjenta nawet cięższego niż jej pojemność; w pozostałych razach suma nie przekracza pojemności."""
    if used >= capacity:
        return False
    return used == 0 or used + weight <= capacity
