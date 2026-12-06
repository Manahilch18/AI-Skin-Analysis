"""Class-name handling: user overrides (Settings page) + keyword -> dashboard category."""
from __future__ import annotations

import json

import config

KEYWORDS = [
    ("Acne", ("acne", "pimple", "comedone", "blackhead", "whitehead", "papule", "pustule", "nodule", "cyst", "breakout")),
    ("Pigmentation", ("pigment", "spot", "dark", "melasma", "freckle", "blemish", "mole", "hyperpig")),
    ("Pores", ("pore", "oily", "sebum", "oiliness")),
    ("Fine Lines", ("wrinkle", "line", "aging", "ageing", "crow", "fold")),
    ("Hydration", ("dry", "dehydrat", "hydrat", "flak", "moisture")),
    ("Texture", ("texture", "redness", "rough", "bump", "rosacea", "eczema", "scar", "uneven", "irritat")),
]


def norm(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def category_for_label(name: str):
    key = norm(name)
    if key in config.SIGNAL_CATEGORY_MAP:
        return config.SIGNAL_CATEGORY_MAP[key]
    for cat, kws in KEYWORDS:
        if any(k in key for k in kws):
            return cat
    return None


def load_overrides() -> dict:
    try:
        return json.loads(config.LABELS_JSON.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_overrides(d: dict):
    config.LABELS_JSON.parent.mkdir(parents=True, exist_ok=True)
    config.LABELS_JSON.write_text(json.dumps(d, indent=2), encoding="utf-8")


def names_for(key: str, default: list[str]) -> list[str]:
    v = load_overrides().get(key)
    return [x.strip() for x in v] if isinstance(v, list) and v else list(default)
