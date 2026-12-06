"""Image-based skin measurements (no model needed): redness, dark spots, pores,
texture roughness, fine lines, shine, tone, evenness - overall and per zone.

All measurements run on the face crop resized to a fixed width so thresholds are
resolution independent.
"""
from __future__ import annotations

import cv2
import numpy as np

WORK_W = 480
PIXEL_METRIC_PENALTY_CAP = 10.0


def _g(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def _nblur(x, m, s):
    """Masked (normalised) gaussian blur: background estimate that ignores non-skin."""
    return _g(x * m, s) / (_g(m, s) + 1e-6)


def _blobs(mask: np.ndarray, lo: int, hi: int):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    keep = np.zeros(mask.shape, bool)
    cnt = 0
    for i in range(1, n):
        if lo <= st[i, cv2.CC_STAT_AREA] <= hi:
            keep |= lab == i
            cnt += 1
    return keep, cnt


def tone_name(ita: float) -> str:
    if ita > 55:
        return "Very Light"
    if ita > 41:
        return "Light"
    if ita > 28:
        return "Intermediate"
    if ita > 10:
        return "Tan"
    if ita > -30:
        return "Brown"
    return "Dark"


def _pct(mask, region):
    n = int(region.sum())
    return float((mask & region).sum()) * 100.0 / n if n else 0.0


def analyze_skin(face_bgr: np.ndarray, skin: np.ndarray, zones: dict):
    """face_bgr/skin/zones are crops of the same face region. Returns dict or None."""
    h, w = face_bgr.shape[:2]
    if h < 20 or w < 20:
        return None
    s = WORK_W / float(w)
    img = cv2.resize(face_bgr, (WORK_W, max(1, int(round(h * s)))),
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    H, W = img.shape[:2]

    def rs(m):
        return cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)

    skin = cv2.erode(rs(skin).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    n = int(skin.sum())
    if n < 800:
        return None
    zones = {k: rs(v) & skin for k, v in zones.items()}
    skf = skin.astype(np.float32)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * 100.0 / 255.0
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    medL, meda, medb = (float(np.median(c[skin])) for c in (L, a, b))

    # ---- redness (acne inflammation, irritation)
    a_hp = a - _nblur(a, skf, 20)
    red = (a_hp > 4.5) & skin
    red = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)

    # ---- dark / brown spots (pigmentation)
    L1 = _g(L, 1.4)
    d = L1 - _nblur(L, skf, 18)
    dark = (d < -5.5) & skin & (a_hp < 4.5)
    spots, spot_cnt = _blobs(dark, 6, 700)

    # ---- tone evenness (large-scale colour variation)
    tone_std = float(np.std((_nblur(L, skf, 5) - _nblur(L, skf, 45))[skin]))

    # ---- pores: tiny dark blobs
    dog = _nblur(L, skf, 1.0) - _nblur(L, skf, 2.6)
    pore_region = zones.get("Nose", np.zeros_like(skin)) | zones.get("Left Cheek", np.zeros_like(skin)) | \
        zones.get("Right Cheek", np.zeros_like(skin))
    if pore_region.sum() < 300:
        pore_region = skin
    pores, pore_cnt = _blobs((dog < -1.8) & skin & ~red, 2, 40)

    # ---- texture roughness
    lap = np.abs(cv2.Laplacian(_g(L, 0.9), cv2.CV_32F))
    rough = float(lap[skin].mean())

    # ---- fine lines: thin dark horizontal creases (forehead + eye area)
    L8 = np.clip(_g(L, 1.0) * 255.0 / 100.0, 0, 255).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, int(W * 0.05) | 1), 3))
    bh = cv2.morphologyEx(L8, cv2.MORPH_BLACKHAT, k)
    line_region = zones.get("Forehead", np.zeros_like(skin)) | zones.get("Eye Area", np.zeros_like(skin))
    if line_region.sum() < 300:
        line_region = skin
    lines = (bh > 10) & skin
    lines, _ = _blobs(lines, 12, 4000)

    # ---- shine (oiliness)
    shine = (hsv[..., 1] < 75) & (hsv[..., 2] > 220) & skin

    ita = float(np.degrees(np.arctan2(medL - 50.0, medb if abs(medb) > 1e-3 else 1e-3)))

    m = {
        "redness_pct": _pct(red, skin),
        "spots_pct": _pct(spots, skin),
        "spot_count": int(spot_cnt),
        "pore_pct": _pct(pores, pore_region),
        "pore_count": int(pore_cnt),
        "roughness": rough,
        "tone_std": tone_std,
        "lines_pct": _pct(lines, line_region),
        "shine_pct": _pct(shine, skin),
        "brightness": medL,
        "skin_a": meda,
        "tone_ita": ita,
        "tone": tone_name(ita),
        "evenness": float(np.clip(100 - tone_std * 4.0, 0, 100)),
        "skin_pixels": n,
    }

    zm = {}
    for name, zmask in zones.items():
        if zmask.sum() < 80:
            zm[name] = None
            continue
        zm[name] = {
            "redness_pct": _pct(red, zmask),
            "spots_pct": _pct(spots, zmask),
            "pore_pct": _pct(pores, zmask),
            "lines_pct": _pct(lines, zmask),
            "shine_pct": _pct(shine, zmask),
            "area_pct": float(zmask.sum()) * 100.0 / n,
        }
    m["zones"] = zm
    return m


def metric_penalties(m: dict | None) -> dict:
    """Convert measurements into capped supporting penalty points per category."""
    if not m:
        return {}
    c = lambda v, lo, hi: float(np.clip(v, lo, hi))
    penalties = {
        "Acne": c((m["redness_pct"] - 3.0) * 2.0, 0, 30),
        "Pigmentation": c(m["spots_pct"] * 5.0, 0, 30) + c((m["tone_std"] - 6.0) * 2.5, 0, 15),
        "Pores": c((m["pore_pct"] - 1.5) * 2.2, 0, 40),
        "Texture": c((m["roughness"] - 0.45) * 25.0, 0, 30),
        "Fine Lines": c((m["lines_pct"] - 1.5) * 3.0, 0, 40),
        "Hydration": c((m["roughness"] - 0.6) * 20.0, 0, 20),
    }
    return {category: c(points, 0, PIXEL_METRIC_PENALTY_CAP)
            for category, points in penalties.items()}
