"""Face / skin localisation.

1. Haar cascade (frontal + profile)
2. Skin-colour segmentation fallback - works for close-ups, tilted and side faces
   (the Haar cascade fails on those, which caused "No face detected").
"""
from __future__ import annotations

import cv2
import numpy as np

_CASCADES = None


def _load():
    global _CASCADES
    if _CASCADES is None:
        base = cv2.data.haarcascades
        names = ["haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml",
                 "haarcascade_profileface.xml"]
        _CASCADES = [cv2.CascadeClassifier(base + n) for n in names]
    return _CASCADES


def skin_color_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean skin mask from YCrCb + HSV thresholds (works for most skin tones)."""
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(ycc, (0, 133, 77), (255, 180, 135))
    m2 = cv2.inRange(hsv, (0, 20, 40), (30, 200, 255))
    m = cv2.bitwise_and(m1, m2)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return m > 0


def _expand(box, w, h, margin):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return (int(max(0, x1 - bw * margin)), int(max(0, y1 - bh * margin * 1.3)),
            int(min(w, x2 + bw * margin)), int(min(h, y2 + bh * margin)))


def box_from_skin(bgr: np.ndarray, min_frac: float = 0.06):
    h, w = bgr.shape[:2]
    s = 320.0 / max(h, w)
    small = cv2.resize(bgr, None, fx=s, fy=s) if s < 1 else bgr
    m = skin_color_mask(small).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < min_frac * small.shape[0] * small.shape[1]:
        return None
    x, y, bw, bh = stats[i, :4]
    sc = 1.0 / s if s < 1 else 1.0
    return int(x * sc), int(y * sc), int((x + bw) * sc), int((y + bh) * sc)


def detect_face(bgr: np.ndarray, margin: float = 0.12):
    """Return (x1, y1, x2, y2) of the main face or None."""
    if bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    scale = 640.0 / max(h, w) if max(h, w) > 640 else 1.0
    small = cv2.resize(bgr, None, fx=scale, fy=scale) if scale != 1.0 else bgr
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))

    faces = []
    for casc in _load():
        if casc.empty():
            continue
        f = casc.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
        if len(f):
            faces = f
            break
    if len(faces):
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        box = tuple(v / scale for v in (x, y, x + fw, y + fh))
        return _expand(box, w, h, margin)

    box = box_from_skin(bgr)
    if box is not None:
        return _expand(box, w, h, 0.03)
    return None


def crop(bgr: np.ndarray, box):
    x1, y1, x2, y2 = box
    return bgr[y1:y2, x1:x2]
