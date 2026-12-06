"""Face parsing (SegFormer, models/face_parsing) -> skin mask, facial landmarks regions and zones."""
from __future__ import annotations

import cv2
import numpy as np

import config
from src.face_detection import skin_color_mask

ZONES = ["Forehead", "Eye Area", "Left Cheek", "Right Cheek", "Nose", "Chin"]


class FaceParser:
    def __init__(self, path=config.FACE_PARSING_DIR):
        import torch
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        self.torch = torch
        self.proc = AutoImageProcessor.from_pretrained(str(path))
        self.model = AutoModelForSemanticSegmentation.from_pretrained(str(path)).eval()
        self.device = "cuda" if (torch.cuda.is_available() and config.DEVICE != "cpu") else "cpu"
        self.model.to(self.device)
        self.id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}

    def parse(self, bgr: np.ndarray) -> np.ndarray:
        """Return HxW uint8 label map."""
        torch = self.torch
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inputs = self.proc(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
            logits = torch.nn.functional.interpolate(logits, size=(512, 512), mode="bilinear", align_corners=False)
            lab = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        return cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)

    def regions(self, labels: np.ndarray) -> dict:
        def pick(pred):
            ids = [i for i, n in self.id2label.items() if pred(n)]
            return np.isin(labels, ids) if ids else np.zeros(labels.shape, bool)

        skin = pick(lambda n: n == "skin")
        nose = pick(lambda n: n == "nose")
        eyes = pick(lambda n: ("eye" in n and "g" not in n.replace("eye", "").replace("_", "")[:1]) and "glass" not in n
                    and n not in ("eye_g", "eyeglasses"))
        brows = pick(lambda n: "brow" in n)
        lips = pick(lambda n: "lip" in n or "mouth" in n)
        hair = pick(lambda n: "hair" in n)
        return {"skin": skin, "nose": nose, "eyes": eyes, "brows": brows, "lips": lips, "hair": hair}


def face_box_from_regions(reg: dict, shape, min_frac: float = 0.02, margin: float = 0.06):
    face = reg["skin"] | reg["nose"] | reg["eyes"] | reg["brows"] | reg["lips"]
    h, w = shape[:2]
    if face.sum() < min_frac * h * w:
        return None
    # largest connected blob only
    n, lab, stats, _ = cv2.connectedComponentsWithStats(face.astype(np.uint8), 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh = stats[i, :4]
    mx, my = bw * margin, bh * margin
    return int(max(0, x - mx)), int(max(0, y - my)), int(min(w, x + bw + mx)), int(min(h, y + bh + my))


def _span(mask, lo=5, hi=95):
    ys = np.where(mask.any(1))[0]
    if len(ys) < 3:
        return None
    return float(np.percentile(ys, lo)), float(np.percentile(ys, hi))


def make_zones(skin: np.ndarray, box, reg: dict | None = None) -> dict:
    """Split the skin mask into 6 zones. Uses facial parts if available, geometry otherwise."""
    h, w = skin.shape
    x1, y1, x2, y2 = box
    bh, bw = max(1, y2 - y1), max(1, x2 - x1)
    reg = reg or {}
    yy, xx = np.mgrid[0:h, 0:w]

    def rng(key, lo, hi, default):
        m = reg.get(key)
        s = _span(m & (np.abs(xx - (x1 + x2) / 2) < bw) , lo, hi) if m is not None and m.any() else None
        return s if s else default

    brows = rng("brows", 5, 50, (y1 + 0.28 * bh, y1 + 0.34 * bh))
    eyes = rng("eyes", 5, 95, (y1 + 0.36 * bh, y1 + 0.46 * bh))
    lips = rng("lips", 5, 95, (y1 + 0.70 * bh, y1 + 0.82 * bh))
    brow_top, eye_bot, mouth_top, mouth_bot = brows[0], eyes[1], lips[0], lips[1]

    nose_m = reg.get("nose")
    if nose_m is not None and nose_m.any():
        nxs = np.where(nose_m.any(0))[0]
        cx, nhalf = float(np.mean(nxs)), float(max(10, (np.percentile(nxs, 95) - np.percentile(nxs, 5)) / 2))
    else:
        cx, nhalf = (x1 + x2) / 2, 0.12 * bw

    inbox = (xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2) & skin
    z = {
        "Forehead": inbox & (yy < brow_top),
        "Eye Area": inbox & (yy >= brow_top) & (yy < eye_bot + 0.02 * bh) & (np.abs(xx - cx) > nhalf * 0.5),
        "Left Cheek": inbox & (yy >= eye_bot) & (yy < mouth_bot) & (xx < cx - nhalf * 0.7),
        "Right Cheek": inbox & (yy >= eye_bot) & (yy < mouth_bot) & (xx > cx + nhalf * 0.7),
        "Chin": inbox & (yy >= mouth_bot),
    }
    nose_zone = (nose_m if (nose_m is not None and nose_m.any()) else
                 ((np.abs(xx - cx) < nhalf * 0.8) & (yy > eye_bot - 0.05 * bh) & (yy < mouth_top)))
    z["Nose"] = nose_zone & (yy >= y1) & (yy < y2)
    return {k: z[k] for k in ZONES}


def color_regions(bgr: np.ndarray, box):
    """Fallback when the parsing model is missing: skin by colour inside the box."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box
    m = np.zeros((h, w), bool)
    m[y1:y2, x1:x2] = skin_color_mask(bgr[y1:y2, x1:x2])
    empty = np.zeros((h, w), bool)
    return {"skin": m, "nose": empty, "eyes": empty, "brows": empty, "lips": empty, "hair": empty}
