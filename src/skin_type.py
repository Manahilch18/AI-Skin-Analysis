"""Skin type: ViT classifier (models/skin_type_vit) with heuristic fallbacks."""
from __future__ import annotations

import cv2
import numpy as np

import config


class SkinTypeViT:
    def __init__(self, path=config.SKIN_TYPE_DIR):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.torch = torch
        self.proc = AutoImageProcessor.from_pretrained(str(path))
        self.model = AutoModelForImageClassification.from_pretrained(str(path)).eval()
        self.device = "cuda" if (torch.cuda.is_available() and config.DEVICE != "cpu") else "cpu"
        self.model.to(self.device)
        self.labels = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}

    def predict(self, face_bgr: np.ndarray) -> dict:
        if face_bgr is None or face_bgr.size == 0:
            return {}
        torch = self.torch
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        inputs = {k: v.to(self.device) for k, v in self.proc(images=rgb, return_tensors="pt").items()}
        with torch.no_grad():
            probs = torch.softmax(self.model(**inputs).logits, dim=-1)[0].cpu().numpy()
        return {self.labels.get(i, f"class_{i}"): float(p) for i, p in enumerate(probs)}


def estimate_skin_type(vit_probs: dict, cond_probs: dict, shine_pct: float = 0.0):
    """Return (label, confidence). Priority: ViT > H5 classifier > shine heuristic."""
    if vit_probs:
        top, p = max(vit_probs.items(), key=lambda kv: kv[1])
        oily, dry = vit_probs.get("oily", 0), vit_probs.get("dry", 0)
        if "combination" not in vit_probs and oily > 0.3 and dry > 0.25:
            return "Combination", max(oily, dry)
        return top.replace("_", " ").title(), p
    if cond_probs and any(k in cond_probs for k in ("oily", "dry", "normal")):
        oily, dry, normal = (cond_probs.get(k, 0.0) for k in ("oily", "dry", "normal"))
        if oily > 0.3 and dry > 0.25:
            return "Combination", max(oily, dry)
        name, p = max(("Oily", oily), ("Dry", dry), ("Normal", normal), key=lambda t: t[1])
        return name, p
    if shine_pct > 5:
        return "Oily", 0.5
    if shine_pct > 1.5:
        return "Combination", 0.4
    return "Normal", 0.4
