"""Segmentation with MobileSAM, prompted by detector bounding boxes.

Wherever a detector draws a bounding box, MobileSAM is asked to segment the
object inside exactly that box (box prompt), so mask == box location.
"""
from __future__ import annotations

import cv2
import numpy as np

import config


def _device():
    if config.DEVICE != "auto":
        return config.DEVICE
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def box_fallback_mask(shape, box) -> np.ndarray:
    """Ellipse inscribed in the box - used if SAM is unavailable."""
    m = np.zeros(shape[:2], np.uint8)
    x1, y1, x2, y2 = box
    cv2.ellipse(m, ((x1 + x2) // 2, (y1 + y2) // 2), (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)),
                0, 0, 360, 1, -1)
    return m.astype(bool)


class MobileSAMSegmenter:
    def __init__(self, path=config.MOBILE_SAM_PATH):
        from ultralytics import SAM

        self.model = SAM(str(path))
        self.device = _device()

    def segment(self, bgr: np.ndarray, boxes: list) -> list:
        """Return one boolean mask (H, W) per box, same order as `boxes`."""
        if not boxes:
            return []
        h, w = bgr.shape[:2]
        masks_out = [None] * len(boxes)
        try:
            res = self.model.predict(
                bgr, bboxes=[list(map(float, b)) for b in boxes], verbose=False, device=self.device
            )[0]
            if res.masks is not None:
                data = res.masks.data.cpu().numpy().astype(bool)
                for i in range(min(len(boxes), len(data))):
                    m = data[i]
                    if m.shape != (h, w):
                        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                    # keep the mask inside its own bounding box (+ small pad)
                    x1, y1, x2, y2 = boxes[i]
                    pad = 4
                    clip = np.zeros_like(m)
                    clip[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad] = True
                    m = m & clip
                    if m.sum() > 0:
                        masks_out[i] = m
        except Exception as e:  # SAM failure must never break the analysis
            print(f"[segmentation] MobileSAM failed: {e}")

        for i, m in enumerate(masks_out):
            if m is None:
                masks_out[i] = box_fallback_mask(bgr.shape, boxes[i])
        return masks_out
