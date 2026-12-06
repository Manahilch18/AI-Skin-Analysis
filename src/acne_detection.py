"""Acne detector - ONNX (YOLO-style) via onnxruntime."""
from __future__ import annotations

import cv2
import numpy as np

import config


class AcneDetector:
    def __init__(self, path=config.ACNE_ONNX_PATH):
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if config.DEVICE in ("auto", "cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        self.session = ort.InferenceSession(str(path), providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        # shape is [1, 3, H, W]; H/W can be dynamic (strings/None)
        h = shape[2] if isinstance(shape[2], int) else config.ACNE_INPUT_SIZE
        w = shape[3] if isinstance(shape[3], int) else config.ACNE_INPUT_SIZE
        self.size = (int(w), int(h))

    # ---------- preprocessing ----------
    def _letterbox(self, img):
        w, h = self.size
        ih, iw = img.shape[:2]
        r = min(w / iw, h / ih)
        nw, nh = int(round(iw * r)), int(round(ih * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((h, w, 3), 114, dtype=np.uint8)
        dx, dy = (w - nw) // 2, (h - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        return canvas, r, dx, dy

    # ---------- inference ----------
    def detect(self, bgr: np.ndarray, conf: float = config.ACNE_CONF, iou: float = config.ACNE_IOU):
        """Return list of dicts: {box:(x1,y1,x2,y2), conf, label}."""
        if bgr is None or bgr.size == 0:
            return []
        img, r, dx, dy = self._letterbox(bgr)
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]
        out = self.session.run(None, {self.input_name: blob})[0]

        boxes, scores, cls_ids = self._decode(out)
        if len(boxes) == 0:
            return []

        keep_mask = scores >= conf
        boxes, scores, cls_ids = boxes[keep_mask], scores[keep_mask], cls_ids[keep_mask]
        if len(boxes) == 0:
            return []

        # xyxy (letterboxed) -> original image coords
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - dx) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - dy) / r
        ih, iw = bgr.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, iw - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, ih - 1)

        xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
        idx = cv2.dnn.NMSBoxes(xywh, scores.astype(float).tolist(), conf, iou)
        idx = np.array(idx).flatten() if len(idx) else []

        results = []
        for i in idx:
            c = int(cls_ids[i])
            label = config.ACNE_CLASSES[c] if c < len(config.ACNE_CLASSES) else "acne"
            results.append({
                "box": tuple(int(v) for v in boxes[i]),
                "conf": float(scores[i]),
                "label": label,
            })
        return results

    def _decode(self, out: np.ndarray):
        """Handle YOLOv5 (N,5+C), YOLOv8 (1,4+C,N) and NMS-exported (1,N,6) outputs."""
        out = np.squeeze(out, axis=0) if out.ndim == 3 else out

        # NMS-exported: (N, 6) -> x1,y1,x2,y2,score,cls
        if out.ndim == 2 and out.shape[1] == 6 and out.shape[0] != 6:
            return out[:, :4].astype(np.float32).copy(), out[:, 4].astype(np.float32), out[:, 5].astype(np.int32)

        # YOLOv8: (4+C, N) -> transpose
        if out.shape[0] < out.shape[1] and out.shape[0] <= 4 + 100:
            out = out.T
            xywh = out[:, :4]
            cls_scores = out[:, 4:]
        else:
            # YOLOv5: (N, 5+C) with objectness
            xywh = out[:, :4]
            obj = out[:, 4:5]
            cls_scores = out[:, 5:] * obj if out.shape[1] > 5 else obj

        scores = cls_scores.max(axis=1)
        cls_ids = cls_scores.argmax(axis=1).astype(np.int32)
        boxes = np.empty_like(xywh, dtype=np.float32)
        boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
        boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
        boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
        boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2
        return boxes, scores.astype(np.float32), cls_ids
