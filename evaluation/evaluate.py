#!/usr/bin/env python3
"""
SKNN model evaluation.

Evaluates the pretrained models used by SKNN with the SAME preprocessing as
model_training_and_testing.ipynb:

  skin_type    models/skin_type_vit/          ViT, 3 classes (dry / normal / oily)
  conditions   models/finetuned_best.h5       Keras CNN, softmax over 5 classes
  acne         models/acne_detector.onnx      YOLOv8 ONNX, 1 class, 640x640
  signals      models/skin_signals_best.pt    EfficientNet-B0 + 4 sigmoid heads
  parsing      models/face_parsing/           SegFormer, 19 classes (skin = 1)

Accuracy-type numbers need labelled images. Models without labels get
sanity checks only (score spread, stability, speed), and the report says so.

Expected data folder (any part may be missing, that part is then skipped):

  eval_data/
    skin_type/<dry|normal|oily>/*.jpg
    conditions/<Acne|Dry Skin|Oily Skin|Dark Spots|Wrinkles>/*.jpg
    acne/images/*.jpg  +  acne/labels/*.txt     (YOLO format: cls cx cy w h, normalised)
    signals/images/*.jpg  +  signals/labels.csv (optional: image,structure,hydration,sun_damage,elasticity)
    any/*.jpg                                    (optional unlabelled faces for speed/stability/parsing)

Run from the project root:

  python evaluation/evaluate.py --data eval_data --models models --out evaluation_results
  python evaluation/evaluate.py --selftest        # checks the maths with fake models, needs no data
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import re
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CONDITION_LABELS = ["Acne", "Dry Skin", "Oily Skin", "Dark Spots", "Wrinkles"]
SIGNAL_LABELS = ["Structure", "Hydration", "Sun Damage", "Elasticity"]


# ---------------------------------------------------------------- helpers
def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def to_py(o):
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and math.isnan(o):
        return None
    raise TypeError(type(o))


# ---------------------------------------------------------------- metrics (numpy only)
def confusion_matrix(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def wilson_interval(k, n, z=1.96):
    """95% confidence interval for an accuracy of k correct out of n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def classification_metrics(cm, names):
    n = cm.sum()
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    prec = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    present = support > 0
    acc = tp.sum() / n if n else float("nan")
    lo, hi = wilson_interval(int(tp.sum()), int(n))
    return {
        "n": int(n),
        "accuracy": float(acc),
        "accuracy_ci95": [lo, hi],
        "macro_precision": float(prec[present].mean()) if present.any() else float("nan"),
        "macro_recall": float(rec[present].mean()) if present.any() else float("nan"),
        "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
        "weighted_f1": float((f1 * support).sum() / support.sum()) if support.sum() else float("nan"),
        "per_class": {
            names[i]: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i in range(len(names))
        },
    }


def expected_calibration_error(conf, correct, bins=10):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if len(conf) == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def iou_xyxy(a, B):
    B = np.asarray(B, float).reshape(-1, 4)
    x1 = np.maximum(a[0], B[:, 0])
    y1 = np.maximum(a[1], B[:, 1])
    x2 = np.minimum(a[2], B[:, 2])
    y2 = np.minimum(a[3], B[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter
    return inter / np.maximum(ua, 1e-9)


def nms(boxes, scores, thr=0.45):
    boxes, scores = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        order = order[1:][iou_xyxy(boxes[i], boxes[order[1:]]) <= thr]
    return keep


def match_image(pred_boxes, pred_scores, gt_boxes, thr):
    """Greedy match by score. Returns a True/False array per prediction (True = correct detection)."""
    pred_boxes = np.asarray(pred_boxes, float).reshape(-1, 4)
    pred_scores = np.asarray(pred_scores, float)
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    tp = np.zeros(len(pred_boxes), bool)
    used = np.zeros(len(gt_boxes), bool)
    if len(gt_boxes) == 0:
        return tp
    for i in np.argsort(-pred_scores):
        ious = iou_xyxy(pred_boxes[i], gt_boxes)
        ious[used] = -1
        j = int(ious.argmax())
        if ious[j] >= thr:
            used[j] = True
            tp[i] = True
    return tp


def average_precision(scores, tps, n_gt):
    """All-point interpolated AP (PASCAL VOC style)."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores))
    tp = np.asarray(tps, float)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())


def detection_metrics(per_image, conf_thr=0.25):
    """per_image: list of dicts {pred_boxes, pred_scores, gt_boxes}."""
    n_gt = sum(len(d["gt_boxes"]) for d in per_image)
    out = {"images": len(per_image), "gt_boxes": int(n_gt)}
    aps = {}
    for thr in np.round(np.arange(0.5, 0.96, 0.05), 2):
        scores, tps = [], []
        for d in per_image:
            tp = match_image(d["pred_boxes"], d["pred_scores"], d["gt_boxes"], thr)
            scores += list(d["pred_scores"])
            tps += list(tp)
        aps[float(thr)] = average_precision(scores, tps, n_gt)
        if abs(thr - 0.5) < 1e-9:
            s, t = np.asarray(scores, float), np.asarray(tps, bool)
            sel = s >= conf_thr
            tp_n, pred_n = int(t[sel].sum()), int(sel.sum())
            p = tp_n / pred_n if pred_n else 0.0
            r = tp_n / n_gt if n_gt else float("nan")
            out.update({
                "conf_threshold": conf_thr,
                "tp": tp_n, "fp": pred_n - tp_n, "fn": int(n_gt - tp_n),
                "precision": p, "recall": r,
                "f1": (2 * p * r / (p + r)) if (p + r) > 0 else 0.0,
            })
            order = np.argsort(-s)
            ctp = np.cumsum(t[order])
            cfp = np.cumsum(~t[order])
            out["pr_curve"] = {
                "precision": (ctp / np.maximum(ctp + cfp, 1)).tolist()[::max(1, len(order) // 200 or 1)],
                "recall": (ctp / max(n_gt, 1)).tolist()[::max(1, len(order) // 200 or 1)],
            }
    out["AP50"] = aps[0.5]
    out["AP75"] = aps[0.75]
    out["mAP50_95"] = float(np.nanmean(list(aps.values())))
    # count agreement per image
    gt_c = np.array([len(d["gt_boxes"]) for d in per_image], float)
    pr_c = np.array([int((np.asarray(d["pred_scores"]) >= conf_thr).sum()) for d in per_image], float)
    out["count_mae"] = float(np.abs(gt_c - pr_c).mean()) if len(gt_c) else float("nan")
    out["count_pearson"] = pearson(gt_c, pr_c)
    return out


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def rank(a):
    a = np.asarray(a, float)
    order = a.argsort()
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    for v in np.unique(a):  # average ranks for ties
        m = a == v
        r[m] = r[m].mean()
    return r


def regression_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "n": int(len(y)),
        "mae": float(np.abs(y - p).mean()),
        "rmse": float(np.sqrt(((y - p) ** 2).mean())),
        "pearson": pearson(y, p),
        "spearman": pearson(rank(y), rank(p)),
    }


# ---------------------------------------------------------------- model wrappers (same preprocessing as the notebook)
class SkinTypeModel:
    def __init__(self, folder: Path):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        self.torch = torch
        self.proc = AutoImageProcessor.from_pretrained(folder)
        self.model = AutoModelForImageClassification.from_pretrained(folder).eval()
        id2 = self.model.config.id2label
        self.names = [str(id2[i]) for i in sorted(int(k) for k in id2)]

    def predict(self, img):
        with self.torch.no_grad():
            x = self.proc(images=img, return_tensors="pt")
            return self.torch.softmax(self.model(**x).logits, dim=-1)[0].numpy()


class ConditionsModel:
    def __init__(self, path: Path, labels=None):
        import tensorflow as tf
        self.model = tf.keras.models.load_model(str(path), compile=False)
        self.names = labels or CONDITION_LABELS

    def predict(self, img):
        a = np.asarray(img.resize((224, 224)), dtype="float32") / 255.0
        return self.model.predict(a[None], verbose=0)[0]


class AcneModel:
    def __init__(self, path: Path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def predict(self, img, min_conf=0.001, iou=0.45):
        import cv2
        size = 640
        arr = np.asarray(img.convert("RGB"))
        h, w = arr.shape[:2]
        scale = min(size / w, size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        canvas = np.full((size, size, 3), 114, np.uint8)
        px, py = (size - nw) // 2, (size - nh) // 2
        canvas[py:py + nh, px:px + nw] = cv2.resize(arr, (nw, nh))
        x = np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[None]
        out = self.sess.run(None, {self.inp: x})[0][0].T  # (8400, 5)
        out = out[out[:, 4] >= min_conf]
        out = out[np.argsort(-out[:, 4])[:300]]
        if len(out) == 0:
            return np.zeros((0, 4)), np.zeros(0)
        cx, cy, bw, bh, conf = out.T
        boxes = np.stack([(cx - bw / 2 - px) / scale, (cy - bh / 2 - py) / scale,
                          (cx + bw / 2 - px) / scale, (cy + bh / 2 - py) / scale], 1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        ok = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, conf = boxes[ok], conf[ok]
        keep = nms(boxes, conf, iou)
        return boxes[keep], conf[keep]


class SignalsModel:
    names = SIGNAL_LABELS

    def __init__(self, path: Path):
        import timm
        import torch
        import torch.nn as nn
        from torchvision import transforms

        class SkinSignalsModel(nn.Module):  # identical to the notebook, state dict loads with strict=True
            def __init__(self):
                super().__init__()
                self.backbone = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
                self.shared = nn.Sequential(nn.Linear(1280, 512), nn.ReLU(), nn.Dropout(0.3),
                                            nn.Linear(512, 256), nn.ReLU())
                self.heads = nn.ModuleList([
                    nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())
                    for _ in range(4)])

            def forward(self, x):
                f = self.shared(self.backbone(x))
                return torch.cat([h(f) for h in self.heads], dim=1)

        self.torch = torch
        self.model = SkinSignalsModel()
        sd = torch.load(str(path), map_location="cpu", weights_only=True)
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()
        self.tf = transforms.Compose([
            transforms.Resize((256, 256)), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def predict(self, img):
        with self.torch.no_grad():
            return self.model(self.tf(img)[None])[0].numpy()


class ParsingModel:
    def __init__(self, folder: Path):
        import torch
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        self.torch = torch
        self.proc = SegformerImageProcessor(do_resize=True, size={"height": 512, "width": 512}, do_normalize=True)
        self.model = SegformerForSemanticSegmentation.from_pretrained(folder).eval()

    def predict(self, img):
        """Returns [skin_fraction, face_found] for one image."""
        F = self.torch.nn.functional
        with self.torch.no_grad():
            x = self.proc(images=img, return_tensors="pt")
            lg = F.interpolate(self.model(**x).logits, size=(img.height, img.width), mode="bilinear", align_corners=False)
            m = lg.argmax(1)[0].numpy()
        skin = float((m == 1).mean())
        face = float(((m == 1) | (m == 2)).mean() >= 0.03)
        return np.array([skin, face])


# ---------------------------------------------------------------- perturbations for the stability test
def perturbations():
    def bright(f):
        return lambda im: Image.eval(im, lambda v: int(min(255, v * f)))

    def jpeg(q):
        def fn(im):
            b = io.BytesIO()
            im.save(b, "JPEG", quality=q)
            b.seek(0)
            return Image.open(b).convert("RGB")
        return fn

    return {
        "darker (x0.6)": bright(0.6),
        "brighter (x1.4)": bright(1.4),
        "blur (radius 2)": lambda im: im.filter(ImageFilter.GaussianBlur(2)),
        "JPEG quality 30": jpeg(30),
        "mirror": lambda im: im.transpose(Image.FLIP_LEFT_RIGHT),
    }


# ---------------------------------------------------------------- evaluations
def match_folder(label, folders):
    n = norm(label)
    for f in folders:
        if norm(f.name) == n:
            return f
    for f in folders:
        m = norm(f.name)
        if m and (n.startswith(m) or m.startswith(n)):
            return f
    return None


def eval_classifier(name, predict, class_names, root: Path, max_per_class, outdir: Path):
    if not root.is_dir():
        return {"skipped": f"folder not found: {root}"}
    sub = [p for p in root.iterdir() if p.is_dir()]
    items, missing = [], []
    for i, c in enumerate(class_names):
        f = match_folder(c, sub)
        if f is None:
            missing.append(c)
            continue
        imgs = list_images(f)[:max_per_class]
        items += [(p, i) for p in imgs]
    if not items:
        return {"skipped": f"no images found for classes {class_names}"}
    y_true, y_pred, conf, rows = [], [], [], []
    for p, t in items:
        probs = np.asarray(predict(load_rgb(p)), float)
        k = int(probs.argmax())
        y_true.append(t)
        y_pred.append(k)
        conf.append(float(probs[k]))
        rows.append([p.name, class_names[t], class_names[k], f"{probs[k]:.4f}"])
    n = len(class_names)
    cm = confusion_matrix(y_true, y_pred, n)
    res = classification_metrics(cm, class_names)
    res["confusion_matrix"] = cm.tolist()
    res["classes"] = class_names
    res["missing_class_folders"] = missing
    correct = np.array(y_true) == np.array(y_pred)
    res["ece"] = expected_calibration_error(conf, correct)
    res["mean_confidence_correct"] = float(np.mean(np.array(conf)[correct])) if correct.any() else float("nan")
    res["mean_confidence_wrong"] = float(np.mean(np.array(conf)[~correct])) if (~correct).any() else float("nan")
    # class-order check: which output index does the model pick most for each true class?
    order = {}
    for t in range(n):
        row = cm[t]
        if row.sum():
            order[class_names[t]] = {"most_predicted_index": int(row.argmax()),
                                     "as_label": class_names[int(row.argmax())],
                                     "share": float(row.max() / row.sum())}
    res["class_order_check"] = order
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / f"{name}_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "true", "predicted", "confidence"])
        w.writerows(rows)
    return res


def read_yolo(label_file: Path, w, h):
    boxes = []
    if label_file.exists():
        for line in label_file.read_text().splitlines():
            v = line.split()
            if len(v) >= 5:
                cx, cy, bw, bh = (float(x) for x in v[1:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(boxes, float).reshape(-1, 4)


def eval_acne(predict, root: Path, max_images):
    imgs = list_images(root / "images")[:max_images]
    if not imgs:
        return {"skipped": f"no images in {root / 'images'}"}
    per_image = []
    for p in imgs:
        im = load_rgb(p)
        gt = read_yolo(root / "labels" / (p.stem + ".txt"), im.width, im.height)
        b, s = predict(im)
        per_image.append({"pred_boxes": np.asarray(b), "pred_scores": np.asarray(s), "gt_boxes": gt})
    return detection_metrics(per_image)


def eval_signals(predict, root: Path, max_images):
    imgs = list_images(root / "images")[:max_images]
    if not imgs:
        return {"skipped": f"no images in {root / 'images'}"}
    preds = {p.name: np.asarray(predict(load_rgb(p)), float) for p in imgs}
    P = np.stack(list(preds.values()))
    res = {"images": len(imgs), "score_stats": {
        SIGNAL_LABELS[i]: {"mean": float(P[:, i].mean()), "std": float(P[:, i].std()),
                           "min": float(P[:, i].min()), "max": float(P[:, i].max())} for i in range(4)}}
    lab = root / "labels.csv"
    if lab.exists():
        rows = list(csv.DictReader(open(lab, newline="")))
        keys = ["structure", "hydration", "sun_damage", "elasticity"]
        res["labelled"] = {}
        for i, k in enumerate(keys):
            y, p = [], []
            for r in rows:
                if r["image"] in preds and r.get(k, "") != "":
                    y.append(float(r[k]))
                    p.append(preds[r["image"]][i])
            if y:
                y = np.array(y)
                if y.max() > 1.5:
                    y = y / 100.0
                res["labelled"][SIGNAL_LABELS[i]] = regression_metrics(y, p)
    else:
        res["note"] = "No signals/labels.csv found, so no error metrics. Only score spread is reported."
    return res


def collect_pool(data: Path, n, seed=42):
    paths = []
    for p in data.rglob("*"):
        if p.suffix.lower() in IMG_EXT:
            paths.append(p)
    random.Random(seed).shuffle(paths)
    return sorted(paths[:n])


def timing(predict, images, warm=2, runs=30):
    ims = images[:runs]
    if not ims:
        return {}
    for im in ims[:warm]:
        predict(im)
    ts = []
    for im in ims:
        t = time.perf_counter()
        predict(im)
        ts.append((time.perf_counter() - t) * 1000)
    return {"images": len(ts), "median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}


def stability(kind, predict, images, perts):
    """How much do outputs change when the image is slightly altered?"""
    res = {}
    base = [predict(im) for im in images]
    for pname, fn in perts.items():
        vals = []
        for im, b in zip(images, base):
            q = predict(fn(im))
            if kind == "classifier":
                vals.append(float(np.argmax(q) == np.argmax(b)))
            elif kind == "detector":
                n0 = int((np.asarray(b[1]) >= 0.25).sum())
                n1 = int((np.asarray(q[1]) >= 0.25).sum())
                vals.append(abs(n0 - n1))
            else:  # regression
                vals.append(float(np.abs(np.asarray(q) - np.asarray(b)).mean()))
        res[pname] = float(np.mean(vals)) if vals else float("nan")
    return res


def consistency(skin_pred, cond_pred, signals_pred, images, skin_names, cond_names):
    out = {}
    if skin_pred and cond_pred:
        sk = [skin_names[int(np.argmax(skin_pred(im)))] for im in images]
        cd = [cond_names[int(np.argmax(cond_pred(im)))] for im in images]
        for tag in ("dry", "oily"):
            idx = [i for i, c in enumerate(cd) if tag in norm(c)]
            if idx:
                agree = np.mean([tag in norm(sk[i]) for i in idx])
                out[f"when conditions says {tag}, skin type agrees"] = {"share": float(agree), "n": len(idx)}
    if signals_pred and cond_pred:
        dry = [i for i, c in enumerate(cond_names) if "dry" in norm(c)]
        if dry:
            h = [signals_pred(im)[1] for im in images]
            d = [np.asarray(cond_pred(im))[dry[0]] for im in images]
            out["correlation: Hydration score vs dry-skin probability"] = {"pearson": pearson(h, d), "n": len(images)}
    return out


# ---------------------------------------------------------------- charts and report
def make_charts(results, outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = {}

    for key in ("skin_type", "conditions"):
        r = results.get(key, {})
        if "confusion_matrix" not in r:
            continue
        cm, names = np.array(r["confusion_matrix"]), r["classes"]
        fig, ax = plt.subplots(figsize=(5.5, 4.6))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{key.replace('_', ' ').title()} confusion matrix")
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.tight_layout()
        files[f"{key}_cm"] = f"{key}_confusion.png"
        fig.savefig(outdir / files[f"{key}_cm"], dpi=150)
        plt.close(fig)

    a = results.get("acne", {})
    if "pr_curve" in a:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(a["pr_curve"]["recall"], a["pr_curve"]["precision"])
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"Acne detector, IoU 0.5 (AP50 = {a['AP50']:.3f})")
        fig.tight_layout()
        files["acne_pr"] = "acne_pr_curve.png"
        fig.savefig(outdir / files["acne_pr"], dpi=150)
        plt.close(fig)

    lat = {k: v["median_ms"] for k, v in results.get("timing", {}).items() if "median_ms" in v}
    if lat:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.barh(list(lat), list(lat.values()))
        ax.set_xlabel("Median time per image (ms, this machine)")
        ax.set_title("Inference speed")
        ax.invert_yaxis()
        fig.tight_layout()
        files["timing"] = "timing.png"
        fig.savefig(outdir / files["timing"], dpi=150)
        plt.close(fig)
    return files


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def build_report(results, meta, charts):
    L = []
    add = L.append
    add("# SKNN model evaluation report\n")
    add(f"Generated {meta['when']}. Data folder: `{meta['data']}`. Images used in the stability and speed tests: {meta['pool']}.\n")
    add("This report measures the pretrained models on the images in the data folder. Numbers are only as good as that test set. "
        "Models without labelled images get sanity checks, not accuracy.\n")

    st = results.get("skin_type", {})
    add("## 1. Skin type classifier (ViT)\n")
    if "accuracy" in st:
        lo, hi = st["accuracy_ci95"]
        add(f"{st['n']} labelled images. Accuracy {fmt(st['accuracy'])} (95% interval {fmt(lo)} to {fmt(hi)}), macro F1 {fmt(st['macro_f1'])}, "
            f"calibration error {fmt(st['ece'])}.\n")
        add("| Class | Precision | Recall | F1 | Images |\n| --- | --- | --- | --- | --- |")
        for c, v in st["per_class"].items():
            add(f"| {c} | {fmt(v['precision'])} | {fmt(v['recall'])} | {fmt(v['f1'])} | {v['support']} |")
        add("")
        if "skin_type_cm" in charts:
            add(f"![Skin type confusion matrix]({charts['skin_type_cm']})\n")
    else:
        add(f"Not evaluated: {st.get('skipped', st.get('error', 'no result'))}.\n")

    cd = results.get("conditions", {})
    add("## 2. Facial condition classifier (Keras CNN)\n")
    if "accuracy" in cd:
        lo, hi = cd["accuracy_ci95"]
        add(f"{cd['n']} labelled images, 5 classes. Accuracy {fmt(cd['accuracy'])} (95% interval {fmt(lo)} to {fmt(hi)}), macro F1 {fmt(cd['macro_f1'])}, "
            f"calibration error {fmt(cd['ece'])}.\n")
        add("| Class | Precision | Recall | F1 | Images |\n| --- | --- | --- | --- | --- |")
        for c, v in cd["per_class"].items():
            add(f"| {c} | {fmt(v['precision'])} | {fmt(v['recall'])} | {fmt(v['f1'])} | {v['support']} |")
        add("")
        add("Class order check. The notebook assumes the output order Acne, Dry Skin, Oily Skin, Dark Spots, Wrinkles, but the model file does not store it. "
            "For each true class, this is the output the model picks most often:\n")
        add("| True class | Most picked output | Share |\n| --- | --- | --- |")
        for c, v in cd["class_order_check"].items():
            flag = "" if norm(c) == norm(v["as_label"]) else " (differs)"
            add(f"| {c} | {v['as_label']}{flag} | {fmt(v['share'], 2)} |")
        add("\nIf several rows differ, the label order in `config.py` or Settings is wrong and should be fixed before trusting the scores.\n")
        if "conditions_cm" in charts:
            add(f"![Condition confusion matrix]({charts['conditions_cm']})\n")
    else:
        add(f"Not evaluated: {cd.get('skipped', cd.get('error', 'no result'))}.\n")

    ac = results.get("acne", {})
    add("## 3. Acne detector (YOLOv8, ONNX)\n")
    if "AP50" in ac:
        add(f"{ac['images']} images with {ac['gt_boxes']} labelled acne boxes. AP50 {fmt(ac['AP50'])}, AP75 {fmt(ac['AP75'])}, mAP50-95 {fmt(ac['mAP50_95'])}.\n")
        add(f"At the app's confidence threshold of {ac['conf_threshold']}: precision {fmt(ac['precision'])}, recall {fmt(ac['recall'])}, F1 {fmt(ac['f1'])} "
            f"({ac['tp']} correct, {ac['fp']} false alarms, {ac['fn']} missed). "
            f"Per-image acne count: mean error {fmt(ac['count_mae'], 2)} spots, correlation with the true count {fmt(ac['count_pearson'])}.\n")
        if "acne_pr" in charts:
            add(f"![Acne precision-recall curve]({charts['acne_pr']})\n")
    else:
        add(f"Not evaluated: {ac.get('skipped', ac.get('error', 'no result'))}.\n")

    sg = results.get("signals", {})
    add("## 4. Skin signals network (EfficientNet-B0)\n")
    if "score_stats" in sg:
        add(f"{sg['images']} images. Score spread per head:\n")
        add("| Signal | Mean | Std | Min | Max |\n| --- | --- | --- | --- | --- |")
        for k, v in sg["score_stats"].items():
            add(f"| {k} | {fmt(v['mean'])} | {fmt(v['std'])} | {fmt(v['min'])} | {fmt(v['max'])} |")
        add("")
        if "labelled" in sg and sg["labelled"]:
            add("Error against the labels in `labels.csv`:\n")
            add("| Signal | Images | MAE | RMSE | Pearson | Spearman |\n| --- | --- | --- | --- | --- | --- |")
            for k, v in sg["labelled"].items():
                add(f"| {k} | {v['n']} | {fmt(v['mae'])} | {fmt(v['rmse'])} | {fmt(v['pearson'])} | {fmt(v['spearman'])} |")
            add("")
        else:
            add(sg.get("note", "") + " A tiny spread (std near 0) would mean the head ignores the image.\n")
    else:
        add(f"Not evaluated: {sg.get('skipped', sg.get('error', 'no result'))}.\n")

    pr = results.get("parsing", {})
    add("## 5. Face parsing (SegFormer)\n")
    if "face_found_rate" in pr:
        add(f"On {pr['images']} images the model found a face region in {fmt(pr['face_found_rate'] * 100, 1)}% of them. "
            f"Average skin share of the image: {fmt(pr['mean_skin_fraction'] * 100, 1)}%. This is a sanity check, because no parsing labels were given.\n")
    else:
        add(f"Not evaluated: {pr.get('skipped', pr.get('error', 'no result'))}.\n")

    cs = results.get("consistency", {})
    if cs:
        add("## 6. Agreement between models\n")
        add("Different models should not contradict each other on the same face. This is a consistency check, not accuracy.\n")
        add("| Check | Result | Images |\n| --- | --- | --- |")
        for k, v in cs.items():
            val = v.get("share", v.get("pearson"))
            add(f"| {k} | {fmt(val)} | {v['n']} |")
        add("")

    sb = results.get("stability", {})
    if sb:
        add("## 7. Stability under small image changes\n")
        add("Classifiers: share of images whose top answer stays the same (1.0 is best). Acne detector: average change in the number of detected spots (0 is best). "
            "Signals: average change in score on a 0 to 1 scale (0 is best).\n")
        perts = list(next(iter(sb.values())).keys())
        add("| Model | " + " | ".join(perts) + " |\n| --- |" + " --- |" * len(perts))
        for m, v in sb.items():
            add(f"| {m} | " + " | ".join(fmt(v[p], 2) for p in perts) + " |")
        add("")

    tm = results.get("timing", {})
    if tm:
        add("## 8. Speed and size\n")
        add("Measured on the machine that ran this script, so numbers differ on other hardware.\n")
        add("| Model | Median (ms) | 95th percentile (ms) | File size (MB) |\n| --- | --- | --- | --- |")
        for m, v in tm.items():
            add(f"| {m} | {fmt(v.get('median_ms'), 1)} | {fmt(v.get('p95_ms'), 1)} | {fmt(results.get('sizes_mb', {}).get(m), 1)} |")
        add("")
        if "timing" in charts:
            add(f"![Inference speed]({charts['timing']})\n")

    add("## Limits of this evaluation\n")
    add("- Results depend on the test images. A small or one-source test set gives wide intervals and may hide bias across skin tones, ages and lighting.")
    add("- The acne detector and condition classifier were trained by other people on data we cannot see. Check that none of your test images were in their training sets.")
    add("- The pixel measurements and the final health scores in the app (redness, pores, skin age) are hand-made heuristics and have no ground truth here. They need dermatologist ratings to evaluate.")
    add("- This is a screening aid and not a medical diagnosis.")
    if meta.get("errors"):
        add("\n## Problems while running\n")
        for e in meta["errors"]:
            add(f"- {e}")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main run
def run(args, predictors=None):
    """predictors lets the self-test inject fake models. Keys: skin_type, conditions, acne, signals, parsing."""
    data, models, out = Path(args.data), Path(args.models), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(",")) if args.only else {"skin_type", "conditions", "acne", "signals", "parsing"}
    errors, results, sizes = [], {}, {}
    P = {}  # name -> dict(predict=..., names=...)

    def try_load(key, fn, path=None):
        if key not in only:
            return
        if predictors and key in predictors:
            P[key] = predictors[key]
            return
        try:
            P[key] = fn()
            if path and Path(path).exists():
                p = Path(path)
                sizes[key] = (sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size) / 1048576
        except Exception as e:  # keep going, report it
            results[key] = {"error": f"{type(e).__name__}: {e}"}
            errors.append(f"{key}: could not load model ({type(e).__name__}: {e})")
            traceback.print_exc()

    def mk_skin():
        m = SkinTypeModel(models / "skin_type_vit")
        return {"predict": m.predict, "names": m.names}

    def mk_cond():
        labels = [s.strip() for s in args.condition_labels.split(",")] if args.condition_labels else None
        m = ConditionsModel(models / "finetuned_best.h5", labels)
        return {"predict": m.predict, "names": m.names}

    def mk_acne():
        return {"predict": AcneModel(models / "acne_detector.onnx").predict}

    def mk_sig():
        return {"predict": SignalsModel(models / "skin_signals_best.pt").predict}

    def mk_parse():
        return {"predict": ParsingModel(models / "face_parsing").predict}

    try_load("skin_type", mk_skin, models / "skin_type_vit")
    try_load("conditions", mk_cond, models / "finetuned_best.h5")
    try_load("acne", mk_acne, models / "acne_detector.onnx")
    try_load("signals", mk_sig, models / "skin_signals_best.pt")
    try_load("parsing", mk_parse, models / "face_parsing")

    def safe(key, fn):
        if key not in P:
            results.setdefault(key, {"skipped": "model not loaded or not selected"})
            return
        try:
            results[key] = fn()
        except Exception as e:
            results[key] = {"error": f"{type(e).__name__}: {e}"}
            errors.append(f"{key}: evaluation failed ({type(e).__name__}: {e})")
            traceback.print_exc()

    if "skin_type" in P:
        safe("skin_type", lambda: eval_classifier("skin_type", P["skin_type"]["predict"], P["skin_type"]["names"],
                                                  data / "skin_type", args.max_per_class, out))
    if "conditions" in P:
        safe("conditions", lambda: eval_classifier("conditions", P["conditions"]["predict"], P["conditions"]["names"],
                                                   data / "conditions", args.max_per_class, out))
    safe("acne", lambda: eval_acne(P["acne"]["predict"], data / "acne", args.max_images))
    safe("signals", lambda: eval_signals(P["signals"]["predict"], data / "signals", args.max_images))

    for k in ("skin_type", "conditions", "acne", "signals", "parsing"):
        if k not in results:
            results[k] = {"skipped": "not selected or model not loaded" if k not in only or k not in P else "no data"}

    # unlabelled pool for stability, speed, parsing, consistency
    pool_paths = collect_pool(data, args.pool_n)
    pool = [load_rgb(p) for p in pool_paths]
    stab_n = pool[:args.stability_n]

    if "parsing" in P and pool:
        def parse_eval():
            r = np.array([P["parsing"]["predict"](im) for im in pool])
            return {"images": len(pool), "mean_skin_fraction": float(r[:, 0].mean()), "face_found_rate": float(r[:, 1].mean())}
        safe("parsing", parse_eval)
    elif "parsing" in P:
        results["parsing"] = {"skipped": "no images found"}

    if pool:
        perts = perturbations()
        kinds = {"skin_type": "classifier", "conditions": "classifier", "acne": "detector", "signals": "regression"}
        results["stability"], results["timing"] = {}, {}
        for k, kind in kinds.items():
            if k not in P:
                continue
            try:
                results["stability"][k] = stability(kind, P[k]["predict"], stab_n, perts)
            except Exception as e:
                errors.append(f"stability {k}: {type(e).__name__}: {e}")
        for k in list(kinds) + ["parsing"]:
            if k in P:
                try:
                    results["timing"][k] = timing(P[k]["predict"], pool)
                except Exception as e:
                    errors.append(f"timing {k}: {type(e).__name__}: {e}")
        try:
            results["consistency"] = consistency(
                P.get("skin_type", {}).get("predict"), P.get("conditions", {}).get("predict"),
                P.get("signals", {}).get("predict"), pool,
                P.get("skin_type", {}).get("names", []), P.get("conditions", {}).get("names", []))
        except Exception as e:
            errors.append(f"consistency: {type(e).__name__}: {e}")
    results["sizes_mb"] = sizes

    charts = make_charts(results, out)
    meta = {"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "data": str(data), "pool": len(pool), "errors": errors}
    (out / "results.json").write_text(json.dumps(results, indent=2, default=to_py))
    (out / "EVALUATION_REPORT.md").write_text(build_report(results, meta, charts), encoding="utf-8")
    print(f"\nDone. Report: {out / 'EVALUATION_REPORT.md'}")
    return results


# ---------------------------------------------------------------- self-test (fake models, synthetic data)
def selftest():
    rng = np.random.default_rng(0)
    # 1. metric maths against known answers
    cm = confusion_matrix([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], 3)
    m = classification_metrics(cm, ["a", "b", "c"])
    assert abs(m["accuracy"] - 4 / 6) < 1e-9 and abs(m["per_class"]["b"]["precision"] - 2 / 3) < 1e-9
    lo, hi = wilson_interval(8, 10)
    assert 0.49 < lo < 0.50 and 0.94 < hi < 0.95, (lo, hi)
    a, b = np.array([0, 0, 10, 10.0]), np.array([[0, 0, 10, 10.0], [100, 100, 110, 110]])
    assert abs(iou_xyxy(a, b)[0] - 1) < 1e-9 and iou_xyxy(a, b)[1] == 0
    assert abs(average_precision([0.9, 0.8], [True, True], 2) - 1.0) < 1e-9
    assert abs(average_precision([0.9, 0.8], [True, False], 2) - 0.5) < 1e-9
    assert abs(average_precision([0.9, 0.8, 0.7], [False, True, True], 2) - (2 / 3)) < 1e-9
    assert nms(np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60.0]]), np.array([0.9, 0.8, 0.7])) == [0, 2]
    from scipy.stats import pearsonr, spearmanr
    x, y = rng.random(50), rng.random(50)
    assert abs(pearson(x, y) - pearsonr(x, y)[0]) < 1e-9
    assert abs(regression_metrics(x, y)["spearman"] - spearmanr(x, y)[0]) < 1e-9
    assert abs(expected_calibration_error([1.0, 1.0], [1, 0]) - 0.5) < 1e-9
    print("metric maths: OK")

    # 2. full pipeline with fake models on synthetic images
    tmp = Path(tempfile.mkdtemp(prefix="sknn_eval_"))
    data = tmp / "data"
    skin_names = ["dry", "normal", "oily"]
    colours = {"dry": (200, 60, 60), "normal": (60, 200, 60), "oily": (60, 60, 200)}
    for c in skin_names:
        (data / "skin_type" / c).mkdir(parents=True)
        for i in range(12):
            arr = np.clip(np.array(colours[c]) + rng.normal(0, 40, (64, 64, 3)), 0, 255).astype("uint8")
            Image.fromarray(arr).save(data / "skin_type" / c / f"{i}.jpg")
    (data / "acne" / "images").mkdir(parents=True)
    (data / "acne" / "labels").mkdir(parents=True)
    truth = {}
    for i in range(10):
        arr = np.full((100, 100, 3), 120, np.uint8)
        bx = []
        for cell in rng.choice(9, size=int(rng.integers(1, 4)), replace=False):
            x, y = 5 + (cell % 3) * 30, 5 + (cell // 3) * 30  # grid cells never overlap
            arr[y:y + 15, x:x + 15] = 255
            bx.append([x, y, x + 15, y + 15])
        Image.fromarray(arr).save(data / "acne" / "images" / f"{i}.jpg")
        truth[f"{i}.jpg"] = np.array(bx, float)
        (data / "acne" / "labels" / f"{i}.txt").write_text("\n".join(
            f"0 {(b[0] + b[2]) / 200:.5f} {(b[1] + b[3]) / 200:.5f} 0.15 0.15" for b in bx))
    (data / "signals" / "images").mkdir(parents=True)
    with open(data / "signals" / "labels.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "structure", "hydration", "sun_damage", "elasticity"])
        for i in range(8):
            v = float(rng.random())
            Image.fromarray(np.full((40, 40, 3), int(v * 255), np.uint8)).save(data / "signals" / "images" / f"s{i}.jpg")
            w.writerow([f"s{i}.jpg", v, v, 1 - v, v])

    def fake_skin(im):
        ch = np.asarray(im, float).mean((0, 1))
        e = np.exp(ch / 40 - (ch / 40).max())
        return e / e.sum()

    def fake_acne(im):
        from scipy import ndimage
        lab, n = ndimage.label(np.asarray(im.convert("L")) > 200)
        boxes = [[sl[1].start, sl[0].start, sl[1].stop, sl[0].stop] for sl in ndimage.find_objects(lab)]
        scores = [0.9] * len(boxes)
        boxes.append([0, 0, 5, 5])  # one deliberate false alarm per image
        scores.append(0.3)
        return np.array(boxes, float), np.array(scores)

    args = argparse.Namespace(data=str(data), models=str(tmp / "no_models"), out=str(tmp / "out"), only="skin_type,acne,signals",
                              max_per_class=1000, max_images=1000, pool_n=30, stability_n=8, condition_labels=None)
    res = run(args, predictors={
        "skin_type": {"predict": fake_skin, "names": skin_names},
        "acne": {"predict": fake_acne},
        "signals": {"predict": lambda im: np.clip(np.array([1, 1, -1, 1]) * np.asarray(im, float).mean() / 255 + np.array([0, 0, 1, 0]), 0, 1)},
    })
    st = res["skin_type"]
    assert st["n"] == 36 and st["accuracy"] > 0.9, st["accuracy"]
    ac = res["acne"]
    assert ac["AP50"] > 0.95 and ac["recall"] > 0.95 and ac["fp"] == 10, ac
    sg = res["signals"]["labelled"]
    assert sg["Hydration"]["mae"] < 0.02 and sg["Sun Damage"]["pearson"] > 0.99, sg
    assert all(abs(v - 1.0) < 1e-9 or v > 0.0 for v in res["stability"]["skin_type"].values())
    rep = (Path(args.out) / "EVALUATION_REPORT.md").read_text()
    assert "Skin type classifier" in rep and "AP50" in rep and (Path(args.out) / "skin_type_confusion.png").exists()
    print(f"full pipeline with fake models: OK  (outputs in {args.out})")


def main():
    ap = argparse.ArgumentParser(description="Evaluate the SKNN models")
    ap.add_argument("--data", default="eval_data")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="evaluation_results")
    ap.add_argument("--only", help="comma list: skin_type,conditions,acne,signals,parsing")
    ap.add_argument("--max-per-class", type=int, default=500)
    ap.add_argument("--max-images", type=int, default=1000, help="limit for acne and signals sets")
    ap.add_argument("--pool-n", type=int, default=60, help="images used for speed, stability, parsing, agreement")
    ap.add_argument("--stability-n", type=int, default=40)
    ap.add_argument("--condition-labels", help='override order, e.g. "Acne,Dry Skin,Oily Skin,Dark Spots,Wrinkles"')
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if not Path(a.data).is_dir():
        sys.exit(f"Data folder not found: {a.data}. See the top of this file for the expected layout.")
    run(a)


if __name__ == "__main__":
    main()
