"""Main analysis pipeline.

image -> face parsing (skin mask + zones) / face box
      -> acne ONNX + skin-signals + facial-conditions H5 + skin-type ViT
      -> MobileSAM segments inside every bounding box (box prompt)
      -> pixel metrics (redness, spots, pores, texture, lines, shine)
      -> scores, skin age, concerns, zone table, insights, recommendations
"""
from __future__ import annotations

import threading
import traceback

import cv2
import numpy as np

import config
from src import face_detection, labels
from src.face_parsing import ZONES, color_regions, face_box_from_regions, make_zones
from src.recommendations import build_recommendations
from src.segmentation import MobileSAMSegmenter, box_fallback_mask
from src.skin_metrics import analyze_skin, metric_penalties
from src.skin_type import estimate_skin_type


def _hex_to_bgr(h: str):
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


CAT_BGR = {k: _hex_to_bgr(v) for k, v in config.CATEGORY_COLORS.items()}

# (key in classifier output, category, penalty weight)
COND_WEIGHTS = {"Acne": 28, "Pigmentation": 25, "Pores": 15, "Fine Lines": 25, "Hydration": 30, "Texture": 20}

MODEL_ROWS = [
    ("face_parsing", "face_parsing/ (SegFormer)"),
    ("skin_type_vit", "skin_type_vit/ (ViT)"),
    ("acne_detector.onnx", None),
    ("skin_signals_best.pt", None),
    ("finetuned_best.h5", None),
    ("mobile_sam.pt", None),
]


def score_label(score: float) -> str:
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 55:
        return "Moderate"
    return "Needs Attention"


def severity(score: float) -> str:
    if score >= 75:
        return "Mild"
    if score >= 55:
        return "Moderate"
    return "Severe"


class SkinAnalyzer:
    """Loads each model lazily; any missing / broken model is skipped with a status message."""

    def __init__(self):
        self.parser = self.vit = self.acne = self.signals = self.facial = self.sam = None
        self.status: dict[str, str] = {}
        self._lock = threading.Lock()
        self._loaded = False
        self._skin_reliable = False

    # ------------------------------------------------------------------ loading
    def load(self):
        if self._loaded:
            return self.status
        loaders = [
            ("face_parsing", config.FACE_PARSING_DIR, "parser", self._load_parser),
            ("skin_type_vit", config.SKIN_TYPE_DIR, "vit", self._load_vit),
            ("acne_detector.onnx", config.ACNE_ONNX_PATH, "acne", self._load_acne),
            ("skin_signals_best.pt", config.SKIN_SIGNALS_PATH, "signals", self._load_signals),
            ("finetuned_best.h5", config.FACIAL_H5_PATH, "facial", self._load_facial),
            ("mobile_sam.pt", config.MOBILE_SAM_PATH, "sam", self._load_sam),
        ]
        for name, path, attr, fn in loaders:
            if not path.exists():
                self.status[name] = "missing - copy it into /models"
                continue
            try:
                setattr(self, attr, fn())
                extra = ""
                if attr == "signals":
                    extra = f" ({self.signals.mode})"
                if attr == "facial" and not self.facial.names_ok:
                    extra = f" (outputs {self.facial.n_out} classes - set names in Settings)"
                self.status[name] = "loaded" + extra
            except Exception as e:
                traceback.print_exc()
                self.status[name] = f"error: {e}"
        self._loaded = True
        return self.status

    @staticmethod
    def _load_parser():
        from src.face_parsing import FaceParser
        return FaceParser()

    @staticmethod
    def _load_vit():
        from src.skin_type import SkinTypeViT
        return SkinTypeViT()

    @staticmethod
    def _load_acne():
        from src.acne_detection import AcneDetector
        return AcneDetector()

    @staticmethod
    def _load_signals():
        from src.skin_signals import SkinSignals
        return SkinSignals()

    @staticmethod
    def _load_facial():
        from src.facial_conditions import FacialConditions
        return FacialConditions()

    @staticmethod
    def _load_sam():
        return MobileSAMSegmenter() if config.SAM_ENABLED else None

    @property
    def models_ready(self) -> int:
        return sum(1 for v in self.status.values() if v.startswith("loaded"))

    @property
    def models_total(self) -> int:
        return len(self.status) or 6

    # ---------------------------------------------------------------- analysis
    def analyze(self, bgr: np.ndarray, use_sam: bool = True, draw: bool = True) -> dict:
        with self._lock:
            self.load()
            h, w = bgr.shape[:2]
            if max(h, w) > config.MAX_IMAGE_SIDE:
                s = config.MAX_IMAGE_SIDE / max(h, w)
                bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            return self._analyze(bgr, use_sam, draw)

    def _locate(self, bgr):
        """-> (face_box, regions dict) using the parsing model, then Haar / skin colour."""
        reg = None
        if self.parser is not None:
            try:
                reg = self.parser.regions(self.parser.parse(bgr))
                box = face_box_from_regions(reg, bgr.shape)
                if box is not None:
                    self._skin_reliable = True
                    return box, reg
            except Exception as e:
                print("[face_parsing]", e)
        self._skin_reliable = False
        box = face_detection.detect_face(bgr)
        if box is None:
            return None, None
        return box, color_regions(bgr, box)

    def _analyze(self, bgr, use_sam, draw):
        h, w = bgr.shape[:2]
        result = {
            "image": bgr, "face_found": False, "face_box": None, "detections": [], "conditions": {},
            "signals": {}, "skin_type_probs": {}, "scores": {}, "overall": None, "skin_age": None,
            "skin_type": "Unknown", "skin_type_conf": 0.0, "concerns": [], "recommendations": None,
            "metrics": None, "zones": [], "profile": {}, "insights": [],
            "annotated": bgr.copy(), "segmented": bgr.copy(), "overview": bgr.copy(),
            "model_status": dict(self.status),
        }
        face_box, reg = self._locate(bgr)
        if face_box is None:
            return result
        result["face_found"], result["face_box"] = True, face_box

        fx1, fy1, fx2, fy2 = face_box
        face = bgr[fy1:fy2, fx1:fx2]
        face_area = float((fy2 - fy1) * (fx2 - fx1))

        skin = reg["skin"] | reg["nose"] if reg is not None else np.zeros((h, w), bool)
        zones = make_zones(skin, face_box, reg)

        # ---- 1) detectors (on the face crop; boxes mapped back to the full image)
        dets, sig_probs = [], {}
        if self.acne is not None:
            try:
                for d in self.acne.detect(face):
                    dets.append(self._shift(d, fx1, fy1, "acne_detector", "Acne"))
            except Exception as e:
                print("[acne]", e)
        if self.signals is not None:
            try:
                if self.signals.mode == "yolo":
                    for d in self.signals.detect(face):
                        if d.get("category"):
                            dets.append(self._shift(d, fx1, fy1, "skin_signals", d["category"]))
                else:
                    sig_probs = self.signals.classify(face)
            except Exception as e:
                print("[signals]", e)

        # keep only boxes whose centre is on skin (drops false hits on hair / eyes / background)
        if skin.any() and getattr(self, "_skin_reliable", False):
            sk_d = cv2.dilate(skin.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            dets = [d for d in dets if sk_d[min(h - 1, (d["box"][1] + d["box"][3]) // 2),
                                            min(w - 1, (d["box"][0] + d["box"][2]) // 2)]]

        # ---- 2) classifiers
        cond, vit = {}, {}
        if self.facial is not None:
            try:
                cond = self.facial.predict(face)
            except Exception as e:
                print("[facial]", e)
        if self.vit is not None:
            try:
                vit = self.vit.predict(face)
            except Exception as e:
                print("[skin_type_vit]", e)

        # ---- 3) segmentation: SAM mask exactly at each bounding box
        boxes = [d["box"] for d in dets]
        if boxes and use_sam and self.sam is not None:
            masks = self.sam.segment(bgr, boxes)
        else:
            masks = [box_fallback_mask(bgr.shape, b) for b in boxes]
        for d, m in zip(dets, masks):
            d["mask_area"] = int(m.sum())
        result["_masks"] = masks

        # ---- 4) pixel metrics
        metrics = None
        if skin.any():
            try:
                cr = lambda x: x[fy1:fy2, fx1:fx2]
                metrics = analyze_skin(face, cr(skin), {k: cr(v) for k, v in zones.items()})
            except Exception as e:
                traceback.print_exc()

        # ---- 5) scores
        scores = self._score(dets, cond, vit, sig_probs, metrics, face_area)
        overall = self._overall(scores)
        shine = metrics["shine_pct"] if metrics else 0.0
        stype, sconf = estimate_skin_type(vit, cond, shine)

        result.update({
            "detections": dets, "conditions": cond, "signals": sig_probs, "skin_type_probs": vit,
            "scores": scores, "overall": overall, "skin_age": self._skin_age(scores),
            "skin_type": stype, "skin_type_conf": sconf, "metrics": metrics,
        })
        self._finalize(result, zones, face_area)

        if draw:
            result["annotated"] = self.draw_boxes(bgr, face_box, dets)
            result["segmented"] = self.draw_segmentation(bgr, face_box, dets, masks)
            result["overview"] = self.split_view(bgr, self.draw_overview(bgr, face_box, dets, masks, zones, result["zones"]),
                                                 face_box)
        result["_zone_masks"] = zones
        return result

    def _finalize(self, result, zones, face_area):
        """Everything derived from scores/detections (also used after averaging video frames)."""
        scores, dets = result["scores"], result["detections"]
        m = result["metrics"]
        result["concerns"] = self._concerns(dets, scores, m)
        result["recommendations"] = build_recommendations(scores, result["skin_type"])
        result["zones"] = self._zone_table(dets, zones, m)
        result["profile"] = self._profile(result, m)
        result["insights"] = self._insights(result)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _shift(d, dx, dy, source, category):
        x1, y1, x2, y2 = d["box"]
        return {"box": (x1 + dx, y1 + dy, x2 + dx, y2 + dy), "conf": d["conf"],
                "label": d.get("label", category), "category": category, "source": source}

    @staticmethod
    def _score(dets, cond, vit, sig, metrics, face_area) -> dict:
        mp = metric_penalties(metrics)
        pen = {c: 0.0 for c in config.CATEGORIES}
        for cat in config.CATEGORIES:
            sens = config.SCORE_SENSITIVITY[cat]
            items = [d for d in dets if d["category"] == cat]
            area_ratio = sum(d.get("mask_area", 0) for d in items) / max(face_area, 1.0)
            pen[cat] += min(50.0, len(items) * sens["count"] * 1.6) + min(30.0, area_ratio * sens["area"])
            pen[cat] += mp.get(cat, 0.0)

        # classifier probabilities (names mapped to categories by keyword)
        for probs in (cond, sig):
            for name, p in probs.items():
                cat = labels.category_for_label(name)
                if cat in pen and labels.norm(name) not in ("normal", "healthy", "clear"):
                    pen[cat] += COND_WEIGHTS[cat] * p
        for name, p in vit.items():
            n = labels.norm(name)
            if n == "dry":
                pen["Hydration"] += 28 * p
            elif n == "oily":
                pen["Pores"] += 14 * p

        return {c: int(round(max(12.0, min(98.0, 100.0 - min(88.0, pen[c]))))) for c in config.CATEGORIES}

    @staticmethod
    def _overall(scores) -> int:
        """Average, but the two weakest areas count extra so one bad area is not hidden."""
        v = sorted(scores.values())
        return int(round(0.65 * float(np.mean(v)) + 0.35 * float(np.mean(v[:2]))))

    @staticmethod
    def _skin_age(scores) -> int:
        deficit = 100 - np.mean(list(scores.values()))
        wrinkle = 100 - scores.get("Fine Lines", 100)
        return int(round(config.BASE_SKIN_AGE + deficit * 0.3 + wrinkle * 0.15))

    @staticmethod
    def _concerns(dets, scores, m) -> list[dict]:
        n_by = {c: sum(1 for d in dets if d["category"] == c) for c in config.CATEGORIES}
        texts = {
            "Acne": lambda: f"{n_by['Acne']} active acne spot(s) detected" + (
                f", redness on {m['redness_pct']:.1f}% of skin" if m and m["redness_pct"] > 3 else ""),
            "Pigmentation": lambda: "Uneven skin tone / dark spots" + (
                f" ({m['spot_count']} marks found)" if m and m["spot_count"] else ""),
            "Pores": lambda: "Visible pores on nose and cheeks",
            "Fine Lines": lambda: "Early fine lines on forehead / eye area",
            "Texture": lambda: "Slightly uneven or rough skin texture",
            "Hydration": lambda: "Signs of dryness / low hydration",
        }
        out = []
        for cat in config.CATEGORIES:
            sc = scores[cat]
            if sc >= 80:
                continue
            out.append({"name": cat, "text": texts[cat]() + ".", "severity": severity(sc), "score": sc})
        return sorted(out, key=lambda c: c["score"])

    @staticmethod
    def _zone_table(dets, zones, m) -> list[dict]:
        rows = []
        zm = (m or {}).get("zones", {})
        for name in ZONES:
            zmask = zones.get(name)
            if zmask is None or not zmask.any():
                continue
            acne = sum(1 for d in dets if d["category"] == "Acne"
                       and zmask[min(zmask.shape[0] - 1, (d["box"][1] + d["box"][3]) // 2),
                                 min(zmask.shape[1] - 1, (d["box"][0] + d["box"][2]) // 2)])
            z = zm.get(name) or {}
            rows.append({
                "zone": name, "acne": acne,
                "redness": round(z.get("redness_pct", 0.0), 1), "spots": round(z.get("spots_pct", 0.0), 1),
                "pores": round(z.get("pore_pct", 0.0), 1), "lines": round(z.get("lines_pct", 0.0), 1),
                "shine": round(z.get("shine_pct", 0.0), 1),
            })
        for r in rows:  # dominant concern per zone (drives the overview tint)
            sev = {"Acne": r["acne"] * 0.6 + r["redness"] / 6.0, "Pigmentation": r["spots"] / 1.2,
                   "Pores": r["pores"] / 3.0, "Fine Lines": r["lines"] / 5.0}
            top = max(sev, key=sev.get)
            r["focus"] = top if sev[top] >= 1.0 else None
            r["level"] = "High" if sev[top] >= 3 else "Medium" if sev[top] >= 1 else "Low"
        return rows

    @staticmethod
    def _profile(res, m) -> dict:
        p = {"Skin Type": res["skin_type"], "Skin Age": f"{res['skin_age']} yrs"}
        if m:
            p.update({
                "Skin Tone": m["tone"],
                "Oiliness (shine)": f"{m['shine_pct']:.1f}%",
                "Redness": f"{m['redness_pct']:.1f}%",
                "Tone Evenness": f"{m['evenness']:.0f}/100",
                "Brightness": f"{m['brightness']:.0f}/100",
                "Dark Marks": str(m["spot_count"]),
            })
        p["Acne Spots"] = str(sum(1 for d in res["detections"] if d["category"] == "Acne"))
        return p

    @staticmethod
    def _insights(res) -> list[str]:
        out = []
        sc = res["scores"]
        worst = sorted(sc.items(), key=lambda kv: kv[1])[:2]
        best = max(sc.items(), key=lambda kv: kv[1])
        out.append(f"Your overall skin score is {res['overall']}/100 ({score_label(res['overall'])}); "
                   f"estimated skin age {res['skin_age']}.")
        if worst[0][1] < 80:
            out.append(f"Main focus: {worst[0][0]} ({worst[0][1]}/100)"
                       + (f" and {worst[1][0]} ({worst[1][1]}/100)." if worst[1][1] < 80 else "."))
        out.append(f"Strongest area: {best[0]} ({best[1]}/100).")
        zs = [z for z in res["zones"] if z["focus"]]
        if zs:
            top = max(zs, key=lambda z: z["acne"] + z["redness"] / 4 + z["spots"] / 2)
            out.append(f"Most affected zone: {top['zone']} ({top['focus']}).")
        out.append(f"Skin type looks {res['skin_type'].lower()}.")
        n = sum(1 for d in res["detections"] if d["category"] == "Acne")
        if n:
            out.append(f"{n} acne region(s) were located and segmented.")
        return out

    # ------------------------------------------------------------ aggregation
    def aggregate(self, results: list[dict]) -> dict:
        """Average several frame results (video) into one representative result."""
        keys = config.CATEGORIES
        mean = {k: float(np.mean([r["scores"][k] for r in results])) for k in keys}
        mean_scores = {k: int(round(v)) for k, v in mean.items()}
        overall = self._overall(mean_scores)
        rep = min(results, key=lambda r: abs(r["overall"] - overall))
        out = dict(rep)
        out["scores"] = mean_scores
        out["overall"] = overall
        out["skin_age"] = self._skin_age(out["scores"])
        types = [r["skin_type"] for r in results]
        out["skin_type"] = max(set(types), key=types.count)
        zones = rep.get("_zone_masks") or {}
        self._finalize(out, zones, 1.0)
        out["frames_used"] = len(results)
        return out

    # ----------------------------------------------------------------- drawing
    @staticmethod
    def draw_boxes(bgr, face_box, dets):
        img = bgr.copy()
        x1, y1, x2, y2 = face_box
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 200, 40), 2)
        for d in dets:
            col = CAT_BGR.get(d["category"], (0, 255, 0))
            bx1, by1, bx2, by2 = d["box"]
            cv2.rectangle(img, (bx1, by1), (bx2, by2), col, 2)
            cv2.putText(img, f'{d["category"]} {d["conf"]:.2f}', (bx1, max(12, by1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        return img

    @staticmethod
    def draw_segmentation(bgr, face_box, dets, masks, alpha=0.55):
        """Coloured masks (MobileSAM) at the exact bounding-box locations."""
        overlay = bgr.copy()
        for d, m in zip(dets, masks):
            overlay[m] = CAT_BGR.get(d["category"], (0, 255, 0))
        img = cv2.addWeighted(overlay, alpha, bgr, 1 - alpha, 0)
        for d, m in zip(dets, masks):
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, CAT_BGR.get(d["category"], (0, 255, 0)), 1, cv2.LINE_AA)
        return img

    @staticmethod
    def draw_overview(bgr, face_box, dets, masks, zones, zone_rows):
        """Zone tints (dominant concern per face zone) + SAM masks, like the dashboard mock-up."""
        img = bgr.copy()
        tint = bgr.copy()
        for row in zone_rows:
            if row.get("focus") and zones.get(row["zone"]) is not None:
                tint[zones[row["zone"]]] = CAT_BGR[row["focus"]]
        img = cv2.addWeighted(tint, 0.28, img, 0.72, 0)
        for d, m in zip(dets, masks):
            img[m] = (0.4 * img[m] + 0.6 * np.array(CAT_BGR.get(d["category"], (0, 255, 0)))).astype(np.uint8)
        for d, m in zip(dets, masks):
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    @staticmethod
    def split_view(bgr, right, face_box):
        """Left half = original, right half = analysis overlay."""
        x1, y1, x2, y2 = face_box
        mid = (x1 + x2) // 2
        out = bgr.copy()
        out[:, mid:] = right[:, mid:]
        cv2.line(out, (mid, y1), (mid, y2), (255, 255, 255), 2)
        return out
