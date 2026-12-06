"""skin_signals_best.pt loader.

Supported file formats
  * raw state_dict of a timm backbone + custom head   (keys like 'backbone.conv_stem.weight', 'head.1.weight')
    -> the timm architecture (efficientnet_b0 / b1 / b2 ...) is detected automatically and the head is
       rebuilt from its weight shapes
  * TorchScript file, or a fully pickled nn.Module / {'model': nn.Module} checkpoint
  * Ultralytics YOLO detector (gives bounding boxes)

Why the old "yolo: references types outside the supported Ultralytics checkpoint format" error appeared:
the file is a plain state_dict, not an Ultralytics checkpoint, so that message is expected and harmless.
"""
from __future__ import annotations

import cv2
import numpy as np

import config
from src import labels

ARCH_CANDIDATES = [
    "efficientnet_b0", "efficientnet_b1", "efficientnet_b2", "efficientnet_b3",
    "tf_efficientnet_b0", "tf_efficientnet_b1", "efficientnet_es", "efficientnetv2_rw_t",
    "mobilenetv3_large_100", "mobilenetv3_small_100", "resnet18", "resnet34", "resnet50",
]


def _device():
    try:
        import torch
        return "cuda" if (config.DEVICE != "cpu" and torch.cuda.is_available()) else "cpu"
    except Exception:
        return "cpu"


def _is_state_dict(obj) -> bool:
    return isinstance(obj, dict) and len(obj) > 0 and all(hasattr(v, "shape") for v in obj.values())


class SkinSignals:
    def __init__(self, path=config.SKIN_SIGNALS_PATH):
        self.mode = None
        self.names: dict[int, str] = {}
        self.arch = None
        self.device = _device()
        self.n_out = 0

        sd, meta = self._peek(path)
        if sd is not None:                       # plain weights file -> go straight to the torch path
            self._finish_torch(self._model_from_state_dict(sd), meta)
            return
        errors = []
        try:
            self._load_yolo(path)
            return
        except Exception as e:
            errors.append(f"yolo: {str(e).splitlines()[0][:120]}")
        try:
            self._load_torch(path)
        except Exception as e:
            errors.append(f"torch: {e}")
            raise RuntimeError(" | ".join(errors))

    # ----------------------------------------------------------------- peek
    @staticmethod
    def _peek(path):
        """Return (state_dict, meta) if the file is a weights-only file, else (None, {})."""
        import torch

        try:
            ck = torch.load(str(path), map_location="cpu", weights_only=False)
        except Exception:
            return None, {}
        if _is_state_dict(ck):
            return ck, {}
        if isinstance(ck, dict):
            for key in ("model_state_dict", "state_dict", "model_state", "model", "net", "weights"):
                v = ck.get(key)
                if _is_state_dict(v):
                    return v, ck
        return None, {}

    # ------------------------------------------------------------------ yolo
    def _load_yolo(self, path):
        from ultralytics import YOLO

        self.model = YOLO(str(path))
        self.names = dict(self.model.names)
        self.mode = "yolo"

    # ----------------------------------------------------------- full torch
    def _load_torch(self, path):
        import torch

        meta = {}
        try:
            obj = torch.jit.load(str(path), map_location="cpu")
        except Exception:
            ck = torch.load(str(path), map_location="cpu", weights_only=False)
            obj = ck if isinstance(ck, torch.nn.Module) else None
            if obj is None and isinstance(ck, dict):
                meta = ck
                for key in ("model", "ema", "net", "module"):
                    if isinstance(ck.get(key), torch.nn.Module):
                        obj = ck[key]
                        break
            if obj is None:
                raise RuntimeError(f"unsupported checkpoint content: {type(ck).__name__}")
        self._finish_torch(obj, meta)

    # -------------------------------------------- state_dict -> nn.Module
    def _model_from_state_dict(self, sd):
        import importlib

        try:
            timm = importlib.import_module("timm")
        except ModuleNotFoundError as exc:
            raise RuntimeError("timm is required to load this model; install it with 'pip install timm'") from exc

        import torch
        import torch.nn as nn

        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        bb = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
        rest = {k: v for k, v in sd.items() if not k.startswith("backbone.")}

        if not bb:  # the whole file is one timm model (classifier included)
            bb, rest = {}, sd
            archs = [config.SIGNALS_ARCH] if config.SIGNALS_ARCH else ARCH_CANDIDATES
            last = [k for k in sd if k.endswith("weight") and sd[k].ndim == 2][-1]
            for arch in archs:
                try:
                    net = timm.create_model(arch, pretrained=False, num_classes=sd[last].shape[0])
                    r = net.load_state_dict(sd, strict=False)
                    if not r.missing_keys:
                        self.arch = arch
                        return net
                except Exception:
                    continue
            raise RuntimeError("could not match the weights to a timm architecture; set SIGNALS_ARCH in config.py")

        # ---- backbone: find the timm architecture whose keys match exactly
        backbone, errs = None, []
        for arch in ([config.SIGNALS_ARCH] if config.SIGNALS_ARCH else ARCH_CANDIDATES):
            try:
                m = timm.create_model(arch, pretrained=False, num_classes=0)
                r = m.load_state_dict(bb, strict=False)
                bad = [k for k in r.unexpected_keys if not k.startswith(("classifier", "fc."))]
                if not r.missing_keys and not bad:
                    backbone, self.arch = m, arch
                    break
                errs.append(f"{arch}: missing {len(r.missing_keys)}, unexpected {len(bad)}")
            except Exception as e:
                errs.append(f"{arch}: {str(e)[:60]}")
        if backbone is None:
            raise RuntimeError("backbone does not match any timm architecture (" + "; ".join(errs[:4]) +
                               "). Set SIGNALS_ARCH in config.py.")

        heads = self._build_heads(rest, backbone.num_features)

        class Net(nn.Module):
            def __init__(self, backbone, heads):
                super().__init__()
                self.backbone = backbone
                self.heads = nn.ModuleList(heads)

            def forward(self, x):
                f = self.backbone(x)
                outs = [h(f) for h in self.heads]
                return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)

        return Net(backbone, heads)

    @staticmethod
    def _build_heads(rest: dict, in_features: int):
        """Rebuild head layer(s) from their parameter names/shapes (Linear / BatchNorm1d / LayerNorm)."""
        import torch.nn as nn

        if not rest:
            raise RuntimeError("file has a backbone but no head weights")
        groups: dict[str, dict] = {}
        for k, v in rest.items():
            groups.setdefault(k.split(".")[0], {})[k] = v

        heads = []
        for top, params in groups.items():
            layers: dict[int, dict] = {}
            for k, v in params.items():
                parts = k.split(".")[1:]
                if parts[0] in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                    layers.setdefault(0, {})[parts[0]] = v
                    direct = True
                elif parts[0].isdigit() and len(parts) == 2:
                    layers.setdefault(int(parts[0]), {})[parts[1]] = v
                    direct = False
                else:
                    raise RuntimeError(f"unsupported head layout: {list(rest)[:12]}")
            seq, prev, need_act = [], in_features, False
            for i in range(max(layers) + 1):
                if i not in layers:
                    seq.append(nn.ReLU() if need_act else nn.Identity())  # activation or dropout slot
                    need_act = False
                    continue
                p = layers[i]
                w = p.get("weight")
                if w is not None and w.ndim == 2:
                    lin = nn.Linear(w.shape[1], w.shape[0], bias="bias" in p)
                    lin.load_state_dict({k: v for k, v in p.items() if k in ("weight", "bias")})
                    seq.append(lin)
                    prev, need_act = w.shape[0], True
                elif w is not None and w.ndim == 1 and "running_mean" in p:
                    bn = nn.BatchNorm1d(w.shape[0])
                    bn.load_state_dict(p)
                    seq.append(bn)
                elif w is not None and w.ndim == 1:
                    ln = nn.LayerNorm(w.shape[0])
                    ln.load_state_dict({k: v for k, v in p.items() if k in ("weight", "bias")})
                    seq.append(ln)
                else:
                    raise RuntimeError(f"unsupported head layer {top}.{i}: {list(p)}")
            heads.append(seq[0] if len(seq) == 1 else nn.Sequential(*seq))
        return heads

    # ----------------------------------------------------------- finish up
    def _finish_torch(self, obj, meta):
        import torch

        self.model = obj.float().eval().to(self.device)
        self.mode = "classify"
        names = None
        for key in ("names", "classes", "class_names", "labels", "idx_to_class"):
            if key in meta:
                names = meta[key]
                break
        if isinstance(names, dict):
            self.names = {int(k): str(v) for k, v in names.items()}
        elif isinstance(names, (list, tuple)):
            self.names = {i: str(n) for i, n in enumerate(names)}

        with torch.no_grad():
            out = self.model(torch.zeros(1, 3, config.SIGNALS_INPUT_SIZE, config.SIGNALS_INPUT_SIZE, device=self.device))
        if isinstance(out, (list, tuple)):
            out = out[0]
        if out.ndim != 2:
            raise RuntimeError(f"unexpected output shape {tuple(out.shape)} (expected [1, num_classes])")
        n = out.shape[1]
        override = labels.names_for("signals", [])
        if len(override) == n:
            self.names = {i: v for i, v in enumerate(override)}
        elif len(self.names) != n:
            self.names = {i: f"class_{i}" for i in range(n)}
        self.n_out = n

    # -------------------------------------------------------------- inference
    def detect(self, bgr: np.ndarray, conf: float = config.SIGNALS_CONF):
        """YOLO mode: list of {box, conf, label, category}. Classify mode: []."""
        if self.mode != "yolo" or bgr is None or bgr.size == 0:
            return []
        res = self.model.predict(bgr, conf=conf, verbose=False, device=0 if self.device == "cuda" else "cpu")[0]
        out = []
        if res.boxes is None:
            return out
        for b in res.boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            cid = int(b.cls[0])
            label = str(self.names.get(cid, cid))
            out.append({"box": (x1, y1, x2, y2), "conf": float(b.conf[0]), "label": label,
                        "category": labels.category_for_label(label)})
        return out

    def classify(self, bgr: np.ndarray) -> dict:
        """Classify mode: {label: probability}. YOLO mode: {}."""
        if self.mode != "classify" or bgr is None or bgr.size == 0:
            return {}
        import torch

        sz = config.SIGNALS_INPUT_SIZE
        x = cv2.cvtColor(cv2.resize(bgr, (sz, sz)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if config.SIGNALS_NORMALIZE:
            x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        t = torch.from_numpy(np.transpose(x, (2, 0, 1))[None]).to(self.device)
        with torch.no_grad():
            out = self.model(t)
            if isinstance(out, (list, tuple)):
                out = out[0]
            v = out[0].float().cpu().numpy()
        act = config.SIGNALS_ACTIVATION
        if act == "auto":
            act = "none" if (v.min() >= 0 and v.max() <= 1) else "sigmoid"
        if act == "sigmoid":
            v = 1 / (1 + np.exp(-v))
        elif act == "softmax":
            e = np.exp(v - v.max())
            v = e / e.sum()
        return {self.names.get(i, f"class_{i}"): float(p) for i, p in enumerate(v)}
