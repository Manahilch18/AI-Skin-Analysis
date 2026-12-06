"""Run:  python inspect_models.py
Prints what is inside each model file so class names / formats can be set correctly."""
from pathlib import Path

import config


def main():
    p = config.SKIN_SIGNALS_PATH
    print("== skin_signals_best.pt ==", p, "exists:", p.exists())
    if p.exists():
        import torch
        try:
            ck = torch.load(str(p), map_location="cpu", weights_only=False)
        except Exception as e:
            print("torch.load failed:", repr(e)[:300])
            ck = None
        if ck is not None:
            print("type:", type(ck))
            if isinstance(ck, dict):
                for k, v in list(ck.items())[:25]:
                    print(f"  {k!r}: {type(v).__name__}", (tuple(v.shape) if hasattr(v, "shape") else ""))
                head = [k for k in ck if not str(k).startswith("backbone.")]
                print("\n  --- keys NOT in backbone (the classifier head) ---")
                for k in head:
                    v = ck[k]
                    print(f"  {k!r}", (tuple(v.shape) if hasattr(v, "shape") else type(v).__name__))
                for key in ("names", "classes", "class_names", "labels"):
                    if key in ck:
                        print("  class names ->", ck[key])
            else:
                print(str(ck)[:1500])

    p = config.FACIAL_H5_PATH
    print("\n== finetuned_best.h5 ==", p, "exists:", p.exists())
    if p.exists():
        import tensorflow as tf
        m = tf.keras.models.load_model(str(p), compile=False)
        print("input:", m.input_shape, "output:", m.output_shape)

    p = config.ACNE_ONNX_PATH
    print("\n== acne_detector.onnx ==", p, "exists:", p.exists())
    if p.exists():
        import onnxruntime as ort
        s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        print("inputs:", [(i.name, i.shape) for i in s.get_inputs()])
        print("outputs:", [(o.name, o.shape) for o in s.get_outputs()])
        print("metadata:", s.get_modelmeta().custom_metadata_map)

    for d in (config.FACE_PARSING_DIR, config.SKIN_TYPE_DIR):
        print("\n==", d.name, "==", d, "exists:", d.exists())
        cfg = d / "config.json"
        if cfg.exists():
            import json
            c = json.loads(cfg.read_text())
            print("id2label:", c.get("id2label"))


if __name__ == "__main__":
    main()
