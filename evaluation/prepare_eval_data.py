#!/usr/bin/env python3
"""
Builds the eval_data/ folder for evaluate.py from Roboflow downloads.

It understands three Roboflow export types and finds them by their structure:
  YOLOv8 detection   data.yaml + <split>/images + <split>/labels
  Folder             <split>/<class>/*.jpg                       (classification)
  Multiclass (CSV)   <split>/_classes.csv + images in <split>/

Only the test split is used. If a dataset has no test split, valid is used.

What goes where:
  acne/images + acne/labels  boxes from YOLO datasets (classes that look like acne).
  skin_type/<dry|normal|oily>  from Folder datasets whose class names match.
  conditions/<label>         image-level labels guessed from class names (YOLO and CSV datasets).
                             Only images that show ONE kind of problem are used.

Run from the project root:
  python evaluation/prepare_eval_data.py --src "C:/path/to/datasets" --out eval_data
Add --dry-run to only print what it found.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
import tempfile
from pathlib import Path

IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

ACNE_WORDS = ("acne", "pimple", "pustule", "papule", "comedone", "blackhead", "whitehead", "nodule", "cyst", "zit")
CONDITION_RULES = [  # (label used by evaluate.py, words that suggest it)
    ("Acne", ACNE_WORDS),
    ("Dry Skin", ("dry", "dryness", "flak")),
    ("Oily Skin", ("oily", "oil", "greasy", "shine")),
    ("Dark Spots", ("dark", "spot", "pigment", "melasma", "freckle", "blemish")),
    ("Wrinkles", ("wrinkle", "fine line", "crow")),
]
SKIN_TYPES = [("dry", ("dry",)), ("normal", ("normal",)), ("oily", ("oily", "oil"))]


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).strip()


def has_word(name, words):
    n = norm(name)
    return any(w in n for w in words)


def condition_for(name):
    hits = [lab for lab, words in CONDITION_RULES if has_word(name, words)]
    return hits[0] if len(hits) == 1 else None  # ambiguous or unknown names are not used


def skin_type_for(name):
    n = norm(name)
    for lab, words in SKIN_TYPES:
        if any(re.search(rf"\b{w}\b", n) for w in words):
            return lab
    return None


def images_in(d: Path):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG) if d.is_dir() else []


def pick_split(root: Path):
    for s in ("test", "valid", "val", "train"):
        if (root / s).is_dir():
            return s
    return None


def read_names(yaml_path: Path):
    text = yaml_path.read_text(encoding="utf-8", errors="replace")
    try:
        import yaml
        names = yaml.safe_load(text).get("names")
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=int)]
        return [str(n) for n in names]
    except Exception:
        m = re.search(r"names:\s*\[(.*?)\]", text, re.S)
        if m:
            return [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
        found = re.findall(r"^\s+(\d+):\s*(.+)$", text, re.M)
        return [n.strip().strip("'\"") for _, n in sorted(found, key=lambda t: int(t[0]))]


def kind_of(d: Path):
    if (d / "data.yaml").exists():
        return "yolo"
    for s in ("test", "valid", "val", "train"):
        sd = d / s
        if (sd / "_classes.csv").exists():
            return "multiclass"
        if sd.is_dir() and any(c.is_dir() and images_in(c) for c in sd.iterdir()) and not (sd / "images").exists():
            return "folder"
    return None


def find_datasets(src: Path):
    """Find dataset roots recursively, without searching inside a detected dataset."""
    found = []
    pending = [src]
    visited = set()
    while pending:
        d = pending.pop()
        resolved = d.resolve()
        if resolved in visited:
            continue
        visited.add(resolved)

        kind = kind_of(d)
        if kind is not None:
            found.append((d, kind))
            continue

        pending.extend(
            sorted((p for p in d.iterdir() if p.is_dir()), reverse=True)
        )
    return sorted(found, key=lambda item: str(item[0]).lower())


def read_boxes(label_file: Path):
    """Returns a list of (class_id, cx, cy, w, h). Polygon labels are turned into their bounding box."""
    out = []
    if not label_file.exists():
        return out
    for line in label_file.read_text().splitlines():
        v = line.split()
        if len(v) == 5:
            c, cx, cy, w, h = int(float(v[0])), *map(float, v[1:])
        elif len(v) > 5 and len(v) % 2 == 1:
            xs, ys = list(map(float, v[1::2])), list(map(float, v[2::2]))
            c = int(float(v[0]))
            cx, cy, w, h = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)
        else:
            continue
        out.append((c, cx, cy, w, h))
    return out


def tag(d: Path):
    return re.sub(r"[^A-Za-z0-9]+", "_", d.name.split(".v")[0]).strip("_")[:30]


def copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def handle_yolo(d: Path, out: Path, dry, stats, notes):
    names = read_names(d / "data.yaml")
    split = pick_split(d)
    if split is None:
        notes.append(f"{d.name}: no split folder found")
        return
    notes.append(f"{d.name}: YOLO detection, split '{split}', classes {names}")
    acne_ids = {i for i, n in enumerate(names) if has_word(n, ACNE_WORDS)}
    if not acne_ids and "acne" in d.name.lower():
        acne_ids = set(range(len(names)))
        notes.append(f"  no class name looks like acne, so ALL classes of this acne dataset are treated as acne")
    elif not acne_ids:
        notes.append(f"  no acne-like class here, so this dataset is not used for the acne detector")
    cond_of = {i: condition_for(n) for i, n in enumerate(names)}
    t = tag(d)
    for img in images_in(d / split / "images"):
        boxes = read_boxes(d / split / "labels" / (img.stem + ".txt"))
        if acne_ids:
            kept = [b for b in boxes if b[0] in acne_ids]
            stats["acne_images"] += 1
            stats["acne_boxes"] += len(kept)
            if not dry:
                copy(img, out / "acne" / "images" / f"{t}_{img.name}")
                (out / "acne" / "labels").mkdir(parents=True, exist_ok=True)
                (out / "acne" / "labels" / f"{t}_{img.stem}.txt").write_text(
                    "\n".join(f"0 {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in kept))
        conds = {cond_of.get(b[0]) for b in boxes}
        if len(conds) == 1 and None not in conds:
            lab = conds.pop()
            stats[f"cond_{lab}"] += 1
            if not dry:
                copy(img, out / "conditions" / lab / f"{t}_{img.name}")


def handle_folder(d: Path, out: Path, dry, stats, notes):
    split = next((s for s in ("test", "valid", "val", "train") if (d / s).is_dir()
                  and any(c.is_dir() and images_in(c) for c in (d / s).iterdir())), None)
    if split is None:
        notes.append(f"{d.name}: no class folders with images")
        return
    classes = [c for c in sorted((d / split).iterdir()) if c.is_dir()]
    notes.append(f"{d.name}: Folder classification, split '{split}', classes {[c.name for c in classes]}")
    t = tag(d)
    for c in classes:
        lab = skin_type_for(c.name)
        if lab is None:
            notes.append(f"  class '{c.name}' is not dry, normal or oily, so it is skipped")
            continue
        for img in images_in(c):
            stats[f"type_{lab}"] += 1
            if not dry:
                copy(img, out / "skin_type" / lab / f"{t}_{img.name}")


def handle_multiclass(d: Path, out: Path, dry, stats, notes):
    split = pick_split(d)
    csv_path = d / split / "_classes.csv" if split else None
    if not csv_path or not csv_path.exists():
        notes.append(f"{d.name}: _classes.csv not found")
        return
    rows = list(csv.reader(open(csv_path, newline="", encoding="utf-8-sig")))
    header = [h.strip() for h in rows[0]]
    cols = header[1:]
    notes.append(f"{d.name}: Multiclass CSV, split '{split}', classes {cols}")
    mapped = {c: condition_for(c) for c in cols}
    if not any(mapped.values()):
        notes.append("  none of these class names clearly match Acne, Dry Skin, Oily Skin, Dark Spots or Wrinkles, so it is skipped")
        return
    for c, lab in mapped.items():
        if lab is None:
            notes.append(f"  class '{c}' does not match a condition, images with it are skipped")
    t = tag(d)
    for r in rows[1:]:
        flags = [c for c, v in zip(cols, r[1:]) if v.strip() in ("1", "1.0")]
        labs = {mapped.get(c) for c in flags}
        if len(flags) >= 1 and len(labs) == 1 and None not in labs:
            lab = labs.pop()
            src = d / split / r[0].strip()
            if src.exists():
                stats[f"cond_{lab}"] += 1
                if not dry:
                    copy(src, out / "conditions" / lab / f"{t}_{src.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder that contains the downloaded dataset folders")
    ap.add_argument("--out", default="eval_data")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if not src.is_dir():
        sys.exit(f"Folder not found: {src}")
    from collections import Counter
    stats, notes = Counter(), []
    datasets = find_datasets(src)
    found = len(datasets)
    for d, k in datasets:
        {"yolo": handle_yolo, "folder": handle_folder, "multiclass": handle_multiclass}[k](d, out, a.dry_run, stats, notes)
    print("\n".join(notes))
    print("\nSummary" + (" (dry run, nothing copied)" if a.dry_run else f" (written to {out})"))
    if found == 0:
        print("No datasets found. Point --src at the folder that CONTAINS the dataset folders.")
        return
    print(f"  acne detector : {stats['acne_images']} images, {stats['acne_boxes']} boxes")
    print("  skin type     : " + ", ".join(f"{n} {stats[f'type_{n}']}" for n, _ in SKIN_TYPES))
    print("  conditions    : " + ", ".join(f"{lab} {stats[f'cond_{lab}']}" for lab, _ in CONDITION_RULES))
    print("\nA class with 0 or under about 30 images gives weak numbers. Image-level condition labels are guessed from box or class names, so treat them as approximate.")


if __name__ == "__main__":
    main()
