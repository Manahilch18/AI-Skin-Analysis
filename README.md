# SKNN - AI Skin Care Analysis

Live webcam / image / video skin analysis with 6 models, dashboard, PDF reports and history.

## Setup
1. `pip install -r requirements.txt`
2. `models/` must contain:
   - `face_parsing/` (HF SegFormer), `skin_type_vit/` (HF ViT)
   - `acne_detector.onnx`, `finetuned_best.h5`, `skin_signals_best.pt`, `mobile_sam.pt`
3. `streamlit run app.py`
4. Settings page -> set the class names of `finetuned_best.h5` / `skin_signals_best.pt` (saved in `models/class_names.json`).

If `skin_signals_best.pt` fails to load, run `python inspect_models.py` and check what it prints.

For Streamlit Community Cloud, `packages.txt` installs the system libraries required by OpenCV.

## Pipeline
face parsing (skin mask, zones) -> acne ONNX + skin_signals + H5 classifier + skin-type ViT
-> MobileSAM segments inside every bounding box -> pixel metrics (redness, spots, pores, texture, lines, shine)
-> scores, skin age, concerns, zone table, AM/PM routine, PDF.
