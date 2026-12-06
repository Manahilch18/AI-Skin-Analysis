"""Central configuration for SKNN - AI Skin Analysis."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "database" / "history.db"
REPORTS_DIR = BASE_DIR / "reports"

# ---- Model files (copy your files into /models) ----
MOBILE_SAM_PATH = MODELS_DIR / "mobile_sam.pt"
ACNE_ONNX_PATH = MODELS_DIR / "acne_detector.onnx"
FACIAL_H5_PATH = MODELS_DIR / "finetuned_best.h5"
SKIN_SIGNALS_PATH = MODELS_DIR / "skin_signals_best.pt"
FACE_PARSING_DIR = MODELS_DIR / "face_parsing"      # HF SegFormer folder (config.json + model.safetensors)
SKIN_TYPE_DIR = MODELS_DIR / "skin_type_vit"        # HF ViT folder
LABELS_JSON = MODELS_DIR / "class_names.json"       # written by the Settings page (overrides names below)

# ---- Class names: EDIT these to match how YOU trained your models ----
# acne_detector.onnx (YOLO-style detector). Output classes:
ACNE_CLASSES = ["acne"]
ACNE_INPUT_SIZE = 640
ACNE_CONF = 0.25
ACNE_IOU = 0.45

# finetuned_best.h5 (Keras image classifier). Order must match training.
FACIAL_CLASSES = ["acne", "dark_spots", "wrinkles", "dry", "oily", "normal"]
FACIAL_INPUT_SIZE = (224, 224)

# skin_signals_best.pt (Ultralytics YOLO). Class names are read from the
# model itself; this map just groups them into dashboard categories.
SIGNAL_CATEGORY_MAP = {
    "acne": "Acne",
    "pimple": "Acne",
    "pigmentation": "Pigmentation",
    "dark_spot": "Pigmentation",
    "dark_spots": "Pigmentation",
    "melasma": "Pigmentation",
    "pore": "Pores",
    "pores": "Pores",
    "enlarged_pore": "Pores",
    "wrinkle": "Fine Lines",
    "wrinkles": "Fine Lines",
    "fine_line": "Fine Lines",
    "fine_lines": "Fine Lines",
    "redness": "Texture",
    "texture": "Texture",
    "bump": "Texture",
    "dryness": "Hydration",
    "dry": "Hydration",
}
SIGNALS_CONF = 0.25

# ---- Dashboard categories (order = display order) ----
CATEGORIES = ["Acne", "Pigmentation", "Hydration", "Pores", "Texture", "Fine Lines"]

CATEGORY_COLORS = {
    "Acne": "#EF4444",
    "Pigmentation": "#F59E0B",
    "Hydration": "#2563EB",
    "Pores": "#14B8A6",
    "Texture": "#8B5CF6",
    "Fine Lines": "#EC4899",
}

# How strongly each detected area/count lowers a 0-100 score
SCORE_SENSITIVITY = {
    "Acne": {"count": 3.0, "area": 220.0},
    "Pigmentation": {"count": 2.0, "area": 160.0},
    "Pores": {"count": 1.2, "area": 120.0},
    "Texture": {"count": 1.5, "area": 140.0},
    "Fine Lines": {"count": 2.0, "area": 150.0},
    "Hydration": {"count": 2.0, "area": 120.0},
}

# Face-to-skin-age heuristic
BASE_SKIN_AGE = 22

# skin_signals_best.pt when it is NOT an Ultralytics YOLO checkpoint (plain PyTorch classifier)
SIGNALS_INPUT_SIZE = 224
SIGNALS_NORMALIZE = True          # ImageNet mean/std
SIGNALS_ACTIVATION = "auto"       # "auto" | "sigmoid" | "softmax"
SIGNALS_ARCH = None               # e.g. "resnet50" / "efficientnet_b0" if the file only holds a state_dict (needs timm)

MAX_IMAGE_SIDE = 1280             # bigger images are down-scaled before analysis

# ---- Runtime ----
DEVICE = "auto"            # "auto" | "cpu" | "cuda"
LIVE_ANALYSIS_EVERY_N = 6  # run heavy models every N-th webcam frame
SAM_ENABLED = True
APP_NAME = "SKNN"
APP_TAGLINE = "AI Skin Analysis"
DISCLAIMER = "This analysis is AI generated and not a substitute for professional medical advice."
