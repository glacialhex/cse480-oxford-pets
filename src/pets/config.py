"""Project-wide paths, seeds and fixed settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
ANNOT_DIR = DATA_DIR / "annotations"
CACHE_DIR = DATA_DIR / "cache"
SPLITS_DIR = ROOT / "splits"
FEATURES_DIR = ROOT / "features"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
LOGS_DIR = RESULTS_DIR / "logs"

SEED = 42
VAL_FRACTION = 0.2
N_CLASSES = 37

# Resolutions compared in the preprocessing study, plus the network input size.
HANDCRAFTED_RESOLUTIONS = (128, 96, 64)
NETWORK_RESOLUTION = 224
ALL_RESOLUTIONS = (224, 128, 96, 64)

SPLITS = ("train", "val", "test")

# K-NN grid (Milestone 1, section 7) and mRMR sizes (section 6).
KNN_KS = (3, 5, 9, 15)
KNN_DISTANCES = ("euclidean", "cosine")
MRMR_KS = (20, 50, 100)
BOVW_VOCAB_SIZES = (100, 200, 500)
BOVW_MAX_DESC_PER_IMAGE = 200


def ensure_dirs() -> None:
    for d in (CACHE_DIR, SPLITS_DIR, FEATURES_DIR, TABLES_DIR, FIGURES_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
