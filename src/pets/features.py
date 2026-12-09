"""Feature matrices in features/ and the column dictionary (feature_dictionary.json)."""
from __future__ import annotations

import numpy as np

from . import config as C
from .descriptors import FAMILIES
from .utils import load_json

METHODS = ("handcrafted", "backbone", "bovw", "all")

# The nine feature sets of Table 1.2 -> (matrix file, column selector inside that matrix)
FEATURE_SETS = ("colour", "lbp", "glcm", "hog", "hog_pooled", "handcrafted", "backbone", "bovw", "all")
FEATURE_SET_LABELS = {
    "colour": "Colour", "lbp": "LBP", "glcm": "GLCM", "hog": "HOG", "hog_pooled": "Pooled HOG",
    "handcrafted": "All handcrafted", "backbone": "Backbone (Swin-T)", "bovw": "BoVW (SIFT)", "all": "ALL",
}


def load_matrix(method: str, split: str) -> np.ndarray:
    return np.load(C.FEATURES_DIR / f"{method}_{split}.npy")


def load_labels(split: str) -> np.ndarray:
    return np.load(C.FEATURES_DIR / f"y_{split}.npy")


def dictionary() -> dict:
    return load_json(C.FEATURES_DIR / "feature_dictionary.json")


def load_feature_set(name: str, split: str, fdict: dict | None = None) -> np.ndarray:
    """Columns of one Table 1.2 feature set, taken from the cached matrices."""
    if name in ("handcrafted", "backbone", "bovw", "all"):
        return load_matrix(name, split)
    assert name in FAMILIES, name
    fdict = fdict or dictionary()
    lo, hi = fdict["families"][name]["handcrafted_columns"]
    return load_matrix("handcrafted", split)[:, lo:hi]
