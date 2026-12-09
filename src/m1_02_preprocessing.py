"""Step 2: preprocessing study (Table 1.1).

One change at a time, descriptor (all handcrafted families) and classifier (1-NN, Euclidean,
TRAIN-standardised) fixed. Stages are run in order; each stage starts from the best
configuration found so far and changes a single step:
  1. resolution     128 (baseline) vs 96 vs 64
  2. filter         none vs 3x3 mean vs Gaussian (sigma 1) vs 3x3 median
  3. contrast       none vs histogram equalisation vs contrast stretching
  4. normalisation  off vs per-image intensity normalisation
Only TRAIN and VAL are used. The chosen configuration is written to
results/logs/preprocessing_choice.json.
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from pets import config as C
from pets.data import labels, load_images
from pets.descriptors import FAMILIES
from pets.extract import extract_handcrafted
from pets.knn import KNNClassifier
from pets.metrics import accuracy
from pets.preprocess import PreprocConfig
from pets.utils import save_json

STAGES = [
    ("resolution", "resolution", [128, 96, 64]),
    ("filter", "filter", ["none", "mean", "gaussian", "median"]),
    ("contrast", "contrast", ["none", "histeq", "stretch"]),
    ("normalisation", "normalise", [False, True]),
]


def evaluate(cfg: PreprocConfig, cache: dict) -> dict:
    key = tuple(cfg.as_dict().values())
    if key in cache:
        return cache[key]
    tr_imgs = load_images("train", cfg.resolution)
    va_imgs = load_images("val", cfg.resolution)
    ftr, st_tr = extract_handcrafted(tr_imgs, cfg)
    fva, _ = extract_handcrafted(va_imgs, cfg)
    Xtr = np.hstack([ftr[f] for f in FAMILIES])
    Xva = np.hstack([fva[f] for f in FAMILIES])
    ytr, yva = labels("train"), labels("val")
    pred = KNNClassifier(1, "euclidean").fit(Xtr, ytr).predict(Xva)
    res = {"val_acc_1nn": accuracy(yva, pred), "n_features": Xtr.shape[1],
           "time_per_image_ms": 1000 * st_tr["time_per_image_s"],
           "preprocess_ms": 1000 * st_tr["preprocess_per_image_s"]}
    # per-family 1-NN accuracy shows *which* features a step helps or hurts
    for f in FAMILIES:
        p = KNNClassifier(1, "euclidean").fit(ftr[f], ytr).predict(fva[f])
        res[f"val_acc_{f}"] = accuracy(yva, p)
    cache[key] = res
    return res


if __name__ == "__main__":
    C.ensure_dirs()
    cache: dict = {}
    best = PreprocConfig()  # 128 px, no filter, no contrast change, no normalisation
    rows = []
    for stage, field, options in STAGES:
        scores = []
        for opt in options:
            cfg = replace(best, **{field: opt})
            res = evaluate(cfg, cache)
            is_ref = opt == getattr(best, field)
            rows.append({"stage": stage, "change": f"{field}={opt}", "config": cfg.label(),
                         "is_reference": is_ref, **res})
            scores.append((res["val_acc_1nn"], -options.index(opt), opt))
            print(f"[{stage}] {cfg.label():60s} VAL 1-NN acc={res['val_acc_1nn']:.4f} "
                  f"d={res['n_features']} t={res['time_per_image_ms']:.1f} ms")
        # highest VAL accuracy; ties go to the earlier (simpler / reference) option
        chosen = max(scores)[2]
        best = replace(best, **{field: chosen})
        for r in rows:
            if r["stage"] == stage:
                r["chosen"] = r["change"] == f"{field}={chosen}"
        print(f"  -> chosen {field}={chosen}")

    df = pd.DataFrame(rows)
    df.to_csv(C.TABLES_DIR / "table_1_1_preprocessing.csv", index=False)
    save_json({"chosen": best.as_dict(), "label": best.label(), "description": best.describe()},
              C.LOGS_DIR / "preprocessing_choice.json")
    print("FINAL:", best.describe())
