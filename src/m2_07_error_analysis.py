"""Milestone 2, step 7: description of the finished TEST results and of the trimap quality, for the report text.

Runs after the TEST evaluations and changes no setting. Classifiers: exact McNemar tests between the tuned network
and the others, accuracy on cats and dogs, the most confused breeds. Trimaps: how often the pet region consists of
several separate parts, which stretches the box taken from the mask's extent.

Writes results/logs/m2_error_analysis.json and results/tables/m2_trimap_quality.csv.
"""
from math import comb

import cv2
import numpy as np
import pandas as pd

from pets import config as C
from pets.data import load_masks, load_split
from pets.features import dictionary
from pets.utils import load_json, save_json


def mcnemar(a_right: np.ndarray, b_right: np.ndarray) -> dict:
    """Exact two-sided McNemar test on the images that exactly one of the two classifiers gets right."""
    only_a, only_b = int((a_right & ~b_right).sum()), int((~a_right & b_right).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return {"only_first": only_a, "only_second": only_b, "p": p}


def trimap_quality(split: str) -> dict:
    """Share of trimaps (256 px) whose pet + border region has several parts, and how much those parts stretch the
    box: area of the largest part's box divided by the area of the whole region's box."""
    ratios, parts, empty = [], [], 0
    for m in load_masks(split, C.SEG_SIZE):
        fg = (m > 0).astype(np.uint8)
        if not fg.any():
            empty += 1
            continue
        n, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        big = stats[1:][np.argmax(stats[1:, cv2.CC_STAT_AREA])]
        ys, xs = np.where(fg)
        ratios.append(big[cv2.CC_STAT_WIDTH] * big[cv2.CC_STAT_HEIGHT] / ((np.ptp(xs) + 1) * (np.ptp(ys) + 1)))
        parts.append(n - 1)
    ratios, parts = np.array(ratios), np.array(parts)
    return {"split": split, "images": len(parts), "empty": empty, "several_parts": float((parts > 1).mean()),
            "box_stretched": float((ratios < 0.95).mean()), "mean_box_ratio": float(ratios.mean())}


if __name__ == "__main__":
    names = dictionary()["class_names"]
    tuned = load_json(C.LOGS_DIR / "m2_stage2_choice.json")["model"] + "_tuned"
    p = pd.read_csv(C.TABLES_DIR / "m2_test_predictions.csv")
    cat = (load_split("test").species == "cat").to_numpy()
    right = {c: (p[c] == p.label).to_numpy() for c in p.columns if c not in ("image_id", "label")}
    cm = np.zeros((C.N_CLASSES, C.N_CLASSES), int)
    np.add.at(cm, (p.label, p[tuned]), 1)
    wrong = cm - np.diag(np.diag(cm))
    pairs = np.triu(wrong + wrong.T)
    top = [divmod(int(i), C.N_CLASSES) for i in np.argsort(-pairs, axis=None, kind="stable")[:6]]
    species = dict(zip(p.label, cat))
    nets = [right[m] for m in C.M2_CLASSIFIERS]
    save_json({
        "tuned_versus": {c: mcnemar(right[tuned], r) for c, r in right.items() if c != tuned},
        "step1_networks": {f"{a}|{b}": mcnemar(right[a], right[b]) for i, a in enumerate(C.M2_CLASSIFIERS)
                           for b in C.M2_CLASSIFIERS[i + 1:]},
        "errors": {c: int((~r).sum()) for c, r in right.items()},
        "species_accuracy": {c: {"cat": float(r[cat].mean()), "dog": float(r[~cat].mean())} for c, r in right.items()},
        "recall": {n: float(v) for n, v in zip(names, np.diag(cm) / cm.sum(1))},
        "confused_pairs": [[names[a], names[b], int(pairs[a, b])] for a, b in top],
        "cat_dog_errors": int(sum(species[a] != species[b] for a, b in zip(p.label, p[tuned]))),
        "wrong_in_all_networks": int((~np.logical_or.reduce(nets + [right[tuned]])).sum()),
    }, C.LOGS_DIR / "m2_error_analysis.json")
    q = pd.DataFrame([trimap_quality(s) for s in C.SPLITS])
    q.to_csv(C.TABLES_DIR / "m2_trimap_quality.csv", index=False)
    print(q.to_string(index=False))
