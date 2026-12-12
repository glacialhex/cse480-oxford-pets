"""Milestone 2, step 8: do stray pieces in the trimaps explain the box AP of Mask R-CNN?

Scores the chosen, already evaluated Mask R-CNN separately on the images whose pet region is one connected piece and
on those where it has several pieces, on VAL and TEST. Description only: no setting depends on it.

Writes results/tables/m2_box_noise.csv.
"""
import cv2
import numpy as np
import pandas as pd
import torch

from m2_04_semantic import seg_data
from pets import config as C
from pets.segment import build_instance, instance_ap, predict_instance
from pets.trials import device
from pets.utils import load_json

if __name__ == "__main__":
    dev = device()
    data = seg_data(dev, splits=("val", "test"))
    trial = load_json(C.LOGS_DIR / "m2_instance_choice.json")["best_trial"]
    model = build_instance(pretrained=False)
    model.load_state_dict(torch.load(C.MODELS_DIR / "instance" / f"maskrcnn_t{trial:02d}.pt", map_location="cpu"))
    model = model.to(dev).eval()
    rows = []
    for split, key in (("val", "va"), ("test", "te")):
        M = data["M" + key].cpu().numpy()
        out = predict_instance(model, data["X" + key])
        several = np.array([cv2.connectedComponents((m > 0).astype(np.uint8), connectivity=8)[0] > 2 for m in M])
        for name, keep in (("all", np.ones(len(M), bool)), ("one piece", ~several), ("several pieces", several)):
            idx = np.where(keep)[0]
            rows.append({"split": split, "trimaps": name, "images": len(idx), **instance_ap([out[i] for i in idx], M[idx])})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(C.TABLES_DIR / "m2_box_noise.csv", index=False)
