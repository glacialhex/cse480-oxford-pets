"""Milestone 2, step 6: the only segmentation step that reads TEST masks (Tables 2.2 and 2.3).

Evaluates the chosen semantic and instance models once on TEST, times their inference, and compares the pet
masks of both models on the same TEST images. For the comparison the pet region is pet + border pixels on both
sides (the instance target merges the border): the semantic model's region is every pixel it labels pet or
border, the instance model's region is the union of its detections scoring at least 0.5.

Writes results/tables/table_2_2_semantic.csv, table_2_3_instance.csv, m2_seg_pet_iou_test.csv (per image),
results/logs/m2_segmentation_test.json and results/logs/m2_seg_examples.npz (a few TEST images for the figures).
"""
import time

import numpy as np
import pandas as pd
import torch

from m2_04_semantic import seg_data
from pets import config as C
from pets.segment import (binary_iou, build_instance, build_semantic, instance_ap, instance_pet_masks,
                          predict_instance, predict_semantic, seg_confusion, seg_scores)
from pets.trials import device, keep_awake, load_records, run_info
from pets.utils import load_json, save_json


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def timed(fn, dev, n):
    fn()   # warm-up
    sync(dev)
    t0 = time.perf_counter()
    out = fn()
    sync(dev)
    return out, (time.perf_counter() - t0) / n * 1000


if __name__ == "__main__":
    keep_awake()
    dev = device()
    amp = dev.type == "cuda"
    data = seg_data(dev, splits=("test",))
    Xte, Mte = data["Xte"], data["Mte"].cpu().numpy()
    hardware = run_info().get("gpu", str(dev))
    ids = data["ids"]["test"]   # TEST images with a usable trimap (see seg_data)

    # ---- semantic
    sc = load_json(C.LOGS_DIR / "m2_semantic_choice.json")
    sem = build_semantic(pretrained=False)
    sem.load_state_dict(torch.load(C.MODELS_DIR / "semantic" / f"deeplabv3_t{sc['best_trial']:02d}.pt", map_location="cpu"))
    sem = sem.to(dev).eval()
    sem_pred, sem_ms = timed(lambda: predict_semantic(sem, Xte, amp=amp), dev, len(Xte))
    sem_test = seg_scores(seg_confusion(Mte, sem_pred))
    del sem
    t22 = pd.read_csv(C.TABLES_DIR / "m2_semantic_trials.csv")
    rec = {r["params"]["trial"]: r for r in load_records(C.LOGS_DIR / "m2_semantic")}
    for k, v in sem_test.items():
        t22[f"test_{k}"] = np.where(t22.chosen, v, np.nan)
    t22["ms_per_image"] = np.where(t22.chosen, sem_ms, np.nan)
    t22["params_total"] = [rec[t]["params_total"] for t in t22.trial]
    t22["hardware"] = hardware
    t22.to_csv(C.TABLES_DIR / "table_2_2_semantic.csv", index=False)
    print("semantic TEST:", {k: round(v, 4) for k, v in sem_test.items()}, f"{sem_ms:.2f} ms/img", flush=True)

    # ---- instance
    ic = load_json(C.LOGS_DIR / "m2_instance_choice.json")
    torch.backends.cudnn.benchmark = False
    ins = build_instance(pretrained=False)
    ins.load_state_dict(torch.load(C.MODELS_DIR / "instance" / f"maskrcnn_t{ic['best_trial']:02d}.pt", map_location="cpu"))
    ins = ins.to(dev).eval()
    ins_out, ins_ms = timed(lambda: predict_instance(ins, Xte), dev, len(Xte))
    ins_test = instance_ap(ins_out, Mte)
    del ins
    t23 = pd.read_csv(C.TABLES_DIR / "m2_instance_trials.csv")
    rec = {r["params"]["trial"]: r for r in load_records(C.LOGS_DIR / "m2_instance")}
    for k, v in ins_test.items():
        t23[f"test_{k}"] = np.where(t23.chosen, v, np.nan)
    t23["ms_per_image"] = np.where(t23.chosen, ins_ms, np.nan)
    t23["params_total"] = [rec[t]["params_total"] for t in t23.trial]
    t23["hardware"] = hardware
    t23.to_csv(C.TABLES_DIR / "table_2_3_instance.csv", index=False)
    print("instance TEST:", {k: round(v, 4) for k, v in ins_test.items()}, f"{ins_ms:.2f} ms/img", flush=True)

    # ---- pet region: semantic versus instance on the same TEST images
    gt = Mte > 0
    sem_fg = sem_pred > 0
    ins_fg = instance_pet_masks(ins_out)
    rows, tot = [], {"semantic": [0, 0], "instance": [0, 0]}
    for i in range(len(ids)):
        r = {"image_id": ids[i], "detections_kept": int((ins_out[i]["scores"] >= C.INS_SCORE_THRESHOLD).sum())}
        for name, pred in (("semantic", sem_fg[i]), ("instance", ins_fg[i])):
            inter, union = binary_iou(gt[i], pred)
            tot[name][0] += inter
            tot[name][1] += union
            r[f"{name}_iou"] = inter / union if union else 1.0
        rows.append(r)
    per_image = pd.DataFrame(rows)
    per_image.to_csv(C.TABLES_DIR / "m2_seg_pet_iou_test.csv", index=False)
    comparison = {name: {"dataset_iou": t[0] / t[1], "mean_image_iou": float(per_image[f"{name}_iou"].mean()),
                         "median_image_iou": float(per_image[f"{name}_iou"].median())} for name, t in tot.items()}
    comparison["images_without_detection"] = int((per_image.detections_kept == 0).sum())
    comparison["semantic_wins"] = int((per_image.semantic_iou > per_image.instance_iou).sum())

    # examples for the figures: best, median and worst instance IoU, and the largest gaps either way
    d = per_image.instance_iou - per_image.semantic_iou
    order = per_image.instance_iou.sort_values().index
    pick = list(dict.fromkeys([order[-1], order[-2], order[len(order) // 2], order[len(order) // 3], order[0], order[1],
                               d.idxmax(), d.idxmin()]))
    np.savez_compressed(C.LOGS_DIR / "m2_seg_examples.npz", index=np.array(pick), image_id=np.array([ids[i] for i in pick]),
                        image=Xte[pick].cpu().numpy(), truth=Mte[pick], semantic=sem_pred[pick], instance=ins_fg[pick],
                        instance_scores=np.array([float(ins_out[i]["scores"].max()) if len(ins_out[i]["scores"]) else 0.0
                                                  for i in pick]))
    save_json({"semantic_test": sem_test, "semantic_ms_per_image": sem_ms, "instance_test": ins_test,
               "instance_ms_per_image": ins_ms, "pet_region_comparison": comparison, "hardware": hardware,
               "amp_semantic": amp, "test_images": len(ids),
               "excluded_test_images": data["excluded"]["test"], "run": run_info()}, C.LOGS_DIR / "m2_segmentation_test.json")
    print("pet region IoU on TEST:", comparison)
