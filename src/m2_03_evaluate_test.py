"""Milestone 2, step 3: the only classifier step that reads TEST labels (Table 2.1 and the TEST part of 2.4).

Runs after both searches are finished, so every choice is fixed on VAL beforehand. Evaluates once on TEST:
the best trial of each network from step 1, the chosen trial of the step 2 search, and, for comparison on the
same hardware, the best Milestone 1 result (frozen Swin-T features + K-NN, re-timed here; its accuracy is
recomputed from features/ and must equal Table 1.2).

Writes results/tables/table_2_1_classifiers.csv, results/tables/table_2_4_tuning.csv,
results/tables/m2_test_predictions.csv, TEST confusion matrices in results/tables/confusion_matrices/ and
results/logs/m2_test_eval.json.
"""
import time

import numpy as np
import pandas as pd
import torch

from pets import config as C
from pets.backbone import build_model as build_frozen_swin, extract
from pets.classify import build_classifier, predict
from pets.data import load_images, load_split
from pets.features import dictionary, load_labels, load_matrix
from pets.knn import KNNClassifier
from pets.metrics import accuracy, confusion_matrix, macro_f1
from pets.trials import device, keep_awake, load_data, load_records, run_info
from pets.utils import load_json, save_json


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def time_inference(model, X, dev, amp):
    """ms per image at batch 64 (throughput) and at batch 1 (latency, median of 50), after a warm-up."""
    model.eval()
    predict(model, X[:128], batch=64, amp=amp)
    sync(dev)
    t0 = time.perf_counter()
    predict(model, X[:1024], batch=64, amp=amp)
    sync(dev)
    per_image = (time.perf_counter() - t0) / 1024 * 1000
    lat = []
    for i in range(60):
        t0 = time.perf_counter()
        predict(model, X[i : i + 1], batch=1, amp=amp)
        sync(dev)
        lat.append((time.perf_counter() - t0) * 1000)
    return per_image, float(np.median(lat[10:]))


def load_trained(record, dev):
    p = record["params"]
    model, _ = build_classifier(record["model"], dropout=p["dropout"], pretrained=False)
    stage = record["stage"]
    ckpt = C.MODELS_DIR / stage / f"{record['model']}_t{p['trial']:02d}.pt"
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model.to(dev).eval(), ckpt


if __name__ == "__main__":
    keep_awake()
    choice1 = load_json(C.LOGS_DIR / "m2_stage1_choice.json")
    choice2 = load_json(C.LOGS_DIR / "m2_stage2_choice.json")   # stops here unless the search is finished
    rec1 = {(r["model"], r["params"]["trial"]): r for r in load_records(C.LOGS_DIR / "m2_stage1")}
    rec2 = {r["params"]["trial"]: r for r in load_records(C.LOGS_DIR / "m2_stage2")}
    candidates = [("stage 1 best", rec1[(m, choice1["best_trial"][m])]) for m in C.M2_CLASSIFIERS]
    candidates.append(("stage 2 tuned", rec2[choice2["best_trial"]]))

    dev = device()
    amp = dev.type == "cuda"
    data = load_data(dev, splits=("test",))
    Xte, yte = data["Xte"], data["yte"].cpu().numpy()
    names = dictionary()["class_names"]
    cm_dir = C.TABLES_DIR / "confusion_matrices"
    hardware = run_info().get("gpu", str(dev))
    preds = load_split("test")[["image_id", "label"]].copy()
    rows, timing = [], {}

    for what, r in candidates:
        model, ckpt = load_trained(r, dev)
        pred = predict(model, Xte, amp=amp).argmax(1).cpu().numpy()
        key = r["model"] if what == "stage 1 best" else f"{r['model']}_tuned"
        preds[key] = pred
        cm = confusion_matrix(yte, pred, C.N_CLASSES)
        pd.DataFrame(cm, index=names, columns=names).to_csv(cm_dir / f"test_m2_{key}.csv")
        ms, lat = time_inference(model, Xte, dev, amp)
        p = r["params"]
        rows.append({"method": what, "network": r["model"], "trial": p["trial"],
                     "setting": ", ".join(f"{k}={p[k]}" for k in ("lr", "weight_decay", "frozen_stages", "batch_size",
                                                                     "dropout", "label_smoothing", "augmentation")),
                     "val_acc": r["val_acc"], "test_acc": accuracy(yte, pred), "test_f1": macro_f1(yte, pred, C.N_CLASSES),
                     "params_total": r["params_total"], "params_trainable": r["params_trainable"],
                     "size_mb": ckpt.stat().st_size / 2**20, "train_s": r["train_s"], "epochs_run": r["epochs_run"],
                     "best_epoch": r["best_epoch"], "ms_per_image_batch64": ms, "ms_latency_batch1": lat,
                     "hardware": hardware})
        print(f"{what:14s} {r['model']:14s} TEST acc {rows[-1]['test_acc']:.4f}  F1 {rows[-1]['test_f1']:.4f}  "
              f"{ms:.2f} ms/img", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # ---- best Milestone 1 result on the same hardware: frozen Swin-T features + K-NN (setting from Table 1.3)
    t12 = pd.read_csv(C.TABLES_DIR / "table_1_2_feature_sets.csv").set_index("feature_set").loc["backbone"]
    K, dist = int(t12["knn_K"]), t12["knn_distance"]
    knn = KNNClassifier(K, dist).fit(load_matrix("backbone", "train"), load_labels("train"))
    p_m1 = knn.predict(load_matrix("backbone", "test"))
    assert abs(accuracy(load_labels("test"), p_m1) - t12["knn_test_acc"]) < 1e-12, "Milestone 1 result not reproduced"
    preds["m1_backbone_knn"] = p_m1
    swin = build_frozen_swin(dev)
    x224 = load_images("test", C.NETWORK_RESOLUTION)[:1024]   # the 224 px images Milestone 1 fed the backbone
    _, t_feat = extract(swin, x224)
    Xq = load_matrix("backbone", "test")[:1024]
    t0 = time.perf_counter()
    knn.predict(Xq)
    t_knn = (time.perf_counter() - t0) / len(Xq)
    rows.append({"method": "Milestone 1 best", "network": "swin_t (frozen) + K-NN", "trial": None,
                 "setting": f"K={K}, {dist}", "val_acc": t12["knn_val_acc"], "test_acc": t12["knn_test_acc"],
                 "test_f1": t12["knn_test_f1"], "params_total": sum(q.numel() for q in swin.parameters()),
                 "params_trainable": 0, "size_mb": (C.FEATURES_DIR / "backbone_train.npy").stat().st_size / 2**20,
                 "train_s": 0.0, "epochs_run": 0, "best_epoch": None,
                 "ms_per_image_batch64": (t_feat + t_knn) * 1000, "ms_latency_batch1": None, "hardware": hardware})
    del swin

    t21 = pd.DataFrame(rows)
    t21.to_csv(C.TABLES_DIR / "table_2_1_classifiers.csv", index=False)
    preds.to_csv(C.TABLES_DIR / "m2_test_predictions.csv", index=False)

    t24 = pd.read_csv(C.TABLES_DIR / "m2_stage2_trials.csv")
    tuned = t21[t21.method == "stage 2 tuned"].iloc[0]
    t24["test_acc"] = np.where(t24.chosen, tuned.test_acc, np.nan)
    t24["test_f1"] = np.where(t24.chosen, tuned.test_f1, np.nan)
    t24.to_csv(C.TABLES_DIR / "table_2_4_tuning.csv", index=False)
    save_json({"hardware": hardware, "amp": amp, "run": run_info(),
               "m1_note": "M1 size_mb is the stored TRAIN feature matrix the K-NN keeps; its time is backbone "
                          "extraction + K-NN query per image, both measured here"},
              C.LOGS_DIR / "m2_test_eval.json")
    print(t21[["method", "network", "val_acc", "test_acc", "test_f1", "ms_per_image_batch64"]].to_string(index=False))
