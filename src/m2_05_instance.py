"""Milestone 2, step 5: instance segmentation with Mask R-CNN (Table 2.3, VAL part).

Mask R-CNN ResNet-50 FPN, pretrained on COCO, with new box and mask predictors for one class (pet) plus
background. Each image has one instance: its mask is the pet pixels of the trimap with the border pixels merged
in, and its box is the mask's extent. Trained on TRAIN at 256 x 256 with the built-in multi-task loss; the
learning rate is chosen on VAL from two values, the number of epochs is the best VAL epoch (mask AP 0.5:0.95)
within a budget of 12 with early stopping. TEST is not read here.

Writes results/logs/m2_instance/, results/tables/m2_instance_trials.csv, results/logs/m2_instance_choice.json and
checkpoints to models/instance/ (git-ignored). Finished settings are skipped.
"""
import pandas as pd

from m2_04_semantic import seg_data
from pets import config as C
from pets.segment import INS_WEIGHTS, train_instance
from pets.trials import device, keep_awake, load_records, record_path, run_info, write_record
from pets.utils import save_json

if __name__ == "__main__":
    keep_awake()
    dev = device()
    data = seg_data(dev)
    out, info = C.LOGS_DIR / "m2_instance", run_info()
    for s in C.INS_SETTINGS:
        p = {**s, **C.INS_FIXED}
        path = record_path(out, "maskrcnn", p["trial"])
        if path.exists():
            continue
        print(f"instance trial {p['trial']}: lr={p['lr']}", flush=True)
        r = train_instance(p, data, dev, C.INS_MAX_EPOCHS, C.INS_PATIENCE,
                           ckpt_path=C.MODELS_DIR / "instance" / f"maskrcnn_t{p['trial']:02d}.pt",
                           log=lambda t: print(t, flush=True))
        r.update(model="maskrcnn_resnet50_fpn", weights=str(INS_WEIGHTS), weights_url=INS_WEIGHTS.url, run=info,
                 max_epochs=C.INS_MAX_EPOCHS, patience=C.INS_PATIENCE,
                 train_images=len(data["Mtr"]), val_images=len(data["Mva"]), excluded=data["excluded"])
        write_record(path, r)
    recs = load_records(out)
    rows = [{"trial": r["params"]["trial"], "lr": r["params"]["lr"], "epochs_run": r["epochs_run"],
             "best_epoch": r["best_epoch"], **{k: v for k, v in r["best"].items() if k.startswith("val_")},
             "train_s": r["train_s"], "peak_gpu_mb": r["peak_gpu_mb"]} for r in recs]
    df = pd.DataFrame(rows).sort_values("trial")
    best = df.sort_values(["val_mask_ap", "trial"], ascending=[False, True]).iloc[0]
    df["chosen"] = df.trial == best.trial
    df.to_csv(C.TABLES_DIR / "m2_instance_trials.csv", index=False)
    if len(recs) == len(C.INS_SETTINGS):
        save_json({"best_trial": int(best.trial), "lr": float(best.lr), "best_epoch": int(best.best_epoch),
                   "val_mask_ap": float(best.val_mask_ap), "rule": "highest VAL mask AP (0.5:0.95), then lower trial"},
                  C.LOGS_DIR / "m2_instance_choice.json")
    print(df.to_string(index=False))
