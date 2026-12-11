"""Milestone 2, step 4: semantic segmentation of the three trimap classes (Table 2.2, VAL part).

DeepLabV3-ResNet50, pretrained on COCO (VOC labels), with a new 3-class output layer, trained on TRAIN at
256 x 256 with pixel-wise cross-entropy. The learning rate is chosen on VAL from three values; the number of
epochs is the best VAL epoch (mean IoU) within a budget of 20 with early stopping. TEST is not read here.

Writes results/logs/m2_semantic/, results/tables/m2_semantic_trials.csv, results/logs/m2_semantic_choice.json and
checkpoints to models/semantic/ (git-ignored). Finished settings are skipped.
"""
import pandas as pd
import torch

from pets import config as C
from pets.data import load_images, load_masks, load_split
from pets.segment import SEM_WEIGHTS, train_semantic
from pets.trials import device, keep_awake, load_records, record_path, run_info, write_record
from pets.utils import save_json


def seg_data(dev, splits=("train", "val")):
    """Images and trimaps (256 px) on the device. Trimaps with no pet or border pixel at all are annotation
    errors (every such image shows a pet): those images are left out of both segmentation tasks, for training
    and evaluation alike, and listed under "excluded"."""
    out = {"excluded": {}, "ids": {}}
    for split, key in (("train", "tr"), ("val", "va"), ("test", "te")):
        if split in splits:
            X, M = load_images(split, C.SEG_SIZE), load_masks(split, C.SEG_SIZE)
            ids = load_split(split)["image_id"].to_numpy()
            keep = (M > 0).reshape(len(M), -1).any(1)
            out["excluded"][split] = ids[~keep].tolist()
            out["ids"][split] = ids[keep].tolist()
            out["X" + key] = torch.from_numpy(X[keep]).to(dev)
            out["M" + key] = torch.from_numpy(M[keep]).to(dev)
    return out


if __name__ == "__main__":
    keep_awake()
    dev = device()
    data = seg_data(dev)
    out, info = C.LOGS_DIR / "m2_semantic", run_info()

    def run(p, max_epochs):
        path = record_path(out, "deeplabv3", p["trial"])
        if path.exists():
            return
        print(f"semantic trial {p['trial']}: lr={p['lr']}, {max_epochs} epochs", flush=True)
        r = train_semantic(p, data, dev, max_epochs, C.SEM_PATIENCE,
                    ckpt_path=C.MODELS_DIR / "semantic" / f"deeplabv3_t{p['trial']:02d}.pt",
                    log=lambda t: print(t, flush=True))
        r.update(model="deeplabv3_resnet50", weights=str(SEM_WEIGHTS), weights_url=SEM_WEIGHTS.url, run=info,
                 max_epochs=max_epochs, patience=C.SEM_PATIENCE,
                 train_images=len(data["Mtr"]), val_images=len(data["Mva"]), excluded=data["excluded"])
        write_record(path, r)

    def table(recs):
        rows = [{"trial": r["params"]["trial"], "lr": r["params"]["lr"], "max_epochs": r["max_epochs"],
                 "extends": r["params"].get("extends"), "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"],
                 **{k: v for k, v in r["best"].items() if k.startswith("val_")},
                 "train_s": r["train_s"], "peak_gpu_mb": r["peak_gpu_mb"]} for r in recs]
        df = pd.DataFrame(rows).sort_values("trial").reset_index(drop=True)
        best = df.sort_values(["val_miou", "trial"], ascending=[False, True]).iloc[0]
        df["chosen"] = df.trial == best.trial
        return df, best

    for s in C.SEM_SETTINGS:
        run({**s, **C.SEM_FIXED}, C.SEM_MAX_EPOCHS)
    # longer schedule if the chosen setting was still improving when its budget ran out (config.EXTEND_WITHIN)
    n = len(C.SEM_SETTINGS)
    _, best = table([r for r in load_records(out) if r["params"]["trial"] < n])
    if best.best_epoch > C.SEM_MAX_EPOCHS - C.EXTEND_WITHIN:
        s = next(s for s in C.SEM_SETTINGS if s["trial"] == best.trial)
        run({**s, **C.SEM_FIXED, "trial": n, "extends": int(best.trial)}, C.EXTEND_FACTOR * C.SEM_MAX_EPOCHS)

    df, best = table(load_records(out))
    df.to_csv(C.TABLES_DIR / "m2_semantic_trials.csv", index=False)
    save_json({"best_trial": int(best.trial), "lr": float(best.lr), "max_epochs": int(best.max_epochs),
               "best_epoch": int(best.best_epoch), "val_miou": float(best.val_miou),
               "rule": "highest VAL mean IoU, then lower trial; a longer schedule of the best setting is trained if "
                       "that setting peaked in the last epochs of its budget"},
              C.LOGS_DIR / "m2_semantic_choice.json")
    print(df.to_string(index=False))
