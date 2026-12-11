"""Milestone 2, step 0: two checks of the training code before any trial is spent.

1. Overfit: ResNet-50 on 2 TRAIN images per breed (74 images), nothing frozen, weak augmentation, no label
   smoothing. Scored on the same 74 images, accuracy must reach at least 95%: the loop, the loss and the labels
   can learn.
2. Head only: Swin-T with all four stages frozen (only the new head learns) on 10 TRAIN images per breed, scored
   on all of VAL. Milestone 1 reached 87% with 1-NN on the same frozen features, so this must land far above
   chance (at least 50%): the input pipeline (RGB order, normalisation, resizing) and the pretrained weights
   are right.

Neither check uses the trial budget or TEST. Writes results/logs/m2_checks.json.
"""
import torch

from pets import config as C
from pets.classify import train_trial
from pets.trials import device, keep_awake, load_data, run_info
from pets.utils import save_json

BASE = {"weight_decay": 1e-4, "batch_size": 32, "dropout": 0.0, "trial": 0, "seed": 1}

if __name__ == "__main__":
    keep_awake()
    dev = device()
    out = {"run": run_info()}

    small = load_data(dev, splits=("train",), per_class={"train": 2})
    data = {"Xtr": small["Xtr"], "ytr": small["ytr"], "Xva": small["Xtr"], "yva": small["ytr"]}
    p = {**BASE, "lr": 3e-4, "frozen_stages": 0, "label_smoothing": 0.0, "augmentation": "weak"}
    r = train_trial("resnet50", p, data, dev, max_epochs=30, patience=30)
    out["overfit"] = {"model": "resnet50", "images": len(data["ytr"]), "params": p,
                      "final_train_acc": r["curves"][-1]["train_acc"], "best_acc_on_same_images": r["val_acc"],
                      "passed": r["val_acc"] >= 0.95}
    print("overfit check:", out["overfit"])

    d = load_data(dev, per_class={"train": 10})
    p = {**BASE, "lr": 1e-3, "frozen_stages": 4, "label_smoothing": 0.1, "augmentation": "medium"}
    r = train_trial("swin_t", p, d, dev, max_epochs=5, patience=5)
    out["head_only"] = {"model": "swin_t", "train_images": len(d["ytr"]), "val_images": len(d["yva"]), "params": p,
                        "params_trainable": r["params_trainable"], "val_acc": r["val_acc"], "passed": r["val_acc"] >= 0.5}
    print("head-only check:", out["head_only"])
    save_json(out, C.LOGS_DIR / "m2_checks.json")
    if not (out["overfit"]["passed"] and out["head_only"]["passed"]):
        raise SystemExit("a check failed; do not start the trials")
    if dev.type == "cuda":
        torch.cuda.empty_cache()
