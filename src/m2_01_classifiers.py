"""Milestone 2, step 1: fine-tune the three classifiers, 8 trials each (Table 2.1, VAL part).

ResNet-50 (convolutional), Swin-T (transformer) and ConvNeXt-T (our choice), all ImageNet-pretrained, are
fine-tuned on TRAIN at 224 x 224 with one shared protocol (src/pets/config.py): the same augmentation, loss,
optimiser, epoch budget and early-stopping rule on VAL. Each network gets the same 8 settings (learning rate,
weight decay, number of frozen stages), drawn once with a fixed seed. TEST is not read here.

Writes one record per trial to results/logs/m2_stage1/, the trial table results/tables/m2_stage1_trials.csv,
the choice results/logs/m2_stage1_choice.json and checkpoints to models/stage1/ (git-ignored).
Finished trials are skipped, so the step can be stopped and restarted.

Usage: python src/m2_01_classifiers.py [resnet50 swin_t convnext_tiny]
       python src/m2_01_classifiers.py --smoke    (tiny subset, 2 epochs, writes only to data/smoke/)
"""
import sys

from pets import config as C
from pets.classify import pick_best, sample_trials
from pets.trials import device, keep_awake, load_data, load_records, run_trials, summarise
from pets.utils import save_json

if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    models = [a for a in sys.argv[1:] if not a.startswith("--")] or list(C.M2_CLASSIFIERS)
    assert set(models) <= set(C.M2_CLASSIFIERS), models
    keep_awake()
    dev = device()
    trials = sample_trials(C.M2_STAGE1_SPACE, C.M2_STAGE1_TRIALS, C.M2_STAGE1_SEED, C.M2_STAGE1_FIXED)
    if smoke:
        out, ckpt = C.DATA_DIR / "smoke" / "m2_stage1", C.DATA_DIR / "smoke" / "models"
        data = load_data(dev, per_class={"train": 4, "val": 2})
        for m in models:
            run_trials("smoke", m, trials[:1], data, dev, out, ckpt, max_epochs=2, patience=1)
        sys.exit(0)

    out, ckpt = C.LOGS_DIR / "m2_stage1", C.MODELS_DIR / "stage1"
    data = load_data(dev)
    print(f"device {dev}; TRAIN {len(data['ytr'])}, VAL {len(data['yva'])} images", flush=True)
    for m in models:
        run_trials("stage1", m, trials, data, dev, out, ckpt)

    records = load_records(out)
    df = summarise(records)
    df.to_csv(C.TABLES_DIR / "m2_stage1_trials.csv", index=False)
    done = {m: sum(r["model"] == m for r in records) for m in C.M2_CLASSIFIERS}
    if all(n == C.M2_STAGE1_TRIALS for n in done.values()):
        best = {m: pick_best([r for r in records if r["model"] == m]) for m in C.M2_CLASSIFIERS}
        overall = pick_best(list(best.values()))
        save_json({"trials": trials, "best_trial": {m: b["params"]["trial"] for m, b in best.items()},
                   "best_val_acc": {m: b["val_acc"] for m, b in best.items()},
                   "best_model": overall["model"], "rule": "highest VAL accuracy, then VAL macro-F1, then lower trial"},
                  C.LOGS_DIR / "m2_stage1_choice.json")
        print("best network for stage 2:", overall["model"], f"(VAL acc {overall['val_acc']:.4f})")
    else:
        print("trials done per network:", done)
