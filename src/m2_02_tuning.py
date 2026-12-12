"""Milestone 2, step 2: random search on the best classifier of step 1 (Table 2.4, VAL part).

The network with the best VAL accuracy in step 1 (results/logs/m2_stage1_choice.json) gets 30 random trials
over seven hyper-parameters: learning rate, weight decay, frozen stages, batch size, dropout, label smoothing and
augmentation strength (src/pets/config.py). Same protocol as step 1 otherwise. TEST is not read here.

Writes results/logs/m2_stage2/, results/tables/m2_stage2_trials.csv, results/logs/m2_stage2_choice.json and
checkpoints to models/stage2/ (git-ignored). Finished trials are skipped, so the step can be restarted.

If the best of the 30 trials peaks in the last epochs of the 15-epoch budget, its setting is trained once more
with 30 epochs (trial 30, same seed) and the better of the two on VAL is chosen (config.EXTEND_WITHIN).
That run would be a 31st trial, above the project's limit of 30. It did not trigger in the reported results; if it does
in a rerun, m2_13_report.py stops so that the trial count can be dealt with first.
"""
from pets import config as C
from pets.classify import pick_best, sample_trials
from pets.trials import device, keep_awake, load_data, load_records, run_trials, summarise
from pets.utils import load_json, save_json

if __name__ == "__main__":
    keep_awake()
    model = load_json(C.LOGS_DIR / "m2_stage1_choice.json")["best_model"]
    trials = sample_trials(C.M2_STAGE2_SPACE, C.M2_STAGE2_TRIALS, C.M2_STAGE2_SEED)
    dev = device()
    data = load_data(dev)
    print(f"stage 2 on {model}; device {dev}", flush=True)
    out = C.LOGS_DIR / "m2_stage2"
    run_trials("stage2", model, trials, data, dev, out, C.MODELS_DIR / "stage2")

    records = load_records(out)
    if len(records) >= C.M2_STAGE2_TRIALS:
        best = pick_best([r for r in records if r["params"]["trial"] < C.M2_STAGE2_TRIALS])
        if best["best_epoch"] > C.M2_MAX_EPOCHS - C.EXTEND_WITHIN:
            longer = {**best["params"], "trial": C.M2_STAGE2_TRIALS, "extends": best["params"]["trial"]}
            print(f"trial {best['params']['trial']} peaked at epoch {best['best_epoch']} of {C.M2_MAX_EPOCHS}: "
                  f"training it again with {C.EXTEND_FACTOR * C.M2_MAX_EPOCHS} epochs", flush=True)
            run_trials("stage2", model, [longer], data, dev, out, C.MODELS_DIR / "stage2",
                       max_epochs=C.EXTEND_FACTOR * C.M2_MAX_EPOCHS)
            records = load_records(out)
    summarise(records).to_csv(C.TABLES_DIR / "m2_stage2_trials.csv", index=False)
    if len(records) >= C.M2_STAGE2_TRIALS:
        best = pick_best(records)
        save_json({"model": model, "trials": trials, "best_trial": best["params"]["trial"],
                   "best_params": best["params"], "best_val_acc": best["val_acc"], "best_val_f1": best["val_f1"],
                   "rule": "highest VAL accuracy, then VAL macro-F1, then lower trial; the best of the 30 trials is "
                           "trained again with 30 epochs if it peaked in the last 2 of its 15"},
                  C.LOGS_DIR / "m2_stage2_choice.json")
        print(f"chosen: trial {best['params']['trial']} (VAL acc {best['val_acc']:.4f})")
    else:
        print(f"{len(records)} of {C.M2_STAGE2_TRIALS} trials done")
