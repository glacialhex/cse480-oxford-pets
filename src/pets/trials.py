"""Milestone 2 trial bookkeeping: data on the GPU, one JSON record per finished trial (append-only), summaries.

A trial whose record exists is never run again, so an interrupted stage resumes where it stopped and the
trial budget (8 per network, 30 in the search) is never exceeded by re-runs.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from .classify import ARCHITECTURES, pick_best, train_trial
from .data import labels, load_images, load_split

PARAM_COLUMNS = ["lr", "weight_decay", "frozen_stages", "batch_size", "dropout", "label_smoothing", "augmentation"]


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def keep_awake() -> None:
    """On Windows, ask the system not to sleep while this process runs (no setting is changed)."""
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def subset_rows(split: str, per_class: int) -> np.ndarray:
    """The first `per_class` rows of every breed (for smoke runs and checks only)."""
    df = load_split(split)
    return df.groupby("label", sort=True).head(per_class).index.to_numpy()


def load_data(dev: torch.device, splits=("train", "val"), per_class: dict | None = None) -> dict:
    """Cached 256 px images (uint8) and labels of the given splits, moved to the device once."""
    out = {}
    for split, key in (("train", "tr"), ("val", "va"), ("test", "te")):
        if split not in splits:
            continue
        X, y = load_images(split, C.M2_CACHE_SIZE), labels(split)
        if per_class and split in per_class:
            rows = subset_rows(split, per_class[split])
            X, y = X[rows], y[rows]
        out["X" + key] = torch.from_numpy(np.ascontiguousarray(X)).to(dev)
        out["y" + key] = torch.from_numpy(y).to(dev)
    return out


def run_info() -> dict:
    """Code version and hardware, stored with every trial."""
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=C.ROOT, text=True).strip()
        except Exception:
            return None
    info = {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": bool(git("status", "--porcelain", "--", "src")),
            "python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
            "cpu": platform.processor(), "argv": sys.argv}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def record_path(out_dir, model: str, trial: int):
    return out_dir / f"{model}_t{trial:02d}.json"


def write_record(path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1))
    os.replace(tmp, path)  # a record is either complete or absent


def load_records(out_dir) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(out_dir.glob("*_t*.json"))]


def run_trials(stage: str, model: str, trials: list[dict], data: dict, dev: torch.device, out_dir, ckpt_dir,
               max_epochs: int = C.M2_MAX_EPOCHS, patience: int = C.M2_PATIENCE) -> None:
    weights = ARCHITECTURES[model][1]
    info = run_info()
    for p in trials:
        path = record_path(out_dir, model, p["trial"])
        if path.exists():
            print(f"{stage} {model} trial {p['trial']}: already done, skipped", flush=True)
            continue
        print(f"{stage} {model} trial {p['trial']}: " + ", ".join(f"{k}={p[k]}" for k in PARAM_COLUMNS), flush=True)
        t0 = time.time()
        res = train_trial(model, p, data, dev, max_epochs=max_epochs, patience=patience,
                          ckpt_path=ckpt_dir / f"{model}_t{p['trial']:02d}.pt",
                          log=lambda s: print(s, flush=True))
        res.update(stage=stage, weights=str(weights), weights_url=weights.url, wall_s=time.time() - t0,
                   finished=time.strftime("%Y-%m-%d %H:%M:%S"), run=info,
                   train_images=int(len(data["ytr"])), val_images=int(len(data["yva"])),
                   max_epochs=max_epochs, patience=patience)
        write_record(path, res)
        print(f"  -> best epoch {res['best_epoch']}: VAL acc {res['val_acc']:.4f}, F1 {res['val_f1']:.4f}, "
              f"train {res['train_s']:.0f}s", flush=True)


def summarise(records: list[dict]) -> pd.DataFrame:
    """One row per trial; `chosen` marks the best trial of each network (pick_best)."""
    rows = []
    for r in records:
        rows.append({"model": r["model"], "trial": r["params"]["trial"], **{k: r["params"][k] for k in PARAM_COLUMNS},
                     "epochs_run": r["epochs_run"], "best_epoch": r["best_epoch"], "val_acc": r["val_acc"],
                     "val_f1": r["val_f1"], "val_loss": r["val_loss"], "train_s": r["train_s"],
                     "peak_gpu_mb": r["peak_gpu_mb"], "params_total": r["params_total"],
                     "params_trainable": r["params_trainable"], "checkpoint_mb": r["checkpoint_mb"],
                     "max_epochs": r.get("max_epochs"), "extends": r["params"].get("extends")})
    df = pd.DataFrame(rows).sort_values(["model", "trial"]).reset_index(drop=True)
    best = {m: pick_best([r for r in records if r["model"] == m])["params"]["trial"] for m in df.model.unique()}
    df["chosen"] = [best[m] == t for m, t in zip(df.model, df.trial)]
    return df
