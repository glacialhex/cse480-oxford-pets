"""Step 11: cost table (Table 1.5).

Extraction time and memory per method (from the logs of steps 3-5), mRMR selection time and
peak memory for each k, and K-NN prediction time per image for each K and distance on ALL
(VAL queries against the TRAIN matrix). Extraction memory is the peak resident set size of the
extraction process (from the step logs); mRMR and K-NN memory is the peak memory allocated during
the call, measured with tracemalloc in a separate, untimed run (mRMR single process, n_jobs=1).
"""
import time
import tracemalloc

import numpy as np
import pandas as pd
from mrmr import mrmr_classif

from pets import config as C
from pets.features import dictionary, load_labels, load_matrix
from pets.knn import KNNClassifier
from pets.utils import hardware_info, load_json, save_json


class PeakAlloc:
    """Peak memory allocated (NumPy/pandas buffers included) inside the block, via tracemalloc."""

    def __enter__(self):
        tracemalloc.start()
        tracemalloc.reset_peak()
        self.base = tracemalloc.get_traced_memory()[0]
        return self

    def __exit__(self, *a):
        self.extra_mb = (tracemalloc.get_traced_memory()[1] - self.base) / 2**20
        tracemalloc.stop()


def mb(path_glob):
    return sum(p.stat().st_size for p in C.FEATURES_DIR.glob(path_glob)) / 2**20


if __name__ == "__main__":
    hw = hardware_info()
    save_json(hw, C.LOGS_DIR / "hardware.json")
    cpu = f"{hw['cpu']}, {hw['logical_cpus']} cores, {hw['ram_gb']} GB RAM"
    hc, bb, bw = (load_json(C.LOGS_DIR / f"{m}_cost.json") for m in ("handcrafted", "backbone", "bovw"))
    rows = []
    n_all = sum(hc["splits"][s]["n_images"] for s in C.SPLITS)

    # ---------------- extraction, per method
    for fam, t in hc["family_time_per_image_s"].items():
        rows.append({"component": "extraction", "item": f"handcrafted: {fam}", "time_ms_per_image": 1000 * t,
                     "hardware": f"{hw['cpu']} (1 core)"})
    t_hc = np.mean([hc["splits"][s]["time_per_image_s"] for s in C.SPLITS])
    wall_hc = sum(hc["splits"][s]["wall_s"] for s in C.SPLITS)
    rows.append({"component": "extraction", "item": "handcrafted (preprocessing + 5 families)",
                 "time_ms_per_image": 1000 * t_hc, "total_s": wall_hc, "storage_mb": mb("handcrafted_*.npy"),
                 "peak_memory_mb": hc["peak_rss_mb_main"],
                 "hardware": f"{hw['cpu']} (time: 1 core; total: {hc['workers']} processes)"})
    t_bb = np.mean([bb["splits"][s]["time_per_image_s"] for s in C.SPLITS])
    rows.append({"component": "extraction", "item": "backbone (Swin-T, frozen)", "time_ms_per_image": 1000 * t_bb,
                 "total_s": t_bb * n_all, "storage_mb": mb("backbone_*.npy"), "peak_memory_mb": bb["peak_rss_mb"],
                 "model_mb": bb["params_without_head"] * 4 / 2**20,
                 "hardware": f"Apple GPU via PyTorch {bb['device']} (batch {bb['batch']})"})
    # the same frozen backbone on the CPU, for comparison (first 256 VAL images; features not used)
    import os

    import torch

    from pets.backbone import build_model, extract
    from pets.data import load_images

    torch.set_num_threads(os.cpu_count())
    _, t_cpu = extract(build_model(torch.device("cpu")), load_images("val", C.NETWORK_RESOLUTION)[:256], 64)
    rows.append({"component": "extraction", "item": "backbone (Swin-T) on CPU, for comparison only",
                 "time_ms_per_image": 1000 * t_cpu, "hardware": f"{cpu} (PyTorch CPU, {os.cpu_count()} threads)"})
    t_sift = np.mean(list(bw["sift_time_per_image_s"].values()))
    t_assign = bw["assign_time_per_image_s"]
    rows.append({"component": "extraction", "item": "BoVW: SIFT + word assignment", "time_ms_per_image": 1000 * (t_sift + t_assign),
                 "total_s": (t_sift + t_assign) * n_all, "storage_mb": mb("bovw_*.npy"), "peak_memory_mb": bw["peak_rss_mb"],
                 "hardware": f"{hw['cpu']} (1 core)"})
    for k, s in bw["kmeans_fit_s"].items():
        rows.append({"component": "vocabulary", "item": f"BoVW k-means, {k} words ({bw['kmeans_sample_size']} descriptors)",
                     "total_s": s, "hardware": f"{hw['cpu']} (1 core)", "chosen": int(k) == bw["chosen_vocab_size"]})
    rows.append({"component": "extraction", "item": "ALL (sum of the three)",
                 "time_ms_per_image": 1000 * (t_hc + t_bb + t_sift + t_assign), "storage_mb": mb("all_*.npy"),
                 "hardware": "mixed"})

    # ---------------- mRMR, each k (time from step 8; memory measured here)
    fdict = dictionary()
    names = [e["name"] for e in fdict["features"]]
    Xtr_all, ytr = load_matrix("all", "train"), load_labels("train")
    Xdf = pd.DataFrame(Xtr_all, columns=names)
    mval = pd.read_csv(C.TABLES_DIR / "mrmr_val.csv")
    sel = load_json(C.LOGS_DIR / "mrmr_selection.json")
    for r in mval.itertuples():
        with PeakAlloc() as pm:
            mrmr_classif(X=Xdf, y=pd.Series(ytr), K=int(r.k), n_jobs=1, show_progress=False)
        rows.append({"component": "mRMR", "item": f"k = {r.k}", "total_s": r.selection_s,
                     "peak_memory_mb": pm.extra_mb, "hardware": cpu, "chosen": r.k == sel["chosen_k"]})

    # ---------------- K-NN prediction time per image, each K (ALL features)
    Xva = load_matrix("all", "val")
    knn_choice = load_json(C.LOGS_DIR / "knn_choice.json")["all"]
    train_mb = Xtr_all.astype(np.float32).nbytes / 2**20
    for metric in C.KNN_DISTANCES:
        for k in (1,) + C.KNN_KS:
            clf = KNNClassifier(k, metric).fit(Xtr_all, ytr)
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                clf.predict(Xva)
                times.append(time.perf_counter() - t0)
            with PeakAlloc() as pm:
                clf.predict(Xva)
            rows.append({"component": "K-NN prediction (ALL)", "item": f"K = {k}, {metric}",
                         "time_ms_per_image": 1000 * np.median(times) / len(Xva),
                         "peak_memory_mb": pm.extra_mb + train_mb, "hardware": cpu,
                         "chosen": k == knn_choice["K"] and metric == knn_choice["distance"]})
    cols = sel["selections"][str(sel["chosen_k"])]["columns"]
    clf = KNNClassifier(knn_choice["K"], knn_choice["distance"]).fit(Xtr_all[:, cols], ytr)
    t0 = time.perf_counter()
    clf.predict(Xva[:, cols])
    rows.append({"component": "K-NN prediction (mRMR)", "item": f"k = {sel['chosen_k']} features, K = {knn_choice['K']}, "
                 f"{knn_choice['distance']}", "time_ms_per_image": 1000 * (time.perf_counter() - t0) / len(Xva),
                 "hardware": cpu, "chosen": True})
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLES_DIR / "table_1_5_cost.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.round(3).to_string(index=False))
