"""Step 3: handcrafted features (Method 1) for TRAIN, VAL and TEST with the chosen preprocessing.

Writes data/cache/hc_{split}.npz (one array per family) and results/logs/handcrafted_cost.json.
The feature matrices in features/ are assembled by m1_06_feature_matrices.py.
"""
import numpy as np

from pets import config as C
from pets.data import load_images
from pets.extract import DEFAULT_WORKERS, extract_handcrafted, time_families
from pets.preprocess import PreprocConfig
from pets.utils import load_json, rss_mb, save_json

if __name__ == "__main__":
    cfg = PreprocConfig(**load_json(C.LOGS_DIR / "preprocessing_choice.json")["chosen"])
    print("preprocessing:", cfg.describe())
    cost = {"config": cfg.as_dict(), "workers": DEFAULT_WORKERS, "splits": {}}
    for split in C.SPLITS:
        imgs = load_images(split, cfg.resolution)
        feats, stats = extract_handcrafted(imgs, cfg)
        np.savez(C.CACHE_DIR / f"hc_{split}.npz", **feats)
        cost["splits"][split] = stats
        print(split, {f: v.shape for f, v in feats.items()}, f"{stats['time_per_image_s'] * 1000:.2f} ms/img")
    cost["family_time_per_image_s"] = time_families(load_images("train", cfg.resolution), cfg, n=300)
    cost["peak_rss_mb_main"] = rss_mb()
    save_json(cost, C.LOGS_DIR / "handcrafted_cost.json")
