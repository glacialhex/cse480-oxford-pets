"""Step 1: stratified TRAIN/VAL split of the official trainval list; official test = TEST.

Writes splits/{train,val,test}.csv (the index files every later step uses, Milestone 2
included) and caches the decoded, resized images under data/cache/.
"""
import pandas as pd

from pets import config as C
from pets.data import build_image_cache, make_splits, save_splits
from pets.utils import save_json, timer

if __name__ == "__main__":
    C.ensure_dirs()
    splits = make_splits()
    save_splits(splits)
    sizes = {k: len(v) for k, v in splits.items()}
    per_class = pd.DataFrame({k: v["label"].value_counts().sort_index() for k, v in splits.items()})
    per_class.index.name = "label"
    per_class.to_csv(C.TABLES_DIR / "split_class_counts.csv")
    overlap = set(splits["train"].image_id) & set(splits["val"].image_id)
    assert not overlap and not (set(splits["train"].image_id) & set(splits["test"].image_id))
    print("split sizes:", sizes)
    print("per-class VAL count min/max:", per_class["val"].min(), per_class["val"].max())
    with timer() as t:
        build_image_cache()
    save_json({"sizes": sizes, "seed": C.SEED, "val_fraction": C.VAL_FRACTION,
               "image_cache_seconds": round(t["seconds"], 1)}, C.SPLITS_DIR / "split_info.json")
    print(f"image cache built in {t['seconds']:.1f}s")
