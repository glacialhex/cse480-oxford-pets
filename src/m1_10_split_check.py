"""Step 10: why VAL is a contiguous block of image numbers (Data and splits section).

Compares the split actually used (one contiguous block per breed) with a random per-image
stratified split of the same size. For each, it reports 1-NN VAL accuracy and the share of
VAL images whose nearest TRAIN image is the same breed with an image number at most 3 away
(a near-duplicate from the same photo session). The same share is reported for TEST.
Only TRAIN+VAL feature rows are re-split; TEST is used for the near-duplicate rate only
(no decision depends on it, the split was fixed before this check).
"""
import numpy as np
import pandas as pd

from pets import config as C
from pets.data import image_number, load_split
from pets.features import dictionary, load_feature_set
from pets.knn import KNNClassifier
from pets.metrics import accuracy


def near_dup_rate(tr_df, q_df, idx):
    nn = tr_df.iloc[idx[:, 0]]
    same = nn["breed"].to_numpy() == q_df["breed"].to_numpy()
    gap = np.abs(image_number(nn["image_id"]).to_numpy() - image_number(q_df["image_id"]).to_numpy())
    return float(np.mean(same & (gap <= 3)))


if __name__ == "__main__":
    fdict = dictionary()
    tr, va, te = load_split("train"), load_split("val"), load_split("test")
    tv = pd.concat([tr, va], ignore_index=True)
    rng = np.random.default_rng(C.SEED)
    rand_val = np.zeros(len(tv), bool)
    for _, g in tv.groupby("label"):
        rand_val[rng.choice(g.index.to_numpy(), int(round(len(g) * C.VAL_FRACTION)), replace=False)] = True
    splits = {"contiguous block (used)": np.r_[np.zeros(len(tr), bool), np.ones(len(va), bool)],
              "random per image": rand_val}
    rows = []
    for fs in ("colour", "handcrafted", "backbone"):
        Xtv = np.vstack([load_feature_set(fs, "train", fdict), load_feature_set(fs, "val", fdict)])
        Xte = load_feature_set(fs, "test", fdict)
        for name, is_val in splits.items():
            trd, vad = tv[~is_val].reset_index(drop=True), tv[is_val].reset_index(drop=True)
            clf = KNNClassifier(1, "euclidean").fit(Xtv[~is_val], trd["label"].to_numpy())
            idx_v, _ = clf.kneighbours(Xtv[is_val], 1)
            idx_t, _ = clf.kneighbours(Xte, 1)
            rows.append({"feature_set": fs, "val_split": name,
                         "val_acc_1nn": accuracy(vad["label"].to_numpy(), trd["label"].to_numpy()[idx_v[:, 0]]),
                         "test_acc_1nn": accuracy(te["label"].to_numpy(), trd["label"].to_numpy()[idx_t[:, 0]]),
                         "val_near_duplicate_rate": near_dup_rate(trd, vad, idx_v),
                         "test_near_duplicate_rate": near_dup_rate(trd, te, idx_t)})
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLES_DIR / "split_check.csv", index=False)
    print(df.round(4).to_string(index=False))
