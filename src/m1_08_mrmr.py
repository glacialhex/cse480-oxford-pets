"""Step 8: mRMR feature selection on ALL (Table 1.4, VAL part).

Package: mrmr_selection (import name `mrmr`), function mrmr_classif with its defaults:
relevance = ANOVA F-statistic between each feature and the breed label,
redundancy = absolute Pearson correlation with the already-selected features (floored at 0.001),
combined as a ratio: score = relevance / mean(redundancy)  (the "FCQ" variant).
The selector is fitted on TRAIN only, once per k in {20, 50, 100} (each run timed on its own, single process: n_jobs=1).
The selected columns keep their original values; the K-NN setting is the one chosen for ALL
in Table 1.3. k is chosen on VAL. TEST is evaluated later in m1_09_evaluate_test.py.
"""
from importlib.metadata import version

import pandas as pd
from mrmr import mrmr_classif

from pets import config as C
from pets.features import dictionary, load_labels, load_matrix
from pets.knn import KNNClassifier
from pets.metrics import accuracy, macro_f1
from pets.utils import load_json, save_json, timer

if __name__ == "__main__":
    fdict = dictionary()
    names = [e["name"] for e in fdict["features"]]
    family = {e["name"]: e["family"] for e in fdict["features"]}
    Xtr = pd.DataFrame(load_matrix("all", "train"), columns=names)
    ytr = pd.Series(load_labels("train"))
    Xva, yva = load_matrix("all", "val"), load_labels("val")
    setting = load_json(C.LOGS_DIR / "knn_choice.json")["all"]
    K, metric = setting["K"], setting["distance"]
    print(f"K-NN setting from Table 1.3 for ALL: K={K}, {metric}")

    rows, selections = [], {}
    for k in C.MRMR_KS:
        with timer() as t:
            selected = mrmr_classif(X=Xtr, y=ytr, K=k, n_jobs=1, show_progress=False)
        cols = [names.index(s) for s in selected]
        pred = KNNClassifier(K, metric).fit(Xtr.to_numpy()[:, cols], ytr.to_numpy()).predict(Xva[:, cols])
        counts = pd.Series([family[s] for s in selected]).value_counts().to_dict()
        rows.append({"k": k, "val_acc": accuracy(yva, pred), "val_f1": macro_f1(yva, pred, C.N_CLASSES),
                     "selection_s": t["seconds"], **{f"n_{f}": counts.get(f, 0) for f in
                                                    ("colour", "lbp", "glcm", "hog", "hog_pooled", "backbone", "bovw")}})
        selections[k] = {"columns": cols, "names": selected}
        print(f"k={k:3d}: VAL acc={rows[-1]['val_acc']:.4f}  selection {t['seconds']:.1f}s  per family {counts}")
    df = pd.DataFrame(rows)
    best_k = int(df.sort_values(["val_acc", "k"], ascending=[False, True]).iloc[0]["k"])
    df["chosen"] = df["k"] == best_k
    df.to_csv(C.TABLES_DIR / "mrmr_val.csv", index=False)
    save_json({"package": "mrmr_selection", "version": version("mrmr_selection"), "function": "mrmr_classif",
               "relevance": "ANOVA F-statistic (sklearn f_classif) per feature vs label",
               "redundancy": "absolute Pearson correlation with each already-selected feature, floored at 0.001",
               "combination": "ratio: relevance / mean redundancy over selected features (FCQ)",
               "fitted_on": "TRAIN", "knn": setting, "chosen_k": best_k, "selections": selections},
              C.LOGS_DIR / "mrmr_selection.json")
    print("chosen k:", best_k)
