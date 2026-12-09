"""Step 9: the only step that reads TEST labels. All settings were fixed on VAL beforehand.

Writes Table 1.2 (feature sets), Table 1.3 (K-NN grid + TEST of the chosen setting),
Table 1.4 (mRMR) and the TEST confusion matrices.
"""
import numpy as np
import pandas as pd

from pets import config as C
from pets.features import FEATURE_SET_LABELS, FEATURE_SETS, dictionary, load_feature_set, load_labels, load_matrix
from pets.knn import KNNClassifier
from pets.metrics import accuracy, confusion_matrix, macro_f1
from pets.utils import load_json

if __name__ == "__main__":
    fdict = dictionary()
    choice = load_json(C.LOGS_DIR / "knn_choice.json")
    ytr, yva, yte = load_labels("train"), load_labels("val"), load_labels("test")
    cm_dir = C.TABLES_DIR / "confusion_matrices"
    cm_dir.mkdir(exist_ok=True)

    # ---------------- Table 1.2 and the TEST column of Table 1.3
    rows = []
    for fs in FEATURE_SETS:
        c = choice[fs]
        Xtr, Xva, Xte = (load_feature_set(fs, s, fdict) for s in ("train", "val", "test"))
        nn1 = KNNClassifier(1, "euclidean").fit(Xtr, ytr)
        knn = KNNClassifier(c["K"], c["distance"]).fit(Xtr, ytr)
        p1_va, p1_te = nn1.predict(Xva), nn1.predict(Xte)
        pk_va, pk_te = knn.predict(Xva), knn.predict(Xte)
        rows.append({
            "feature_set": fs, "label": FEATURE_SET_LABELS[fs], "n_features": Xtr.shape[1],
            "nn1_val_acc": accuracy(yva, p1_va), "nn1_val_f1": macro_f1(yva, p1_va, C.N_CLASSES),
            "nn1_test_acc": accuracy(yte, p1_te), "nn1_test_f1": macro_f1(yte, p1_te, C.N_CLASSES),
            "knn_K": c["K"], "knn_distance": c["distance"],
            "knn_val_acc": accuracy(yva, pk_va), "knn_val_f1": macro_f1(yva, pk_va, C.N_CLASSES),
            "knn_test_acc": accuracy(yte, pk_te), "knn_test_f1": macro_f1(yte, pk_te, C.N_CLASSES),
        })
        cm = confusion_matrix(yte, pk_te, C.N_CLASSES)
        pd.DataFrame(cm, index=fdict["class_names"], columns=fdict["class_names"]).to_csv(cm_dir / f"test_knn_{fs}.csv")
        cm1 = confusion_matrix(yte, p1_te, C.N_CLASSES)
        pd.DataFrame(cm1, index=fdict["class_names"], columns=fdict["class_names"]).to_csv(cm_dir / f"test_1nn_{fs}.csv")
        print(f"{fs:12s} 1-NN test={rows[-1]['nn1_test_acc']:.4f}  K-NN(K={c['K']},{c['distance']}) "
              f"test={rows[-1]['knn_test_acc']:.4f}")
    t12 = pd.DataFrame(rows)
    t12.to_csv(C.TABLES_DIR / "table_1_2_feature_sets.csv", index=False)

    grid = pd.read_csv(C.TABLES_DIR / "knn_grid_val.csv")
    wide = grid.pivot_table(index="feature_set", columns=["distance", "K"], values="val_acc")
    wide.columns = [f"val_acc_{d}_K{k}" for d, k in wide.columns]
    wide = wide.reindex(list(FEATURE_SETS)).reset_index()
    t13 = wide.merge(t12[["feature_set", "knn_K", "knn_distance", "knn_val_acc", "knn_test_acc"]], on="feature_set")
    t13 = t13.rename(columns={"knn_K": "chosen_K", "knn_distance": "chosen_distance",
                              "knn_val_acc": "chosen_val_acc", "knn_test_acc": "test_acc"})
    t13.to_csv(C.TABLES_DIR / "table_1_3_knn_grid.csv", index=False)

    # ---------------- Table 1.4 (mRMR on ALL)
    sel = load_json(C.LOGS_DIR / "mrmr_selection.json")
    K, metric = sel["knn"]["K"], sel["knn"]["distance"]
    mval = pd.read_csv(C.TABLES_DIR / "mrmr_val.csv")
    Xtr, Xte = load_matrix("all", "train"), load_matrix("all", "test")
    test_acc, test_f1 = [], []
    for k in mval["k"]:
        cols = sel["selections"][str(k)]["columns"]
        p = KNNClassifier(K, metric).fit(Xtr[:, cols], ytr).predict(Xte[:, cols])
        test_acc.append(accuracy(yte, p))
        test_f1.append(macro_f1(yte, p, C.N_CLASSES))
        if k == sel["chosen_k"]:
            cm = confusion_matrix(yte, p, C.N_CLASSES)
            pd.DataFrame(cm, index=fdict["class_names"], columns=fdict["class_names"]).to_csv(
                cm_dir / f"test_knn_mrmr_k{k}.csv")
    mval["test_acc"], mval["test_f1"] = test_acc, test_f1
    mval.insert(1, "knn_setting", f"K={K}, {metric}")
    mval.to_csv(C.TABLES_DIR / "table_1_4_mrmr.csv", index=False)
    print(mval[["k", "val_acc", "test_acc", "selection_s", "chosen"]].to_string(index=False))
