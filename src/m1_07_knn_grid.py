"""Step 7: K-NN grid search on VAL (Table 1.3, VAL part) for the nine feature sets.

K in {3, 5, 9, 15} x distance in {euclidean, cosine}, uniform weights, features standardised
with TRAIN statistics. The 1-NN (Euclidean) VAL accuracy is recorded as well. TEST is not
touched here; the chosen setting per feature set goes to results/logs/knn_choice.json.
"""
import pandas as pd

from pets import config as C
from pets.features import FEATURE_SETS, dictionary, load_feature_set, load_labels
from pets.knn import KNNClassifier
from pets.metrics import accuracy, macro_f1
from pets.utils import save_json

if __name__ == "__main__":
    fdict = dictionary()
    ytr, yva = load_labels("train"), load_labels("val")
    rows, choice = [], {}
    for fs in FEATURE_SETS:
        Xtr, Xva = load_feature_set(fs, "train", fdict), load_feature_set(fs, "val", fdict)
        p1 = KNNClassifier(1, "euclidean").fit(Xtr, ytr).predict(Xva)
        choice[fs] = {"n_features": Xtr.shape[1], "val_acc_1nn": accuracy(yva, p1),
                      "val_f1_1nn": macro_f1(yva, p1, C.N_CLASSES)}
        val_acc = {}
        for metric in C.KNN_DISTANCES:
            preds = KNNClassifier(max(C.KNN_KS), metric).fit(Xtr, ytr).predict_many_k(Xva, C.KNN_KS)
            for k in C.KNN_KS:
                val_acc[(k, metric)] = accuracy(yva, preds[k])
                rows.append({"feature_set": fs, "K": k, "distance": metric, "val_acc": val_acc[(k, metric)],
                             "val_f1": macro_f1(yva, preds[k], C.N_CLASSES)})
        # highest VAL accuracy; ties go to the smaller K, then to Euclidean
        k_best, d_best = max(val_acc, key=lambda km: (val_acc[km], -km[0], km[1] == "euclidean"))
        choice[fs].update({"K": k_best, "distance": d_best, "val_acc_knn": val_acc[(k_best, d_best)]})
        print(f"{fs:12s} d={Xtr.shape[1]:5d}  1-NN={choice[fs]['val_acc_1nn']:.4f}  "
              f"best K-NN: K={k_best:2d} {d_best:9s} acc={val_acc[(k_best, d_best)]:.4f}")
    df = pd.DataFrame(rows)
    df["chosen"] = [choice[r.feature_set]["K"] == r.K and choice[r.feature_set]["distance"] == r.distance
                    for r in df.itertuples()]
    df.to_csv(C.TABLES_DIR / "knn_grid_val.csv", index=False)
    save_json(choice, C.LOGS_DIR / "knn_choice.json")
