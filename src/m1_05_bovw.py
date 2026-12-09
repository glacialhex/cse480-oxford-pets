"""Step 5: Bag of Visual Words (Method 3).

SIFT on the 224x224 greyscale images; a vocabulary is fitted with k-means on at most 200
descriptors per TRAIN image for each size in {100, 200, 500}; the size is chosen by 1-NN
(Euclidean, TRAIN-standardised) accuracy on VAL. TEST histograms are computed only for the
chosen vocabulary. Writes data/cache/bovw_{split}.npy, data/cache/bovw_vocab.npy,
results/tables/bovw_vocabulary.csv and results/logs/bovw_cost.json.
"""
import numpy as np
import pandas as pd

from pets import config as C
from pets.bovw import bovw_histograms, build_vocabulary, sample_descriptors, sift_descriptors
from pets.data import labels, load_images
from pets.knn import KNNClassifier
from pets.metrics import accuracy
from pets.utils import rss_mb, save_json

if __name__ == "__main__":
    descs, t_sift = {}, {}
    for split in C.SPLITS:
        descs[split], _, t_sift[split] = sift_descriptors(load_images(split, C.NETWORK_RESOLUTION))
        counts = np.array([len(d) for d in descs[split]])
        print(f"{split}: {t_sift[split] * 1000:.1f} ms/img SIFT, keypoints/img mean={counts.mean():.0f} "
              f"median={np.median(counts):.0f} min={counts.min()} zero={np.sum(counts == 0)}")
    sample = sample_descriptors(descs["train"], C.BOVW_MAX_DESC_PER_IMAGE, C.SEED)
    print("k-means sample:", sample.shape)

    ytr, yva = labels("train"), labels("val")
    rows, vocabs = [], {}
    for k in C.BOVW_VOCAB_SIZES:
        vocab, t_fit = build_vocabulary(sample, k, C.SEED)
        Htr, t_assign = bovw_histograms(descs["train"], vocab)
        Hva, _ = bovw_histograms(descs["val"], vocab)
        acc = accuracy(yva, KNNClassifier(1, "euclidean").fit(Htr, ytr).predict(Hva))
        rows.append({"vocab_size": k, "val_acc_1nn": acc, "kmeans_fit_s": t_fit,
                     "assign_ms_per_image": 1000 * t_assign})
        vocabs[k] = (vocab, Htr, Hva)
        print(f"vocab={k}: VAL 1-NN acc={acc:.4f}  k-means {t_fit:.1f}s")
    df = pd.DataFrame(rows)
    best_k = int(df.sort_values(["val_acc_1nn", "vocab_size"], ascending=[False, True]).iloc[0]["vocab_size"])
    df["chosen"] = df["vocab_size"] == best_k
    df.to_csv(C.TABLES_DIR / "bovw_vocabulary.csv", index=False)
    vocab, Htr, Hva = vocabs[best_k]
    Hte, t_assign_test = bovw_histograms(descs["test"], vocab)
    np.save(C.CACHE_DIR / "bovw_vocab.npy", vocab)
    for split, H in (("train", Htr), ("val", Hva), ("test", Hte)):
        np.save(C.CACHE_DIR / f"bovw_{split}.npy", H)
    kp = {s: [len(d) for d in descs[s]] for s in C.SPLITS}
    save_json({"chosen_vocab_size": best_k, "sift_time_per_image_s": t_sift,
               "assign_time_per_image_s": t_assign_test, "kmeans_sample_size": int(len(sample)),
               "kmeans_fit_s": {int(r["vocab_size"]): r["kmeans_fit_s"] for r in rows},
               "keypoints_mean": {s: float(np.mean(v)) for s, v in kp.items()},
               "keypoints_zero": {s: int(np.sum(np.array(v) == 0)) for s, v in kp.items()},
               "peak_rss_mb": rss_mb()}, C.LOGS_DIR / "bovw_cost.json")
    print("chosen vocabulary size:", best_k)
