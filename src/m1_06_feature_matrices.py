"""Step 6: save the feature matrices and the feature dictionary to features/.

features/{handcrafted,backbone,bovw,all}_{train,val,test}.npy  float32, rows follow splits/*.csv
features/y_{train,val,test}.npy                               int64 breed labels 0..36
features/feature_dictionary.json                              one entry per column of ALL
features/bovw_vocabulary.npy                                  the chosen visual words
"""
import numpy as np

from pets import config as C
from pets import descriptors as D
from pets.backbone import MODEL_NAME, WEIGHTS
from pets.data import class_names, labels
from pets.preprocess import PreprocConfig
from pets.utils import load_json, save_json

RGB_EDGES = np.linspace(0, 256, D.COLOUR_RGB_BINS + 1)


def colour_doc(name: str) -> str:
    parts = name.split(".")
    if parts[1] == "moment":
        ch, m = parts[2], parts[3]
        scale = {"R": "R/255", "G": "G/255", "B": "B/255", "H": "OpenCV hue/180 (0-1 = 0-360 deg)",
                 "S": "S/255", "V": "V/255"}[ch]
        what = {"mean": "mean", "std": "standard deviation (population)", "skew": "skewness E[(x-mu)^3]/sigma^3",
                "kurt": "excess kurtosis E[(x-mu)^4]/sigma^4 - 3"}[m]
        return f"{what} of channel {ch} over all pixels, values {scale}"
    if parts[1] == "hist":
        ch, b = parts[2], int(parts[3][3:])
        return (f"fraction of pixels with {ch} in [{RGB_EDGES[b]:.0f}, {RGB_EDGES[b + 1]:.0f}) "
                f"({D.COLOUR_RGB_BINS}-bin histogram, sums to 1)")
    b = int(parts[2][3:])
    w = 360 / D.COLOUR_HUE_BINS
    return f"fraction of pixels with hue in [{b * w:.0f}, {(b + 1) * w:.0f}) deg ({D.COLOUR_HUE_BINS}-bin hue histogram)"


def lbp_doc(name: str, res: int) -> str:
    _, region, code = name.split(".")
    c = int(code[4:])
    meaning = (f"uniform pattern with {c} of {D.LBP_P} neighbours >= centre" if c <= D.LBP_P
               else "any non-uniform pattern (> 2 bit transitions)")
    if region == "full":
        where = "the whole image"
    else:
        r, cc = int(region[6]), int(region[8])
        size = res // D.LBP_GRID
        where = f"cell row {r}, col {cc} of a {D.LBP_GRID}x{D.LBP_GRID} grid ({size}x{size} px)"
    return (f"fraction of pixels in {where} with rotation-invariant uniform LBP code {c} ({meaning}); "
            f"P={D.LBP_P}, R={D.LBP_R:g}, bilinear interpolation, greyscale")


GLCM_FORMULA = {
    "contrast": "sum_ij P(i,j)(i-j)^2",
    "homogeneity": "sum_ij P(i,j)/(1+(i-j)^2)",
    "energy": "sqrt(sum_ij P(i,j)^2)",
    "correlation": "sum_ij P(i,j)(i-mu_i)(j-mu_j)/(sigma_i sigma_j)",
    "entropy": "-sum_ij P(i,j) log2 P(i,j)",
}


def glcm_doc(name: str) -> str:
    _, d, a, prop = name.split(".")
    return (f"GLCM {prop} = {GLCM_FORMULA[prop]} for offset distance {d[1:]} px at {a[1:]} deg; greyscale "
            f"quantised to {D.GLCM_LEVELS} levels, symmetric, normalised to sum 1")


def hog_doc(name: str) -> str:
    _, block, cell, b = name.split(".")
    by, bx = int(block[7]), int(block.split("c")[-1])
    ci, cj = int(cell[4]), int(cell[5])
    lo = int(b[3:]) * 180 / D.HOG_BINS
    return (f"L2-Hys-normalised orientation histogram value of cell ({by + ci},{bx + cj}) inside block ({by},{bx}), "
            f"orientation bin {b[3:]} = [{lo:.0f}, {lo + 20:.0f}) deg unsigned; cells {D.HOG_CELL}x{D.HOG_CELL} px, "
            f"{D.HOG_BLOCK}x{D.HOG_BLOCK} cells per block, stride 1 cell; [-1,0,1] gradients on greyscale, "
            f"magnitude votes split linearly between the two nearest bins")


def hog_pooled_doc(name: str) -> str:
    _, region, b = name.split(".")
    r, c = int(region[8]), int(region[10])
    lo = int(b[3:]) * 180 / D.HOG_BINS
    return (f"mean, over region row {r}, col {c} of a {D.HOG_POOL_GRID}x{D.HOG_POOL_GRID} grid of cells, of the "
            f"block-normalised cell histograms (each cell averaged over the blocks containing it), "
            f"orientation bin [{lo:.0f}, {lo + 20:.0f}) deg")


if __name__ == "__main__":
    C.ensure_dirs()
    pre = load_json(C.LOGS_DIR / "preprocessing_choice.json")
    cfg = PreprocConfig(**pre["chosen"])
    bovw_info = load_json(C.LOGS_DIR / "bovw_cost.json")
    vocab_k = bovw_info["chosen_vocab_size"]
    res_hc = f"{cfg.resolution}x{cfg.resolution}"
    res_net = f"{C.NETWORK_RESOLUTION}x{C.NETWORK_RESOLUTION}"

    # ---- matrices
    shapes = {}
    for split in C.SPLITS:
        hc_npz = np.load(C.CACHE_DIR / f"hc_{split}.npz")
        hc = np.hstack([hc_npz[f] for f in D.FAMILIES]).astype(np.float32)
        bb = np.load(C.CACHE_DIR / f"backbone_{split}.npy").astype(np.float32)
        bw = np.load(C.CACHE_DIR / f"bovw_{split}.npy").astype(np.float32)
        al = np.hstack([hc, bb, bw]).astype(np.float32)
        for m, X in (("handcrafted", hc), ("backbone", bb), ("bovw", bw), ("all", al)):
            np.save(C.FEATURES_DIR / f"{m}_{split}.npy", X)
            shapes[f"{m}_{split}"] = list(X.shape)
        np.save(C.FEATURES_DIR / f"y_{split}.npy", labels(split))
    np.save(C.FEATURES_DIR / "bovw_vocabulary.npy", np.load(C.CACHE_DIR / "bovw_vocab.npy"))

    # ---- dictionary
    hc_names = D.handcrafted_names(cfg.resolution)
    docs = {"colour": colour_doc, "lbp": lambda n: lbp_doc(n, cfg.resolution), "glcm": glcm_doc,
            "hog": hog_doc, "hog_pooled": hog_pooled_doc}
    entries, families = [], {}
    col = 0
    for fam in D.FAMILIES:
        start = col
        for name in hc_names[fam]:
            entries.append({"index": col, "name": name, "method": "handcrafted", "family": fam,
                            "method_index": col, "computation": docs[fam](name),
                            "preprocessing": cfg.describe(), "resolution": res_hc})
            col += 1
        families[fam] = {"method": "handcrafted", "handcrafted_columns": [start, col], "all_columns": [start, col]}
    n_hc = col
    bb_dim = shapes["backbone_train"][1]
    for i in range(bb_dim):
        entries.append({"index": col, "name": f"backbone.swin_t.dim{i:03d}", "method": "backbone", "family": "backbone",
                        "method_index": i,
                        "computation": (f"channel {i} of the frozen {MODEL_NAME} ({WEIGHTS}) output: patch embedding, "
                                        "4 Swin stages, final LayerNorm, global average pooling; classification head "
                                        "removed"),
                        "preprocessing": "resize to 224x224 (area), RGB scaled to [0,1], ImageNet mean/std normalisation",
                        "resolution": res_net})
        col += 1
    families["backbone"] = {"method": "backbone", "all_columns": [n_hc, col]}
    for i in range(vocab_k):
        entries.append({"index": col, "name": f"bovw.word{i:03d}", "method": "bovw", "family": "bovw",
                        "method_index": i,
                        "computation": (f"fraction of the image's SIFT descriptors whose nearest visual word (Euclidean) "
                                        f"is word {i}; vocabulary of {vocab_k} k-means centres fitted on <= "
                                        f"{C.BOVW_MAX_DESC_PER_IMAGE} TRAIN descriptors per image; histogram L1-normalised"),
                        "preprocessing": "resize to 224x224 (area), greyscale; OpenCV SIFT keypoints and descriptors",
                        "resolution": res_net})
        col += 1
    families["bovw"] = {"method": "bovw", "all_columns": [n_hc + bb_dim, col]}

    fdict = {
        "schema": {
            "description": "One entry per column of the ALL matrix (features/all_<split>.npy). The method matrices "
                           "(handcrafted, backbone, bovw) hold the same columns in the same order; method_index is "
                           "the column inside the method matrix.",
            "fields": {"index": "int, column in all_<split>.npy",
                       "name": "str, unique dotted name <family>.<part>...",
                       "method": "handcrafted | backbone | bovw",
                       "family": "colour | lbp | glcm | hog | hog_pooled | backbone | bovw",
                       "method_index": "int, column in <method>_<split>.npy",
                       "computation": "str, how the value is computed",
                       "preprocessing": "str, preprocessing applied before extraction",
                       "resolution": "str, image size the feature is computed at"},
        },
        "dataset": "Oxford-IIIT Pet (37 breeds)",
        "class_names": class_names(),
        "files": {k: {"shape": v, "dtype": "float32"} for k, v in shapes.items()},
        "label_files": {s: f"y_{s}.npy" for s in C.SPLITS},
        "row_order": {s: f"splits/{s}.csv" for s in C.SPLITS},
        "families": families,
        "n_features": {"handcrafted": n_hc, "backbone": bb_dim, "bovw": vocab_k, "all": col},
        "features": entries,
    }
    save_json(fdict, C.FEATURES_DIR / "feature_dictionary.json")
    print({k: v for k, v in fdict["n_features"].items()}, "entries:", len(entries))
