"""Step 12: every Milestone 1 figure, written to results/figures/."""
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from pets import config as C
from pets import descriptors as D
from pets.data import load_images, load_split
from pets.features import FEATURE_SET_LABELS, FEATURE_SETS
from pets.preprocess import FILTERS, PreprocConfig, contrast_stretching, histogram, histogram_equalisation, \
    intensity_normalisation, preprocess, to_grey, to_hsv
from pets.utils import load_json

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
F = C.FIGURES_DIR
BLUE, ORANGE, GREY, GREEN = "#2f6db3", "#e08a2c", "#8c8c8c", "#3a9a5b"
EXAMPLE_BREEDS = ["Abyssinian", "Persian", "beagle", "pug"]


def example_rows(split="val", breeds=EXAMPLE_BREEDS):
    df = load_split(split)
    return [int(df.index[df.breed == b][0]) for b in breeds]


def plot_hist(ax, img):
    for c, col in enumerate(("#d62728", "#2ca02c", "#1f77b4")):
        ax.plot(histogram(img[..., c], 64, (0, 256)) / img[..., c].size, color=col, lw=0.8)
    ax.plot(histogram(to_grey(img), 64, (0, 256)) / img[..., 0].size, color="k", lw=1.0)
    ax.set_xticks([0, 32, 63], ["0", "128", "255"])
    ax.set_yticks([])


# ------------------------------------------------------------------ preprocessing examples
def fig_preprocessing_examples():
    rows = example_rows()[:2]
    names = load_split("val").breed.to_numpy()
    imgs = load_images("val", 64)
    steps = [("original 64 px", lambda im: im), ("3x3 mean", FILTERS["mean"]), ("Gaussian σ=1", FILTERS["gaussian"]),
             ("3x3 median", FILTERS["median"]), ("hist. equalisation", histogram_equalisation),
             ("contrast stretch", contrast_stretching), ("intensity norm.", intensity_normalisation)]
    fig, axes = plt.subplots(4, len(steps), figsize=(1.6 * len(steps), 6.4),
                             gridspec_kw={"height_ratios": [1.3, 0.7, 1.3, 0.7]})
    for r, idx in enumerate(rows):
        for c, (name, fn) in enumerate(steps):
            out = fn(imgs[idx])
            axes[2 * r, c].imshow(out)
            axes[2 * r, c].set_xticks([]), axes[2 * r, c].set_yticks([])
            axes[2 * r, c].set_title(name if r == 0 else "")
            plot_hist(axes[2 * r + 1, c], out)
        axes[2 * r, 0].set_ylabel(names[idx])
    fig.suptitle("Preprocessing steps (each applied alone to the 64 px image) and R, G, B, grey histograms", y=1.0)
    fig.savefig(F / "fig_1_1a_preprocessing_examples.png")
    plt.close(fig)

    idx = rows[0]
    fig, axes = plt.subplots(2, 3, figsize=(6, 3.6), gridspec_kw={"height_ratios": [1.3, 0.7]})
    for c, res in enumerate(C.HANDCRAFTED_RESOLUTIONS):
        im = load_images("val", res)[idx]
        axes[0, c].imshow(im), axes[0, c].set_xticks([]), axes[0, c].set_yticks([])
        axes[0, c].set_title(f"{res} x {res}")
        plot_hist(axes[1, c], im)
    fig.suptitle("Resolutions compared", y=1.0)
    fig.savefig(F / "fig_1_1b_resolutions.png")
    plt.close(fig)


def fig_preprocessing_accuracy():
    df = pd.read_csv(C.TABLES_DIR / "table_1_1_preprocessing.csv")
    df = df.drop_duplicates("config", keep="first").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 3))
    colours = [GREEN if ch else (GREY if ref else BLUE) for ch, ref in zip(df.chosen, df.is_reference)]
    ax.bar(range(len(df)), 100 * df.val_acc_1nn, color=colours)
    se = 100 * np.sqrt(df.val_acc_1nn * (1 - df.val_acc_1nn) / 736)
    ax.errorbar(range(len(df)), 100 * df.val_acc_1nn, yerr=se, fmt="none", ecolor="k", lw=0.8, capsize=2)
    ax.set_xticks(range(len(df)), [f"{s}\n{c.split('=')[1]}" for s, c in zip(df.stage, df.change)], fontsize=7)
    ax.set_ylabel("1-NN VAL accuracy (%)")
    ax.set_title("Preprocessing study: one change at a time (green = kept; bars ±1 binomial s.e.)")
    for i, v in enumerate(df.val_acc_1nn):
        ax.text(i, 100 * v + 1.3, f"{100 * v:.1f}", ha="center", fontsize=7)
    ax.set_ylim(0, 100 * df.val_acc_1nn.max() + 4)
    fig.savefig(F / "fig_1_1c_preprocessing_val_accuracy.png")
    plt.close(fig)


# ------------------------------------------------------------------ descriptor examples
def fig_descriptor_examples():
    cfg = PreprocConfig(**load_json(C.LOGS_DIR / "preprocessing_choice.json")["chosen"])
    rows = example_rows()
    df = load_split("val")
    imgs = load_images("val", cfg.resolution)
    fig, axes = plt.subplots(5, len(rows), figsize=(2.3 * len(rows), 9.5))
    for c, idx in enumerate(rows):
        im = preprocess(imgs[idx], cfg)
        g = to_grey(im)
        axes[0, c].imshow(im), axes[0, c].set_xticks([]), axes[0, c].set_yticks([])
        axes[0, c].set_title(f"{df.breed[idx]} ({df.species[idx]})")
        f = D.colour_features(im)
        rgb = f[24 : 24 + 48].reshape(3, 16)
        for k, col in enumerate(("#d62728", "#2ca02c", "#1f77b4")):
            axes[1, c].plot(rgb[k], color=col, lw=1)
        axes[1, c].set_title("RGB histograms (16 bins)")
        hue = f[72:]
        hue_cols = [cv2.cvtColor(np.uint8([[[int((b + 0.5) * 10), 255, 230]]]), cv2.COLOR_HSV2RGB)[0, 0] / 255 for b in range(18)]
        axes[2, c].bar(range(18), hue, color=hue_cols)
        axes[2, c].set_title("hue histogram (18 bins)")
        lbp = D.lbp_features(g)[:10]
        axes[3, c].bar(range(10), lbp, color=BLUE)
        axes[3, c].set_xticks(range(10), [str(i) if i < 9 else "nu" for i in range(10)], fontsize=7)
        axes[3, c].set_title("LBP riu2 histogram (whole image)")
        q = D.quantise(g)
        props = np.array([[D.glcm_props(D.glcm(q, d, a, D.GLCM_LEVELS)) for a in D.GLCM_ANGLES] for d in D.GLCM_DISTANCES]).mean(1)
        x = np.arange(len(D.GLCM_PROPS))
        for k, d in enumerate(D.GLCM_DISTANCES):
            norm = props[k] / np.array([10, 1, 1, 1, 8])  # scale contrast and entropy to a comparable range
            axes[4, c].bar(x + (k - 1) * 0.27, norm, width=0.27, label=f"d={d}",
                           color=[BLUE, ORANGE, GREEN][k])
        axes[4, c].set_xticks(x, ["contr/10", "homog", "energy", "corr", "entr/8"], fontsize=7, rotation=30)
        axes[4, c].set_title("GLCM statistics (mean of 4 angles)")
        if c == 0:
            axes[4, c].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(F / "fig_1_2a_descriptor_examples.png")
    plt.close(fig)


def hog_glyphs(ax, grey, cell, title):
    cells = D.hog_cells(grey, cell, D.HOG_BINS)
    ax.imshow(grey, cmap="gray", alpha=0.35)
    cy, cx, nb = cells.shape
    mx = cells.max() + 1e-9
    for i in range(cy):
        for j in range(cx):
            yc, xc = (i + 0.5) * cell - 0.5, (j + 0.5) * cell - 0.5
            for b in range(nb):
                ang = np.deg2rad((b + 0.5) * 180 / nb + 90)  # edge direction is perpendicular to gradient
                L = 0.5 * cell * cells[i, j, b] / mx
                ax.plot([xc - L * np.cos(ang), xc + L * np.cos(ang)], [yc + L * np.sin(ang), yc - L * np.sin(ang)],
                        color="#c0392b", lw=1.0)
    ax.set_xlim(-0.5, grey.shape[1] - 0.5), ax.set_ylim(grey.shape[0] - 0.5, -0.5)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(title)


def fig_visualisations():
    cfg = PreprocConfig(**load_json(C.LOGS_DIR / "preprocessing_choice.json")["chosen"])
    rows = example_rows()[:3]
    df = load_split("val")
    i64, i128, i224 = load_images("val", cfg.resolution), load_images("val", 128), load_images("val", 224)
    sift = cv2.SIFT_create()
    fig, axes = plt.subplots(len(rows), 5, figsize=(12, 2.6 * len(rows)))
    for r, idx in enumerate(rows):
        im = preprocess(i64[idx], cfg)
        g = to_grey(im)
        axes[r, 0].imshow(i224[idx]), axes[r, 0].set_xticks([]), axes[r, 0].set_yticks([])
        axes[r, 0].set_ylabel(df.breed[idx])
        hog_glyphs(axes[r, 1], g, D.HOG_CELL, f"HOG as used ({cfg.resolution} px, {D.HOG_CELL} px cells)")
        hog_glyphs(axes[r, 2], to_grey(i128[idx]), 8, "HOG, 128 px, 8 px cells (illustration)")
        codes = D.lbp_codes(g)
        lbp_im = axes[r, 3].imshow(codes, cmap="viridis", vmin=0, vmax=9, interpolation="nearest")
        fig.colorbar(lbp_im, ax=axes[r, 3], fraction=0.046, pad=0.02, ticks=[0, 3, 6, 9])
        axes[r, 3].set_xticks([]), axes[r, 3].set_yticks([])
        axes[r, 3].set_title("LBP riu2 codes (9 = non-uniform)")
        g224 = cv2.cvtColor(i224[idx], cv2.COLOR_RGB2GRAY)
        kps = sift.detect(g224, None)
        vis = cv2.drawKeypoints(cv2.cvtColor(g224, cv2.COLOR_GRAY2RGB), kps, None,
                                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        axes[r, 4].imshow(vis), axes[r, 4].set_xticks([]), axes[r, 4].set_yticks([])
        axes[r, 4].set_title(f"SIFT keypoints ({len(kps)})")
        if r > 0:
            for a in axes[r, 1:]:
                a.set_title("")
    axes[0, 0].set_title("input (224 px)")
    fig.tight_layout()
    fig.savefig(F / "fig_1_2b_hog_lbp_sift_visualisation.png")
    plt.close(fig)


# ------------------------------------------------------------------ K-NN and mRMR
def fig_knn_vs_K():
    grid = pd.read_csv(C.TABLES_DIR / "knn_grid_val.csv")
    choice = load_json(C.LOGS_DIR / "knn_choice.json")
    fig, axes = plt.subplots(3, 3, figsize=(9, 7.2), sharex=True)
    for ax, fs in zip(axes.ravel(), FEATURE_SETS):
        for metric, col in (("euclidean", BLUE), ("cosine", ORANGE)):
            g = grid[(grid.feature_set == fs) & (grid.distance == metric)].sort_values("K")
            ax.plot(g.K, 100 * g.val_acc, "o-", color=col, label=metric, ms=4)
        ax.plot([1], [100 * choice[fs]["val_acc_1nn"]], "s", color="k", ms=4, label="1-NN (Euclidean)")
        c = choice[fs]
        ax.plot([c["K"]], [100 * c["val_acc_knn"]], "o", mfc="none", mec=GREEN, ms=11, mew=1.6, label="chosen")
        ax.set_title(f"{FEATURE_SET_LABELS[fs]} ({c['n_features']} features)")
        ax.set_xticks([1, 3, 5, 9, 15])
    for ax in axes[:, 0]:
        ax.set_ylabel("VAL accuracy (%)")
    for ax in axes[-1]:
        ax.set_xlabel("K")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(F / "fig_1_3_knn_val_vs_K.png")
    plt.close(fig)


def fig_mrmr():
    t = pd.read_csv(C.TABLES_DIR / "table_1_4_mrmr.csv")
    t12 = pd.read_csv(C.TABLES_DIR / "table_1_2_feature_sets.csv").set_index("feature_set")
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.plot(t.k, 100 * t.val_acc, "o-", color=BLUE, label=f"mRMR on ALL ({t.knn_setting[0]})")
    ax.axhline(100 * t12.loc["all", "knn_val_acc"], color=GREY, ls="--", lw=1,
               label=f"ALL, no selection ({int(t12.loc['all', 'n_features'])} features)")
    ax.axhline(100 * t12.loc["backbone", "knn_val_acc"], color=ORANGE, ls=":", lw=1.2,
               label=f"Backbone alone ({int(t12.loc['backbone', 'n_features'])} features)")
    ch = t[t.chosen]
    ax.plot(ch.k, 100 * ch.val_acc, "o", mfc="none", mec=GREEN, ms=11, mew=1.6, label="chosen k")
    ax.set_xticks(list(t.k)), ax.set_xlabel("number of selected features k"), ax.set_ylabel("VAL accuracy (%)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("mRMR: VAL accuracy versus k")
    fig.savefig(F / "fig_1_4_mrmr_val_vs_k.png")
    plt.close(fig)


# ------------------------------------------------------------------ confusion matrices
def fig_confusions():
    d = C.TABLES_DIR / "confusion_matrices"
    t12 = pd.read_csv(C.TABLES_DIR / "table_1_2_feature_sets.csv").set_index("feature_set")
    # display order: the 12 cat breeds, then the 25 dog breeds (labels themselves are alphabetical)
    sp = load_split("train").drop_duplicates("label").sort_values("label")
    order = np.r_[sp.label[sp.species == "cat"].to_numpy(), sp.label[sp.species == "dog"].to_numpy()]
    n_cat = int((sp.species == "cat").sum())

    def load_cm(fs):
        cm = pd.read_csv(d / f"test_knn_{fs}.csv", index_col=0)
        return cm.iloc[order, order]

    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for ax, fs in zip(axes.ravel(), FEATURE_SETS):
        cm = load_cm(fs).to_numpy().astype(float)
        cm = cm / cm.sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{FEATURE_SET_LABELS[fs]}: TEST acc {100 * t12.loc[fs, 'knn_test_acc']:.1f}%")
        ax.set_xticks([]), ax.set_yticks([])
        ax.axvline(n_cat - 0.5, color=ORANGE, lw=0.6), ax.axhline(n_cat - 0.5, color=ORANGE, lw=0.6)
    fig.suptitle("TEST confusion matrices of the tuned K-NN (rows = true breed, normalised; "
                 "orange lines separate the 12 cat from the 25 dog breeds)", y=0.995)
    fig.tight_layout()
    fig.savefig(F / "fig_1_5a_confusion_all_feature_sets.png")
    plt.close(fig)

    names = list(load_cm("backbone").index)
    for fs, fname in (("backbone", "fig_1_5b_confusion_backbone.png"), ("handcrafted", "fig_1_5c_confusion_handcrafted.png")):
        cm = load_cm(fs).to_numpy().astype(float)
        cmn = cm / cm.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(9, 8.2))
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(37), names, rotation=90, fontsize=6.5)
        ax.set_yticks(range(37), names, fontsize=6.5)
        ax.set_xlabel("predicted breed"), ax.set_ylabel("true breed")
        for i in range(37):
            for j in range(37):
                if cm[i, j] > 0 and (i == j or cmn[i, j] >= 0.08):
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=4.5,
                            color="white" if cmn[i, j] > 0.5 else "black")
        ax.axvline(n_cat - 0.5, color=ORANGE, lw=0.6), ax.axhline(n_cat - 0.5, color=ORANGE, lw=0.6)
        fig.colorbar(im, fraction=0.04)
        ax.set_title(f"{FEATURE_SET_LABELS[fs]} + K-NN (K={int(t12.loc[fs, 'knn_K'])}, {t12.loc[fs, 'knn_distance']}): "
                     f"TEST confusion matrix\n(row-normalised colour; counts on the diagonal and where >= 8% of a row; cats first, then dogs)")
        fig.savefig(fname=F / fname)
        plt.close(fig)


# ------------------------------------------------------------------ Swin-T block diagram
def fig_swin_architecture():
    import torch
    from pets.backbone import build_model

    m = build_model(torch.device("cpu"))
    f = m.features
    count = lambda mod: sum(p.numel() for p in mod.parameters())
    p_embed, stages = count(f[0]), [count(f[i]) for i in (1, 3, 5, 7)]
    merges = [count(f[i]) for i in (2, 4, 6)]
    p_norm = count(m.norm)
    with torch.no_grad():
        x = torch.zeros(1, 3, 224, 224)
        shapes = []
        for layer in f:
            x = layer(x)
            shapes.append(tuple(x.shape[1:]))
    boxes = [
        ("Input image", "3 x 224 x 224\nImageNet mean/std", "#eeeeee"),
        ("Patch partition\n4x4 + linear\nembedding", f"-> 56 x 56 x 96\n{p_embed / 1e3:.1f} k params", "#dbe8f6"),
        ("Stage 1\n2 Swin blocks\n3 heads", f"56 x 56 x 96\n{stages[0] / 1e6:.2f} M", "#c6dbef"),
        ("Patch merging\n+ Stage 2\n2 blocks, 6 heads", f"28 x 28 x 192\n{(merges[0] + stages[1]) / 1e6:.2f} M", "#9ecae1"),
        ("Patch merging\n+ Stage 3\n6 blocks, 12 heads", f"14 x 14 x 384\n{(merges[1] + stages[2]) / 1e6:.2f} M", "#6baed6"),
        ("Patch merging\n+ Stage 4\n2 blocks, 24 heads", f"7 x 7 x 768\n{(merges[2] + stages[3]) / 1e6:.2f} M", "#4292c6"),
        ("LayerNorm +\nglobal average\npooling", f"-> 768\n{p_norm / 1e3:.1f} k params", "#dbe8f6"),
        ("Feature vector", "768-d, cached\nto features/", "#d9f0d3"),
    ]
    fig, ax = plt.subplots(figsize=(13, 3.1))
    ax.set_xlim(0, len(boxes) * 1.6 + 1.5), ax.set_ylim(0, 3.1), ax.axis("off")
    for i, (title, sub, col) in enumerate(boxes):
        x = 0.1 + i * 1.6
        ax.add_patch(FancyBboxPatch((x, 0.9), 1.35, 1.6, boxstyle="round,pad=0.02", fc=col, ec="#333333", lw=0.8))
        ax.text(x + 0.675, 2.05, title, ha="center", va="center", fontsize=6.6, weight="bold")
        ax.text(x + 0.675, 1.2, sub, ha="center", va="center", fontsize=6.6)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + 1.6, 1.7), xytext=(x + 1.35, 1.7), arrowprops=dict(arrowstyle="->", lw=0.9))
    x = 0.1 + len(boxes) * 1.6
    ax.add_patch(FancyBboxPatch((x, 0.9), 1.25, 1.6, boxstyle="round,pad=0.02", fc="white", ec="#b03030", lw=0.8, ls="--"))
    ax.text(x + 0.625, 1.7, "Linear head\n768 -> 1000\n(removed)", ha="center", va="center", fontsize=7, color="#b03030")
    ax.text(0.1, 0.35, f"All {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M parameters are ImageNet-1K pretrained "
            f"(Swin_T_Weights.IMAGENET1K_V1) and frozen (eval mode, no gradients). No layer is trained; no head is attached.\n"
            "Each Swin block: LayerNorm, window (W-MSA) or shifted-window (SW-MSA) self-attention over 7x7 windows, LayerNorm, MLP; residual connections.",
            fontsize=7.5)
    ax.text(0.1, 2.85, "Method 2: frozen Swin-Tiny feature extractor (torchvision)", fontsize=10, weight="bold")
    fig.savefig(F / "fig_1_6_swin_t_architecture.png")
    plt.close(fig)
    return shapes


if __name__ == "__main__":
    C.ensure_dirs()
    fig_preprocessing_examples()
    fig_preprocessing_accuracy()
    fig_descriptor_examples()
    fig_visualisations()
    fig_knn_vs_K()
    fig_mrmr()
    fig_confusions()
    print(fig_swin_architecture())
    print(sorted(p.name for p in F.glob("*.png")))
