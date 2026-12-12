"""Milestone 2, step 12: every Milestone 2 figure, written to results/figures/ (fig_2_*.png).

Reads only result files (records, tables, the segmentation examples) and the raw images; no training, no TEST
decision. Architecture diagrams are drawn from the torchvision models built without weights (shapes and parameter
counts do not depend on them) and the frozen / fine-tuned / new status of the chosen settings.
"""
import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch, Patch

from pets import config as C
from pets.classify import build_classifier, freeze
from pets.data import load_images, load_masks, load_split
from pets.features import dictionary
from pets.segment import build_instance, build_semantic
from pets.trials import load_records
from pets.utils import load_json

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
F = C.FIGURES_DIR
NET_LABEL = {"resnet50": "ResNet-50", "swin_t": "Swin-T", "convnext_tiny": "ConvNeXt-T"}
NET_COLOUR = {"resnet50": "#2f6db3", "swin_t": "#e08a2c", "convnext_tiny": "#3a9a5b"}
STATUS = {"frozen": ("#c9d3df", "pretrained, frozen"), "tuned": ("#f6c48f", "pretrained, fine-tuned"),
          "new": ("#a8dcb0", "new, trained from scratch"), "none": ("#f2f2f2", "no parameters")}


def count(mod) -> int:
    return sum(p.numel() for p in mod.parameters())


def fmt_params(n: int) -> str:
    return f"{n / 1e6:.2f} M" if n >= 1e5 else (f"{n / 1e3:.1f} k" if n else "0")


def chosen_settings() -> dict:
    """The setting whose TEST result is reported for each network: the tuned one for the searched network."""
    c1, c2 = load_json(C.LOGS_DIR / "m2_stage1_choice.json"), load_json(C.LOGS_DIR / "m2_stage2_choice.json")
    rec1 = {(r["model"], r["params"]["trial"]): r for r in load_records(C.LOGS_DIR / "m2_stage1")}
    out = {m: rec1[(m, c1["best_trial"][m])]["params"] for m in C.M2_CLASSIFIERS}
    out[c2["model"]] = c2["best_params"]
    return out


# ------------------------------------------------------------------ architecture diagrams
def draw_blocks(blocks, title, note, fname, width=13.5):
    """blocks: (title, detail, status) left to right."""
    n = len(blocks)
    fig, ax = plt.subplots(figsize=(width, 3.7))
    step = 1.6
    ax.set_xlim(0, n * step + 0.2), ax.set_ylim(0, 3.7), ax.axis("off")
    for i, (t, sub, st) in enumerate(blocks):
        x = 0.1 + i * step
        ax.add_patch(FancyBboxPatch((x, 0.95), 1.35, 1.65, boxstyle="round,pad=0.02", fc=STATUS[st][0], ec="#333333", lw=0.8))
        ax.text(x + 0.675, 2.12, t, ha="center", va="center", fontsize=6.2, weight="bold")
        ax.text(x + 0.675, 1.28, sub, ha="center", va="center", fontsize=6.3)
        if i < n - 1:
            ax.annotate("", xy=(x + step, 1.77), xytext=(x + 1.35, 1.77), arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.text(0.1, 3.45, title, fontsize=10, weight="bold")
    ax.text(0.1, 0.38, note, fontsize=7.2, va="center")
    ax.legend(handles=[Patch(fc=v[0], ec="#333333", label=v[1]) for v in STATUS.values()], loc="upper left",
              bbox_to_anchor=(0.0, 0.9), ncol=4, fontsize=7, frameon=False)
    fig.savefig(F / fname)
    plt.close(fig)


def shapes_through(modules, x):
    out = []
    for m in modules:
        x = m(x)
        out.append(tuple(x.shape[1:]))
    return out, x


def fig_classifier_architectures(settings):
    for name in C.M2_CLASSIFIERS:
        p = settings[name]
        model, groups = build_classifier(name, dropout=p["dropout"], pretrained=False)
        k = p["frozen_stages"]
        freeze(groups, k)
        st = lambda i: "frozen" if i < k else "tuned"
        model.eval()
        with torch.no_grad():
            if name == "resnet50":
                m = model
                s, _ = shapes_through([torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1), m.layer2,
                                       m.layer3, m.layer4], torch.zeros(1, 3, 224, 224))
                blocks = [("Input", "3 x 224 x 224\nImageNet mean/std", "none"),
                          ("Stem + layer1\n7x7 conv, max pool,\n3 bottlenecks", f"{s[0][0]} x {s[0][1]} x {s[0][2]}\n{fmt_params(count(groups[0]))}", st(0)),
                          ("layer2\n4 bottlenecks", f"{s[1][0]} x {s[1][1]} x {s[1][2]}\n{fmt_params(count(m.layer2))}", st(1)),
                          ("layer3\n6 bottlenecks", f"{s[2][0]} x {s[2][1]} x {s[2][2]}\n{fmt_params(count(m.layer3))}", st(2)),
                          ("layer4\n3 bottlenecks", f"{s[3][0]} x {s[3][1]} x {s[3][2]}\n{fmt_params(count(m.layer4))}", st(3)),
                          ("Global average\npooling", "2048", "none"),
                          (f"Head: dropout {p['dropout']}\n+ linear", f"2048 -> 37\n{fmt_params(count(m.fc))}", "new"),
                          ("Output", "37 breed scores", "none")]
                note = ("Bottleneck block: 1x1 conv (reduce), 3x3 conv, 1x1 conv (expand), each with BatchNorm, plus a residual "
                        "connection. Frozen stages keep their BatchNorm statistics (eval mode).")
            else:
                f = model.features
                s, _ = shapes_through([torch.nn.Sequential(f[0], f[1]), torch.nn.Sequential(f[2], f[3]),
                                       torch.nn.Sequential(f[4], f[5]), torch.nn.Sequential(f[6], f[7])],
                                      torch.zeros(1, 3, 224, 224))
                if name == "swin_t":   # channels last
                    dims = [f"{a} x {b} x {c}" for a, b, c in s]
                    depth, unit = [2, 2, 6, 2], "Swin blocks"
                    heads = [3, 6, 12, 24]
                    first = "Patch embedding\n4x4, 96 ch\n+ stage 1"
                    tail = ("LayerNorm +\naverage pooling", "768", count(model.norm))
                    head_mod = model.head
                    note = ("Swin block: LayerNorm, self-attention inside 7x7 windows (shifted by half a window in every second "
                            "block), LayerNorm, MLP; residual connections. Between stages, patch merging joins 2x2 tokens.")
                else:
                    dims = [f"{c} x {a} x {b}" for c, a, b in s]
                    depth, unit = [3, 3, 9, 3], "ConvNeXt blocks"
                    heads = None
                    first = "Stem 4x4 conv\nstride 4, 96 ch\n+ stage 1"
                    tail = ("Average pooling\n+ LayerNorm", "768", count(model.classifier[0]))
                    head_mod = model.classifier[2]
                    note = ("ConvNeXt block: 7x7 depthwise conv, LayerNorm, 1x1 conv to 4x channels, GELU, 1x1 conv back, "
                            "layer scale, residual connection. Between stages, LayerNorm + 2x2 stride-2 conv halves the grid.")
                blocks = [("Input", "3 x 224 x 224\nImageNet mean/std", "none")]
                for i in range(4):
                    t = first if i == 0 else f"Down-sampling\n+ stage {i + 1}"
                    t += f"\n{depth[i]} {unit}" + (f"\n{heads[i]} heads" if heads else "")
                    blocks.append((t, f"{dims[i]}\n{fmt_params(count(groups[i]))}", st(i)))
                blocks += [(tail[0], f"{tail[1]}\n{fmt_params(tail[2])}", "tuned"),
                           (f"Head: dropout {p['dropout']}\n+ linear", f"768 -> 37\n{fmt_params(count(head_mod))}", "new"),
                           ("Output", "37 breed scores", "none")]
        total, trainable = count(model), sum(q.numel() for q in model.parameters() if q.requires_grad)
        title = (f"{NET_LABEL[name]} (torchvision, ImageNet-1K weights): {fmt_params(total)} parameters, "
                 f"{fmt_params(trainable)} trained with the chosen setting ({k} of 4 stages frozen)")
        draw_blocks(blocks, title, note, f"fig_2_arch_{name}.png")


def fig_segmentation_architectures():
    sem = build_semantic(pretrained=False).eval()
    b = sem.backbone
    with torch.no_grad():
        feat = b(torch.zeros(1, 3, 256, 256))["out"]
    blocks = [("Input", "3 x 256 x 256\nImageNet mean/std", "none"),
              ("ResNet-50 stem\n+ layer1", f"256 x 64 x 64\n{fmt_params(count(b.conv1) + count(b.bn1) + count(b.layer1))}", "tuned"),
              ("layer2", f"512 x 32 x 32\n{fmt_params(count(b.layer2))}", "tuned"),
              ("layer3 (dilated 2)", f"1024 x 32 x 32\n{fmt_params(count(b.layer3))}", "tuned"),
              ("layer4 (dilated 4)", f"{feat.shape[1]} x {feat.shape[2]} x {feat.shape[3]}\n{fmt_params(count(b.layer4))}", "tuned"),
              ("ASPP: 1x1 conv,\n3x3 rates 12/24/36,\nimage pooling", f"256 x 32 x 32\n{fmt_params(count(sem.classifier[0]))}", "tuned"),
              ("3x3 conv + BN\n+ ReLU", f"256 x 32 x 32\n{fmt_params(count(sem.classifier[1]) + count(sem.classifier[2]))}", "tuned"),
              ("1x1 conv\n(new head)", f"3 x 32 x 32\n{fmt_params(count(sem.classifier[4]))}", "new"),
              ("Bilinear\nup-sampling x8", "3 x 256 x 256\nper-pixel scores", "none")]
    draw_blocks(blocks, f"Semantic model: DeepLabV3-ResNet50 (COCO-pretrained, VOC labels): {fmt_params(count(sem))} parameters, all trained",
                "Output stride 8: layer3 and layer4 use dilated convolutions instead of striding. The 21-class VOC output layer and "
                "the auxiliary head are replaced by one 3-class 1x1 convolution (background, pet, border).",
                "fig_2_arch_deeplabv3.png", width=14.5)

    ins = build_instance(pretrained=False)
    body = ins.backbone.body
    fpn, rpn, rh = ins.backbone.fpn, ins.rpn, ins.roi_heads
    blocks = [("Input", "3 x 256 x 256\n(transform keeps 256)", "none"),
              ("ResNet-50 stem\n+ layer1", f"256 x 64 x 64\n{fmt_params(count(body.conv1) + count(body.layer1))}", "frozen"),
              ("ResNet-50\nlayer2-4", f"512-2048 ch, 32-8 px\n{fmt_params(count(body.layer2) + count(body.layer3) + count(body.layer4))}", "tuned"),
              ("FPN\n5 levels, 256 ch", f"64 to 4 px\n{fmt_params(count(fpn))}", "tuned"),
              ("RPN\n3 anchors per place", f"proposals\n{fmt_params(count(rpn))}", "tuned"),
              ("RoIAlign +\nbox head (2 FC)", f"1024 per RoI\n{fmt_params(count(rh.box_head))}", "tuned"),
              ("Box predictor\n(new: pet / bg)", f"2 scores + 8 box\n{fmt_params(count(rh.box_predictor))}", "new"),
              ("RoIAlign +\nmask head (4 conv)", f"256 x 14 x 14\n{fmt_params(count(rh.mask_head))}", "tuned"),
              ("Mask predictor\n(new: pet / bg)", f"2 x 28 x 28\n{fmt_params(count(rh.mask_predictor))}", "new")]
    draw_blocks(blocks, f"Instance model: Mask R-CNN ResNet-50 FPN (COCO-pretrained): {fmt_params(count(ins))} parameters",
                "torchvision keeps the stem and layer1 frozen when it loads pretrained weights (3 trainable backbone stages); all "
                "BatchNorm layers are frozen. Loss: RPN objectness + RPN box + classifier + box regression + mask (binary cross-entropy).",
                "fig_2_arch_maskrcnn.png", width=15.5)


# ------------------------------------------------------------------ curves
def fig_classifier_curves(settings):
    rec1 = {(r["model"], r["params"]["trial"]): r for r in load_records(C.LOGS_DIR / "m2_stage1")}
    rec2 = {r["params"]["trial"]: r for r in load_records(C.LOGS_DIR / "m2_stage2")}
    c1, c2 = load_json(C.LOGS_DIR / "m2_stage1_choice.json"), load_json(C.LOGS_DIR / "m2_stage2_choice.json")
    runs = [(f"{NET_LABEL[m]} (step 1, trial {c1['best_trial'][m]})", rec1[(m, c1["best_trial"][m])]) for m in C.M2_CLASSIFIERS]
    runs.append((f"{NET_LABEL[c2['model']]} tuned (step 2, trial {c2['best_trial']})", rec2[c2["best_trial"]]))
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.4), sharex="col")
    for j, (title, r) in enumerate(runs):
        cv = pd.DataFrame(r["curves"])
        a = axes[0, j]
        a.plot(cv.epoch, cv.train_loss, "o-", ms=2.5, label="TRAIN (augmented)")
        a.plot(cv.epoch, cv.val_loss, "s-", ms=2.5, label="VAL")
        a.set_title(title)
        b = axes[1, j]
        b.plot(cv.epoch, 100 * cv.train_acc, "o-", ms=2.5, label="TRAIN (augmented)")
        b.plot(cv.epoch, 100 * cv.val_acc, "s-", ms=2.5, label="VAL")
        b.axvline(r["best_epoch"], color="#888888", ls=":", lw=0.9)
        b.set_xlabel("epoch"), b.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        b.set_ylim(min(80, 100 * cv.val_acc.min() - 2), 100.5)
    axes[0, 0].set_ylabel("loss (cross-entropy)")
    axes[1, 0].set_ylabel("accuracy (%)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Classifiers: training and validation curves of the chosen runs (dotted line: best VAL epoch, whose weights are kept)", y=1.0)
    fig.tight_layout()
    fig.savefig(F / "fig_2_1_classifier_curves.png")
    plt.close(fig)

    # every step 1 trial, VAL accuracy per epoch
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for ax, m in zip(axes, C.M2_CLASSIFIERS):
        for t in range(C.M2_STAGE1_TRIALS):
            cv = pd.DataFrame(rec1[(m, t)]["curves"])
            best = t == c1["best_trial"][m]
            ax.plot(cv.epoch, 100 * cv.val_acc, "-", lw=1.8 if best else 0.8, color=NET_COLOUR[m] if best else "#9a9a9a",
                    label=f"trial {t}" + (" (chosen)" if best else ""))
        ax.set_title(f"{NET_LABEL[m]}: VAL accuracy of all 8 trials")
        ax.set_xlabel("epoch")
        ax.set_ylim(40, 100)
    axes[0].set_ylabel("VAL accuracy (%)")
    fig.tight_layout()
    fig.savefig(F / "fig_2_1b_stage1_val_curves.png")
    plt.close(fig)


def fig_segmentation_curves():
    sem, ins = load_records(C.LOGS_DIR / "m2_semantic"), load_records(C.LOGS_DIR / "m2_instance")
    cs, ci = load_json(C.LOGS_DIR / "m2_semantic_choice.json"), load_json(C.LOGS_DIR / "m2_instance_choice.json")
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.1))
    for r in sorted(sem, key=lambda r: r["params"]["trial"]):
        cv = pd.DataFrame(r["curves"])
        lab = f"lr {r['params']['lr']:g}" + (" (chosen)" if r["params"]["trial"] == cs["best_trial"] else "")
        lab += f", {r['max_epochs']}-epoch budget" if r["params"].get("extends") is not None else ""
        axes[0].plot(cv.epoch, cv.train_loss, "o-", ms=2.5, label=lab)
        axes[1].plot(cv.epoch, 100 * cv.val_miou, "o-", ms=2.5, label=lab)
    for r in sorted(ins, key=lambda r: r["params"]["trial"]):
        cv = pd.DataFrame(r["curves"])
        lab = f"lr {r['params']['lr']:g}" + (" (chosen)" if r["params"]["trial"] == ci["best_trial"] else "")
        axes[2].plot(cv.epoch, cv.train_total, "o-", ms=2.5, label=lab)
        axes[3].plot(cv.epoch, 100 * cv.val_mask_ap, "o-", ms=2.5, label=lab + " mask")
        axes[3].plot(cv.epoch, 100 * cv.val_box_ap, "--", lw=0.9, color=axes[3].lines[-1].get_color(), label=lab + " box")
    for ax, t, y in zip(axes, ["DeepLabV3: TRAIN loss", "DeepLabV3: VAL mean IoU", "Mask R-CNN: TRAIN loss (sum)",
                               "Mask R-CNN: VAL AP 0.5:0.95"], ["pixel cross-entropy", "mean IoU (%)", "multi-task loss", "AP (%)"]):
        ax.set_title(t), ax.set_xlabel("epoch"), ax.set_ylabel(y), ax.legend(fontsize=6.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(F / "fig_2_2_segmentation_curves.png")
    plt.close(fig)


# ------------------------------------------------------------------ hyper-parameters
def fig_hyperparameters():
    s1 = pd.read_csv(C.TABLES_DIR / "m2_stage1_trials.csv")
    s2 = pd.read_csv(C.TABLES_DIR / "table_2_4_tuning.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.0), sharey=True)
    for ax, col, log in zip(axes, ["lr", "weight_decay", "frozen_stages"], [True, True, False]):
        for m in C.M2_CLASSIFIERS:
            d = s1[s1.model == m]
            jit = 0 if log else (list(C.M2_CLASSIFIERS).index(m) - 1) * 0.12
            ax.scatter(d[col] + jit, 100 * d.val_acc, s=22, color=NET_COLOUR[m], label=NET_LABEL[m], alpha=0.85)
        ax.set_xscale("log" if log else "linear"), ax.set_xlabel(col.replace("_", " "))
    axes[0].set_ylabel("VAL accuracy (%)"), axes[0].legend(fontsize=7)
    fig.suptitle("Step 1: VAL accuracy of the 8 trials per network against the three settings that vary", y=1.02)
    fig.tight_layout()
    fig.savefig(F / "fig_2_3a_stage1_hyperparameters.png")
    plt.close(fig)

    cols = ["lr", "weight_decay", "frozen_stages", "batch_size", "dropout", "label_smoothing", "augmentation"]
    fig, axes = plt.subplots(1, 7, figsize=(15, 2.9), sharey=True)
    order = {"weak": 0, "medium": 1, "strong": 2}
    for ax, col in zip(axes, cols):
        x = s2[col].map(order) if col == "augmentation" else s2[col]
        ax.scatter(x, 100 * s2.val_acc, s=18, color="#7a7a7a")
        ch = s2[s2.chosen]
        ax.scatter(ch[col].map(order) if col == "augmentation" else ch[col], 100 * ch.val_acc, s=60, marker="*",
                   color="#d62728", zorder=3, label="chosen")
        if col in ("lr", "weight_decay"):
            ax.set_xscale("log")
        if col == "augmentation":
            ax.set_xticks([0, 1, 2], ["weak", "medium", "strong"])
        ax.set_xlabel(col.replace("_", " "))
    axes[0].set_ylabel("VAL accuracy (%)"), axes[0].legend(fontsize=7)
    net = load_json(C.LOGS_DIR / "m2_stage2_choice.json")["model"]
    fig.suptitle(f"Step 2: VAL accuracy of the 30 random-search trials on {NET_LABEL[net]} against each tuned hyper-parameter", y=1.03)
    fig.tight_layout()
    fig.savefig(F / "fig_2_3b_tuning_hyperparameters.png")
    plt.close(fig)


# ------------------------------------------------------------------ confusion matrices and predictions
def cat_dog_order():
    sp = load_split("train").drop_duplicates("label").sort_values("label")
    order = np.r_[sp.label[sp.species == "cat"].to_numpy(), sp.label[sp.species == "dog"].to_numpy()]
    return order, int((sp.species == "cat").sum())


def fig_confusions():
    order, n_cat = cat_dog_order()
    d = C.TABLES_DIR / "confusion_matrices"
    net = load_json(C.LOGS_DIR / "m2_stage2_choice.json")["model"]
    t21 = pd.read_csv(C.TABLES_DIR / "table_2_1_classifiers.csv")
    cm = pd.read_csv(d / f"test_m2_{net}_tuned.csv", index_col=0).iloc[order, order]
    names = list(cm.index)
    a = cm.to_numpy().astype(float)
    an = a / a.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(9, 8.2))
    im = ax.imshow(an, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(37), names, rotation=90, fontsize=6.5), ax.set_yticks(range(37), names, fontsize=6.5)
    ax.set_xlabel("predicted breed"), ax.set_ylabel("true breed")
    for i in range(37):
        for j in range(37):
            if a[i, j] > 0 and (i == j or an[i, j] >= 0.04):
                ax.text(j, i, int(a[i, j]), ha="center", va="center", fontsize=4.5, color="white" if an[i, j] > 0.5 else "black")
    ax.axvline(n_cat - 0.5, color="#e08a2c", lw=0.6), ax.axhline(n_cat - 0.5, color="#e08a2c", lw=0.6)
    fig.colorbar(im, fraction=0.04)
    acc = t21[t21.method == "stage 2 tuned"].test_acc.iloc[0]
    ax.set_title(f"{NET_LABEL[net]} tuned: TEST confusion matrix, accuracy {100 * acc:.1f}%\n"
                 "(row-normalised colour; counts on the diagonal and where >= 4% of a row; cats first, then dogs)")
    fig.savefig(F / "fig_2_4a_confusion_tuned.png")
    plt.close(fig)

    keys = [(m, f"test_m2_{m}.csv") for m in C.M2_CLASSIFIERS] + [("m1", "test_knn_backbone.csv")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    s1 = t21[t21.method == "stage 1 best"].set_index("network")
    for ax, (k, fn) in zip(axes, keys):
        a = pd.read_csv(d / fn, index_col=0).iloc[order, order].to_numpy().astype(float)
        ax.imshow(a / a.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks([]), ax.set_yticks([])
        ax.axvline(n_cat - 0.5, color="#e08a2c", lw=0.6), ax.axhline(n_cat - 0.5, color="#e08a2c", lw=0.6)
        acc = np.trace(a) / a.sum()
        ax.set_title(f"{NET_LABEL[k]} (step 1): {100 * acc:.1f}%" if k != "m1" else f"Milestone 1 best (K-NN): {100 * acc:.1f}%")
    fig.suptitle("TEST confusion matrices (rows = true breed, normalised; orange lines separate cats from dogs)", y=1.02)
    fig.tight_layout()
    fig.savefig(F / "fig_2_4b_confusion_all.png")
    plt.close(fig)


def thumb(image_id, size=160):
    img = cv2.cvtColor(cv2.imread(str(C.IMAGES_DIR / f"{image_id}.jpg")), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = size / max(h, w)
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def fig_classification_examples():
    names = dictionary()["class_names"]
    net = load_json(C.LOGS_DIR / "m2_stage2_choice.json")["model"]
    p = pd.read_csv(C.TABLES_DIR / "m2_test_predictions.csv")
    col = f"{net}_tuned"
    rng = np.random.default_rng(C.SEED)
    right = p.index[p[col] == p.label].to_numpy()
    wrong = p.index[p[col] != p.label].to_numpy()
    pick = list(rng.choice(right, 6, replace=False)) + list(rng.choice(wrong, min(6, len(wrong)), replace=False))
    fig, axes = plt.subplots(2, 6, figsize=(13, 5.0))
    for ax, i in zip(axes.ravel(), pick):
        r = p.loc[i]
        ax.imshow(thumb(r.image_id)), ax.axis("off")
        ok = r[col] == r.label
        m1 = "M1 right" if r.m1_backbone_knn == r.label else f"M1: {names[r.m1_backbone_knn]}"
        ax.set_title(f"true: {names[r.label]}\npred: {names[r[col]]}\n({m1})", fontsize=7, color="#1a7a2e" if ok else "#b02020")
    fig.suptitle(f"TEST predictions of the tuned {NET_LABEL[net]} next to the true breed: six right (green), six wrong (red), "
                 "chosen at random; the Milestone 1 K-NN prediction is shown in brackets", y=1.0)
    fig.tight_layout()
    fig.savefig(F / "fig_2_5a_classification_examples.png")
    plt.close(fig)


def fig_segmentation_examples():
    z = np.load(C.LOGS_DIR / "m2_seg_examples.npz")
    per = pd.read_csv(C.TABLES_DIR / "m2_seg_pet_iou_test.csv").set_index("image_id")
    cmap = matplotlib.colors.ListedColormap(["#2b2b2b", "#f0c05a", "#d9534f"])
    n = len(z["index"])
    fig, axes = plt.subplots(4, n, figsize=(1.75 * n, 7.4))
    for j in range(n):
        iid = str(z["image_id"][j])
        axes[0, j].imshow(z["image"][j])
        axes[1, j].imshow(z["truth"][j], cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        axes[2, j].imshow(z["semantic"][j], cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        axes[3, j].imshow(z["image"][j])
        axes[3, j].imshow(np.ma.masked_where(~z["instance"][j], z["instance"][j]), cmap="autumn", alpha=0.55, interpolation="nearest")
        axes[0, j].set_title(iid.replace("_", " "), fontsize=6.5)
        axes[2, j].set_title(f"pet IoU {per.loc[iid, 'semantic_iou']:.2f}", fontsize=6.5)
        axes[3, j].set_title(f"pet IoU {per.loc[iid, 'instance_iou']:.2f}", fontsize=6.5)
        for a in axes[:, j]:
            a.axis("off")
    for a, t in zip(axes[:, 0], ["TEST image", "ground truth", "DeepLabV3", "Mask R-CNN"]):
        a.text(-0.08, 0.5, t, transform=a.transAxes, rotation=90, ha="right", va="center", fontsize=8)
    fig.legend(handles=[Patch(fc=c, label=l) for c, l in zip(["#2b2b2b", "#f0c05a", "#d9534f"], C.SEG_CLASSES)],
               loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Segmentation on TEST (256 x 256): trimap classes and the Mask R-CNN pet mask (detections with score >= 0.5). "
                 "Pet IoU counts pet + border pixels on both sides.", y=0.995, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(F / "fig_2_5b_segmentation_examples.png")
    plt.close(fig)


def fig_label_errors():
    """TEST images whose trimap is wrong: pet and background swapped, or no pet pixel at all."""
    per = pd.read_csv(C.TABLES_DIR / "m2_seg_pet_iou_test.csv").set_index("image_id")
    ids = load_split("test")["image_id"].tolist()
    X, M = load_images("test", C.SEG_SIZE), load_masks("test", C.SEG_SIZE)
    cmap = matplotlib.colors.ListedColormap(["#2b2b2b", "#f0c05a", "#d9534f"])
    show = ["Maine_Coon_268", "Persian_268", "Persian_273", "Egyptian_Mau_20", "saint_bernard_60"]
    fig, axes = plt.subplots(2, len(show), figsize=(1.5 * len(show), 3.5))
    for j, iid in enumerate(show):
        i = ids.index(iid)
        axes[0, j].imshow(X[i]), axes[1, j].imshow(M[i], cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        axes[0, j].set_title(iid.replace("_", " "), fontsize=7)
        axes[1, j].set_title(f"IoU {per.loc[iid, 'semantic_iou']:.2f} / {per.loc[iid, 'instance_iou']:.2f}"
                             if iid in per.index else "excluded", fontsize=7)
        axes[0, j].axis("off"), axes[1, j].axis("off")
    fig.tight_layout()
    fig.savefig(F / "fig_2_5c_label_errors.png")
    plt.close(fig)


# ------------------------------------------------------------------ accuracy versus cost
def fig_accuracy_cost():
    t12 = pd.read_csv(C.TABLES_DIR / "table_1_2_feature_sets.csv").set_index("feature_set")
    t14 = pd.read_csv(C.TABLES_DIR / "table_1_4_mrmr.csv")
    t15 = pd.read_csv(C.TABLES_DIR / "table_1_5_cost.csv")
    ext = dict(zip(t15["item"], t15["time_ms_per_image"]))
    knn_ms = float(t15[(t15.component == "K-NN prediction (ALL)") & (t15["item"] == "K = 9, cosine")].time_ms_per_image.iloc[0])
    m1_ms = {"colour": ext["handcrafted: colour"], "lbp": ext["handcrafted: lbp"], "glcm": ext["handcrafted: glcm"],
             "hog": ext["handcrafted: hog"], "hog_pooled": ext["handcrafted: hog_pooled"],
             "handcrafted": ext["handcrafted (preprocessing + 5 families)"], "backbone": ext["backbone (Swin-T, frozen)"],
             "bovw": ext["BoVW: SIFT + word assignment"], "all": ext["ALL (sum of the three)"]}
    t21 = pd.read_csv(C.TABLES_DIR / "table_2_1_classifiers.csv")
    arch_ms = t21[t21.method == "stage 1 best"].set_index("network").ms_per_image_batch64.to_dict()
    s1 = pd.read_csv(C.TABLES_DIR / "m2_stage1_trials.csv")
    s2 = pd.read_csv(C.TABLES_DIR / "table_2_4_tuning.csv")
    net = load_json(C.LOGS_DIR / "m2_stage2_choice.json")["model"]
    gpu = str(t21.hardware.iloc[0]).replace("NVIDIA GeForce ", "")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax = axes[0]
    for fs, ms in m1_ms.items():
        ax.scatter(ms + knn_ms, 100 * t12.loc[fs, "nn1_val_acc"], marker="v", s=22, color="#8c8c8c")
        ax.scatter(ms + knn_ms, 100 * t12.loc[fs, "knn_val_acc"], marker="o", s=26, color="#555555")
        ax.annotate(fs.replace("_", " "), (ms + knn_ms, 100 * t12.loc[fs, "knn_val_acc"]), fontsize=6, xytext=(3, 2),
                    textcoords="offset points")
    mr_ms = float(t15[t15.component == "K-NN prediction (mRMR)"].time_ms_per_image.iloc[0]) + m1_ms["all"]
    ax.scatter([mr_ms] * len(t14), 100 * t14.val_acc, marker="D", s=20, color="#9467bd", label="M1 mRMR (k = 20, 50, 100), Apple M4 Pro")
    for m in C.M2_CLASSIFIERS:
        d = s1[s1.model == m]
        ax.scatter([arch_ms[m]] * len(d), 100 * d.val_acc, s=24, color=NET_COLOUR[m], alpha=0.75, label=f"M2 {NET_LABEL[m]}, 8 trials, {gpu}")
    ax.scatter([arch_ms[net] * 1.08] * len(s2), 100 * s2.val_acc, s=12, marker="x", color=NET_COLOUR[net],
               label=f"M2 {NET_LABEL[net]} search, 30 trials, {gpu}")
    ax.scatter([], [], marker="v", color="#8c8c8c", label="M1 feature set, 1-NN, Apple M4 Pro")
    ax.scatter([], [], marker="o", color="#555555", label="M1 feature set, tuned K-NN, Apple M4 Pro")
    ax.set_xscale("log"), ax.set_xlabel("inference time per image (ms, log scale)"), ax.set_ylabel("VAL accuracy (%)")
    ax.set_title("Every configuration of both milestones: accuracy versus inference cost\n(M1: extraction + K-NN on ALL features, an upper bound; M2: network at batch 64)", fontsize=8)
    ax.legend(fontsize=6.3, loc="center right")
    ax = axes[1]
    for m in C.M2_CLASSIFIERS:
        d = s1[s1.model == m]
        ax.scatter(d.train_s / 60, 100 * d.val_acc, s=24, color=NET_COLOUR[m], label=f"{NET_LABEL[m]}, step 1")
    ax.scatter(s2.train_s / 60, 100 * s2.val_acc, s=14, marker="x", color=NET_COLOUR[net], label=f"{NET_LABEL[net]}, step 2")
    ax.axhline(100 * t12.loc["backbone", "knn_val_acc"], color="#555555", ls="--", lw=0.9, label="M1 best (no training)")
    ax.set_xlabel("training time (min)"), ax.set_ylabel("VAL accuracy (%)"), ax.set_title("Milestone 2 trials: accuracy versus training time")
    ax.legend(fontsize=6.5)
    lo = min(80, 100 * min(s1.val_acc.min(), s2.val_acc.min()) - 2)
    ax.set_ylim(lo, 100)
    fig.tight_layout()
    fig.savefig(F / "fig_2_6_accuracy_cost.png")
    plt.close(fig)


if __name__ == "__main__":
    C.ensure_dirs()
    settings = chosen_settings()
    fig_classifier_architectures(settings)
    fig_segmentation_architectures()
    fig_classifier_curves(settings)
    fig_segmentation_curves()
    fig_hyperparameters()
    fig_confusions()
    fig_classification_examples()
    fig_segmentation_examples()
    fig_label_errors()
    fig_accuracy_cost()
    print(sorted(p.name for p in F.glob("fig_2_*.png")))
