"""Step 13: build report/m1_report.pdf from the template, the result tables and the figures.

Every number and table in the report is read from results/ and features/ here, so the PDF
always matches the files in the repository. The report uses the IEEE conference layout:
report/m1_report_template.tex (IEEEtran class) is filled in, written to report/m1_report.tex and
compiled with Tectonic, a self-contained LaTeX engine that also runs BibTeX for report/refs.bib.
"""
import datetime
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from pets import config as C
from pets.features import FEATURE_SET_LABELS, FEATURE_SETS
from pets.utils import load_json

REPORT = C.ROOT / "report"
STUDENT_NAME = "Youssef Mohammed Mahmoud Helmy Ismail"
STUDENT_ID = "20p7954"
COURSE = "CSE480 Machine Vision"
TITLE = "Features and nearest-neighbour classification on Oxford-IIIT Pet"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def num(x, d=1):
    return f"{100 * x:.{d}f}"


TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
               "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex_escape(text: str) -> str:
    """Plain text -> LaTeX: escape the characters that LaTeX treats as commands."""
    return "".join(TEX_SPECIAL.get(ch, ch) for ch in text)


def tex_inline(value) -> str:
    """A table cell: plain text, with **bold** and `code` marked as in Markdown."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = tex_escape(str(value))
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    return re.sub(r"`(.+?)`", r"\\texttt{\1}", text)


LINE_BREAK = r"\\"


def frame(columns: list[str], *values) -> pd.DataFrame:
    """A table whose column names may repeat (e.g. 'VAL acc' under two different group headings)."""
    df = pd.DataFrame({i: list(v) for i, v in enumerate(values)})
    df.columns = columns
    return df


def tex_table(df: pd.DataFrame, align: list[str] | None = None, groups: list[tuple[int, str]] | None = None) -> str:
    """A booktabs tabular. Column names may contain '\\n' (a line break in the header).

    groups: optional (number of columns, label) pairs for a header row above the column names;
    a label of "" leaves those columns without a group heading.
    """
    align = align or ["l"] + ["r"] * (df.shape[1] - 1)
    lines = [r"\begin{tabular}{@{}" + "".join(align) + "@{}}", r"\toprule"]
    if groups:
        assert sum(n for n, _ in groups) == df.shape[1]
        cells, rules, col = [], [], 1
        for n, label in groups:
            cells.append(rf"\multicolumn{{{n}}}{{c}}{{{tex_inline(label)}}}" if label else " & " * (n - 1))
            if label:
                rules.append(rf"\cmidrule(lr){{{col}-{col + n - 1}}}")
            col += n
        lines += [" & ".join(c for c in cells) + r" \\", "".join(rules)]

    def head(name, a):
        parts = [tex_inline(p) for p in str(name).split("\n")]
        side = a if a in ("l", "r", "c") else "l"
        return rf"\thead[{side}b]{{{LINE_BREAK.join(parts)}}}" if len(parts) > 1 else parts[0]

    lines.append(" & ".join(head(c, a) for c, a in zip(df.columns, align)) + r" \\")
    lines.append(r"\midrule")
    for row in df.itertuples(index=False):
        lines.append(" & ".join(tex_inline(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


# How feature sets are named inside sentences, and the order in which they are listed.
SET_NAMES = {"colour": "colour", "lbp": "LBP", "glcm": "GLCM", "hog": "HOG", "hog_pooled": "pooled HOG",
             "handcrafted": "all handcrafted", "backbone": "the backbone", "bovw": "BoVW", "all": "ALL"}
LIST_ORDER = ["backbone", "all", "handcrafted", "bovw", "colour", "lbp", "glcm", "hog", "hog_pooled"]
WEAK_SETS = ["colour", "lbp", "glcm", "hog", "hog_pooled", "handcrafted", "bovw"]


def join_words(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def name_list(sets) -> str:
    """'the backbone, ALL and both HOG variants' for a set of feature-set keys."""
    sets, names = set(sets), []
    for fs in LIST_ORDER:
        if fs not in sets:
            continue
        if fs in ("hog", "hog_pooled") and {"hog", "hog_pooled"} <= sets:
            if "both HOG variants" not in names:
                names.append("both HOG variants")
            continue
        names.append(SET_NAMES[fs])
    return join_words(names)


def check(condition: bool, claim: str) -> None:
    """The template states some results in words; stop the build if the data no longer support them."""
    if not condition:
        raise ValueError(f"the report text claims '{claim}', which the current results do not support; "
                         "update report/m1_report_template.tex")


def build_values_and_tables():
    T = C.TABLES_DIR
    V, TB = {}, {}
    t11 = pd.read_csv(T / "table_1_1_preprocessing.csv")
    t12 = pd.read_csv(T / "table_1_2_feature_sets.csv").set_index("feature_set")
    t13 = pd.read_csv(T / "table_1_3_knn_grid.csv")
    t14 = pd.read_csv(T / "table_1_4_mrmr.csv")
    t15 = pd.read_csv(T / "table_1_5_cost.csv")
    bovw_t = pd.read_csv(T / "bovw_vocabulary.csv")
    split_chk = pd.read_csv(T / "split_check.csv")
    pre = load_json(C.LOGS_DIR / "preprocessing_choice.json")
    bb = load_json(C.LOGS_DIR / "backbone_cost.json")
    bw = load_json(C.LOGS_DIR / "bovw_cost.json")
    hc = load_json(C.LOGS_DIR / "handcrafted_cost.json")
    hw = load_json(C.LOGS_DIR / "hardware.json")
    sel = load_json(C.LOGS_DIR / "mrmr_selection.json")
    info = load_json(C.SPLITS_DIR / "split_info.json")
    counts = pd.read_csv(T / "split_class_counts.csv")

    # ---------------- splits
    sizes = info["sizes"]
    V.update(n_train=f"{sizes['train']:,}", n_val=f"{sizes['val']:,}", n_test=f"{sizes['test']:,}",
             n_trainval=f"{sizes['train'] + sizes['val']:,}", seed=str(info["seed"]),
             val_per_class=f"{counts.val.min()}–{counts.val.max()}")
    TB["T_splits"] = tex_table(pd.DataFrame({
        "split": ["TRAIN", "VAL", "TEST"], "source": ["official trainval", "official trainval", "official test"],
        "images": [f"{sizes[s]:,}" for s in C.SPLITS],
        "per breed\n(min–max)": [f"{counts[s].min()}–{counts[s].max()}" for s in C.SPLITS],
        "index file": [f"`splits/{s}.csv`" for s in C.SPLITS]}), ["l", "l", "r", "r", "l"])
    sc = split_chk
    TB["T_split_check"] = tex_table(frame(
        ["features", "VAL split", "VAL", "TEST", "VAL", "TEST"],
        sc.feature_set.map(FEATURE_SET_LABELS), sc.val_split, sc.val_acc_1nn.map(num), sc.test_acc_1nn.map(num),
        sc.val_near_duplicate_rate.map(num), sc.test_near_duplicate_rate.map(num)),
        ["l", "l", "r", "r", "r", "r"], groups=[(2, ""), (2, "1-NN accuracy (%)"), (2, "near-duplicate share (%)")])
    g = lambda fs, split: split_chk[(split_chk.feature_set == fs) & split_chk.val_split.str.startswith(split)].iloc[0]
    V.update(dup_rand_backbone=pct(g("backbone", "random").val_near_duplicate_rate),
             dup_test_backbone=pct(g("backbone", "random").test_near_duplicate_rate),
             dup_block_backbone=pct(g("backbone", "contiguous").val_near_duplicate_rate),
             colour_rand_val=pct(g("colour", "random").val_acc_1nn), colour_test=pct(g("colour", "random").test_acc_1nn),
             dup_block_hc=pct(g("handcrafted", "contiguous").val_near_duplicate_rate),
             dup_test_hc=pct(g("handcrafted", "contiguous").test_near_duplicate_rate))

    # ---------------- Table 1.1
    ref = {r.stage: r.val_acc_1nn for r in t11[t11.is_reference].itertuples()}
    V["pre_range"] = num(max(abs(r.val_acc_1nn - ref[r.stage]) for r in t11.itertuples()))
    acc = lambda change: t11[t11.change == change].val_acc_1nn.iloc[0]
    V.update(pre_choice=pre["description"], pre_acc_64=pct(acc("resolution=64")), pre_acc_128=pct(acc("resolution=128")),
             pre_norm_gain=num(acc("normalise=True") - acc("normalise=False"), 2))
    ms_per_img = lambda change: t11[t11.change == change].time_per_image_ms.iloc[0]
    V["pre_speedup"] = f"{ms_per_img('resolution=128') / ms_per_img('resolution=64'):.1f}"
    shown = t11.drop_duplicates("config", keep="first")
    TB["T_1_1"] = tex_table(pd.DataFrame({
        "stage": shown.stage, "change (vs. current best)": shown.change.str.replace("normalise=", "normalisation=")
        .str.replace("True", "on").str.replace("False", "off"),
        "all\nhandcrafted": shown.val_acc_1nn.map(num),
        "colour": shown.val_acc_colour.map(num), "LBP": shown.val_acc_lbp.map(num), "GLCM": shown.val_acc_glcm.map(num),
        "HOG": shown.val_acc_hog.map(num), "pooled\nHOG": shown.val_acc_hog_pooled.map(num),
        "features": shown.n_features.map(lambda x: f"{x:,}"),
        "time / image\n(ms)": shown.time_per_image_ms.map(lambda x: f"{x:.2f}"),
        "kept": shown.chosen.map(lambda c: "**yes**" if c else "")}),
        ["l", "l"] + ["r"] * 8 + ["l"], groups=[(2, ""), (6, "1-NN VAL accuracy (%)"), (3, "")])

    # ---------------- Table 1.2
    for fs in FEATURE_SETS:
        r = t12.loc[fs]
        V.update({f"{fs}_d": f"{int(r.n_features):,}", f"{fs}_nn1_test": pct(r.nn1_test_acc),
                  f"{fs}_setting": f"K = {int(r.knn_K)}, {r.knn_distance}", f"{fs}_knn_test": pct(r.knn_test_acc),
                  f"{fs}_knn_val": pct(r.knn_val_acc), f"{fs}_knn_test_f1": pct(r.knn_test_f1)})
    V["best_single_hc_test"] = pct(t12.loc[["colour", "lbp", "glcm", "hog", "hog_pooled"], "knn_test_acc"].max())
    V["noise_cols"] = f"{int(t12.loc['handcrafted', 'n_features'] + t12.loc['bovw', 'n_features']):,}"
    V["bb_val_test_gap"] = num(abs(t12.loc["backbone", "knn_val_acc"] - t12.loc["backbone", "knn_test_acc"]))
    words = {7: "seven", 8: "eight", 9: "all nine", 6: "six", 5: "five", 4: "four", 3: "three", 2: "two", 1: "one", 0: "none"}
    V["n_cos_chosen"] = words[int((t12.knn_distance == "cosine").sum())]
    TB["T_1_2"] = tex_table(frame(
        ["feature set", "features", "VAL acc", "VAL F1", "TEST acc", "TEST F1",
         "K, distance", "VAL acc", "VAL F1", "TEST acc", "TEST F1"],
        [FEATURE_SET_LABELS[f] for f in t12.index], t12.n_features.map(lambda x: f"{x:,}"),
        t12.nn1_val_acc.map(num), t12.nn1_val_f1.map(num), t12.nn1_test_acc.map(num), t12.nn1_test_f1.map(num),
        [f"{int(k)}, {d[:3]}" for k, d in zip(t12.knn_K, t12.knn_distance)],
        t12.knn_val_acc.map(num), t12.knn_val_f1.map(num), t12.knn_test_acc.map(lambda x: f"**{num(x)}**"),
        t12.knn_test_f1.map(num)),
        ["l"] + ["r"] * 5 + ["l"] + ["r"] * 4, groups=[(2, ""), (4, "1-NN (Euclidean)"), (5, "tuned K-NN")])

    # ---------------- Table 1.3
    rows = []
    for r in t13.itertuples():
        row = [FEATURE_SET_LABELS[r.feature_set]]
        for d in ("euclidean", "cosine"):
            for k in C.KNN_KS:
                s = num(getattr(r, f"val_acc_{d}_K{k}"))
                row.append(f"**{s}**" if (k == r.chosen_K and d == r.chosen_distance) else s)
        rows.append(row + [f"K = {r.chosen_K}, {r.chosen_distance[:3]}", num(r.test_acc)])
    # ---------------- sentences about Tables 1.2 and 1.3, computed so that they follow the data
    t13i = t13.set_index("feature_set")
    groups = [(int(k), name_list(t13i.index[t13i.chosen_K == k])) for k in sorted(t13i.chosen_K.unique(), reverse=True)]
    parts = [f"K = {groups[0][0]} is chosen for {groups[0][1]}"] + [f"K = {k} for {n}" for k, n in groups[1:]]
    V["k_choice_sentence"] = (f"K = {groups[0][0]} is chosen for every feature set." if len(parts) == 1 else
                              "; ".join(parts) + "." if len(parts) == 2 else
                              "; ".join(parts[:-1]) + "; and " + parts[-1] + ".")
    V["cos_sets"] = name_list(t13i.index[t13i.chosen_distance == "cosine"])
    V["euc_sets"] = name_list(t13i.index[t13i.chosen_distance == "euclidean"])
    for fs in ("backbone", "all"):
        margin = [t13i.loc[fs, f"val_acc_cosine_K{k}"] - t13i.loc[fs, f"val_acc_euclidean_K{k}"] for k in C.KNN_KS]
        check(min(margin) > 0, f"cosine is ahead at every K for {SET_NAMES[fs]}")
        V[f"cos_margin_{fs}"] = f"{num(min(margin))}–{num(max(margin))}"
    gaps = t12.loc[WEAK_SETS, "knn_val_acc"] - t12.loc[WEAK_SETS, "knn_test_acc"]
    check(bool((gaps > 0).all()), "for the weak sets VAL is above TEST")
    V["weak_gap"] = f"{num(gaps.min())}–{num(gaps.max())}"
    worse = [fs for fs in LIST_ORDER if t12.loc[fs, "knn_test_acc"] <= t12.loc[fs, "nn1_test_acc"]]
    V["knn_vs_1nn_sentence"] = ("K-NN beats 1-NN on TEST for every feature set." if not worse else
                                f"K-NN beats 1-NN on TEST for every feature set except {name_list(worse)}.")
    V["bb_minus_hc"] = num(t12.loc["backbone", "knn_test_acc"] - t12.loc["handcrafted", "knn_test_acc"])
    check(t12.loc["all", "knn_test_acc"] < t12.loc["backbone", "knn_test_acc"], "adding the other columns to the backbone hurts")
    check(t12.loc["handcrafted", "knn_test_acc"] > t12.loc[["colour", "lbp", "glcm", "hog", "hog_pooled"], "knn_test_acc"].max(),
          "combining the five handcrafted families helps")
    best_single = t12.loc[["colour", "lbp", "glcm", "hog", "hog_pooled"], "knn_test_acc"].max()
    check(abs(t12.loc["bovw", "knn_test_acc"] - best_single) < 0.02, "BoVW is at the level of the best single handcrafted family")
    check({t13i.loc[fs, "chosen_distance"] for fs in ("backbone", "all", "bovw", "hog", "hog_pooled")} == {"cosine"},
          "cosine wins for the backbone, ALL, BoVW and both HOG variants (the explanation relies on it)")
    check({t13i.loc[fs, "chosen_distance"] for fs in ("lbp", "glcm")} == {"euclidean"}, "Euclidean wins for LBP and GLCM")
    check({int(t13i.loc[fs, "chosen_K"]) for fs in ("backbone", "all")} <= {9, 15}, "strong sets peak at K = 9-15")

    TB["T_1_3"] = tex_table(frame(["feature set"] + [f"K = {k}" for k in C.KNN_KS] * 2 + ["chosen", "TEST acc\n(once)"],
                                  *zip(*rows)),
                            ["l"] + ["r"] * 8 + ["l", "r"],
                            groups=[(1, ""), (4, "Euclidean: VAL acc (%)"), (4, "cosine: VAL acc (%)"), (2, "")])

    # ---------------- Table 1.4
    V.update(mrmr_k=str(sel["chosen_k"]), mrmr_version=sel["version"])
    ch = t14[t14.chosen].iloc[0]
    V.update(mrmr_test=pct(ch.test_acc), mrmr_test_f1=pct(ch.test_f1),
             mrmr_gap=num(t12.loc["backbone", "knn_test_acc"] - ch.test_acc),
             mrmr_time_100=f"{t14[t14.k == 100].selection_s.iloc[0]:.1f}",
             mrmr_share=f"{100 * sel['chosen_k'] / t12.loc['all', 'n_features']:.0f}%")
    check(bool((t14.n_backbone == t14.k).all()), "every selected feature, for every k, is a backbone dimension")
    check(bool(t14.sort_values("k").val_acc.is_monotonic_increasing), "VAL accuracy rises steadily with k")
    loss = t12.loc["backbone", "knn_test_acc"] - t12.loc["all", "knn_test_acc"]
    check(ch.test_acc - t12.loc["all", "knn_test_acc"] > 0.5 * loss, "mRMR recovers most of the loss of ALL")
    fam_cols = ["n_backbone", "n_colour", "n_lbp", "n_glcm", "n_hog", "n_hog_pooled", "n_bovw"]
    assert all(c in t14.columns for c in fam_cols)
    TB["T_1_4"] = tex_table(pd.DataFrame({
        "k": t14.k, "K-NN setting\n(Table 1.3, ALL)": t14.knn_setting.str.replace("K=", "K = "),
        "VAL acc": t14.val_acc.map(num), "VAL F1": t14.val_f1.map(num),
        "TEST acc": t14.test_acc.map(num), "TEST F1": t14.test_f1.map(num),
        "selection\ntime (s)": t14.selection_s.map(lambda x: f"{x:.1f}"),
        "backbone": t14.n_backbone,
        "handcrafted": t14.n_colour + t14.n_lbp + t14.n_glcm + t14.n_hog + t14.n_hog_pooled,
        "BoVW": t14.n_bovw,
        "chosen": t14.chosen.map(lambda c: "**yes**" if c else "")}),
        ["r", "l"] + ["r"] * 8 + ["l"],
        groups=[(2, ""), (4, "accuracy and macro-F1 (%)"), (1, ""), (3, "selected features per method"), (1, "")])
    top = sel["selections"][str(sel["chosen_k"])]["names"][:8]
    TB["T_1_4_top"] = ", ".join(rf"\texttt{{{tex_escape(n)}}}" for n in top)

    # ---------------- Table 1.5 (one CSV, shown as four compact parts)
    def fmt(x, d=2):
        return "" if pd.isna(x) else f"{x:,.{d}f}"

    def device(h):
        if h == "mixed":
            return "CPU + GPU"
        if "processes" in h:
            return "CPU, 1 core (total: 12 processes)"
        if "mps" in h:
            return "GPU (MPS)"
        if "threads" in h:
            return "CPU, 14 threads"
        if "1 core" in h or "time: 1 core" in h:
            return "CPU, 1 core"
        return "CPU"

    ex = t15[t15.component == "extraction"]
    TB["T_1_5a"] = tex_table(pd.DataFrame({
        "method": ex["item"], "device": ex.hardware.map(device),
        "extraction time\nper image (ms)": ex.time_ms_per_image.map(lambda x: fmt(x, 2)),
        "total for\n7,349 images (s)": ex.total_s.map(lambda x: fmt(x, 1)),
        "peak memory\n(MB)": ex.peak_memory_mb.map(lambda x: fmt(x, 0)),
        "stored features,\n3 splits (MB)": ex.storage_mb.map(lambda x: fmt(x, 1))}), ["l", "l", "r", "r", "r", "r"])
    vb = t15[t15.component == "vocabulary"]
    TB["T_1_5b"] = tex_table(pd.DataFrame({
        "vocabulary": vb["item"].str.extract(r"(\d+) words")[0] + " words" + vb.chosen.map(lambda c: " (chosen)" if c is True else ""),
        "k-means fit time (s)": vb.total_s.map(lambda x: fmt(x, 1))}), ["l", "r"])
    mr = t15[t15.component == "mRMR"]
    TB["T_1_5c"] = tex_table(pd.DataFrame({
        "mRMR": mr["item"] + mr.chosen.map(lambda c: " (chosen)" if c is True else ""),
        "selection time (s)": mr.total_s.map(lambda x: fmt(x, 1)),
        "peak memory (MB)": mr.peak_memory_mb.map(lambda x: fmt(x, 1))}), ["l", "r", "r"])
    kn = t15[t15.component == "K-NN prediction (ALL)"].copy()
    kn["K"] = kn["item"].str.extract(r"K = (\d+)")[0].astype(int)
    kn["metric"] = kn["item"].str.split(", ").str[1]
    rows_d = []
    for k, g in kn.groupby("K", sort=True):
        e, c = g[g.metric == "euclidean"].iloc[0], g[g.metric == "cosine"].iloc[0]
        chosen = c.chosen is True  # the setting chosen for ALL on VAL (always cosine here)
        rows_d.append([f"{k}" + (" (1-NN)" if k == 1 else "") + (" (chosen)" if chosen else ""),
                       fmt(e.time_ms_per_image, 3),
                       f"**{fmt(c.time_ms_per_image, 3)}**" if chosen else fmt(c.time_ms_per_image, 3),
                       fmt(e.peak_memory_mb, 0), fmt(c.peak_memory_mb, 0)])
    ms = t15[t15.component == "K-NN prediction (mRMR)"].iloc[0]
    TB["T_1_5d"] = tex_table(frame(["K", "Euclidean", "cosine", "Euclidean", "cosine"], *zip(*rows_d)),
                             ["l", "r", "r", "r", "r"],
                             groups=[(1, ""), (2, "time per image (ms)"), (2, "peak memory (MB)")])
    V.update(mrmr_knn_setting=ms["item"].split(", ", 1)[1], mrmr_knn_ms=f"{ms.time_ms_per_image:.3f}")
    item = lambda s: t15[t15["item"].str.startswith(s)].iloc[0]
    V.update(hc_ms=f"{item('handcrafted (').time_ms_per_image:.1f}", bb_ms=f"{item('backbone (Swin-T, frozen)').time_ms_per_image:.1f}",
             bb_cpu_ms=f"{item('backbone (Swin-T) on CPU').time_ms_per_image:.1f}",
             bovw_ms=f"{item('BoVW: SIFT').time_ms_per_image:.1f}",
             knn_ms=f"{item('K = ' + str(t12.loc['all', 'knn_K']) + ', ' + t12.loc['all', 'knn_distance']).time_ms_per_image:.2f}",
             knn_ms_k1=f"{t15[t15['item'].str.startswith('K = ') & (t15.component == 'K-NN prediction (ALL)')].time_ms_per_image.min():.3f}",
             knn_ms_k15=f"{t15[t15['item'].str.startswith('K = ') & (t15.component == 'K-NN prediction (ALL)')].time_ms_per_image.max():.3f}",
             bovw_total_s=f"{item('BoVW: SIFT').total_s:.1f}",
             mrmr_speedup=f"{item('K = ' + str(t12.loc['all', 'knn_K']) + ', ' + t12.loc['all', 'knn_distance']).time_ms_per_image / ms.time_ms_per_image:.1f}",
             kmeans_100=f"{bw['kmeans_fit_s']['100']:.1f}", kmeans_500=f"{bw['kmeans_fit_s']['500']:.1f}",
             train_mb=f"{sizes['train'] * int(t12.loc['all', 'n_features']) * 4 / 2**20:.1f}")

    # ---------------- methods / protocol values
    check(bw["chosen_vocab_size"] == min(C.BOVW_VOCAB_SIZES), "the smallest vocabulary is chosen (larger ones are sparser)")
    V.update(bovw_k=str(bw["chosen_vocab_size"]), bovw_kp_mean=f"{np.mean(list(bw['keypoints_mean'].values())):.0f}",
             bovw_sample=f"{bw['kmeans_sample_size']:,}", bovw_zero_text=("every image had at least one" if sum(bw["keypoints_zero"].values()) == 0
                             else f"{sum(bw['keypoints_zero'].values())} images had none"),
             bb_weights=bb["weights"],
             bb_top1=f"{bb['imagenet_top1']:.1f}")
    bovw_tab = pd.DataFrame({"vocabulary\nsize": bovw_t.vocab_size, "1-NN\nVAL acc": bovw_t.val_acc_1nn.map(pct),
                             "k-means\nfit (s)": bovw_t.kmeans_fit_s.map(lambda x: f"{x:.1f}"),
                             "assignment\n(ms / image)": bovw_t.assign_ms_per_image.map(lambda x: f"{x:.2f}"),
                             "chosen": bovw_t.chosen.map(lambda c: "**yes**" if c else "")})
    TB["T_bovw"] = tex_table(bovw_tab, ["r", "r", "r", "r", "l"])
    V.update(hardware=f"{hw['cpu']} ({hw['logical_cpus']} cores, {hw['ram_gb']:.0f} GB unified memory), macOS, "
                      f"integrated GPU via PyTorch MPS",
             hc_workers=str(hc["workers"]), python=hw["python"], torch=hw["torch"])
    secs = load_json(C.LOGS_DIR / "pipeline_time.json")["seconds"]  # written by run_m1.sh
    kmeans_total = sum(bw["kmeans_fit_s"].values())
    V.update(pipeline_min=f"{secs / 60:.0f}", pipeline_s=str(secs), kmeans_total_s=f"{kmeans_total:.0f}",
             kmeans_share=f"{100 * kmeans_total / secs:.0f}%")

    # ---------------- per-class recalls quoted in the text
    cmd = T / "confusion_matrices"
    rec = {}
    for fs in ("backbone", "handcrafted"):
        cm = pd.read_csv(cmd / f"test_knn_{fs}.csv", index_col=0)
        rec[fs] = pd.Series(np.diag(cm) / cm.sum(axis=1).to_numpy(), index=cm.index)
    V.update(bb_rec_bs=pct(rec["backbone"]["British_Shorthair"], 0), bb_rec_aby=pct(rec["backbone"]["Abyssinian"], 0),
             bb_rec_pit=pct(rec["backbone"]["american_pit_bull_terrier"], 0),
             hc_rec_bombay=pct(rec["handcrafted"]["Bombay"], 0), hc_rec_newf=pct(rec["handcrafted"]["newfoundland"], 0),
             hc_rec_wheaten=pct(rec["handcrafted"]["wheaten_terrier"], 0))

    # ---------------- Swin-T parameter counts
    import torch

    from pets.backbone import build_model

    m = build_model(torch.device("cpu"))
    cnt = lambda mod: sum(p.numel() for p in mod.parameters())
    f = m.features
    fmtp = lambda n: f"{n:,}"
    V.update(p_embed=fmtp(cnt(f[0])), p_s1=fmtp(cnt(f[1])), p_s2=fmtp(cnt(f[2]) + cnt(f[3])),
             p_s3=fmtp(cnt(f[4]) + cnt(f[5])), p_s4=fmtp(cnt(f[6]) + cnt(f[7])), p_norm=fmtp(cnt(m.norm)),
             p_total=fmtp(cnt(m)))
    return V, TB


def render(template: str, V: dict, TB: dict) -> str:
    """Fill every {{key}}: values (V) are plain text and are escaped, tables (TB) are LaTeX already."""
    def sub(mo):
        key = mo.group(1)
        if key in TB:
            return TB[key]
        if key in V:
            return tex_escape(V[key])
        raise KeyError(f"no value for placeholder {{{{{key}}}}}")

    return re.sub(r"\{\{([A-Za-z0-9_]+)\}\}", sub, template)


if __name__ == "__main__":
    V, TB = build_values_and_tables()
    today = datetime.date.today()
    V.update(student_name=STUDENT_NAME, student_id=STUDENT_ID, report_date=f"{today.day} {today:%B %Y}",
             course=COURSE, pdf_title=f"{COURSE}, Milestone 1: {TITLE}", pdf_author=f"{STUDENT_NAME} ({STUDENT_ID})")
    tex = REPORT / "m1_report.tex"
    body = render((REPORT / "m1_report_template.tex").read_text(), V, TB)
    body = re.sub(r"\A(%.*\n)+", "", body)  # the template's own header comment does not apply to the output
    tex.write_text("% Generated by src/m1_13_report.py from report/m1_report_template.tex; do not edit this file.\n"
                   + body)
    tectonic = shutil.which("tectonic")
    if tectonic is None:
        raise SystemExit("building the PDF needs Tectonic (https://tectonic-typesetting.github.io), "
                         "e.g. `brew install tectonic`; report/m1_report.tex has been written")
    # Tectonic runs XeLaTeX and BibTeX as often as needed and leaves only the PDF next to the .tex file.
    subprocess.run([tectonic, "-X", "compile", tex.name], cwd=REPORT, check=True)
    pdf = REPORT / "m1_report.pdf"
    print("wrote", pdf, f"{pdf.stat().st_size / 2**20:.1f} MB")
