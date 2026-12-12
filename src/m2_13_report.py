"""Milestone 2, step 13: fill report/m2_report_template.tex from results/ and compile report/m2_report.pdf.

Same approach as m1_13_report.py, whose helpers are reused: every number in the text comes from a result file, and
check() stops the build when a statement made in words is no longer supported by the results.
"""
import datetime
import re
import shutil
import subprocess

import numpy as np
import pandas as pd

from m1_13_report import (COURSE, REPORT, STUDENT_ID, STUDENT_NAME, frame, num, pct, render, tex_table)
from pets import config as C
from pets.classify import build_classifier, freeze
from pets.segment import build_instance, build_semantic
from pets.trials import load_records
from pets.utils import load_json

TITLE = "Fine-tuned classification and segmentation on Oxford-IIIT Pet"
NET = {"resnet50": "ResNet-50", "swin_t": "Swin-T", "convnext_tiny": "ConvNeXt-T"}


def check(condition, claim: str) -> None:
    if not bool(condition):
        raise ValueError(f"the report text claims '{claim}', which the current results do not support; "
                         "update report/m2_report_template.tex")


def sci(x: float) -> str:
    """Learning rates and weight decays: 6.9e-05 -> 6.9e-5."""
    return re.sub(r"e([+-])0?(\d)$", r"e\1\2", f"{x:.1e}")


def millions(n) -> str:
    return f"{n / 1e6:.2f}"


def yes(flag) -> str:
    return "**yes**" if flag else ""


def build():
    T, L = C.TABLES_DIR, C.LOGS_DIR
    V, TB = {}, {}
    t21 = pd.read_csv(T / "table_2_1_classifiers.csv")
    t22 = pd.read_csv(T / "table_2_2_semantic.csv")
    t23 = pd.read_csv(T / "table_2_3_instance.csv")
    t24 = pd.read_csv(T / "table_2_4_tuning.csv")
    s1 = pd.read_csv(T / "m2_stage1_trials.csv")
    seg, err = load_json(L / "m2_segmentation_test.json"), load_json(L / "m2_error_analysis.json")
    quality = pd.read_csv(T / "m2_trimap_quality.csv").set_index("split")
    per = pd.read_csv(T / "m2_seg_pet_iou_test.csv")
    sizes = load_json(C.SPLITS_DIR / "split_info.json")["sizes"]
    choice1, choice2 = load_json(L / "m2_stage1_choice.json"), load_json(L / "m2_stage2_choice.json")
    run = seg["run"]

    # ---------------- data
    q = quality
    V.update({f"n_{s}": f"{sizes[s]:,}" for s in C.SPLITS})
    V.update({f"seg_{s}": f"{int(q.loc[s, 'images']):,}" for s in C.SPLITS})
    V.update({f"empty_{s}": str(int(q.loc[s, "empty"])) for s in C.SPLITS}, empty_all=str(int(q["empty"].sum())))
    V.update({f"parts_{s}": pct(q.loc[s, "several_parts"], 0) for s in C.SPLITS})
    TB["T_data"] = tex_table(frame(
        ["split", "images", "trimap\nempty", "used for\nsegmentation", "several\nparts", "box\nstretched"],
        ["TRAIN", "VAL", "TEST"], [f"{sizes[s]:,}" for s in C.SPLITS], [int(q.loc[s, "empty"]) for s in C.SPLITS],
        [f"{int(q.loc[s, 'images']):,}" for s in C.SPLITS], [pct(q.loc[s, "several_parts"]) for s in C.SPLITS],
        [pct(q.loc[s, "box_stretched"]) for s in C.SPLITS]))

    # ---------------- table 2.1
    r = {("m1" if m == "Milestone 1 best" else "tuned" if m == "stage 2 tuned" else n): row
         for m, n, row in zip(t21.method, t21.network, t21.itertuples())}
    order = [*C.M2_CLASSIFIERS, "tuned", "m1"]
    best_net = choice1["best_model"]
    label = {**NET, "tuned": f"{NET[best_net]}, tuned", "m1": "Milestone 1 best: frozen Swin-T + K-NN"}
    swin_mb = r["m1"].params_total * 4 / 2**20
    TB["T_2_1"] = tex_table(frame(
        ["network", "VAL\nacc", "TEST\nacc", "TEST\nmacro-F1", "total", "trained", "size\n(MB)", "time\n(s)", "epochs\n(best)",
         "batch 64\n(ms/img)", "batch 1\n(ms)"],
        [label[k] for k in order], [pct(r[k].val_acc) for k in order],
        [f"**{pct(r[k].test_acc)}**" if k == "tuned" else pct(r[k].test_acc) for k in order],
        [f"**{pct(r[k].test_f1)}**" if k == "tuned" else pct(r[k].test_f1) for k in order],
        [millions(r[k].params_total) for k in order], [millions(r[k].params_trainable) for k in order],
        [f"{r[k].size_mb:.0f}" if k != "m1" else f"{swin_mb:.0f} + {r[k].size_mb:.0f}" for k in order],
        [f"{r[k].train_s:.0f}" if k != "m1" else "0" for k in order],
        [f"{int(r[k].epochs_run)} ({int(r[k].best_epoch)})" if k != "m1" else "–" for k in order],
        [f"{r[k].ms_per_image_batch64:.2f}" for k in order],
        [f"{r[k].ms_latency_batch1:.0f}" if k != "m1" else "–" for k in order]),
        groups=[(1, ""), (3, "accuracy"), (2, "parameters (M)"), (1, ""), (2, "training"), (2, "inference")])
    for k in order:
        V.update({f"{k}_val": pct(r[k].val_acc), f"{k}_test": pct(r[k].test_acc), f"{k}_f1": pct(r[k].test_f1),
                  f"{k}_ms": f"{r[k].ms_per_image_batch64:.2f}", f"{k}_train_s": f"{r[k].train_s:.0f}"})
    V["best_net"] = NET[best_net]
    check(best_net == "convnext_tiny", "ConvNeXt-T is the best network of step 1 on VAL")
    check(r["tuned"].test_acc == t21.test_acc.max(), "the tuned network has the highest TEST accuracy")
    step1_test = [r[m].test_acc for m in C.M2_CLASSIFIERS]
    V["lead_resnet"], V["lead_swin"] = (num(r[best_net].val_acc - r[m].val_acc) for m in ("resnet50", "swin_t"))
    V["step1_spread"] = num(max(step1_test) - min(step1_test))
    V["gain_m1"] = num(r["tuned"].test_acc - r["m1"].test_acc)
    V["gain_tuning_val"] = num(r["tuned"].val_acc - r[best_net].val_acc, 2)
    V["gain_tuning"] = num(r["tuned"].test_acc - r[best_net].test_acc, 2)
    V["gain_tuning_images"] = str(err["errors"][best_net] - err["errors"][f"{best_net}_tuned"])
    V["swin_gain"] = num(r["swin_t"].test_acc - r["m1"].test_acc)
    V["val_test_gap"] = num(r["tuned"].val_acc - r["tuned"].test_acc)
    a = r["tuned"].test_acc
    V["se_test"] = num(np.sqrt(a * (1 - a) / sizes["test"]))
    a = r["tuned"].val_acc
    se_val = np.sqrt(a * (1 - a) / sizes["val"])
    V["se_val"] = num(se_val)
    vs = err["tuned_versus"]
    V.update(p_tuned_step1=f"{vs[best_net]['p']:.2f}", p_tuned_resnet=f"{vs['resnet50']['p']:.2f}",
             p_tuned_swin=f"{vs['swin_t']['p']:.2f}", p_step1_min=f"{min(d['p'] for d in err['step1_networks'].values()):.2f}",
             err_tuned=str(err["errors"][f"{best_net}_tuned"]), err_m1=str(err["errors"]["m1_backbone_knn"]),
             err_drop=f"{100 * (1 - err['errors'][f'{best_net}_tuned'] / err['errors']['m1_backbone_knn']):.0f}%",
             wrong_all=str(err["wrong_in_all_networks"]), cat_dog=str(err["cat_dog_errors"]))
    check(vs["m1_backbone_knn"]["p"] < 1e-10, "the gain over Milestone 1 has p < 1e-10")
    check(min([vs[m]["p"] for m in C.M2_CLASSIFIERS] + [d["p"] for d in err["step1_networks"].values()]) > 0.05,
          "no significant difference between the fine-tuned networks")
    sp = err["species_accuracy"]
    for k, c in (("m1", "m1_backbone_knn"), ("tuned", f"{best_net}_tuned")):
        V.update({f"{k}_cat": pct(sp[c]["cat"]), f"{k}_dog": pct(sp[c]["dog"])})
    check(sp[f"{best_net}_tuned"]["cat"] - sp["m1_backbone_knn"]["cat"] > 0.1, "cats gain more than 10 points")
    check(abs(sp[f"{best_net}_tuned"]["dog"] - sp["m1_backbone_knn"]["dog"]) < 0.005, "dogs do not change")
    rec = err["recall"]
    V.update(rec_staff=pct(rec["staffordshire_bull_terrier"], 0), rec_pit=pct(rec["american_pit_bull_terrier"], 0),
             rec_birman=pct(rec["Birman"], 0), rec_ragdoll=pct(rec["Ragdoll"], 0))
    check(set(sorted(rec, key=rec.get)[:4]) == {"staffordshire_bull_terrier", "american_pit_bull_terrier", "Birman", "Ragdoll"},
          "the four weakest breeds")
    pair = {frozenset(x[:2]): x[2] for x in err["confused_pairs"]}
    bull = ["american_bulldog", "american_pit_bull_terrier", "staffordshire_bull_terrier"]
    V["n_bull"] = str(sum(v for k, v in pair.items() if k <= set(bull)))
    V["n_birman"] = str(pair[frozenset(("Birman", "Ragdoll"))])
    V["n_mau"] = str(pair[frozenset(("Bengal", "Egyptian_Mau"))])
    V["bull_share"] = f"{100 * int(V['n_bull']) / int(V['err_tuned']):.0f}%"

    # ---------------- step 1 trials: the same eight settings for every network
    g = {m: s1[s1.model == m].sort_values("trial").reset_index(drop=True) for m in C.M2_CLASSIFIERS}
    ref = g["resnet50"]
    for m in C.M2_CLASSIFIERS:
        check((g[m][["lr", "weight_decay", "frozen_stages"]] == ref[["lr", "weight_decay", "frozen_stages"]]).all().all(),
              "the same settings for all three networks")
    cell = lambda d: [(f"**{pct(v)}**" if c else pct(v)) + f" ({e})" for v, c, e in zip(d.val_acc, d.chosen, d.best_epoch)]
    TB["T_stage1"] = tex_table(frame(
        ["trial", "lr", "weight\ndecay", "frozen\nstages", *(NET[m] for m in C.M2_CLASSIFIERS)],
        ref.trial, ref.lr.map(sci), ref.weight_decay.map(sci), ref.frozen_stages, *(cell(g[m]) for m in C.M2_CLASSIFIERS)),
        ["r"] * 7, groups=[(4, "setting"), (3, "VAL accuracy (best epoch)")])
    top_lr = s1[s1.lr == s1.lr.max()].set_index("model").val_acc
    loss = [g[m].val_acc.max() - top_lr[m] for m in C.M2_CLASSIFIERS]
    V.update(lr_max=sci(s1.lr.max()), lr_max_lo=num(min(loss)), lr_max_hi=num(max(loss)))
    check(all(g[m].val_acc.idxmin() == g[m].lr.idxmin() for m in C.M2_CLASSIFIERS), "the smallest learning rate is the worst for every network")
    lat = [r[k].ms_latency_batch1 for k in order if k != "m1"]
    V.update(resnet50_peak=str(int(r["resnet50"].best_epoch)), swin_t_peak=str(int(r["swin_t"].best_epoch)), lat_lo=f"{min(lat):.0f}", lat_hi=f"{max(lat):.0f}")
    V["stage1_min"] = f"{s1.train_s.sum() / 60:.0f}"

    # ---------------- table 2.4
    check(len(t24) == C.M2_STAGE2_TRIALS and t24["extends"].isna().all(), "exactly 30 trials, no longer schedule")
    d = t24.sort_values("trial")
    b = lambda col, f: [f"**{f(v)}**" if c else f(v) for v, c in zip(d[col], d.chosen)]
    TB["T_2_4"] = tex_table(frame(
        ["trial", "lr", "weight\ndecay", "frozen\nstages", "batch\nsize", "dropout", "label\nsmoothing", "augment-\nation",
         "epochs\n(best)", "train\n(s)", "VAL\nacc", "VAL\nmacro-F1", "TEST\nacc", "TEST\nmacro-F1"],
        b("trial", str), b("lr", sci), b("weight_decay", sci), b("frozen_stages", str), b("batch_size", str),
        b("dropout", lambda v: f"{v:g}"), b("label_smoothing", lambda v: f"{v:g}"), b("augmentation", str),
        [f"{e} ({x})" for e, x in zip(d.epochs_run, d.best_epoch)], [f"{v:.0f}" for v in d.train_s],
        b("val_acc", pct), b("val_f1", pct), [f"**{pct(v)}**" if c else "" for v, c in zip(d.test_acc, d.chosen)],
        [f"**{pct(v)}**" if c else "" for v, c in zip(d.test_f1, d.chosen)]), ["r"] * 7 + ["l"] + ["r"] * 6)
    ch = t24[t24.chosen].iloc[0]
    V.update(tuned_trial=str(ch.trial), tuned_lr=sci(ch.lr), tuned_wd=sci(ch.weight_decay), tuned_frozen=str(ch.frozen_stages),
             tuned_bs=str(ch.batch_size), tuned_do=f"{ch.dropout:g}", tuned_ls=f"{ch.label_smoothing:g}", tuned_aug=ch.augmentation,
             tune_lo=pct(t24.val_acc.min()), tune_hi=pct(t24.val_acc.max()), stage2_min=f"{t24.train_s.sum() / 60:.0f}")
    band = lambda lo, hi: t24[(t24.lr > lo) & (t24.lr <= hi)].val_acc
    low, mid, high = band(0, 2e-5), band(2e-5, 1e-4), band(3e-4, 1)
    V.update(lr_low_med=pct(low.median()), lr_mid_med=pct(mid.median()), lr_mid_min=pct(mid.min()), lr_high_med=pct(high.median()),
             n_mid=str(len(mid)), n_within_se=str(int((t24.val_acc >= t24.val_acc.max() - se_val).sum())))
    check(mid.median() > max(low.median(), high.median()) + 0.015, "learning rates of 2e-5 to 1e-4 work best")
    rho = {k: t24[k].corr(t24.val_acc, method="spearman") for k in
           ("weight_decay", "frozen_stages", "batch_size", "dropout", "label_smoothing")}
    V.update(rho_wd=f"{rho['weight_decay']:.2f}", rho_other=f"{max(abs(v) for k, v in rho.items() if k != 'weight_decay'):.2f}")
    check(max(abs(v) for v in rho.values()) < 0.36, "no other hyper-parameter has a significant rank correlation")
    f3 = t24[t24.frozen_stages == 3].sort_values("val_acc").iloc[-1]
    V.update(f3_trial=str(f3.trial), f3_val=pct(f3.val_acc), f3_s=f"{f3.train_s:.0f}", f3_speed=f"{ch.train_s / f3.train_s:.1f}")

    # ---------------- table 2.2
    ious = ["iou_background", "iou_pet", "iou_border", "miou", "pixel_acc"]
    ch = t22[t22.chosen].iloc[0]
    rows = [[sci(x.lr), str(x.max_epochs), f"{x.epochs_run} ({x.best_epoch})", "VAL", *(pct(getattr(x, f"val_{k}")) for k in ious),
             f"{x.train_s / 60:.0f}", "", yes(x.chosen)] for x in t22.itertuples()]
    rows.append([sci(ch.lr), str(ch.max_epochs), "", "**TEST**", *(f"**{pct(ch[f'test_{k}'])}**" for k in ious), "",
                 f"{ch.ms_per_image:.1f}", ""])
    TB["T_2_2"] = tex_table(frame(
        ["lr", "epoch\nbudget", "epochs\n(best)", "split", "background", "pet", "border", "mean", "pixel\naccuracy",
         "training\n(min)", "inference\n(ms/img)", "chosen"], *zip(*rows)), ["r", "r", "r", "l"] + ["r"] * 7 + ["l"],
        groups=[(4, ""), (4, "IoU"), (4, "")])
    longer = t22[t22["extends"].notna()]
    check(len(longer) == 1 and longer.iloc[0].val_miou < ch.val_miou, "the longer DeepLabV3 run did not beat the original")
    check(quality.loc["val", "several_parts"] > 4 * quality.loc["test", "several_parts"], "VAL trimaps have far more stray parts")
    V.update(sem_peak=str(int(ch.best_epoch)), sem_long_peak=str(int(longer.iloc[0].best_epoch)))
    V.update(sem_miou=pct(ch.test_miou), sem_miou_val=pct(ch.val_miou), sem_bg=pct(ch.test_iou_background), sem_pet=pct(ch.test_iou_pet),
             sem_border=pct(ch.test_iou_border), sem_acc=pct(ch.test_pixel_acc), sem_ms=f"{ch.ms_per_image:.1f}", sem_lr=sci(ch.lr),
             sem_long_miou=pct(longer.iloc[0].val_miou, 2), sem_short_miou=pct(ch.val_miou, 2), sem_worst=pct(t22.val_miou.min()),
             sem_min=f"{ch.train_s / 60:.0f}", sem_total_min=f"{t22.train_s.sum() / 60:.0f}")

    # ---------------- table 2.3
    aps = ["box_ap50", "box_ap", "mask_ap50", "mask_ap"]
    ch = t23[t23.chosen].iloc[0]
    rows = [[sci(x.lr), f"{x.epochs_run} ({x.best_epoch})", "VAL", *(pct(getattr(x, f"val_{k}")) for k in aps),
             f"{x.train_s / 60:.0f}", "", yes(x.chosen)] for x in t23.itertuples()]
    rows.append([sci(ch.lr), "", "**TEST**", *(f"**{pct(ch[f'test_{k}'])}**" for k in aps), "", f"{ch.ms_per_image:.1f}", ""])
    TB["T_2_3"] = tex_table(frame(
        ["lr", "epochs\n(best)", "split", "0.5", "0.5:0.95", "0.5", "0.5:0.95", "training\n(min)", "inference\n(ms/img)", "chosen"],
        *zip(*rows)), ["r", "r", "l"] + ["r"] * 6 + ["l"], groups=[(3, ""), (2, "box AP at IoU"), (2, "mask AP at IoU"), (3, "")])
    check(len(t23) == len(C.INS_SETTINGS), "no longer schedule for Mask R-CNN")
    V.update({f"ins_{k}": pct(ch[f"test_{k}"]) for k in aps}, ins_ms=f"{ch.ms_per_image:.1f}", ins_lr=sci(ch.lr),
             ins_box_ap_val=pct(ch.val_box_ap), ins_mask_ap_val=pct(ch.val_mask_ap), ins_box_ap50_val=pct(ch.val_box_ap50),
             ins_lr_gap=num(t23.val_mask_ap.max() - t23.val_mask_ap.min(), 2), ins_min=f"{ch.train_s / 60:.0f}",
             ins_total_min=f"{t23.train_s.sum() / 60:.0f}", ins_box_gap=num(ch.test_box_ap - ch.val_box_ap),
             ins_mask_gap=num(ch.test_mask_ap - ch.val_mask_ap), seg_speed=f"{seg['instance_ms_per_image'] / seg['semantic_ms_per_image']:.1f}")

    # ---------------- box AP by trimap quality
    noise = pd.read_csv(T / "m2_box_noise.csv")
    TB["T_noise"] = tex_table(frame(["split", "trimaps", "images", "box AP", "mask AP"], noise.split.str.upper(), noise.trimaps,
                                    [f"{n:,}" for n in noise.images], noise.box_ap.map(pct), noise.mask_ap.map(pct)), ["l", "l", "r", "r", "r"])
    nz = noise.set_index(["split", "trimaps"]).box_ap
    V.update(noise_val_one=pct(nz["val", "one piece"]), noise_test_one=pct(nz["test", "one piece"]))
    check(abs(nz["val", "one piece"] - nz["test", "one piece"]) < 0.01, "no VAL / TEST gap in box AP on one-piece trimaps")
    check(all(abs(nz[s, "several pieces"] - 0.58) < 0.005 for s in ("val", "test")), "box AP about 58% on several-piece trimaps")

    # ---------------- pet region, both models
    cmp = seg["pet_region_comparison"]
    TB["T_compare"] = tex_table(frame(
        ["model", "all pixels\npooled", "mean per\nimage", "median per\nimage", "images\n< 0.8", "inference\n(ms/img)"],
        ["DeepLabV3", "Mask R-CNN"], *[[pct(cmp[m][k]) for m in ("semantic", "instance")]
                                        for k in ("dataset_iou", "mean_image_iou", "median_image_iou")],
        [int((per[f"{m}_iou"] < 0.8).sum()) for m in ("semantic", "instance")], [V["sem_ms"], V["ins_ms"]]))
    check(cmp["semantic"]["dataset_iou"] > cmp["instance"]["dataset_iou"], "the semantic model has the higher pet IoU")
    several = int((per.detections_kept > 1).sum())
    V.update(cmp_sem=pct(cmp["semantic"]["dataset_iou"]), cmp_ins=pct(cmp["instance"]["dataset_iou"]),
             cmp_gap=num(cmp["semantic"]["dataset_iou"] - cmp["instance"]["dataset_iou"]),
             sem_wins=f"{cmp['semantic_wins']:,}", sem_wins_share=pct(cmp["semantic_wins"] / len(per), 0),
             n_nodet=str(cmp["images_without_detection"]), n_several=str(several))
    iou = per.set_index("image_id")
    pin = iou.loc["miniature_pinscher_76"]
    V.update(pin_sem=f"{pin.semantic_iou:.2f}", pin_ins=f"{pin.instance_iou:.2f}")
    check((iou.loc[["Maine_Coon_268", "Persian_268", "Persian_273"], ["semantic_iou", "instance_iou"]] < 0.2).all().all(),
          "both models score below 0.2 on the three swapped trimaps")

    # ---------------- network architectures
    n_par = lambda m: sum(p.numel() for p in m.parameters())
    n_tr = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
    rec1 = {(x["model"], x["params"]["trial"]): x["params"] for x in load_records(L / "m2_stage1")}
    rows = [["Swin-T, Milestone 1", "3×224×224 → 768", millions(r["m1"].params_total), "0", "ImageNet-1K", "everything", "none (K-NN)"]]
    runs = [(m, NET[m], rec1[(m, choice1["best_trial"][m])]) for m in C.M2_CLASSIFIERS]
    runs.append((best_net, f"{NET[best_net]}, tuned", choice2["best_params"]))
    for m, name, p in runs:
        net, groups = build_classifier(m, dropout=p["dropout"], pretrained=False)
        freeze(groups, p["frozen_stages"])
        k = p["frozen_stages"]
        width = 2048 if m == "resnet50" else 768
        rows.append([name, "3×224×224 → 37", millions(n_par(net)), millions(n_tr(net)), "ImageNet-1K",
                     ("stem + stage 1" if k == 1 else f"stem + stages 1–{k}") if k else "nothing", f"linear {width} → 37"])
    sem, ins = build_semantic(pretrained=False), build_instance(pretrained=False)
    rows.append(["DeepLabV3-ResNet50", "3×256×256 → 3×256×256", millions(n_par(sem)), millions(n_tr(sem)), "COCO (VOC labels)", "nothing",
                 "1×1 conv 256 → 3"])
    rows.append(["Mask R-CNN R50-FPN", "3×256×256 → boxes, masks", millions(n_par(ins)), millions(n_tr(ins)), "COCO",
                 "stem + stage 1, BatchNorm", "box + mask predictors"])
    TB["T_arch"] = tex_table(frame(["network", "input → output", "total", "trained", "pretrained on", "frozen", "new head"], *zip(*rows)),
                             ["l", "l", "r", "r", "l", "l", "l"], groups=[(2, ""), (2, "parameters (M)"), (3, "")])
    V.update(gpu=run["gpu"].replace("NVIDIA GeForce ", ""), torch=run["torch"], python=run["python"],
             cls_total_min=f"{(s1.train_s.sum() + t24.train_s.sum()) / 60:.0f}",
             train_total_h=f"{(s1.train_s.sum() + t24.train_s.sum() + t22.train_s.sum() + t23.train_s.sum()) / 3600:.1f}")
    chk = load_json(L / "m2_checks.json")
    check(chk["overfit"]["passed"] and chk["head_only"]["passed"], "both training-loop checks passed")
    V.update(chk_images=str(chk["overfit"]["images"]), chk_head=pct(chk["head_only"]["val_acc"]), chk_head_n=str(chk["head_only"]["train_images"]))
    return V, TB


if __name__ == "__main__":
    V, TB = build()
    today = datetime.date.today()
    V.update(student_name=STUDENT_NAME, student_id=STUDENT_ID, report_date=f"{today.day} {today:%B %Y}",
             course=COURSE, pdf_title=f"{COURSE}, Milestone 2: {TITLE}", pdf_author=f"{STUDENT_NAME} ({STUDENT_ID})")
    body = render((REPORT / "m2_report_template.tex").read_text(), V, TB)
    body = re.sub(r"\A(%.*\n)+", "", body)
    tex = REPORT / "m2_report.tex"
    tex.write_text("% Generated by src/m2_13_report.py from report/m2_report_template.tex; do not edit this file.\n" + body)
    tectonic = shutil.which("tectonic")
    if tectonic is None:
        raise SystemExit("building the PDF needs Tectonic (https://tectonic-typesetting.github.io), "
                         "e.g. `brew install tectonic`; report/m2_report.tex has been written")
    subprocess.run([tectonic, "-X", "compile", tex.name], cwd=REPORT, check=True)
    pdf = REPORT / "m2_report.pdf"
    print("wrote", pdf, f"{pdf.stat().st_size / 2**20:.1f} MB")
