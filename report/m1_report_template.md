---
title: "CSE480 Machine Vision — Milestone 1"
subtitle: "Features and nearest-neighbour classification on Oxford-IIIT Pet"
---

<div class="cover-meta">Ain Shams University · Faculty of Engineering · Mechatronics Engineering Department · Fall 2026<br>
Team: see <a href="#individual-contributions">Individual contributions</a> · Repository tag: <code>m1-final</code></div>

# Summary

We classify the 37 breeds of Oxford-IIIT Pet with three feature extractors (handcrafted descriptors, a frozen
Swin-Tiny transformer, and a SIFT bag of visual words), mRMR feature selection, and 1-NN / K-NN classifiers written
from scratch in NumPy. All settings were chosen on VAL, and each chosen setting was evaluated once on TEST at the end.

| | features | 1-NN TEST acc | tuned K-NN | K-NN TEST acc | K-NN TEST macro-F1 |
|---|---:|---:|---|---:|---:|
| All handcrafted (colour + LBP + GLCM + HOG + pooled HOG) | {{handcrafted_d}} | {{handcrafted_nn1_test}} | {{handcrafted_setting}} | {{handcrafted_knn_test}} | {{handcrafted_knn_test_f1}} |
| Backbone (frozen Swin-T) | {{backbone_d}} | {{backbone_nn1_test}} | {{backbone_setting}} | **{{backbone_knn_test}}** | **{{backbone_knn_test_f1}}** |
| BoVW (SIFT, {{bovw_k}} words) | {{bovw_d}} | {{bovw_nn1_test}} | {{bovw_setting}} | {{bovw_knn_test}} | {{bovw_knn_test_f1}} |
| ALL (the three concatenated) | {{all_d}} | {{all_nn1_test}} | {{all_setting}} | {{all_knn_test}} | {{all_knn_test_f1}} |
| ALL + mRMR, k = {{mrmr_k}} | {{mrmr_k}} | – | {{all_setting}} | {{mrmr_test}} | {{mrmr_test_f1}} |

Chance level is 2.7% (1/37).

**Main finding.** A frozen ImageNet transformer is far stronger than anything handcrafted. Its 768-d vector with a
tuned K-NN reaches **{{backbone_knn_test}} TEST accuracy**. The best handcrafted combination reaches {{handcrafted_knn_test}}
and BoVW {{bovw_knn_test}}. Adding the weak handcrafted and BoVW columns to the backbone *hurts* (ALL: {{all_knn_test}}),
because after standardisation every column gets the same weight in the distance, so {{noise_cols}} mostly uninformative columns
blur the neighbourhoods. mRMR on ALL selects only backbone columns, and {{mrmr_k}} of them recover most of that loss
({{mrmr_test}}). Cosine distance beats Euclidean for every strong feature set. Preprocessing changes moved 1-NN VAL
accuracy of the handcrafted features by at most {{pre_range}} points, about 1.5 standard errors. A methodological finding
also shaped every number here: a random per-image TRAIN/VAL split leaks near-duplicate photos into VAL. We therefore
take VAL as a contiguous block of image numbers per breed, the same way the official test set is separated.

Main costs: handcrafted features cost {{hc_ms}} ms per image on one CPU core, the backbone {{bb_ms}} ms per image on the
laptop GPU, and BoVW {{bovw_ms}} ms per image. K-NN prediction on ALL costs about {{knn_ms}} ms per image.

# Data and splits

**Dataset.** Oxford-IIIT Pet: 7,349 colour images of 37 breeds (12 cat, 25 dog), about 200 per breed, at varying sizes,
downloaded from the official site. Each image has a breed label and a trimap mask; Milestone 1 uses only the labels.
Labels 0–36 follow the official class ids (alphabetical, so cat and dog breeds interleave).

**Splits.** The official `trainval` list ({{n_trainval}} images) is split into TRAIN and VAL. The official `test` list
is TEST.

{{T_splits}}

VAL takes {{val_per_class}} images per breed (20%). The split is stratified by breed. For each breed, VAL is **one
contiguous block of image numbers** with a random start and seed {{seed}}, not a random set of images. The reason is
the table below. Consecutive image numbers of a breed are often the same animal photographed in one session. The
official trainval/test split keeps such runs together: for example, the Abyssinian test images are numbers 2–9,
20–99 and 201–232. A random per-image VAL puts near-duplicates of VAL images into TRAIN. We measured this as the share of images
whose 1-NN in TRAIN is the same breed with an image number at most 3 away. Under a random split this share is
{{dup_rand_backbone}} of VAL images with backbone features, against {{dup_test_backbone}} for TEST. VAL then
overestimates accuracy, especially for colour features, which match same-session photos easily: colour 1-NN VAL
{{colour_rand_val}} against TEST {{colour_test}}. With contiguous blocks the near-duplicate share drops to
{{dup_block_backbone}} and VAL tracks TEST far better. We found the problem in a first run with a random split, when
VAL accuracies were far above TEST, and redid every step with the contiguous split. That first look at TEST is the
only time TEST influenced a decision. The change of split stands without TEST: it rests on the block structure of the
official split and on the near-duplicate share between TRAIN and VAL, the first column of the table below. No model
setting was revisited after that look.

{{T_split_check}}

**Index files.** `splits/{train,val,test}.csv` list `row, image_id, label, species, breed`. Every feature matrix in
`features/` has its rows in exactly this order, and every script loads data through these files, so Milestone 2 will
reuse the same splits. `splits/split_info.json` stores the sizes and the seed, and
`results/tables/split_class_counts.csv` the per-breed counts.

# Methods

## Preprocessing (implemented from scratch)

All filters, histograms and contrast operations are our own NumPy code (`src/pets/preprocess.py`). Libraries are used
only for decoding, resizing (`cv2.resize`, area interpolation) and colour conversion to greyscale and HSV
(`cv2.cvtColor`), which the description allows. The unit tests check each step against OpenCV.

* **Filtering.** Mean filter (3×3 box) and Gaussian filter (σ = 1, 7×7 kernel built from the formula). Both are
  separable correlations computed as sums of shifted copies of a reflect-padded image. The median filter (3×3) takes
  the median over a sliding-window view of the padded image.
* **Contrast.** Histogram equalisation maps each level through the normalised cumulative histogram,
  (cdf − cdf_min)·255/(N − cdf_min). Contrast stretching maps the 2nd–98th percentile range (read from the cumulative
  histogram) linearly to 0–255. Both act on the V channel of HSV so hue is unchanged. The histogram is our own code:
  values are mapped to bin indices, then counted.
* **Normalisation.** Per-image intensity normalisation applies one gain and offset to all three channels so the image
  has mean 128 and standard deviation 48. Colour ratios are kept.
* **Resizing.** Every image is squashed (aspect ratio not kept) to 128×128, 96×96 or 64×64.

The pipeline order is resize → filter → contrast → normalise. The preprocessing study (Table 1.1) changes one step at a
time and keeps everything else fixed: all handcrafted features, and 1-NN with Euclidean distance on TRAIN-standardised
features. The stages run in the order resolution → filter → contrast → normalisation, and each starts from the best
setting found so far. The option with the highest VAL accuracy is kept; ties go to the simpler option. **Chosen:**
{{pre_choice}}.

## Method 1: handcrafted descriptors (from scratch)

Each family is a separate, unit-tested function that takes an image and returns a vector (`src/pets/descriptors.py`).
No ready-made descriptor function is used; scikit-image appears only in the tests, as a reference.

| family | what | settings and why | dims |
|---|---|---|---:|
| A colour | mean, std, skewness, excess kurtosis of R, G, B, H, S, V | 6 channels × 4 moments; HSV adds hue and saturation, which separate coat colours better than RGB | 24 |
| | per-channel RGB histogram | 16 bins per channel: 256 bins would be sparse at 64×64 = 4,096 pixels | 48 |
| | hue histogram | 18 bins of 20° of true hue | 18 |
| B texture | rotation-invariant uniform LBP (riu2) | P = 8, R = 1, bilinear interpolation; 10 codes; histogram of the whole image + 4×4 grid of cells. R = 1 captures fur texture at 64 px; riu2 keeps 10 instead of 256 bins; the grid adds coarse layout | 170 |
| | GLCM statistics | grey quantised to 16 levels; distances 1, 2, 4 px; angles 0°, 45°, 90°, 135°; symmetric and normalised; contrast, homogeneity, energy, correlation, entropy. 16 levels keep the 16×16 matrix well populated | 60 |
| C gradients | HOG | [−1, 0, 1] gradients on greyscale, 9 unsigned bins over 0–180° with linear vote splitting, 16×16 px cells, 2×2-cell blocks with stride 1, L2-Hys block normalisation. At 64 px: 4×4 cells → 3×3 blocks | 324 |
| | pooled HOG | each cell's normalised histogram averaged over the blocks containing it, then average-pooled over a 4×4 grid | 144 |

The HOG cell size is fixed in pixels, so the HOG length depends on the resolution: 1,764 at 128 px, 900 at 96 px and
324 at 64 px. Table 1.1 shows that this matters.

## Method 2: frozen pretrained transformer

We use `torchvision.models.swin_t` with weights `{{bb_weights}}` (ImageNet-1K top-1 {{bb_top1}}%, file
`swin_t-704ceda3.pth`). Images are resized to 224×224, scaled to [0, 1] and normalised with the ImageNet mean (0.485,
0.456, 0.406) and std (0.229, 0.224, 0.225). The torchvision weights were trained with these statistics, which we
checked. The classification head is replaced by the identity, so the output is the 768-d vector after the final
LayerNorm and global average pooling: one vector per image. The network runs once in eval mode with no gradients on
the Apple GPU (PyTorch MPS, batch 64), and the vectors are cached (`features/backbone_*.npy`). There is no training or
fine-tuning.

## Method 3: bag of visual words

OpenCV SIFT (default parameters) detects keypoints and computes 128-d descriptors on the greyscale 224×224 image, on
average {{bovw_kp_mean}} keypoints per image ({{bovw_zero_text}}). From TRAIN only, at most 200 random descriptors per
image are sampled ({{bovw_sample}} descriptors), and k-means (scikit-learn, one initialisation, seed {{seed}}) builds
a vocabulary for each size in {100, 200, 500}. k-means runs on a single thread: with several threads, scikit-learn adds
the per-thread partial sums in a varying order, so the vocabulary changes slightly from run to run. Each descriptor of an image is assigned to its nearest word (Euclidean,
our NumPy code), and the word counts are L1-normalised. The vocabulary size is chosen on VAL with 1-NN:

{{T_bovw}}

**{{bovw_k}} words** were chosen. Larger vocabularies spread the about 300 descriptors of an image over more bins,
which gives sparser, noisier histograms. Standardising each bin then amplifies the rare words.

## Feature matrices and feature dictionary

`features/` holds float32 matrices (images × features) for each method and for ALL, in TRAIN, VAL and TEST:
`handcrafted_*.npy` ({{handcrafted_d}} columns), `backbone_*.npy` ({{backbone_d}}), `bovw_*.npy` ({{bovw_d}}), and
`all_*.npy` ({{all_d}} = the three concatenated in that order). Labels are in `y_*.npy`. The rows follow `splits/*.csv`.
The nine feature sets of Table 1.2 are column ranges of these matrices.

`features/feature_dictionary.json` describes every column. Its schema:

```
{
  "schema":       {description, fields},          # this description, machine-readable
  "dataset":      "Oxford-IIIT Pet (37 breeds)",
  "class_names":  [37 breed names, index = label],
  "files":        {"<method>_<split>": {"shape": [rows, cols], "dtype": "float32"}},
  "label_files":  {"<split>": "y_<split>.npy"},
  "row_order":    {"<split>": "splits/<split>.csv"},
  "families":     {"<family>": {"method", "all_columns": [start, end), "handcrafted_columns"?}},
  "n_features":   {"handcrafted", "backbone", "bovw", "all"},
  "features": [                                   # one entry per column of ALL, in order
    {"index":        int,   # column in all_<split>.npy
     "name":         str,   # e.g. "glcm.d2.a45.entropy", "hog.block_r1c2.cell01.bin4", "backbone.swin_t.dim017"
     "method":       "handcrafted" | "backbone" | "bovw",
     "family":       "colour" | "lbp" | "glcm" | "hog" | "hog_pooled" | "backbone" | "bovw",
     "method_index": int,   # column in <method>_<split>.npy
     "computation":  str,   # exact definition, e.g. "GLCM entropy = -sum P log2 P for offset distance 2 px at 45 deg; ..."
     "preprocessing": str,  # e.g. "resize to 64x64 (area); no filter; ...; per-image intensity normalisation ..."
     "resolution":   str}   # "64x64" for handcrafted, "224x224" for backbone and BoVW
  ]
}
```

Extraction times per image are recorded in `results/logs/*_cost.json` and summarised in Table 1.5.

## mRMR feature selection

We use the `mrmr_selection` package, version {{mrmr_version}}, function `mrmr_classif` with its defaults. We read
these from the installed source:

* **Relevance:** the ANOVA F-statistic between each feature and the breed label (scikit-learn `f_classif`).
* **Redundancy:** the absolute Pearson correlation between a candidate and each already-selected feature, floored at 0.001.
* **Combination:** a **ratio**, score = relevance / mean redundancy (the "FCQ" variant), not a difference.

At each step the feature with the highest score is added greedily. The selector is fitted on TRAIN only, on ALL, once
for each k ∈ {20, 50, 100}. Each run is timed on its own, in a single process (`n_jobs=1`), which was faster than the
parallel default and gives the same selection. The selected columns keep their original values and go to the K-NN
setting chosen for ALL in Table 1.3. k is chosen on VAL.

## Nearest-neighbour classifiers (from scratch)

`src/pets/knn.py` uses NumPy only. Every feature is standardised with TRAIN mean and standard deviation; a constant
column gets std 1. Distances are computed for a chunk of 512 queries against all TRAIN rows at once with matrix
products: Euclidean as √(‖q‖² + ‖x‖² − 2q·x), cosine as 1 − q·x / (‖q‖‖x‖). There is no loop over pairs. The k
nearest neighbours are found with `argpartition`, then sorted by distance. **1-NN** returns the label of the closest
TRAIN image under Euclidean distance. **K-NN** takes a uniform majority vote of the K nearest. A tie is broken by the
nearest neighbour whose class is among the tied classes. The grid K ∈ {3, 5, 9, 15} × {Euclidean, cosine} is searched
on VAL separately for each feature set; ties go to the smaller K and then Euclidean. The chosen setting is evaluated
once on TEST. Accuracy, macro-F1 (the unweighted mean of per-class F1) and the confusion matrix are computed in NumPy
(`src/pets/metrics.py`). Tests compare the classifier with scikit-learn's brute-force K-NN and the metrics with
`sklearn.metrics`.

# Network architectures

Milestone 1 uses one network, the frozen Swin-Tiny backbone of Method 2.

![Frozen Swin-T feature extractor. Per-block parameter counts are measured on the loaded model.](../results/figures/fig_1_6_swin_t_architecture.png){width=100%}

| part | input → output | parameters | status |
|---|---|---:|---|
| Patch partition (4×4) + linear embedding + LayerNorm | 3×224×224 → 56×56×96 | {{p_embed}} | pretrained, frozen |
| Stage 1: 2 Swin blocks (3 heads, 7×7 windows) | 56×56×96 → 56×56×96 | {{p_s1}} | pretrained, frozen |
| Patch merging + Stage 2: 2 blocks (6 heads) | → 28×28×192 | {{p_s2}} | pretrained, frozen |
| Patch merging + Stage 3: 6 blocks (12 heads) | → 14×14×384 | {{p_s3}} | pretrained, frozen |
| Patch merging + Stage 4: 2 blocks (24 heads) | → 7×7×768 | {{p_s4}} | pretrained, frozen |
| Final LayerNorm + global average pooling + flatten | 7×7×768 → 768 | {{p_norm}} | pretrained, frozen |
| Classification head (Linear 768 → 1000) | – | (769,000) | **removed** (identity) |
| **Total used** | 3×224×224 → 768 | **{{p_total}}** | nothing trained, no head attached |

Each Swin block applies LayerNorm, multi-head self-attention inside 7×7 windows (alternating regular and shifted
windows, so information flows between windows), LayerNorm and a two-layer MLP, with residual connections. Patch merging
concatenates 2×2 neighbouring tokens and projects them, which halves the resolution and doubles the channels, giving a
CNN-like feature pyramid. The 768-d output is the input of the K-NN; no layer is attached on top.

# Protocol

* **What was fitted on which split.** TRAIN only: the TRAIN-statistics standardisation inside every K-NN, the BoVW
  vocabularies (k-means on TRAIN descriptors), mRMR, and the K-NN reference set. VAL only: every decision (the
  preprocessing configuration, the vocabulary size, K and the distance per feature set, and the mRMR k). TEST: one
  final evaluation of the settings fixed on VAL (`src/m1_09_evaluate_test.py`, the only script that reads TEST labels
  for evaluation). Table 1.4 reports TEST for all three k as the description asks, but k was chosen from VAL alone.
  The split check above reads TEST only to measure near-duplicates, and no setting depends on it.
* **Seeds and repeatability.** One seed, {{seed}}, for the VAL block positions, the descriptor subsample and k-means.
  The backbone has no randomness at inference. With k-means on one thread, rerunning `run_m1.sh` gives the same
  numbers in every table; only the measured times change.
* **Hardware.** {{hardware}}. Handcrafted extraction ran in {{hc_workers}} worker processes, but its per-image time is
  measured on one core. The backbone ran on the integrated Apple GPU through PyTorch MPS. Software: Python
  {{python}}, PyTorch {{torch}}, NumPy, OpenCV, scikit-learn, mrmr_selection {{mrmr_version}}. Exact versions are in
  `requirements.txt`.
* **Time budget.** The whole Milestone 1 pipeline (`run_m1.sh`, from decoded images to all tables and figures)
  runs in about {{pipeline_min}} minutes ({{pipeline_s}} s) on this machine, excluding the one-off dataset and weight
  downloads. Single-thread k-means for the three BoVW vocabularies accounts for {{kmeans_total_s}} s
  ({{kmeans_share}}) of it. The demonstration notebook reproduces Table 1.3 from the cached features in a few seconds.

# Results

## Table 1.1 — Preprocessing (one change at a time, all handcrafted features, 1-NN)

{{T_1_1}}

*Columns colour … pooled HOG give the 1-NN VAL accuracy of each family alone, to show which features a step affects.
Time is single-core preprocessing plus extraction per image.*

**Interpretation.** Resolution had the largest effect. 64 px gave the best combined accuracy ({{pre_acc_64}} vs
{{pre_acc_128}} at 128 px) and is {{pre_speedup}}× faster. LBP alone is better at 128 px, because finer fur texture is visible
there. The combination still improves at 64 px because, with HOG cells fixed at 16 px, HOG shrinks from 1,764 to 324
dimensions: from 79% to 41% of the vector. Under a standardised Euclidean distance every dimension counts equally, so
at 128 px the weak HOG block dominates the distance. No filter helped. Mean and Gaussian smoothing remove exactly the
pixel-scale texture that LBP (R = 1) and GLCM (d = 1) measure, and lower LBP accuracy. The median filter preserves edges
and LBP, but it is the slowest step and the combined accuracy fell. Histogram equalisation tied with no change: it
lowered colour accuracy (it rewrites the V distribution that the colour statistics describe) and raised LBP, so the
simpler "none" was kept. Contrast stretching was worse. Per-image normalisation added 2 VAL images (+{{pre_norm_gain}}
points) and was kept by the rule. Every step-to-step difference is within about 1.5 standard errors (s.e. ≈ 1.2
points at 11% on 736 images), so the conclusion is that preprocessing hardly matters for these features. The chosen
configuration is also the cheapest.

![Example images and their R, G, B and grey histograms before (left column) and after each preprocessing step, at 64 px.](../results/figures/fig_1_1a_preprocessing_examples.png){width=100%}

Equalisation flattens the histogram and over-amplifies the dark Persian background. Stretching widens a narrow
histogram. Normalisation shifts and rescales it, which removes brightness information that the colour moments would
otherwise carry. The smoothing filters barely change the histogram but blur fur and whiskers, which is the texture the
LBP and GLCM features measure.

![The three resolutions compared.](../results/figures/fig_1_1b_resolutions.png){width=52%}

At 64 px, fine fur texture and whiskers are mostly gone, while the colour layout and the outline of the animal
survive. The histograms barely change with resolution, because area interpolation preserves the intensity
distribution. The colour features therefore hardly depend on resolution, while the texture features (LBP, GLCM) lose
detail as the image shrinks.

![1-NN VAL accuracy for each preprocessing change (error bars: ±1 binomial standard error).](../results/figures/fig_1_1c_preprocessing_val_accuracy.png){width=82%}

The error bars overlap for every change. Resolution is the only factor with a consistent direction, and that direction
comes from the vector composition explained above more than from image detail.

## Descriptor examples

![Colour histograms, hue histograms, LBP histograms and GLCM statistics for four breeds (VAL images, preprocessed as used).](../results/figures/fig_1_2a_descriptor_examples.png){width=86%}

The colour descriptors mostly describe the **background**: the beagle's hue histogram is dominated by green grass, and
a large share of the Abyssinian's comes from a blue blanket. This is why colour features generalise poorly between photo sessions. The LBP histograms
of the four images look alike. Code 4, a straight edge, is the most frequent everywhere; the long-haired Persian has
fewer non-uniform codes than the beagle on textured grass. GLCM contrast grows with distance for all images, while
correlation falls fastest for the beagle (high-frequency grass). These statistics separate scene types more than breeds.

![HOG as used (64 px, 16 px cells) and at a finer illustrative setting, the LBP code map, and SIFT keypoints.](../results/figures/fig_1_2b_hog_lbp_sift_visualisation.png){width=100%}

At the chosen setting, HOG sees only a 4×4 grid of cells, enough for the dominant edge directions (the beagle's
vertical legs, the Persian's horizontal eye line) but not for breed-specific shape. The finer illustration shows how
much shape detail is lost. The LBP map is noisy over fur, uniform (code 8) on flat regions, and non-uniform on
cluttered texture. SIFT keypoints concentrate on eyes, nose and high-contrast background clutter, which explains why
BoVW mixes animal and background words.

## Table 1.2 — Feature sets

{{T_1_2}}

*1-NN uses Euclidean distance. K-NN uses the setting chosen on VAL in Table 1.3. Accuracy and macro-F1 in %.
TEST confusion matrices: CSV files in `results/tables/confusion_matrices/` and figures in the Confusion matrices section below.*

**Interpretation.** The frozen Swin-T backbone is in a different league from every handcrafted set: its 768 features
reach {{backbone_knn_test}} TEST with K-NN, against {{handcrafted_knn_test}} for all handcrafted features together. ImageNet
already contains many dog and some cat breeds, and the transformer encodes shape, texture and parts in a
background-invariant way. The handcrafted families are individually weak, at 5–8% TEST (2–3× chance); LBP and the
HOG variants do slightly better than colour and GLCM. Combining the five families helps ({{handcrafted_knn_test}} vs at most {{best_single_hc_test}}), since
each family adds partly independent evidence. BoVW ({{bovw_knn_test}}) is only at the level of the best single
handcrafted family: about 300 SIFT descriptors per image, a {{bovw_k}}-word vocabulary and no spatial layout do not separate 37 fine-grained classes. ALL is
worse than the backbone alone ({{all_knn_test}} vs {{backbone_knn_test}}) because the {{noise_cols}} handcrafted and BoVW
columns get as much weight as the backbone columns after standardisation. {{knn_vs_1nn_sentence}} Macro-F1 follows
accuracy closely because the classes are balanced. For the weak sets, VAL is {{weak_gap}} points above TEST. Part of that gap is selection on VAL: the best of eight grid settings, plus the preprocessing and the
vocabulary chosen on VAL. Part is that VAL still meets a few same-session photos at the block edges (near-duplicate
share {{dup_block_hc}} for VAL against {{dup_test_hc}} for TEST with handcrafted features). For the backbone, VAL and
TEST agree within {{bb_val_test_gap}} points.

## Table 1.3 — K-NN grid (VAL accuracy per setting, chosen setting, TEST once)

{{T_1_3}}

Cosine is chosen for {{n_cos_chosen}} of the nine feature sets. {{k_choice_sentence}} The backbone's TEST accuracy is
within {{bb_val_test_gap}} points of its VAL accuracy. For the weak sets TEST is {{weak_gap}} points lower, because picking
the best of eight noisy VAL scores is optimistic.

![VAL accuracy versus K for every feature set (squares: 1-NN; circles: chosen setting).](../results/figures/fig_1_3_knn_val_vs_K.png){width=88%}

**Interpretation: which distance suits which feature set.** **Cosine** wins for {{cos_sets}}. For the backbone and
ALL the margin is clear: cosine is ahead at every K, by {{cos_margin_backbone}} points for the backbone and
{{cos_margin_all}} points for ALL.
Cosine ignores vector length and compares only direction. Transformer embeddings carry their information in direction,
while the norm varies with image content and contrast. BoVW histograms are sparse, and cosine compares the pattern of
active words rather than how many words were active. The block-normalised HOG cells behave the same way. **Euclidean**
wins for {{euc_sets}}. These are low-dimensional, dense statistics where the absolute value is the information (for
example, how much of the image is flat), and normalising the length removes part of it. For the strong feature sets,
accuracy rises gently with K up to 9–15, because averaging over more neighbours removes single-neighbour noise. For the
weak handcrafted sets the curves are flat or noisy: 1–2 points equals 7–15 VAL images, so these choices matter little.

## Table 1.4 — mRMR on ALL

{{T_1_4}}

![VAL accuracy versus the number of mRMR-selected features k.](../results/figures/fig_1_4_mrmr_val_vs_k.png){width=55%}

**Interpretation.** With the K-NN setting chosen for ALL ({{all_setting}}), VAL accuracy rises steadily with k,
and **k = {{mrmr_k}}** is chosen on VAL. **Every selected feature, for every k, is a backbone dimension.** Their
F-statistics are much higher than those of any colour, texture, gradient or BoVW column, and the correlation
penalty is never large enough to let a handcrafted column in. With {{mrmr_k}} of the {{all_d}} columns ({{mrmr_share}}), mRMR beats ALL on TEST
({{mrmr_test}} vs {{all_knn_test}}) and comes within {{mrmr_gap}} points of the full 768-d backbone. In effect it
removes the harmful handcrafted and BoVW columns. Individual backbone dimensions have no fixed meaning (the network
was never trained to make them interpretable), so the selection can be read only at the level of blocks: the selector
found, from TRAIN labels alone, that the transformer block is the informative one. Still, {{mrmr_k}} F-statistic-ranked dimensions carry less than the whole
embedding, because the backbone's information is spread over many weakly relevant directions. Selection is cheap
({{mrmr_time_100}} s for k = 100), and the smaller vector makes K-NN {{mrmr_speedup}}× faster (Table 1.5).

## Table 1.5 — Cost

{{T_1_5}}

*Hardware: {{hardware}}. "1 core" means the step ran on a single CPU core. Extraction memory is the peak resident set of
the extraction process, which includes cached images and, for the backbone, the loaded model and PyTorch runtime. mRMR
and K-NN memory is the peak memory allocated during the call (tracemalloc). K-NN memory includes the {{train_mb}} MB
standardised TRAIN matrix.*

**Interpretation.** All three extractors cost a few milliseconds per image. The handcrafted features are cheapest on
a CPU core ({{hc_ms}} ms with preprocessing), the backbone costs {{bb_ms}} ms on the laptop GPU ({{bb_cpu_ms}} ms on the
CPU; its 27.5 M parameters take 105 MB as float32), and BoVW {{bovw_ms}} ms, mostly SIFT. The vocabulary is a one-off cost on TRAIN: on one core, k-means takes
{{kmeans_100}} s for 100 words and {{kmeans_500}} s for 500, roughly linear in the number of words, while extracting the
BoVW histograms of all 7,349 images takes {{bovw_total_s}} s. mRMR
selection takes a few seconds and grows with k, because each step updates one correlation column. K-NN prediction is
dominated by the distance matrix product against {{n_train}} TRAIN images, so it hardly depends on K
({{knn_ms_k1}}–{{knn_ms_k15}} ms per image); the vote over K neighbours is negligible. Accuracy per cost clearly favours
the backbone: one GPU pass of {{bb_ms}} ms per image buys {{bb_minus_hc}} points of TEST accuracy over the handcrafted features.

## Confusion matrices

![TEST confusion matrices of the tuned K-NN for all nine feature sets (rows normalised; cats first, then dogs).](../results/figures/fig_1_5a_confusion_all_feature_sets.png){width=88%}

For the handcrafted sets and BoVW the matrices are nearly uniform, with only a faint diagonal, and the off-diagonal
mass does not respect the cat/dog boundary. These features do not even separate species reliably. With backbone
features and ALL, almost all errors stay inside the species block.

![Backbone + K-NN, TEST confusion matrix with breed names.](../results/figures/fig_1_5b_confusion_backbone.png){width=92%}

The backbone's errors are the classic fine-grained confusions: Abyssinian ↔ Bengal ↔ Egyptian Mau (spotted or
ticked short-haired cats), Ragdoll ↔ Birman ↔ Siamese (colour-pointed cats), British Shorthair ↔ Russian Blue
↔ Bombay (solid-coloured cats), and American pit bull terrier ↔ Staffordshire bull terrier ↔ American bulldog.
Twenty of the 25 dog breeds reach at least 95% recall; the weakest classes are British Shorthair ({{bb_rec_bs}}),
Abyssinian ({{bb_rec_aby}}) and the pit bull terrier ({{bb_rec_pit}}). Cats are harder because several cat breeds differ mainly in coat pattern and colour,
which a short-haired cat in poor light hides.

![All handcrafted + K-NN, TEST confusion matrix with breed names.](../results/figures/fig_1_5c_confusion_handcrafted.png){width=92%}

With handcrafted features only a few breeds stand out. The best recalls are the Bombay ({{hc_rec_bombay}}) and the
Newfoundland ({{hc_rec_newf}}), two uniformly black animals whose colour statistics are distinctive, followed by the
Egyptian Mau, the Birman and the German shorthaired pointer. Several breeds are almost never recognised (wheaten
terrier {{hc_rec_wheaten}}). Most predictions are spread across many breeds.

# Discussion

**What worked.** The frozen ImageNet Swin-T with a cosine K-NN: {{backbone_knn_test}} TEST accuracy with no training at
all, in about 4 ms per image. The contiguous VAL split, which removed a near-duplicate leak and made VAL a trustworthy
estimate of TEST (for the backbone, VAL {{backbone_knn_val}} vs TEST {{backbone_knn_test}}). Cosine distance for
embeddings and histograms. mRMR as a filter: it identified the useful block of ALL without being told which block that
was.

**What did not work, and why.** Handcrafted global descriptors reached only {{handcrafted_knn_test}}. Breeds differ in
fine shape and coat details that 64×64 global statistics cannot capture, and colour and texture statistics are dominated
by the background, which varies freely within a breed. The preprocessing study found no step that clearly helps,
because LBP is invariant to monotonic intensity changes, HOG block normalisation removes contrast changes, and
smoothing destroys texture. BoVW with about 300 SIFT points and {{bovw_k}} words is too coarse and has no spatial layout.
Concatenating everything into ALL lowered accuracy: K-NN with standardised features has no way to weight informative
columns more. mRMR fixes that, but only by discarding the handcrafted part entirely.

**Accuracy versus cost.** Per image, the three extractors cost about the same (2–5 ms). The backbone uses the GPU
(on the 14-core CPU it takes {{bb_cpu_ms}} ms per image) and 105 MB of weights, while the handcrafted features need
only NumPy on one core. K-NN prediction is
microseconds per image at this TRAIN size and grows linearly with TRAIN size and dimension. mRMR (k = {{mrmr_k}}) makes
it {{mrmr_speedup}}× faster. Given the accuracies, the extra cost of the backbone is clearly worth paying.

**Limitations.** VAL has only 736 images, so differences below about 2 points (≈ 1.5 s.e.) are not meaningful; most
preprocessing and many grid decisions fall in that range. The preprocessing study is greedy (one stage at a time), so
interactions between steps were not explored. Images were squashed to a square, which distorts shape. The handcrafted
descriptors are global and ignore the provided trimap, which could restrict them to the animal. We used one backbone,
one set of descriptor parameters, and K-NN with uniform weights only. Times were measured on one laptop and include
Python overheads.

# Individual contributions

<div class="todo">To be completed by the team before submission: one row per member, with name and student ID, listing
the parts of the code and report each member wrote. Marks are individual and the oral assessment covers the whole
code.</div>

| member (name, ID) | contribution in Milestone 1 |
|---|---|
| | |
| | |
| | |
| | |
| | |

Milestone 1 work packages, for reference: data download, splits and leakage check (`m1_01`, `m1_10`, `data.py`);
preprocessing and its study (`preprocess.py`, `m1_02`); colour, LBP and GLCM descriptors (`descriptors.py`); HOG and
pooled HOG (`descriptors.py`); backbone extraction (`backbone.py`, `m1_04`); BoVW (`bovw.py`, `m1_05`); feature
matrices and dictionary (`m1_06`); K-NN, metrics and grid search (`knn.py`, `metrics.py`, `m1_07`, `m1_09`); mRMR
(`m1_08`); cost measurements (`m1_11`); figures, report and demonstration notebook (`m1_12`, `m1_13`,
`notebooks/`); unit tests (`tests/`).
