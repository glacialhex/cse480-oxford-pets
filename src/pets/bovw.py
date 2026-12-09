"""Method 3: Bag of Visual Words over SIFT descriptors (OpenCV SIFT, k-means vocabulary)."""
from __future__ import annotations

import time

import cv2
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from .knn import pairwise_distances


def sift_descriptors(images: np.ndarray) -> tuple[list[np.ndarray], list[list[cv2.KeyPoint]] | None, float]:
    """SIFT keypoints + 128-d descriptors on the greyscale version of each 224x224 image.
    Returns per-image descriptor arrays and the mean time per image."""
    sift = cv2.SIFT_create()
    descs = []
    t0 = time.perf_counter()
    for img in images:
        grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, d = sift.detectAndCompute(grey, None)
        descs.append(np.zeros((0, 128), np.float32) if d is None else d.astype(np.float32))
    return descs, None, (time.perf_counter() - t0) / len(images)


def sample_descriptors(descs: list[np.ndarray], max_per_image: int, seed: int) -> np.ndarray:
    """At most `max_per_image` randomly chosen descriptors from every image (TRAIN only)."""
    rng = np.random.default_rng(seed)
    out = []
    for d in descs:
        if len(d) > max_per_image:
            d = d[rng.choice(len(d), max_per_image, replace=False)]
        out.append(d)
    return np.concatenate(out)


def build_vocabulary(sample: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, float]:
    """k-means centres (the visual words) and the fit time. scikit-learn's multi-threaded k-means adds the
    per-thread partial sums in whatever order the threads finish, so its centres differ slightly from run to
    run; with one OpenMP thread the order is fixed and the vocabulary repeats exactly."""
    t0 = time.perf_counter()
    with threadpool_limits(1, user_api="openmp"):
        km = KMeans(n_clusters=k, n_init=1, max_iter=300, random_state=seed).fit(sample)
    return km.cluster_centers_.astype(np.float32), time.perf_counter() - t0


def assign_words(desc: np.ndarray, vocab: np.ndarray) -> np.ndarray:
    """Index of the nearest visual word (Euclidean) for every descriptor."""
    if len(desc) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.argmin(pairwise_distances(desc, vocab, "euclidean"), axis=1)


def bovw_histograms(descs: list[np.ndarray], vocab: np.ndarray) -> tuple[np.ndarray, float]:
    """L1-normalised word histogram per image (all zeros if an image has no keypoints)."""
    k = len(vocab)
    H = np.zeros((len(descs), k), dtype=np.float32)
    t0 = time.perf_counter()
    for i, d in enumerate(descs):
        words = assign_words(d, vocab)
        if len(words):
            h = np.bincount(words, minlength=k).astype(np.float32)
            H[i] = h / h.sum()
    return H, (time.perf_counter() - t0) / len(descs)
