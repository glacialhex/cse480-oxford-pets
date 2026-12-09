"""Parallel handcrafted feature extraction over many images."""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .descriptors import FAMILIES, handcrafted_features
from .preprocess import PreprocConfig, preprocess

DEFAULT_WORKERS = max(1, (os.cpu_count() or 2) - 2)


def _work(args):
    chunk, cfg = args
    out = {f: [] for f in FAMILIES}
    times = np.empty(len(chunk))
    pre_times = np.empty(len(chunk))
    for i, img in enumerate(chunk):
        t0 = time.perf_counter()
        x = preprocess(img, cfg)
        t1 = time.perf_counter()
        feats = handcrafted_features(x)
        t2 = time.perf_counter()
        for f in FAMILIES:
            out[f].append(feats[f])
        pre_times[i] = t1 - t0
        times[i] = t2 - t0
    return {f: np.stack(v) for f, v in out.items()}, times, pre_times


def _init_worker():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    import cv2

    cv2.setNumThreads(1)


def extract_handcrafted(images: np.ndarray, cfg: PreprocConfig, workers: int = DEFAULT_WORKERS,
                        chunk: int = 32) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Returns {family: (n, d) float32} and timing statistics.

    time_per_image_s is single-core time (preprocessing + all five descriptors) averaged over
    images; wall_s is the elapsed time with `workers` processes.
    """
    chunks = [(images[s : s + chunk], cfg) for s in range(0, len(images), chunk)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers, initializer=_init_worker) as ex:
        results = list(ex.map(_work, chunks))
    wall = time.perf_counter() - t0
    feats = {f: np.concatenate([r[0][f] for r in results]).astype(np.float32) for f in FAMILIES}
    times = np.concatenate([r[1] for r in results])
    pre = np.concatenate([r[2] for r in results])
    stats = {"time_per_image_s": float(times.mean()), "preprocess_per_image_s": float(pre.mean()),
             "wall_s": wall, "workers": workers, "n_images": len(images)}
    return feats, stats


def time_families(images: np.ndarray, cfg: PreprocConfig, n: int = 200) -> dict[str, float]:
    """Single-core time per image for each descriptor family on the first n images."""
    from . import descriptors as D
    from .preprocess import to_grey

    fns = {"colour": lambda im, g: D.colour_features(im), "lbp": lambda im, g: D.lbp_features(g),
           "glcm": lambda im, g: D.glcm_features(g), "hog": lambda im, g: D.hog_features(g),
           "hog_pooled": lambda im, g: D.hog_pooled_features(g)}
    pre = [preprocess(im, cfg) for im in images[:n]]
    greys = [to_grey(im) for im in pre]
    out = {}
    for name, fn in fns.items():
        t0 = time.perf_counter()
        for im, g in zip(pre, greys):
            fn(im, g)
        out[name] = (time.perf_counter() - t0) / len(pre)
    return out
