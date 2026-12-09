"""Preprocessing implemented from scratch with NumPy.

Library use is limited to colour-space conversion (cv2.cvtColor) and resizing (cv2.resize),
which the project description allows. Filters, histograms, equalisation, stretching and
normalisation are written here.

All functions take and return uint8 RGB images of shape (H, W, 3) unless stated otherwise.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .data import resize

# --------------------------------------------------------------------------- helpers


def _pad(img: np.ndarray, r: int, mode: str = "reflect") -> np.ndarray:
    pad = [(r, r), (r, r)] + [(0, 0)] * (img.ndim - 2)
    return np.pad(img, pad, mode=mode)


def _to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def convolve2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2-D correlation of every channel with `kernel` (odd size), reflect-101 border.

    Implemented as a sum of shifted copies of the padded image: one vectorised
    multiply-add per kernel tap, no loop over pixels.
    """
    kh, kw = kernel.shape
    assert kh % 2 == 1 and kw % 2 == 1, "kernel must have odd size"
    ry, rx = kh // 2, kw // 2
    x = img.astype(np.float32)
    pad = [(ry, ry), (rx, rx)] + [(0, 0)] * (x.ndim - 2)
    xp = np.pad(x, pad, mode="reflect")
    h, w = x.shape[:2]
    out = np.zeros_like(x)
    for i in range(kh):
        for j in range(kw):
            if kernel[i, j] != 0:
                out += kernel[i, j] * xp[i : i + h, j : j + w]
    return out


def separable_convolve(img: np.ndarray, k1d: np.ndarray) -> np.ndarray:
    """Apply a symmetric separable kernel: rows then columns."""
    tmp = convolve2d(img, k1d[None, :])
    return convolve2d(tmp, k1d[:, None])


# --------------------------------------------------------------------------- filters


def mean_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    k = np.full(size, 1.0 / size, dtype=np.float32)
    return _to_uint8(separable_convolve(img, k))


def gaussian_kernel1d(sigma: float, size: int | None = None) -> np.ndarray:
    if size is None:
        size = 2 * int(np.ceil(3 * sigma)) + 1
    r = size // 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x**2) / (2 * sigma**2))
    return (k / k.sum()).astype(np.float32)


def gaussian_filter(img: np.ndarray, sigma: float = 1.0, size: int | None = None) -> np.ndarray:
    return _to_uint8(separable_convolve(img, gaussian_kernel1d(sigma, size)))


def median_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Median over a size x size window per channel (sliding-window view, reflect border)."""
    r = size // 2
    xp = _pad(img, r)
    win = sliding_window_view(xp, (size, size), axis=(0, 1))  # (H, W, [C,] size, size)
    return np.median(win, axis=(-2, -1)).astype(np.uint8)


# --------------------------------------------------------------------------- histograms / contrast


def histogram(channel: np.ndarray, n_bins: int = 256, value_range: tuple[float, float] = (0, 256)) -> np.ndarray:
    """Own histogram: map values to bin indices, then count them."""
    lo, hi = value_range
    x = np.asarray(channel, dtype=np.float64).ravel()
    idx = np.floor((x - lo) / (hi - lo) * n_bins).astype(np.int64)
    idx = np.clip(idx, 0, n_bins - 1)
    return np.bincount(idx, minlength=n_bins)


def equalize_channel(ch: np.ndarray) -> np.ndarray:
    """Histogram equalisation of one uint8 channel with the classic CDF mapping."""
    hist = histogram(ch, 256)
    cdf = np.cumsum(hist)
    nz = cdf[hist > 0]
    cdf_min = nz[0] if len(nz) else 0
    denom = cdf[-1] - cdf_min
    if denom == 0:
        return ch.copy()
    lut = _to_uint8((cdf - cdf_min) * 255.0 / denom)
    return lut[ch]


def stretch_channel(ch: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    """Linear contrast stretch between two percentiles found from the cumulative histogram."""
    hist = histogram(ch, 256)
    cdf = np.cumsum(hist) / hist.sum()
    lo = int(np.searchsorted(cdf, low_pct / 100.0))
    hi = int(np.searchsorted(cdf, high_pct / 100.0))
    if hi <= lo:
        return ch.copy()
    lut = _to_uint8((np.arange(256) - lo) * 255.0 / (hi - lo))
    return lut[ch]


def _apply_on_value(img: np.ndarray, fn) -> np.ndarray:
    """Apply a single-channel mapping to the V channel of HSV so hue is preserved."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hsv[..., 2] = fn(hsv[..., 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def histogram_equalisation(img: np.ndarray) -> np.ndarray:
    return _apply_on_value(img, equalize_channel)


def contrast_stretching(img: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    return _apply_on_value(img, lambda v: stretch_channel(v, low_pct, high_pct))


def intensity_normalisation(img: np.ndarray, target_mean: float = 128.0, target_std: float = 48.0) -> np.ndarray:
    """Per-image intensity normalisation: one gain and offset for all channels so the
    image intensity has a fixed mean and standard deviation (colour ratios kept)."""
    x = img.astype(np.float32)
    mu, sd = float(x.mean()), float(x.std())
    if sd < 1e-6:
        return img.copy()
    return _to_uint8((x - mu) / sd * target_std + target_mean)


# --------------------------------------------------------------------------- pipeline


@dataclass(frozen=True)
class PreprocConfig:
    resolution: int = 128
    filter: str = "none"  # none | mean | gaussian | median
    contrast: str = "none"  # none | histeq | stretch
    normalise: bool = False

    def label(self) -> str:
        parts = [f"{self.resolution}px", f"filter={self.filter}", f"contrast={self.contrast}",
                 f"norm={'on' if self.normalise else 'off'}"]
        return ", ".join(parts)

    def describe(self) -> str:
        filt = {"none": "no filter", "mean": "3x3 mean filter", "gaussian": "Gaussian filter (sigma=1, 7x7)",
                "median": "3x3 median filter"}[self.filter]
        con = {"none": "no contrast change", "histeq": "histogram equalisation of V (HSV)",
               "stretch": "2-98 percentile contrast stretch of V (HSV)"}[self.contrast]
        nrm = "per-image intensity normalisation (mean 128, std 48)" if self.normalise else "no normalisation"
        return f"resize to {self.resolution}x{self.resolution} (area); {filt}; {con}; {nrm}"

    def as_dict(self) -> dict:
        return asdict(self)


FILTERS = {
    "none": lambda im: im,
    "mean": lambda im: mean_filter(im, 3),
    "gaussian": lambda im: gaussian_filter(im, 1.0),
    "median": lambda im: median_filter(im, 3),
}
CONTRASTS = {
    "none": lambda im: im,
    "histeq": histogram_equalisation,
    "stretch": contrast_stretching,
}


def preprocess(img: np.ndarray, cfg: PreprocConfig) -> np.ndarray:
    """Resize -> filter -> contrast -> normalisation (input: uint8 RGB of any size)."""
    if img.shape[0] != cfg.resolution or img.shape[1] != cfg.resolution:
        img = resize(img, cfg.resolution)
    img = FILTERS[cfg.filter](img)
    img = CONTRASTS[cfg.contrast](img)
    if cfg.normalise:
        img = intensity_normalisation(img)
    return img


def to_grey(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def to_hsv(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
