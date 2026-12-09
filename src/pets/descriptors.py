"""Handcrafted descriptors written from scratch (Milestone 1, Method 1).

Each family is a separate function: image in, 1-D float32 feature vector out. A matching
`*_names` function returns one name per output column, in the same order.
Only NumPy (plus cv2.cvtColor for colour conversion) is used; no ready-made descriptor
functions.
"""
from __future__ import annotations

import numpy as np

from .preprocess import histogram, to_grey, to_hsv

# =========================================================================== settings

COLOUR_RGB_BINS = 16
COLOUR_HUE_BINS = 18

LBP_P = 8
LBP_R = 1.0
LBP_GRID = 4  # 4 x 4 cells, plus the full image

GLCM_LEVELS = 16
GLCM_DISTANCES = (1, 2, 4)
GLCM_ANGLES = (0, 45, 90, 135)
GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation", "entropy")

HOG_CELL = 16
HOG_BLOCK = 2
HOG_BINS = 9
HOG_POOL_GRID = 4

# =========================================================================== Family A: colour


def _moments(x: np.ndarray) -> np.ndarray:
    """mean, std, skewness, excess kurtosis of a 1-D sample (population formulas)."""
    x = x.astype(np.float64)
    mu = x.mean()
    d = x - mu
    var = (d**2).mean()
    sd = np.sqrt(var)
    if sd < 1e-12:
        return np.array([mu, 0.0, 0.0, 0.0])
    skew = (d**3).mean() / sd**3
    kurt = (d**4).mean() / var**2 - 3.0
    return np.array([mu, sd, skew, kurt])


def colour_features(img: np.ndarray) -> np.ndarray:
    """img: uint8 RGB. Moments of R,G,B,H,S,V (values scaled to [0,1]),
    16-bin histogram per RGB channel, 18-bin hue histogram (all histograms sum to 1)."""
    rgb = img.reshape(-1, 3).astype(np.float64) / 255.0
    hsv = to_hsv(img).reshape(-1, 3).astype(np.float64)
    hsv[:, 0] /= 180.0  # OpenCV hue is 0..179
    hsv[:, 1:] /= 255.0
    channels = [rgb[:, 0], rgb[:, 1], rgb[:, 2], hsv[:, 0], hsv[:, 1], hsv[:, 2]]
    moments = np.concatenate([_moments(c) for c in channels])
    n = rgb.shape[0]
    rgb_hist = np.concatenate([histogram(img[..., c], COLOUR_RGB_BINS, (0, 256)) / n for c in range(3)])
    hue_hist = histogram(hsv[:, 0], COLOUR_HUE_BINS, (0.0, 1.0)) / n
    return np.concatenate([moments, rgb_hist, hue_hist]).astype(np.float32)


def colour_names() -> list[str]:
    names = []
    for ch in ("R", "G", "B", "H", "S", "V"):
        for m in ("mean", "std", "skew", "kurt"):
            names.append(f"colour.moment.{ch}.{m}")
    for ch in ("R", "G", "B"):
        for b in range(COLOUR_RGB_BINS):
            names.append(f"colour.hist.{ch}.bin{b:02d}")
    for b in range(COLOUR_HUE_BINS):
        names.append(f"colour.hue_hist.bin{b:02d}")
    return names


# =========================================================================== Family B: LBP


def _bilinear_sample(gp: np.ndarray, pad: int, dy: float, dx: float, h: int, w: int) -> np.ndarray:
    """Sample the padded image at (y+dy, x+dx) for every pixel (y, x) with bilinear weights."""
    y0, x0 = int(np.floor(dy)), int(np.floor(dx))
    fy, fx = dy - y0, dx - x0
    if abs(fy) < 1e-9 and abs(fx) < 1e-9:
        return gp[pad + y0 : pad + y0 + h, pad + x0 : pad + x0 + w]

    def at(oy, ox):
        return gp[pad + oy : pad + oy + h, pad + ox : pad + ox + w]

    return ((1 - fy) * (1 - fx) * at(y0, x0) + (1 - fy) * fx * at(y0, x0 + 1)
            + fy * (1 - fx) * at(y0 + 1, x0) + fy * fx * at(y0 + 1, x0 + 1))


def lbp_codes(grey: np.ndarray, P: int = LBP_P, R: float = LBP_R) -> np.ndarray:
    """Rotation-invariant uniform LBP (riu2) code per pixel, values 0..P+1.

    Neighbour p sits at angle 2*pi*p/P on a circle of radius R; non-integer positions are
    bilinearly interpolated. A pattern with at most two 0/1 transitions gets its number of
    ones as code (0..P); every other pattern gets P+1.
    """
    g = grey.astype(np.float64)
    h, w = g.shape
    pad = int(np.ceil(R)) + 1
    gp = np.pad(g, pad, mode="edge")
    bits = np.empty((P, h, w), dtype=np.uint8)
    for p in range(P):
        a = 2 * np.pi * p / P
        dy, dx = round(-R * np.sin(a), 6), round(R * np.cos(a), 6)
        bits[p] = _bilinear_sample(gp, pad, dy, dx, h, w) >= g
    transitions = np.sum(bits != np.roll(bits, 1, axis=0), axis=0)
    ones = bits.sum(axis=0)
    return np.where(transitions <= 2, ones, P + 1).astype(np.int64)


def lbp_features(img: np.ndarray, P: int = LBP_P, R: float = LBP_R, grid: int = LBP_GRID) -> np.ndarray:
    """Normalised riu2-LBP histogram of the whole image, then of each cell of a grid x grid split."""
    grey = to_grey(img) if img.ndim == 3 else img
    codes = lbp_codes(grey, P, R)
    n_bins = P + 2
    feats = [np.bincount(codes.ravel(), minlength=n_bins) / codes.size]
    for rows in np.array_split(np.arange(codes.shape[0]), grid):
        for cols in np.array_split(np.arange(codes.shape[1]), grid):
            cell = codes[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
            feats.append(np.bincount(cell.ravel(), minlength=n_bins) / cell.size)
    return np.concatenate(feats).astype(np.float32)


def lbp_names(P: int = LBP_P, grid: int = LBP_GRID) -> list[str]:
    names = [f"lbp.full.code{c:02d}" for c in range(P + 2)]
    for r in range(grid):
        for c in range(grid):
            names += [f"lbp.cell_r{r}c{c}.code{k:02d}" for k in range(P + 2)]
    return names


# =========================================================================== Family B: GLCM


def glcm(q: np.ndarray, distance: int, angle_deg: float, levels: int) -> np.ndarray:
    """Symmetric, normalised grey-level co-occurrence matrix for one offset.

    Pixel pairs are (r, c) and (r + dr, c + dc) with dr = round(sin(angle) * d) and
    dc = round(cos(angle) * d) (same convention as the common reference implementation).
    """
    a = np.deg2rad(angle_deg)
    dr, dc = int(round(np.sin(a) * distance)), int(round(np.cos(a) * distance))
    h, w = q.shape
    r0, r1 = max(0, -dr), min(h, h - dr)
    c0, c1 = max(0, -dc), min(w, w - dc)
    i = q[r0:r1, c0:c1]
    j = q[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
    m = np.bincount((i * levels + j).ravel(), minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    m = m + m.T
    s = m.sum()
    return m / s if s > 0 else m


def glcm_props(p: np.ndarray) -> np.ndarray:
    """contrast, homogeneity, energy, correlation, entropy of a normalised GLCM."""
    L = p.shape[0]
    i, j = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    contrast = np.sum(p * (i - j) ** 2)
    homogeneity = np.sum(p / (1.0 + (i - j) ** 2))
    energy = np.sqrt(np.sum(p**2))
    mu_i, mu_j = np.sum(i * p), np.sum(j * p)
    sd_i = np.sqrt(np.sum(p * (i - mu_i) ** 2))
    sd_j = np.sqrt(np.sum(p * (j - mu_j) ** 2))
    correlation = 1.0 if sd_i < 1e-12 or sd_j < 1e-12 else np.sum(p * (i - mu_i) * (j - mu_j)) / (sd_i * sd_j)
    nz = p[p > 0]
    entropy = -np.sum(nz * np.log2(nz))
    return np.array([contrast, homogeneity, energy, correlation, entropy])


def quantise(grey: np.ndarray, levels: int = GLCM_LEVELS) -> np.ndarray:
    return (grey.astype(np.int64) * levels) // 256


def glcm_features(img: np.ndarray, distances=GLCM_DISTANCES, angles=GLCM_ANGLES, levels: int = GLCM_LEVELS) -> np.ndarray:
    grey = to_grey(img) if img.ndim == 3 else img
    q = quantise(grey, levels)
    feats = [glcm_props(glcm(q, d, a, levels)) for d in distances for a in angles]
    return np.concatenate(feats).astype(np.float32)


def glcm_names(distances=GLCM_DISTANCES, angles=GLCM_ANGLES) -> list[str]:
    return [f"glcm.d{d}.a{a}.{p}" for d in distances for a in angles for p in GLCM_PROPS]


# =========================================================================== Family C: HOG


def _gradients(grey: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Central differences [-1, 0, 1]; magnitude and unsigned orientation in [0, 180)."""
    g = grey.astype(np.float64) / 255.0
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    return mag, ang


def hog_cells(grey: np.ndarray, cell: int = HOG_CELL, n_bins: int = HOG_BINS) -> np.ndarray:
    """Orientation histogram per cell, shape (cells_y, cells_x, n_bins).

    Each pixel votes with its gradient magnitude, split linearly between the two nearest
    orientation bin centres (bins wrap around at 180 degrees).
    """
    mag, ang = _gradients(grey)
    h, w = grey.shape
    cy, cx = h // cell, w // cell
    mag, ang = mag[: cy * cell, : cx * cell], ang[: cy * cell, : cx * cell]
    width = 180.0 / n_bins
    pos = ang / width - 0.5  # bin centres at (b + 0.5) * width
    b0 = np.floor(pos).astype(np.int64)
    frac = pos - b0
    b0m = b0 % n_bins
    b1m = (b0 + 1) % n_bins
    rr, cc = np.indices(mag.shape)
    cell_id = (rr // cell) * cx + (cc // cell)
    size = cy * cx * n_bins
    hist = np.bincount((cell_id * n_bins + b0m).ravel(), weights=(mag * (1 - frac)).ravel(), minlength=size)
    hist += np.bincount((cell_id * n_bins + b1m).ravel(), weights=(mag * frac).ravel(), minlength=size)
    return hist.reshape(cy, cx, n_bins)


def _l2hys(v: np.ndarray, clip: float = 0.2, eps: float = 1e-5) -> np.ndarray:
    v = v / np.sqrt(np.sum(v**2, axis=-1, keepdims=True) + eps**2)
    v = np.minimum(v, clip)
    return v / np.sqrt(np.sum(v**2, axis=-1, keepdims=True) + eps**2)


def hog_blocks(cells: np.ndarray, block: int = HOG_BLOCK) -> np.ndarray:
    """L2-Hys normalised blocks of block x block cells, stride one cell.
    Returns (blocks_y, blocks_x, block, block, n_bins)."""
    cy, cx, nb = cells.shape
    by, bx = cy - block + 1, cx - block + 1
    out = np.empty((by, bx, block, block, nb))
    for i in range(block):
        for j in range(block):
            out[:, :, i, j, :] = cells[i : i + by, j : j + bx, :]
    flat = _l2hys(out.reshape(by, bx, -1))
    return flat.reshape(by, bx, block, block, nb)


def hog_features(img: np.ndarray, cell: int = HOG_CELL, block: int = HOG_BLOCK, n_bins: int = HOG_BINS) -> np.ndarray:
    grey = to_grey(img) if img.ndim == 3 else img
    return hog_blocks(hog_cells(grey, cell, n_bins), block).ravel().astype(np.float32)


def hog_pooled_features(img: np.ndarray, cell: int = HOG_CELL, block: int = HOG_BLOCK, n_bins: int = HOG_BINS,
                        grid: int = HOG_POOL_GRID) -> np.ndarray:
    """Lower-dimensional HOG: average every cell's normalised histogram over the blocks that
    contain it, then average-pool the cells into a grid x grid layout (grid*grid*n_bins dims)."""
    grey = to_grey(img) if img.ndim == 3 else img
    cells = hog_cells(grey, cell, n_bins)
    blocks = hog_blocks(cells, block)
    cy, cx, _ = cells.shape
    acc = np.zeros((cy, cx, n_bins))
    cnt = np.zeros((cy, cx, 1))
    by, bx = blocks.shape[:2]
    for i in range(block):
        for j in range(block):
            acc[i : i + by, j : j + bx] += blocks[:, :, i, j, :]
            cnt[i : i + by, j : j + bx] += 1
    norm_cells = acc / np.maximum(cnt, 1)
    out = []
    for rows in np.array_split(np.arange(cy), grid):
        for cols in np.array_split(np.arange(cx), grid):
            out.append(norm_cells[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].mean(axis=(0, 1)))
    return np.concatenate(out).astype(np.float32)


def hog_names(resolution: int, cell: int = HOG_CELL, block: int = HOG_BLOCK, n_bins: int = HOG_BINS) -> list[str]:
    nc = resolution // cell
    nb = nc - block + 1
    return [f"hog.block_r{by}c{bx}.cell{i}{j}.bin{b}"
            for by in range(nb) for bx in range(nb) for i in range(block) for j in range(block) for b in range(n_bins)]


def hog_pooled_names(grid: int = HOG_POOL_GRID, n_bins: int = HOG_BINS) -> list[str]:
    return [f"hog_pooled.region_r{r}c{c}.bin{b}" for r in range(grid) for c in range(grid) for b in range(n_bins)]


# =========================================================================== all handcrafted

FAMILIES = ("colour", "lbp", "glcm", "hog", "hog_pooled")


def handcrafted_features(img: np.ndarray) -> dict[str, np.ndarray]:
    """All five handcrafted blocks for one preprocessed uint8 RGB image."""
    grey = to_grey(img)
    return {
        "colour": colour_features(img),
        "lbp": lbp_features(grey),
        "glcm": glcm_features(grey),
        "hog": hog_features(grey),
        "hog_pooled": hog_pooled_features(grey),
    }


def handcrafted_names(resolution: int) -> dict[str, list[str]]:
    return {
        "colour": colour_names(),
        "lbp": lbp_names(),
        "glcm": glcm_names(),
        "hog": hog_names(resolution),
        "hog_pooled": hog_pooled_names(),
    }
