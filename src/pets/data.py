"""Dataset access: official lists, stratified TRAIN/VAL split, cached resized images."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from . import config as C


def read_official_list(name: str) -> pd.DataFrame:
    """Read annotations/{trainval,test}.txt -> image_id, label (0-36), species, breed."""
    rows = []
    with open(C.ANNOT_DIR / f"{name}.txt") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            image_id, class_id, species, _breed_id = line.split()
            rows.append((image_id, int(class_id) - 1, "cat" if species == "1" else "dog"))
    df = pd.DataFrame(rows, columns=["image_id", "label", "species"])
    # Breed name = file stem without the trailing _<number>.
    df["breed"] = df["image_id"].str.rsplit("_", n=1).str[0]
    return df


def class_names() -> list[str]:
    df = read_official_list("trainval")
    names = df.drop_duplicates("label").sort_values("label")["breed"].tolist()
    assert len(names) == C.N_CLASSES
    return names


def image_number(image_id: pd.Series) -> pd.Series:
    return image_id.str.rsplit("_", n=1).str[1].astype(int)


def make_splits(seed: int = C.SEED, val_fraction: float = C.VAL_FRACTION) -> dict[str, pd.DataFrame]:
    """Split the official trainval list into TRAIN/VAL, stratified by breed; official test = TEST.

    Consecutive image numbers of a breed are often the same animal or photo session, and the
    official trainval/test split keeps such runs together. A random per-image split would put
    near-duplicates in both TRAIN and VAL and make VAL optimistic, so VAL takes, for every
    breed, one contiguous block of image numbers holding `val_fraction` of that breed's
    trainval images (random start, fixed seed).
    """
    trainval = read_official_list("trainval")
    test = read_official_list("test")
    rng = np.random.default_rng(seed)
    val_idx = []
    for label, group in trainval.groupby("label"):
        group = group.assign(num=image_number(group["image_id"])).sort_values("num")
        idx = group.index.to_numpy()
        n_val = int(round(len(idx) * val_fraction))
        start = int(rng.integers(0, len(idx) - n_val + 1))
        val_idx.extend(idx[start : start + n_val].tolist())
    is_val = trainval.index.isin(val_idx)
    train = trainval[~is_val].reset_index(drop=True)
    val = trainval[is_val].reset_index(drop=True)
    return {"train": train, "val": val, "test": test.reset_index(drop=True)}


def save_splits(splits: dict[str, pd.DataFrame]) -> None:
    C.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        out = df.copy()
        out.insert(0, "row", np.arange(len(out)))
        out.to_csv(C.SPLITS_DIR / f"{name}.csv", index=False)


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(C.SPLITS_DIR / f"{name}.csv")


def labels(name: str) -> np.ndarray:
    return load_split(name)["label"].to_numpy(dtype=np.int64)


def read_image_rgb(image_id: str) -> np.ndarray:
    """Read an image as uint8 RGB (handles the few greyscale / RGBA files)."""
    path = C.IMAGES_DIR / f"{image_id}.jpg"
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:  # fall back to PIL for unusual encodings
        return np.asarray(Image.open(path).convert("RGB"))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize(img: np.ndarray, size: int) -> np.ndarray:
    """Resize to size x size (aspect ratio not kept). Area interpolation when shrinking."""
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interp)


def _load_resized(image_id: str, sizes: tuple[int, ...]) -> list[np.ndarray]:
    img = read_image_rgb(image_id)
    return [resize(img, s) for s in sizes]


def _ids_path(split: str):
    return C.CACHE_DIR / f"img_{split}_ids.txt"


def _cache_is_current(split: str, ids: list[str]) -> bool:
    """The cached arrays of a split are valid only for the exact image list (and order) they were built from."""
    path = _ids_path(split)
    return path.exists() and path.read_text().split() == ids


def build_image_cache(sizes: tuple[int, ...] = C.ALL_RESOLUTIONS, workers: int = 12) -> None:
    """Decode every image once and store uint8 arrays per split and resolution.

    Each split's arrays are stored with the image ids they hold (img_<split>_ids.txt). If the split
    file lists other images or another order (a new seed or VAL share), every array of that split
    is rebuilt, so cached rows always match the rows and labels of splits/<split>.csv.
    """
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for split in C.SPLITS:
        ids = load_split(split)["image_id"].tolist()
        if _cache_is_current(split, ids):
            todo = [s for s in sizes if not (C.CACHE_DIR / f"img_{split}_{s}.npy").exists()]
        else:
            todo = list(sizes)
            _ids_path(split).unlink(missing_ok=True)
        if not todo:
            continue
        with ThreadPoolExecutor(workers) as ex:
            results = list(ex.map(lambda i: _load_resized(i, tuple(todo)), ids))
        for k, s in enumerate(todo):
            arr = np.stack([r[k] for r in results]).astype(np.uint8)
            np.save(C.CACHE_DIR / f"img_{split}_{s}.npy", arr)
        if not _ids_path(split).exists():
            # any other cached size of this split was built for an older list; drop it so it cannot be mixed in
            for path in C.CACHE_DIR.glob(f"img_{split}_*.npy"):
                if path.stem.rsplit("_", 1)[1] not in {str(s) for s in todo}:
                    path.unlink()
            _ids_path(split).write_text("\n".join(ids) + "\n")


def read_trimap(image_id: str) -> np.ndarray:
    """Trimap as class indices: 0 = background, 1 = pet, 2 = border (the files store 2, 1 and 3)."""
    tri = np.asarray(Image.open(C.ANNOT_DIR / "trimaps" / f"{image_id}.png"))
    return np.select([tri == 1, tri == 3], [1, 2], default=0).astype(np.uint8)


def load_masks(split: str, size: int) -> np.ndarray:
    """Trimaps of a split resized to size x size with nearest-neighbour interpolation (uint8, N x size x size).
    Cached in data/cache/mask_<split>_<size>.npy with the image ids it holds; rebuilt if the split changes."""
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path, ids_path = C.CACHE_DIR / f"mask_{split}_{size}.npy", C.CACHE_DIR / f"mask_{split}_{size}_ids.txt"
    ids = load_split(split)["image_id"].tolist()
    if path.exists() and ids_path.exists() and ids_path.read_text().split() == ids:
        return np.load(path)
    resize_one = lambda i: cv2.resize(read_trimap(i), (size, size), interpolation=cv2.INTER_NEAREST)
    with ThreadPoolExecutor(12) as ex:
        arr = np.stack(list(ex.map(resize_one, ids))).astype(np.uint8)
    np.save(path, arr)
    ids_path.write_text("\n".join(ids) + "\n")
    return arr


def load_images(split: str, size: int) -> np.ndarray:
    path = C.CACHE_DIR / f"img_{split}_{size}.npy"
    if not path.exists() or not _cache_is_current(split, load_split(split)["image_id"].tolist()):
        build_image_cache(tuple(sorted(set(C.ALL_RESOLUTIONS) | {size}, reverse=True)))
    return np.load(path)
