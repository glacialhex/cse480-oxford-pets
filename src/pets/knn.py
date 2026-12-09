"""1-NN and K-NN written from scratch with NumPy (no scikit-learn neighbours)."""
from __future__ import annotations

import numpy as np


class Standardiser:
    """Z-score every feature with statistics of the data it is fitted on (TRAIN only)."""

    def fit(self, X: np.ndarray) -> "Standardiser":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.std_ = np.where(sd < 1e-12, 1.0, sd)  # constant columns stay at 0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, dtype=np.float64) - self.mean_) / self.std_).astype(np.float32)


def pairwise_distances(Q: np.ndarray, X: np.ndarray, metric: str) -> np.ndarray:
    """Distance matrix (n_query, n_train), computed with matrix products (no pair loop).

    euclidean: sqrt(|q|^2 + |x|^2 - 2 q.x)   cosine: 1 - q.x / (|q| |x|)
    """
    Q = Q.astype(np.float64, copy=False)
    X = X.astype(np.float64, copy=False)
    if metric == "euclidean":
        d2 = (Q**2).sum(1)[:, None] + (X**2).sum(1)[None, :] - 2.0 * Q @ X.T
        return np.sqrt(np.maximum(d2, 0.0))
    if metric == "cosine":
        qn = np.linalg.norm(Q, axis=1, keepdims=True)
        xn = np.linalg.norm(X, axis=1, keepdims=True)
        Qh = Q / np.where(qn < 1e-12, 1.0, qn)
        Xh = X / np.where(xn < 1e-12, 1.0, xn)
        return 1.0 - Qh @ Xh.T
    raise ValueError(f"unknown metric {metric!r}")


def nearest_neighbours(Q: np.ndarray, X: np.ndarray, k: int, metric: str, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Indices and distances of the k nearest rows of X for every row of Q, sorted by
    distance (stable: equal distances keep TRAIN order). Queries are processed in chunks."""
    n = Q.shape[0]
    k = min(k, X.shape[0])
    idx = np.empty((n, k), dtype=np.int64)
    dist = np.empty((n, k), dtype=np.float64)
    for s in range(0, n, chunk):
        D = pairwise_distances(Q[s : s + chunk], X, metric)
        if k < X.shape[0]:
            part = np.argpartition(D, k - 1, axis=1)[:, :k]
        else:
            part = np.tile(np.arange(X.shape[0]), (D.shape[0], 1))
        pd_ = np.take_along_axis(D, part, axis=1)
        # sort by (distance, train index) for determinism
        order = np.lexsort((part, pd_), axis=1)
        idx[s : s + chunk] = np.take_along_axis(part, order, axis=1)
        dist[s : s + chunk] = np.take_along_axis(pd_, order, axis=1)
    return idx, dist


def vote(neigh_labels: np.ndarray, k: int, n_classes: int) -> np.ndarray:
    """Majority vote over the first k neighbour labels (each row sorted nearest first).
    Ties go to the tied class whose member is nearest."""
    lab = neigh_labels[:, :k]
    n = lab.shape[0]
    counts = np.zeros((n, n_classes), dtype=np.int64)
    np.add.at(counts, (np.repeat(np.arange(n), k), lab.ravel()), 1)
    best = counts.max(axis=1, keepdims=True)
    tied = counts == best  # (n, n_classes)
    in_tie = np.take_along_axis(tied, lab, axis=1)  # (n, k): is neighbour's class among the tied?
    first = in_tie.argmax(axis=1)  # nearest neighbour belonging to a tied class
    return lab[np.arange(n), first]


class KNNClassifier:
    """K-NN with uniform weights. K=1 with Euclidean distance is the 1-NN classifier."""

    def __init__(self, k: int = 1, metric: str = "euclidean", standardise: bool = True):
        self.k, self.metric, self.standardise = k, metric, standardise

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        self.scaler_ = Standardiser().fit(X) if self.standardise else None
        self.X_ = self.scaler_.transform(X) if self.standardise else np.asarray(X, np.float32)
        self.y_ = np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(self.y_.max()) + 1
        return self

    def _prep(self, X: np.ndarray) -> np.ndarray:
        return self.scaler_.transform(X) if self.standardise else np.asarray(X, np.float32)

    def kneighbours(self, X: np.ndarray, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        return nearest_neighbours(self._prep(X), self.X_, k or self.k, self.metric)

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx, _ = self.kneighbours(X)
        return vote(self.y_[idx], self.k, self.n_classes_)

    def predict_many_k(self, X: np.ndarray, ks) -> dict[int, np.ndarray]:
        """Predictions for several K from one neighbour search (used by the grid search)."""
        idx, _ = self.kneighbours(X, max(ks))
        lab = self.y_[idx]
        return {k: vote(lab, k, self.n_classes_) for k in ks}
