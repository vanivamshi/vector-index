"""Lloyd's k-means with k-means++ seeding (numpy), used by the coarse quantizer
and by product quantization. Trains on a (sub)sample for speed.
"""
from __future__ import annotations

import numpy as np

from .util import assign, sqr_dists


def kmeans_plusplus(data: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = len(data)
    centers = np.empty((k, data.shape[1]), dtype=np.float32)
    centers[0] = data[rng.integers(n)]
    closest = sqr_dists(centers[:1], data)[0]      # (n,)
    for c in range(1, k):
        probs = closest / max(closest.sum(), 1e-12)
        idx = int(rng.choice(n, p=probs))
        centers[c] = data[idx]
        closest = np.minimum(closest, sqr_dists(centers[c : c + 1], data)[0])
    return centers


def kmeans(data: np.ndarray, k: int, n_iter: int = 20, rng: np.random.Generator | None = None,
           max_train: int = 50_000, pp_max_k: int = 384) -> np.ndarray:
    """Return k centroids. Empty clusters are re-seeded from random points.

    k-means++ seeding is O(k) Python iterations, so for a large coarse quantizer
    (k > pp_max_k) we fall back to a random distinct-point init, which is standard
    for IVF and keeps build time reasonable. Lloyd refinement is unchanged.
    """
    rng = rng or np.random.default_rng(0)
    data = np.ascontiguousarray(data, dtype=np.float32)
    if len(data) > max_train:
        data = data[rng.choice(len(data), max_train, replace=False)]
    k = min(k, len(data))
    if k <= pp_max_k:
        centers = kmeans_plusplus(data, k, rng)
    else:
        centers = data[rng.choice(len(data), k, replace=False)].copy()
    for _ in range(n_iter):
        labels = assign(data, centers)
        new = np.zeros_like(centers)
        counts = np.bincount(labels, minlength=k).astype(np.float32)
        np.add.at(new, labels, data)
        empty = counts == 0
        counts[empty] = 1.0
        new /= counts[:, None]
        if empty.any():
            new[empty] = data[rng.integers(0, len(data), int(empty.sum()))]
        shift = float(((new - centers) ** 2).sum())
        centers = new
        if shift < 1e-6:
            break
    return centers
