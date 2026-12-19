"""Distance / top-k helpers used across indexes (numpy, blocked for memory)."""
from __future__ import annotations

import numpy as np


def sqr_dists(queries: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Squared L2 distances, shape (nq, n). Caller ensures n is modest."""
    q2 = (queries * queries).sum(1, keepdims=True)          # (nq,1)
    d2 = (data * data).sum(1)[None, :]                       # (1,n)
    return np.maximum(q2 + d2 - 2.0 * queries @ data.T, 0.0)


def assign(points: np.ndarray, centroids: np.ndarray, block: int = 8192) -> np.ndarray:
    """Nearest-centroid id for each point (blocked over points)."""
    out = np.empty(len(points), dtype=np.int32)
    c2 = (centroids * centroids).sum(1)
    for i in range(0, len(points), block):
        p = points[i : i + block]
        d = (p * p).sum(1, keepdims=True) + c2[None, :] - 2.0 * p @ centroids.T
        out[i : i + block] = np.argmin(d, axis=1)
    return out


def flat_topk(queries: np.ndarray, data: np.ndarray, k: int, block: int = 4096):
    """Exact k nearest neighbours by L2. Blocked over `data` to bound memory.

    Returns (ids [nq,k], dists [nq,k]) sorted ascending by distance.
    """
    nq = len(queries)
    k = min(k, len(data))
    best_d = np.full((nq, k), np.inf, dtype=np.float32)
    best_i = np.full((nq, k), -1, dtype=np.int64)
    q2 = (queries * queries).sum(1, keepdims=True)
    for s in range(0, len(data), block):
        blk = data[s : s + block]
        d = q2 + (blk * blk).sum(1)[None, :] - 2.0 * queries @ blk.T   # (nq, b)
        np.maximum(d, 0.0, out=d)
        ids = np.arange(s, s + blk.shape[0])
        # merge this block's candidates with running best
        cat_d = np.concatenate([best_d, d], axis=1)
        cat_i = np.concatenate([best_i, np.broadcast_to(ids, (nq, blk.shape[0]))], axis=1)
        part = np.argpartition(cat_d, k - 1, axis=1)[:, :k]
        best_d = np.take_along_axis(cat_d, part, axis=1)
        best_i = np.take_along_axis(cat_i, part, axis=1)
    order = np.argsort(best_d, axis=1)
    return np.take_along_axis(best_i, order, axis=1), np.take_along_axis(best_d, order, axis=1)
