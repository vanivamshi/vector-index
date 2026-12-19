"""Recall and timing for approximate search, measured against exact neighbours."""
from __future__ import annotations

import time

import numpy as np


def recall_at_k(found: np.ndarray, gt: np.ndarray, k: int) -> float:
    """k-recall@k: fraction of the true top-k found in the returned top-k,
    averaged over queries. `found` and `gt` are id arrays (nq, >=k)."""
    nq = len(found)
    hits = 0.0
    for i in range(nq):
        f = set(int(x) for x in found[i, :k] if x >= 0)
        g = set(int(x) for x in gt[i, :k])
        hits += len(f & g) / max(len(g), 1)
    return hits / max(nq, 1)


def recall_1(found: np.ndarray, gt: np.ndarray) -> float:
    """Fraction of queries whose true nearest neighbour is returned at rank 1."""
    return float(np.mean([found[i, 0] == gt[i, 0] for i in range(len(found))]))


def time_search(index, queries: np.ndarray, k: int, repeats: int = 1, **params) -> dict:
    """Return (ids, dists, timing). QPS is measured on the fastest repeat."""
    best = np.inf
    ids = dst = None
    for _ in range(repeats):
        t = time.perf_counter()
        ids, dst = index.search(queries, k=k, **params)
        best = min(best, time.perf_counter() - t)
    return {"ids": ids, "dists": dst,
            "qps": len(queries) / best, "ms_per_query": 1000.0 * best / len(queries)}
