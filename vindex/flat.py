"""Exact brute-force index. Serves as the baseline and as the ground-truth oracle
when a dataset ships no precomputed neighbours.
"""
from __future__ import annotations

import numpy as np

from .util import flat_topk


class FlatIndex:
    name = "Flat"

    def __init__(self, dim: int):
        self.dim = dim
        self._vecs = np.zeros((0, dim), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self._vecs = vectors if len(self._vecs) == 0 else np.vstack([self._vecs, vectors])

    @property
    def ntotal(self) -> int:
        return len(self._vecs)

    def memory_bytes(self) -> int:
        return self._vecs.nbytes

    def search(self, queries: np.ndarray, k: int = 10, **_):
        return flat_topk(np.ascontiguousarray(queries, dtype=np.float32), self._vecs, k)
