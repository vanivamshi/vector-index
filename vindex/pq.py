"""Product Quantization — the memory-compression half of a scaled index.

A d-dim vector is split into `m` sub-vectors; each sub-space has its own codebook
of 2**nbits centroids learned by k-means. A vector is stored as `m` codebook ids
(m bytes at nbits=8) instead of d floats — e.g. 128 floats (512 B) -> 16 bytes, a
32x reduction. Search uses Asymmetric Distance Computation (ADC): per query we
precompute, for each sub-space, the distance to every sub-centroid, then a code's
distance is just `m` table look-ups summed.
"""
from __future__ import annotations

import numpy as np

from .kmeans import kmeans


class ProductQuantizer:
    def __init__(self, dim: int, m: int = 8, nbits: int = 8):
        assert dim % m == 0, f"dim {dim} not divisible by m {m}"
        assert nbits <= 8, "codes stored as uint8"
        self.dim, self.m, self.nbits = dim, m, nbits
        self.dsub = dim // m
        self.ksub = 1 << nbits
        self.codebooks = np.zeros((m, self.ksub, self.dsub), dtype=np.float32)

    def train(self, data: np.ndarray, n_iter: int = 20, rng=None) -> "ProductQuantizer":
        data = np.ascontiguousarray(data, np.float32)
        for j in range(self.m):
            sub = data[:, j * self.dsub : (j + 1) * self.dsub]
            c = kmeans(sub, self.ksub, n_iter, rng)
            cb = self.codebooks[j]
            cb[: len(c)] = c
            if len(c) < self.ksub:               # pad if fewer unique points
                cb[len(c):] = c[0]
        return self

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        vectors = np.ascontiguousarray(vectors, np.float32)
        codes = np.empty((len(vectors), self.m), dtype=np.uint8)
        for j in range(self.m):
            sub = vectors[:, j * self.dsub : (j + 1) * self.dsub]
            cb = self.codebooks[j]
            d = (sub * sub).sum(1, keepdims=True) + (cb * cb).sum(1)[None, :] - 2.0 * sub @ cb.T
            codes[:, j] = np.argmin(d, axis=1)
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        out = np.empty((len(codes), self.dim), dtype=np.float32)
        for j in range(self.m):
            out[:, j * self.dsub : (j + 1) * self.dsub] = self.codebooks[j][codes[:, j]]
        return out

    def distance_table(self, query: np.ndarray) -> np.ndarray:
        """(m, ksub) squared-L2 table for one query."""
        tab = np.empty((self.m, self.ksub), dtype=np.float32)
        for j in range(self.m):
            qs = query[j * self.dsub : (j + 1) * self.dsub][None, :]
            cb = self.codebooks[j]
            tab[j] = ((cb - qs) ** 2).sum(1)
        return tab

    @staticmethod
    def adc(table: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """Approximate distances for codes (c, m) given one query's table (m, ksub)."""
        m = table.shape[0]
        return table[np.arange(m)[None, :], codes].sum(axis=1)
