"""IVF-PQ — the full scaled index design: coarse IVF routing + PQ-compressed
residuals. This is what lets a billion-scale store fit in RAM: vectors live as
`m`-byte codes inside inverted lists, and search is ADC over only the probed cells.

Residual PQ (encode `x - centroid` rather than `x`) matters: residuals have much
smaller, more uniform magnitude than raw vectors, so a shared codebook quantizes
them far more accurately.
"""
from __future__ import annotations

import numpy as np

from .kmeans import kmeans
from .pq import ProductQuantizer
from .util import assign, sqr_dists


class IVFPQIndex:
    name = "IVFPQ"

    def __init__(self, dim: int, nlist: int = 256, m: int = 8, nbits: int = 8):
        self.dim, self.nlist, self.m, self.nbits = dim, nlist, m, nbits
        self.centroids: np.ndarray | None = None
        self.pq = ProductQuantizer(dim, m, nbits)
        self._codes = np.zeros((0, m), dtype=np.uint8)
        self.invlists: list[list[int]] = [[] for _ in range(nlist)]
        self._n = 0
        self._cnorm: np.ndarray | None = None
        self._arr: list[np.ndarray] | None = None

    # ---- build -------------------------------------------------------------
    def train(self, data: np.ndarray, n_iter: int = 20, rng=None) -> "IVFPQIndex":
        data = np.ascontiguousarray(data, np.float32)
        c = kmeans(data, self.nlist, n_iter, rng)
        self.centroids, self.nlist = c, len(c)
        self._cnorm = (c * c).sum(1)
        self.invlists = [[] for _ in range(self.nlist)]
        labels = self._coarse_assign(data)
        residuals = data - c[labels]
        self.pq.train(residuals, n_iter, rng)
        return self

    def _coarse_assign(self, vectors: np.ndarray) -> np.ndarray:
        return assign(vectors, self.centroids)   # blocked: bounds memory at scale

    def add(self, vectors: np.ndarray) -> None:
        assert self.centroids is not None, "train() before add()"
        vectors = np.ascontiguousarray(vectors, np.float32)
        labels = self._coarse_assign(vectors)
        residuals = vectors - self.centroids[labels]
        codes = self.pq.encode(residuals)
        start = self._n
        self._codes = codes if start == 0 else np.vstack([self._codes, codes])
        for off, lab in enumerate(labels):
            self.invlists[lab].append(start + off)
        self._n += len(vectors)
        self._arr = None

    @property
    def ntotal(self) -> int:
        return self._n

    def memory_bytes(self) -> int:
        return self._codes.nbytes + self.centroids.nbytes + self.pq.codebooks.nbytes + 8 * self._n

    # ---- search ------------------------------------------------------------
    def search(self, queries: np.ndarray, k: int = 10, nprobe: int = 8, **_):
        queries = np.ascontiguousarray(queries, np.float32)
        nq = len(queries)
        nprobe = min(nprobe, self.nlist)
        cdist = sqr_dists(queries, self.centroids)                 # (nq, nlist)
        probes = np.argpartition(cdist, nprobe - 1, axis=1)[:, :nprobe]
        if self._arr is None:
            self._arr = [np.asarray(l, dtype=np.int64) for l in self.invlists]
        ids_out = np.full((nq, k), -1, dtype=np.int64)
        dst_out = np.full((nq, k), np.inf, dtype=np.float32)
        for qi in range(nq):
            cand_ids, cand_d = [], []
            q = queries[qi]
            for lab in probes[qi]:
                rows = self._arr[lab]
                if rows.size == 0:
                    continue
                table = self.pq.distance_table(q - self.centroids[lab])
                d = self.pq.adc(table, self._codes[rows])
                cand_ids.append(rows)
                cand_d.append(d)
            if not cand_ids:
                continue
            cid = np.concatenate(cand_ids)
            cd = np.concatenate(cand_d)
            kk = min(k, len(cid))
            top = np.argpartition(cd, kk - 1)[:kk]
            top = top[np.argsort(cd[top])]
            ids_out[qi, :kk] = cid[top]
            dst_out[qi, :kk] = cd[top]
        return ids_out, dst_out
