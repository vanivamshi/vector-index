"""IVF (inverted file) index — the classic coarse-quantizer design.

Training clusters the data into `nlist` Voronoi cells (k-means). Each vector is
stored in the inverted list of its nearest centroid. Search probes the `nprobe`
cells nearest to the query and does exact L2 re-ranking over just those candidates
(this is "IVFFlat"). nprobe trades recall for latency; nlist trades index build
cost / cell granularity for both.
"""
from __future__ import annotations

import numpy as np

from .kmeans import kmeans
from .util import assign, sqr_dists


class IVFIndex:
    name = "IVF"

    def __init__(self, dim: int, nlist: int = 256):
        self.dim = dim
        self.nlist = nlist
        self.centroids: np.ndarray | None = None
        self._vecs = np.zeros((0, dim), dtype=np.float32)
        self.invlists: list[list[int]] = [[] for _ in range(nlist)]
        self._cnorm: np.ndarray | None = None
        self._arr: list[np.ndarray] | None = None   # cached numpy inverted lists

    # ---- build -------------------------------------------------------------
    def train(self, data: np.ndarray, n_iter: int = 20, rng=None) -> "IVFIndex":
        c = kmeans(np.ascontiguousarray(data, np.float32), self.nlist, n_iter, rng)
        self.centroids = c
        self.nlist = len(c)
        self.invlists = [[] for _ in range(self.nlist)]
        self._cnorm = (c * c).sum(1)
        return self

    def add(self, vectors: np.ndarray) -> None:
        assert self.centroids is not None, "train() before add()"
        vectors = np.ascontiguousarray(vectors, np.float32)
        start = len(self._vecs)
        self._vecs = vectors if start == 0 else np.vstack([self._vecs, vectors])
        labels = self._coarse_assign(vectors)
        for off, lab in enumerate(labels):
            self.invlists[lab].append(start + off)
        self._arr = None   # invalidate cache

    def _coarse_assign(self, vectors: np.ndarray) -> np.ndarray:
        return assign(vectors, self.centroids)   # blocked: bounds memory at scale

    @property
    def ntotal(self) -> int:
        return len(self._vecs)

    def memory_bytes(self) -> int:
        return self._vecs.nbytes + self.centroids.nbytes + 8 * self.ntotal

    # ---- search ------------------------------------------------------------
    def _probe_lists(self, queries: np.ndarray, nprobe: int) -> np.ndarray:
        d = sqr_dists(queries, self.centroids)            # (nq, nlist)
        nprobe = min(nprobe, self.nlist)
        return np.argpartition(d, nprobe - 1, axis=1)[:, :nprobe]

    def search(self, queries: np.ndarray, k: int = 10, nprobe: int = 8, **_):
        queries = np.ascontiguousarray(queries, np.float32)
        nq = len(queries)
        probes = self._probe_lists(queries, nprobe)
        if self._arr is None:
            self._arr = [np.asarray(l, dtype=np.int64) for l in self.invlists]
        ids_out = np.full((nq, k), -1, dtype=np.int64)
        dst_out = np.full((nq, k), np.inf, dtype=np.float32)
        for qi in range(nq):
            parts = [self._arr[lab] for lab in probes[qi] if self._arr[lab].size]
            if not parts:
                continue
            cand = np.concatenate(parts)
            cv = self._vecs[cand]
            d = sqr_dists(queries[qi : qi + 1], cv)[0]
            kk = min(k, len(cand))
            top = np.argpartition(d, kk - 1)[:kk]
            top = top[np.argsort(d[top])]
            ids_out[qi, :kk] = cand[top]
            dst_out[qi, :kk] = d[top]
        return ids_out, dst_out
