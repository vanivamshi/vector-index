"""Dynamic indexing: streaming inserts, deletes (tombstones), and a rebuild policy.

A static IVF index is trained once; as the live set drifts away from the data the
centroids were trained on (new inserts) and tombstones pile up (deletes), both
recall and latency degrade. DynamicIndex makes that observable and fixable:

  * insert()      - append to the live store and the base index incrementally
  * delete()      - tombstone ids; search over-fetches and filters them out
  * maybe_rebuild() - retrain + compact from the live vectors once churn crosses a
                      threshold (added-since-train fraction, or deleted fraction)

The full-precision vectors are kept so a rebuild can retrain the quantizer; a real
system keeps those on disk. Rebuild cost is the price of keeping recall flat under
churn — the benchmark shows the trade-off.
"""
from __future__ import annotations

import numpy as np

from .ivf import IVFIndex


class DynamicIndex:
    name = "Dynamic-IVF"

    def __init__(self, dim: int, nlist: int = 256,
                 rebuild_add_frac: float = 1.0, rebuild_del_frac: float = 0.2):
        self.dim = dim
        self.nlist = nlist
        self.rebuild_add_frac = rebuild_add_frac
        self.rebuild_del_frac = rebuild_del_frac
        self._store = np.zeros((0, dim), dtype=np.float32)
        self._alive = np.zeros(0, dtype=bool)
        self._base: IVFIndex | None = None
        self._trained_size = 0
        self._added_since_train = 0
        self.rebuilds = 0

    # ---- lifecycle ---------------------------------------------------------
    def _rebuild(self, rng=None) -> None:
        alive_rows = np.flatnonzero(self._alive)
        live = self._store[alive_rows]
        # compact: live vectors become the new store, row ids renumbered 0..
        self._store = np.ascontiguousarray(live)
        self._alive = np.ones(len(live), dtype=bool)
        self._base = IVFIndex(self.dim, self.nlist).train(live, rng=rng)
        self._base.add(live)
        self._trained_size = len(live)
        self._added_since_train = 0
        self.rebuilds += 1

    def insert(self, vectors: np.ndarray, rng=None) -> np.ndarray:
        vectors = np.ascontiguousarray(vectors, np.float32)
        start = len(self._store)
        self._store = vectors if start == 0 else np.vstack([self._store, vectors])
        self._alive = np.concatenate([self._alive, np.ones(len(vectors), bool)])
        if self._base is None:
            self._base = IVFIndex(self.dim, self.nlist).train(vectors, rng=rng)
            self._base.add(vectors)
            self._trained_size = len(vectors)
        else:
            self._base.add(vectors)
            self._added_since_train += len(vectors)
        return np.arange(start, start + len(vectors))

    def delete(self, ids) -> None:
        self._alive[np.asarray(ids, dtype=np.int64)] = False

    @property
    def n_alive(self) -> int:
        return int(self._alive.sum())

    @property
    def n_deleted(self) -> int:
        return int((~self._alive).sum())

    def churn(self) -> dict:
        add_frac = self._added_since_train / max(self._trained_size, 1)
        del_frac = self.n_deleted / max(len(self._store), 1)
        return {"add_frac": add_frac, "del_frac": del_frac,
                "rebuilds": self.rebuilds, "n_alive": self.n_alive}

    def maybe_rebuild(self, rng=None) -> bool:
        c = self.churn()
        if c["add_frac"] >= self.rebuild_add_frac or c["del_frac"] >= self.rebuild_del_frac:
            self._rebuild(rng=rng)
            return True
        return False

    def memory_bytes(self) -> int:
        return self._base.memory_bytes() if self._base else 0

    # ---- search (tombstone-aware) -----------------------------------------
    def search(self, queries: np.ndarray, k: int = 10, nprobe: int = 8, overfetch: int = 4):
        ids, dst = self._base.search(queries, k=k * overfetch, nprobe=nprobe)
        out_i = np.full((len(queries), k), -1, dtype=np.int64)
        out_d = np.full((len(queries), k), np.inf, dtype=np.float32)
        for qi in range(len(queries)):
            kept = 0
            for j, row in enumerate(ids[qi]):
                if row < 0:
                    break
                if self._alive[row]:
                    out_i[qi, kept] = row
                    out_d[qi, kept] = dst[qi, j]
                    kept += 1
                    if kept == k:
                        break
        return out_i, out_d
