"""Readers for the texmex .fvecs / .ivecs vector formats.

Layout: each record is  int32 dim  followed by `dim` values (float32 for .fvecs,
int32 for .ivecs). All records in a file share the same dim.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_fvecs(path: str | Path) -> np.ndarray:
    a = np.fromfile(str(path), dtype=np.int32)
    if a.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    d = int(a[0])
    a = a.reshape(-1, d + 1)
    return np.ascontiguousarray(a[:, 1:]).view(np.float32)


def read_ivecs(path: str | Path) -> np.ndarray:
    a = np.fromfile(str(path), dtype=np.int32)
    if a.size == 0:
        return np.zeros((0, 0), dtype=np.int32)
    d = int(a[0])
    return np.ascontiguousarray(a.reshape(-1, d + 1)[:, 1:])


def load_sift(folder: str | Path, prefix: str):
    """Return (base, query, groundtruth). groundtruth may be None."""
    folder = Path(folder)
    base = read_fvecs(folder / f"{prefix}_base.fvecs")
    query = read_fvecs(folder / f"{prefix}_query.fvecs")
    gt_path = folder / f"{prefix}_groundtruth.ivecs"
    gt = read_ivecs(gt_path) if gt_path.exists() else None
    return base, query, gt
