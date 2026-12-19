"""Paths, determinism, and defaults for the vector-index project."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("VINDEX_ROOT", Path(__file__).resolve().parent.parent))
DATA = Path(os.environ.get("VINDEX_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("VINDEX_RESULTS", ROOT / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = int(os.environ.get("VINDEX_SEED", "0"))


def rng(seed: int | None = None) -> np.random.Generator:
    return np.random.default_rng(SEED if seed is None else seed)


# Dataset locations (texmex SIFT). siftsmall ships with its own ground truth and
# is used for tests/validation; sift (SIFT1M) powers the scaling study.
SIFTSMALL = DATA / "siftsmall"
SIFT1M = DATA / "sift"
