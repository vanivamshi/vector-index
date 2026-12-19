"""Unit tests — synthetic data, no dataset download required."""
import numpy as np
import pytest

from vindex import DynamicIndex, FlatIndex, IVFIndex, IVFPQIndex, ProductQuantizer
from vindex.io import read_fvecs, read_ivecs
from vindex.metrics import recall_at_k
from vindex.util import flat_topk


def _clustered(n=2000, d=32, k=10, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 5, (k, d)).astype(np.float32)
    x = centers[rng.integers(0, k, n)] + rng.normal(0, 0.5, (n, d)).astype(np.float32)
    return np.ascontiguousarray(x, np.float32)


def test_fvecs_ivecs_roundtrip(tmp_path):
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    p = tmp_path / "x.fvecs"
    with open(p, "wb") as fh:
        for row in x:
            np.array([4], dtype=np.int32).tofile(fh)
            row.astype(np.float32).tofile(fh)
    assert np.allclose(read_fvecs(p), x)

    ints = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    q = tmp_path / "x.ivecs"
    with open(q, "wb") as fh:
        for row in ints:
            np.array([3], dtype=np.int32).tofile(fh)
            row.tofile(fh)
    assert np.array_equal(read_ivecs(q), ints)


def test_flat_matches_bruteforce():
    x = _clustered(500, 16)
    q = x[:20]
    ids, _ = flat_topk(q, x, 5)
    # true NN of each query (itself) must be rank 0
    assert np.all(ids[:, 0] == np.arange(20))


def test_ivf_full_probe_is_exact():
    x = _clustered(1500, 24)
    q = x[:50]
    gt, _ = flat_topk(q, x, 10)
    ivf = IVFIndex(24, nlist=32).train(x, rng=np.random.default_rng(0))
    ivf.add(x)
    found, _ = ivf.search(q, k=10, nprobe=32)   # probe every list -> exact
    assert recall_at_k(found, gt, 10) > 0.999


def test_ivf_recall_increases_with_nprobe():
    x = _clustered(3000, 32)
    q = x[:100]
    gt, _ = flat_topk(q, x, 10)
    ivf = IVFIndex(32, nlist=64).train(x, rng=np.random.default_rng(0))
    ivf.add(x)
    r1 = recall_at_k(ivf.search(q, 10, nprobe=1)[0], gt, 10)
    r8 = recall_at_k(ivf.search(q, 10, nprobe=16)[0], gt, 10)
    assert r8 >= r1


def test_pq_reconstruction_and_codes():
    x = _clustered(2000, 32)
    pq = ProductQuantizer(32, m=4, nbits=6).train(x, rng=np.random.default_rng(0))
    codes = pq.encode(x)
    assert codes.shape == (2000, 4) and codes.max() < (1 << 6)
    recon = pq.decode(codes)
    err = np.mean((recon - x) ** 2)
    var = np.mean((x - x.mean(0)) ** 2)
    assert err < var          # quantization beats predicting the mean


def test_ivfpq_memory_and_recall():
    x = _clustered(4000, 32)
    q = x[:100]
    gt, _ = flat_topk(q, x, 10)
    ipq = IVFPQIndex(32, nlist=64, m=8, nbits=8).train(x, rng=np.random.default_rng(0))
    ipq.add(x)
    found, _ = ipq.search(q, k=10, nprobe=16)
    assert recall_at_k(found, gt, 10) > 0.3           # approximate but useful
    # codes are 8 bytes/vec vs 128 bytes raw -> far smaller than a Flat index
    flat = FlatIndex(32); flat.add(x)
    assert ipq.memory_bytes() < flat.memory_bytes()


def test_dynamic_delete_is_filtered():
    x = _clustered(2000, 16)
    idx = DynamicIndex(16, nlist=32, rebuild_add_frac=1e9, rebuild_del_frac=1e9)
    ids = idx.insert(x, rng=np.random.default_rng(0))
    dead = ids[:500]
    idx.delete(dead)
    found, _ = idx.search(x[:50], k=10, nprobe=32, overfetch=8)
    dead_set = set(int(i) for i in dead)
    assert not (set(int(i) for i in found.ravel() if i >= 0) & dead_set)
    assert idx.n_alive == 1500


def test_dynamic_rebuild_restores_and_compacts():
    x = _clustered(4000, 16)
    idx = DynamicIndex(16, nlist=32, rebuild_add_frac=0.5, rebuild_del_frac=0.2)
    idx.insert(x[:1000], rng=np.random.default_rng(0))
    idx.insert(x[1000:4000], rng=np.random.default_rng(1))   # add_frac=3 -> triggers
    idx.delete(np.arange(200))
    rebuilt = idx.maybe_rebuild(rng=np.random.default_rng(2))
    assert rebuilt and idx.rebuilds >= 1
    # after compaction the store holds only live vectors
    assert idx._store.shape[0] == idx.n_alive
