"""The scaling study. Produces results/results.json with three experiments:

  design   - at a fixed N, Flat vs IVF vs IVF-PQ across nprobe: the
             recall / latency / memory trade-off of each index design.
  scaling  - N = 10k, 100k, 1M: how recall, QPS, speedup-over-Flat and memory
             move as the index scales.
  dynamic  - stream inserts + deletes into a Dynamic-IVF index with vs without the
             rebuild policy: recall under churn.

Ground truth is computed exactly with FlatIndex for whatever subset an experiment
uses, so recall numbers are honest for that subset.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

from .config import RESULTS, SIFT1M, SIFTSMALL, rng
from .dynamic import DynamicIndex
from .flat import FlatIndex
from .io import load_sift
from .ivf import IVFIndex
from .ivfpq import IVFPQIndex
from .metrics import recall_1, recall_at_k, time_search


def _load(which: str):
    if which == "sift1m":
        return load_sift(SIFT1M, "sift")
    return load_sift(SIFTSMALL, "siftsmall")


def _flat_gt(base: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    idx = FlatIndex(base.shape[1])
    idx.add(base)
    ids, _ = idx.search(queries, k=k)
    return ids


def _nlist_for(n: int) -> int:
    return int(min(4096, max(64, 2 ** round(math.log2(8 * math.sqrt(n))))))


def _eval(index, queries, gt, k, build_s, **params) -> dict:
    t = time_search(index, queries, k, **params)
    return {
        "recall@%d" % k: round(recall_at_k(t["ids"], gt, k), 4),
        "recall@1": round(recall_1(t["ids"], gt), 4),
        "qps": round(t["qps"], 1),
        "ms_per_query": round(t["ms_per_query"], 3),
        "memory_mb": round(index.memory_bytes() / 1e6, 2),
        "build_s": round(build_s, 2),
        "ntotal": index.ntotal,
        **{kk: vv for kk, vv in params.items()},
    }


# --------------------------------------------------------------------------- #
def exp_design(base, query, k=10, n_queries=1000, nprobes=(1, 4, 8, 16, 32)):
    q = query[:n_queries]
    gt = _flat_gt(base, q, k)
    nlist = _nlist_for(len(base))
    rows = []

    flat = FlatIndex(base.shape[1]); t = time.perf_counter(); flat.add(base)
    rows.append({"index": "Flat", **_eval(flat, q, gt, k, time.perf_counter() - t)})

    t = time.perf_counter(); ivf = IVFIndex(base.shape[1], nlist).train(base, rng=rng()); ivf.add(base)
    bt = time.perf_counter() - t
    for np_ in nprobes:
        rows.append({"index": "IVF", **_eval(ivf, q, gt, k, bt, nprobe=np_)})

    t = time.perf_counter(); ipq = IVFPQIndex(base.shape[1], nlist, m=8, nbits=8).train(base, rng=rng()); ipq.add(base)
    bt = time.perf_counter() - t
    for np_ in nprobes:
        rows.append({"index": "IVFPQ(m=8)", **_eval(ipq, q, gt, k, bt, nprobe=np_)})
    return {"nlist": nlist, "n_base": len(base), "n_queries": len(q), "rows": rows}


def exp_scaling(base, query, sizes, k=10, n_queries=1000, target_recall=0.9):
    out = []
    for n in sizes:
        if n > len(base):
            continue
        sub = base[:n]
        q = query[:n_queries]
        gt = _flat_gt(sub, q, k)
        nlist = _nlist_for(n)
        nprobe = max(8, nlist // 32)

        flat = FlatIndex(sub.shape[1]); t = time.perf_counter(); flat.add(sub)
        frow = _eval(flat, q, gt, k, time.perf_counter() - t)

        t = time.perf_counter(); ivf = IVFIndex(sub.shape[1], nlist).train(sub, rng=rng()); ivf.add(sub)
        ivf_r = _eval(ivf, q, gt, k, time.perf_counter() - t, nprobe=nprobe)

        t = time.perf_counter(); ipq = IVFPQIndex(sub.shape[1], nlist, m=8, nbits=8).train(sub, rng=rng()); ipq.add(sub)
        ipq_r = _eval(ipq, q, gt, k, time.perf_counter() - t, nprobe=nprobe)

        out.append({
            "N": n, "nlist": nlist, "nprobe": nprobe,
            "flat": frow, "ivf": ivf_r, "ivfpq": ipq_r,
            "ivf_speedup": round(ivf_r["qps"] / frow["qps"], 1),
            "ivfpq_mem_ratio": round(frow["memory_mb"] / max(ipq_r["memory_mb"], 1e-9), 1),
        })
    return out


def exp_dynamic(base, query, k=10, n_queries=500, n_stream=200_000,
                batch=20_000, del_frac=0.1):
    """Stream `n_stream` vectors in batches; after warmup, delete a fraction each
    batch. Measure recall on the live set with and without the rebuild policy."""
    n_stream = min(n_stream, len(base))
    q = query[:n_queries]
    dim = base.shape[1]
    timelines = {}
    for policy in ("no-rebuild", "rebuild"):
        r = rng(123)
        kwargs = dict(rebuild_add_frac=1e9, rebuild_del_frac=1e9) if policy == "no-rebuild" \
            else dict(rebuild_add_frac=1.0, rebuild_del_frac=del_frac)
        idx = DynamicIndex(dim, _nlist_for(n_stream // 4), **kwargs)
        timeline = []
        pos = 0
        while pos < n_stream:
            chunk = base[pos : pos + batch]
            rows = idx.insert(chunk, rng=r)
            pos += len(chunk)
            # delete a random live fraction after the first two batches
            if pos > 2 * batch and del_frac > 0:
                alive = np.flatnonzero(idx._alive)
                ndel = int(del_frac * len(alive))
                if ndel:
                    idx.delete(r.choice(alive, ndel, replace=False))
            rebuilt = idx.maybe_rebuild(rng=r) if policy == "rebuild" else False
            # measure recall against exact NN over the current LIVE set
            live_rows = np.flatnonzero(idx._alive)
            live = idx._store[live_rows]
            gt_local = _flat_gt(live, q, k)                  # ids into live array
            found, _ = idx.search(q, k=k, nprobe=max(8, idx.nlist // 16))
            # map found store-rows -> positions in live array for comparison
            row2live = -np.ones(len(idx._store), dtype=np.int64)
            row2live[live_rows] = np.arange(len(live_rows))
            found_live = np.where(found >= 0, row2live[found], -1)
            timeline.append({
                "after": pos, "n_alive": idx.n_alive, "rebuilt": rebuilt,
                "rebuilds": idx.rebuilds,
                "recall@%d" % k: round(recall_at_k(found_live, gt_local, k), 4),
            })
        timelines[policy] = timeline
    return {"n_stream": n_stream, "batch": batch, "del_frac": del_frac, "timelines": timelines}


# --------------------------------------------------------------------------- #
def run(profile: str = "full", verbose: bool = True) -> dict:
    t0 = time.time()
    which = "sift1m" if profile == "full" else "siftsmall"
    base, query, gt_full = _load(which)
    if verbose:
        print(f"[bench] {which}: base={base.shape} query={query.shape} profile={profile}")

    if profile == "full":
        sizes = [10_000, 100_000, 1_000_000]
        design_n, design_q, scaling_q = 100_000, 500, 300
        dyn_stream, dyn_batch, dyn_q = 100_000, 20_000, 300
    else:  # quick / test
        sizes = [2_000, 10_000]
        design_n, design_q, scaling_q = 10_000, 100, 100
        dyn_stream, dyn_batch, dyn_q = 10_000, 2_000, 100

    results = {"meta": {"dataset": which, "dim": int(base.shape[1]), "profile": profile}}
    results["design"] = exp_design(base[:design_n], query, k=10, n_queries=design_q)
    if verbose:
        print(f"[bench] design done ({time.time() - t0:.0f}s)")
    results["scaling"] = exp_scaling(base, query, sizes, k=10, n_queries=scaling_q)
    if verbose:
        print(f"[bench] scaling done ({time.time() - t0:.0f}s)")
    results["dynamic"] = exp_dynamic(
        base, query, k=10, n_queries=dyn_q, n_stream=dyn_stream, batch=dyn_batch)
    results["meta"]["seconds"] = round(time.time() - t0, 1)

    out = RESULTS / "results.json"
    out.write_text(json.dumps(results, indent=2))
    if verbose:
        print(f"[bench] wrote {out} ({results['meta']['seconds']}s)")
    return results
