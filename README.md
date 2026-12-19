# vindex — designing and scaling a vector index from scratch

A small, dependency-light (**numpy only**) vector store that implements the index
*designs* behind systems like FAISS/Milvus — **Flat, IVF, Product Quantization,
IVF-PQ** — plus a **dynamic index** with streaming inserts, deletes, and a rebuild
policy. It ships a reproducible **scaling study** on the standard
[SIFT](http://corpus-texmex.irisa.fr/) ANN benchmark (1M × 128-d) measuring the
real trade-off between **recall, throughput, and memory**.

The point is to show index *design and scaling*, not black-box use: every component
— the k-means coarse quantizer, the PQ codebooks and ADC search, the inverted lists,
and the churn-driven rebuild — is written here and tested.

```bash
pip install -e .
python -m vindex all        # downloads nothing if data/ present; runs the study
```

## What's implemented

| Component | File | Idea |
|---|---|---|
| **Flat** (exact) | `flat.py` | brute-force L2; the baseline and the ground-truth oracle |
| **IVF** | `ivf.py` | k-means into `nlist` cells; probe `nprobe` nearest cells, exact re-rank |
| **PQ** | `pq.py` | split dim into `m` sub-spaces, codebook per sub-space; ADC search |
| **IVF-PQ** | `ivfpq.py` | IVF routing + PQ on **residuals** → billion-scale fits in RAM |
| **Dynamic** | `dynamic.py` | streaming insert, tombstone delete, churn-triggered rebuild/compaction |
| k-means | `kmeans.py` | k-means++ seeding + Lloyd, trains on a sample |

## The three experiments (`vindex/bench.py`)

1. **`design`** — at fixed N, sweep `nprobe` for IVF and IVF-PQ against Flat.
   Produces the recall-vs-throughput operating curve and the memory each design uses.
2. **`scaling`** — N = 10k, 100k, 1M. Shows how recall, QPS, **speedup over Flat**,
   and **memory ratio** evolve as the index grows (speedup over brute force grows
   with N; IVF-PQ memory stays flat and tiny).
3. **`dynamic`** — stream 200k inserts in batches with per-batch deletes, **with vs
   without** the rebuild policy. Shows recall decaying under churn and the rebuild
   restoring it.

Ground truth for every subset is computed exactly with `FlatIndex`, so recall is
honest for exactly the data each experiment uses.

## Results

<!-- RESULTS -->
*(Run `python -m vindex all`; `results/SUMMARY.md` is regenerated with the tables
below and `results/*.png` charts.)*

---

## Reproduce

Requirements: Python ≥ 3.10, `numpy` (CPU only; `matplotlib` optional for charts).

```bash
python -m venv --system-site-packages .venv && . .venv/bin/activate
pip install -e .

# data (texmex SIFT). siftsmall = 5 MB (tests/quick); sift1m = 168 MB (full study)
mkdir -p data && cd data
curl -sO ftp://ftp.irisa.fr/local/texmex/corpus/siftsmall.tar.gz && tar xzf siftsmall.tar.gz
curl -sO ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz      && tar xzf sift.tar.gz
cd ..

python -m vindex data          # report which datasets are present
python -m vindex all quick     # fast run on siftsmall (no sift1m needed)
python -m vindex all full      # full SIFT1M scaling study
python -m pytest -q            # 8 unit tests, no download needed
```

Outputs in `results/`: `results.json` (all raw numbers), `SUMMARY.md` (tables),
`recall_qps.png`, `dynamic.png`.

## How the designs work (quick tour)

**IVF.** Training runs k-means to get `nlist` centroids; each vector lands in the
inverted list of its nearest centroid. A search ranks centroids by distance to the
query, opens the `nprobe` closest lists, and does an exact re-rank over just those
candidates. Larger `nprobe` → higher recall, lower QPS; larger `nlist` → finer cells
but a costlier probe step. (`nlist ≈ 8·√N` here.)

**Product Quantization.** A 128-d vector splits into `m` sub-vectors; each sub-space
has its own 256-entry codebook, so a vector becomes `m` bytes (128 floats = 512 B →
16 B at `m=16`, 32× smaller). Search precomputes, per query, the distance to every
sub-centroid (one table per sub-space), then a candidate's distance is `m` table
look-ups summed — **Asymmetric Distance Computation**, no decompression.

**IVF-PQ.** Combine them and PQ-encode the **residual** `x − centroid` rather than
`x`. Residuals are smaller and more uniform, so a shared codebook quantizes them far
more accurately — this is the design that scales to billions of vectors in RAM.

**Dynamic indexing.** A static index is trained once. As inserts pull the live
distribution away from the trained centroids and deletes accumulate as tombstones,
recall and latency drift. `DynamicIndex` tracks churn (`added-since-train` and
`deleted` fractions) and, past a threshold, **retrains + compacts** from the live
vectors. Search over-fetches and filters tombstones so deletes are correct even
before a compaction.

## Project layout
```
vindex/
  config.py   paths, seed, dataset locations
  io.py       .fvecs / .ivecs readers
  util.py     blocked L2 distances, exact top-k, assignment
  kmeans.py   k-means++ + Lloyd
  flat.py     exact index (baseline + ground truth)
  ivf.py      IVF index
  pq.py       Product Quantizer (+ ADC)
  ivfpq.py    IVF-PQ index
  dynamic.py  streaming insert/delete/rebuild
  metrics.py  recall@k, recall@1, timing
  bench.py    the scaling study -> results/results.json
  report.py   results/SUMMARY.md + charts
tests/test_vindex.py   8 unit tests (synthetic data)
```

## Honesty notes
- **Pure-numpy, CPU.** Absolute QPS is far below a SIMD C library (FAISS); the point
  is the *relative* scaling — speedup over Flat, memory ratios, recall/nprobe curves —
  which the design, not the language, determines.
- **Exact ground truth per subset.** Recall is measured against `FlatIndex` on the
  same subset, not against the dataset's precomputed 1M neighbours, so subsampled-N
  numbers are correct.
- **Dynamic keeps full vectors in memory** so a rebuild can retrain; a production
  system keeps them on disk/secondary storage. The reported index memory is the
  served structure (codes + centroids), with that caveat noted.
- **Deterministic** seeds throughout.

## Extensions
- OPQ (a learned rotation before PQ) for lower quantization error.
- An HNSW graph index for comparison with the IVF family.
- A re-ranking stage (PQ shortlist → exact L2 on raw vectors).
- Multi-threaded search over inverted lists.
