"""Format results/results.json into results/SUMMARY.md (+ optional charts)."""
from __future__ import annotations

import json

from .config import RESULTS


def _design_table(d: dict) -> list[str]:
    lines = [f"### Index design @ N={d['n_base']:,} ({d['n_queries']} queries)\n",
             "| Index | nprobe | recall@10 | QPS | ms/q | memory (MB) |",
             "|---|---|---|---|---|---|"]
    for r in d["rows"]:
        lines.append(f"| {r['index']} | {r.get('nprobe','-')} | {r['recall@10']:.4f} | "
                     f"{r['qps']:.0f} | {r['ms_per_query']:.3f} | {r['memory_mb']:.2f} |")
    return lines + [""]


def _scaling_table(rows: list[dict]) -> list[str]:
    lines = ["### Scaling with N (IVF & IVF-PQ, nprobe = nlist/32 \u2192 ~3% of cells)\n",
             "The implementation-independent scaling signals: IVF holds a *constant "
             "fraction of data scanned* while recall **rises** with N, and IVF-PQ's "
             "memory advantage **grows** with N.\n",
             "| N | nlist | nprobe | % scanned | IVF recall@10 | IVFPQ recall@10 | "
             "Flat MB | IVFPQ MB | mem ratio |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        pct = 100.0 * r["nprobe"] / r["nlist"]
        lines.append(
            f"| {r['N']:,} | {r['nlist']} | {r['nprobe']} | {pct:.1f}% | "
            f"{r['ivf']['recall@10']:.4f} | {r['ivfpq']['recall@10']:.4f} | "
            f"{r['flat']['memory_mb']:.1f} | {r['ivfpq']['memory_mb']:.2f} | "
            f"{r['ivfpq_mem_ratio']:.0f}× |")
    lines += ["",
              "*(Wall-clock QPS is in `results.json`. It is **not** used as the "
              "headline: the exact baseline is one BLAS matmul while IVF/IVF-PQ run "
              "Python per-query loops, so QPS reflects numpy, not index design. "
              "Fraction-scanned and memory are the design-level, language-independent "
              "metrics.)*", ""]
    return lines


def _dynamic_section(dyn: dict) -> list[str]:
    lines = [f"### Dynamic indexing — streaming {dyn['n_stream']:,} inserts, "
             f"{int(dyn['del_frac']*100)}% deletes/batch\n",
             "| after inserts | policy | n_alive | recall@10 | rebuilds |",
             "|---|---|---|---|---|"]
    for policy, tl in dyn["timelines"].items():
        for row in tl:
            lines.append(f"| {row['after']:,} | {policy} | {row['n_alive']:,} | "
                         f"{row['recall@10']:.4f} | {row['rebuilds']} |")
    # summary deltas (last measurement of each policy)
    nr = dyn["timelines"]["no-rebuild"][-1]["recall@10"]
    rb = dyn["timelines"]["rebuild"][-1]["recall@10"]
    lines += ["", f"**Final live recall@10:** no-rebuild {nr:.4f} vs rebuild {rb:.4f} "
                  f"({rb - nr:+.4f}).", ""]
    return lines


def to_markdown(results: dict) -> str:
    m = results["meta"]
    out = [f"# Vector index scaling study — {m['dataset'].upper()} (dim {m['dim']})\n",
           f"From-scratch Flat / IVF / IVF-PQ and a dynamic index, built on CPU "
           f"in {m['seconds']}s.\n"]
    out += _design_table(results["design"])
    out += _scaling_table(results["scaling"])
    out += _dynamic_section(results["dynamic"])
    return "\n".join(out) + "\n"


def _charts(results: dict):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    made = []
    # recall vs qps (design) — the operating curve
    rows = results["design"]["rows"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for idx_name, marker in [("IVF", "o"), ("IVFPQ(m=8)", "s")]:
        pts = [(r["qps"], r["recall@10"]) for r in rows if r["index"] == idx_name]
        if pts:
            xs, ys = zip(*sorted(pts))
            ax.plot(xs, ys, marker=marker, label=idx_name)
    flat = [r for r in rows if r["index"] == "Flat"][0]
    ax.axvline(flat["qps"], ls="--", color="gray", alpha=0.6, label="Flat QPS")
    ax.set_xscale("log"); ax.set_xlabel("QPS (log)"); ax.set_ylabel("recall@10")
    ax.set_title(f"Recall vs throughput @ N={results['design']['n_base']:,}")
    ax.legend(); fig.tight_layout()
    p = RESULTS / "recall_qps.png"; fig.savefig(p, dpi=120); plt.close(fig); made.append(str(p))

    # dynamic timeline
    dyn = results["dynamic"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for policy, tl in dyn["timelines"].items():
        ax.plot([r["after"] for r in tl], [r["recall@10"] for r in tl],
                marker="o", label=policy)
    ax.set_xlabel("vectors inserted"); ax.set_ylabel("live recall@10")
    ax.set_title("Recall under churn: rebuild vs no-rebuild"); ax.legend()
    fig.tight_layout()
    p = RESULTS / "dynamic.png"; fig.savefig(p, dpi=120); plt.close(fig); made.append(str(p))
    return made


def run(verbose: bool = True) -> str:
    results = json.loads((RESULTS / "results.json").read_text())
    md = to_markdown(results)
    (RESULTS / "SUMMARY.md").write_text(md)
    charts = _charts(results)
    if verbose:
        print(md)
        if charts:
            print("charts:", ", ".join(charts))
    return md
