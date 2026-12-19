"""CLI:

    python -m vindex data             # check which SIFT datasets are present
    python -m vindex bench [quick|full]   # run the scaling study -> results/results.json
    python -m vindex report           # format results -> results/SUMMARY.md (+charts)
    python -m vindex all  [quick|full]    # bench then report  (default: full)
"""
from __future__ import annotations

import sys

from .config import SIFT1M, SIFTSMALL


def _check_data() -> str | None:
    have_small = (SIFTSMALL / "siftsmall_base.fvecs").exists()
    have_1m = (SIFT1M / "sift_base.fvecs").exists()
    print(f"[data] siftsmall: {'ok' if have_small else 'MISSING'}  "
          f"sift1m: {'ok' if have_1m else 'MISSING'}")
    if not (have_small or have_1m):
        print("Download SIFT (texmex):")
        print("  siftsmall (5MB): ftp://ftp.irisa.fr/local/texmex/corpus/siftsmall.tar.gz")
        print("  sift1m (168MB) : ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz")
        print("  extract each into data/<name>/")
    return ("full" if have_1m else "quick") if (have_small or have_1m) else None


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    cmd = args[0] if args else "all"
    profile = args[1] if len(args) > 1 else None

    if cmd == "data":
        return 0 if _check_data() else 1
    if cmd in ("bench", "all"):
        avail = _check_data()
        if avail is None:
            return 1
        prof = profile or avail
        from .bench import run as run_bench
        run_bench(profile=prof)
        if cmd == "all":
            from .report import run as run_report
            run_report()
        return 0
    if cmd == "report":
        from .report import run as run_report
        run_report()
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
