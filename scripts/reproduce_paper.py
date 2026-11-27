"""Recompute every paper table, figure and number from the shareable result bundles.

No database, no API key and no provider continuation material are needed::

    uv sync --locked --dev
    uv run python scripts/reproduce_paper.py --results results --out paper/generated

Checks each bundle's ``SHA256SUMS`` first, then writes ``numbers.json``,
``macros.tex``, ``tab_*.tex``, ``fig_*.pdf`` and ``analysis.md`` to ``--out``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REQUIRED = ("main_v1", "pilot_r1", "pilot_r2", "pilot_r3", "preflight")


def main(argv: list[str] | None = None) -> int:
    from dungeon_gourmet.analysis.paper import reproduce

    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper/generated")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--bundles", nargs="+", default=list(REQUIRED),
                    help="explicit bundle selection for a partial reproduction (main_v1 is always required)")
    args = ap.parse_args(argv)
    r = Path(args.results)
    unknown = [k for k in args.bundles if k not in REQUIRED]
    missing = [k for k in args.bundles if not (r / k / "SHA256SUMS").exists()]
    if unknown or missing or "main_v1" not in args.bundles:
        # Check everything before writing anything, so a partial tree never yields totals that look complete.
        print(json.dumps({"requested": args.bundles, "unknown": unknown, "missing": missing}), file=sys.stderr)
        print("error: requested result bundles missing (main_v1 is required); pass --bundles explicitly for a "
              "partial reproduction", file=sys.stderr)
        return 3
    pilots = {k: r / k for k in ("pilot_r1", "pilot_r2", "pilot_r3") if k in args.bundles}
    preflight = r / "preflight" if "preflight" in args.bundles else None
    out = reproduce(r / "main_v1", pilots, args.out, figures=not args.no_figures, preflight_bundle=preflight)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
