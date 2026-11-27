"""Build the shareable result bundles from working copies of the live studies (post-main A1).

Usage (after ``scripts/backup_studies.py`` created the backups and working copies)::

    uv run python scripts/build_bundles.py --work artifacts/work \
        --provenance artifacts/backups/2026-11-26/provenance.json --out results

Writes ``results/main_v1``, ``results/pilot_r1``, ``results/pilot_r2`` and
``results/pilot_r3`` (``pilot_r3`` is the study directory ``artifacts/pilot``,
the pilot named in the frozen protocol).  Offline; no model API is contacted.
The audit copied into each bundle is the one produced on the working copy with
code identical to the collection-freeze commit (``audit_at_collection_code.json``).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

#: Sidecar files each bundle must carry; a missing one aborts the export instead of being skipped silently.
REQUIRED_EXTRA = {
    "preflight": ("preflight.json",),
    "main_v1": ("audit.json", "report.md", "intervention_manifest.json", "coding_export.json",
                "frozen_protocol.json"),
    "pilot_r1": ("audit.json", "report.md", "coding_export.json"),
    "pilot_r2": ("audit.json", "report.md", "coding_export.json"),
    "pilot_r3": ("audit.json", "report.md", "intervention_manifest.json", "coding_export.json"),
}

STUDIES = {  # bundle label -> working-copy directory name
    "preflight": "preflight",
    "main_v1": "main",
    "pilot_r1": "pilot_r1",
    "pilot_r2": "pilot_r2",
    "pilot_r3": "pilot",
}


def git_head() -> dict:
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "pyproject.toml", "uv.lock"],
                                capture_output=True, text=True).stdout.strip())
    return {"commit": head, "code_dirty": dirty}


def main(argv: list[str] | None = None) -> int:
    from dungeon_gourmet.analysis.bundle import build_bundle

    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="artifacts/work")
    ap.add_argument("--provenance", required=True)
    ap.add_argument("--backups", default=None, help="backup dir holding frozen_protocol.json (default: provenance dir)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", default=None, help="comma-separated bundle labels")
    args = ap.parse_args(argv)
    prov = json.loads(Path(args.provenance).read_text(encoding="utf-8"))
    by_study = {s["study"]: s for s in prov["studies"]}
    backups = Path(args.backups) if args.backups else Path(args.provenance).parent
    head = git_head()
    if head["code_dirty"]:
        print("warning: analysis code has uncommitted changes; the bundle records the HEAD commit only",
              file=sys.stderr)
    labels = [x for x in (args.only.split(",") if args.only else list(STUDIES)) if x]
    unknown = [x for x in labels if x not in STUDIES]
    if unknown or not labels:
        print(f"error: unknown or empty bundle labels {unknown}; choose from {sorted(STUDIES)}", file=sys.stderr)
        return 2
    def sidecars(label: str) -> dict[str, Path]:
        work = Path(args.work) / STUDIES[label]
        return {name: path for name, path in {
            "audit.json": work / "audit_at_collection_code.json",
            "report.md": work / "report.md",
            "intervention_manifest.json": work / "intervention_manifest.json",
            "coding_export.json": work / "coding" / "export.json",
            "frozen_protocol.json": backups / "frozen_protocol.json",
            "preflight.json": work / "preflight.json",
        }.items() if name in REQUIRED_EXTRA[label]}

    missing = [f"{label}: {Path(args.work) / STUDIES[label]}/study.sqlite" for label in labels
               if not (Path(args.work) / STUDIES[label] / "study.sqlite").exists()]
    missing += [f"{label}: {name} <- {path}" for label in labels for name, path in sidecars(label).items()
                if not path.exists()]
    missing += [f"{label}: no provenance record for {STUDIES[label]} in {args.provenance}"
                for label in labels if STUDIES[label] not in by_study]
    missing += [f"{label}: backup of {STUDIES[label]} not verified in {args.provenance}"
                for label in labels if STUDIES[label] in by_study and not (
                    by_study[STUDIES[label]].get("backup_integrity_check") == "ok"
                    and by_study[STUDIES[label]].get("backup_row_counts_match")
                    and by_study[STUDIES[label]].get("source_unchanged_after_backup"))]
    if missing:
        # Fail before building anything, so stale bundles are never mistaken for a fresh, complete export.
        print(json.dumps({"requested": labels, "missing": missing, "done": []}), file=sys.stderr)
        print("error: working copies or required sidecar files missing; restore them or pass --only explicitly",
              file=sys.stderr)
        return 3
    out = {}
    for label in labels:
        study = STUDIES[label]
        work = Path(args.work) / study
        src = by_study[study]
        source = {k: src.get(k) for k in (
            "source_sqlite_sha256", "backup_sqlite_sha256", "source_sqlite_bytes", "backup_integrity_check",
            "backup_row_counts_match", "source_unchanged_after_backup", "row_counts", "attempts_by_status",
            "collection_commit", "collection_tree_dirty")}
        source["export_commit"] = head["commit"]
        source["export_code_dirty"] = head["code_dirty"]
        source["exporter"] = "scripts/build_bundles.py (dungeon_gourmet.analysis.bundle.build_bundle)"
        info = build_bundle(work, Path(args.out) / label, label=label, source_provenance=source,
                            extra_files=sidecars(label))
        out[label] = {"counts": info["counts"], "scrubbed_local_paths": info["scrubbed_local_paths"],
                      "copied": sorted(info["copied_files"]),
                      "processing_mismatches": info["processing_history_reconstruction_mismatches"]}
        print(f"{label}: {json.dumps(out[label])}", file=sys.stderr)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
