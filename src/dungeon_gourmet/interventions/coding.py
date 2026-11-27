"""Blinded memory-artifact coding forms and inter-rater agreement (plan 8.4).

``export_coding`` writes ``<study_dir>/coding/``:

* ``items/<blind_id>.md`` - one sampled ``self_organized`` checkpoint workspace
  each, containing only the agent's files (paths and contents).  No run id,
  condition, seed, checkpoint step, outcome or score.
* ``key.csv`` - blind id -> run/checkpoint mapping, for researchers only and
  only after both coders have finished.
* ``coder_A.csv`` / ``coder_B.csv`` - two identical *blank* forms to be filled
  independently by two different people.
* ``README.md`` and ``export.json`` (sampling provenance).

The categories are researcher analysis categories; they are never part of any
agent prompt, tool or schema.  No automated coding or suggestion is produced,
and no agreement statistic exists until both forms are completely filled:
``agreement`` returns ``status='pending'`` otherwise.  It cannot verify that the
two forms were filled independently by two people; the README says so.

When the study has **no non-empty workspace snapshot** there is nothing to
code: the export records ``not_applicable: no_nonempty_artifacts``, writes no
coding forms, requires no human action, and ``agreement`` reports ``NA`` (an
agreement statistic over zero items is never computed).
"""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
from typing import Any

from ..util import canonical_json, sha256_hex, stable_int

CATEGORIES: tuple[str, ...] = (
    "episodic_log",
    "general_rule",
    "uncertainty",
    "counterexample",
    "revision",
    "executable_representation",
    "incorrect_knowledge",
)
FORM_COLUMNS: tuple[str, ...] = ("blind_id",) + CATEGORIES + ("notes",)
KEY_COLUMNS: tuple[str, ...] = (
    "blind_id", "run_id", "run_kind", "seed", "condition", "checkpoint_id", "scheduled_step", "actual_step",
    "terminal", "memory_version", "n_files", "n_bytes",
)
PARENT_KINDS = ("smoke", "pilot", "main")
SAMPLE_STREAM = "memory-coding-sample"
NOT_APPLICABLE_NO_ARTIFACTS = "not_applicable: no_nonempty_artifacts"

README = """# Memory-artifact coding (blinded)

This folder is for **independent human coding** of agent workspace snapshots
(plan section 8.4).  Study type: {study_kind}; adapter: {adapter}.
{synthetic_line}

## Files

- `items/<blind_id>.md` - one workspace snapshot per item: only the files the
  agent wrote (path and content).  Run, condition, seed, checkpoint and every
  outcome are withheld.
- `coder_A.csv`, `coder_B.csv` - two blank, identical coding forms.
- `key.csv` - maps blind ids back to runs and checkpoints. **Researchers only.
  Do not open it until both coding forms are complete.**
- `export.json` - sampling provenance (deterministic RNG, population size).

## Instructions

1. Two different people each take one form (A or B) and fill it **without
   consulting each other, the other form, `key.csv`, or any results**.
2. For every item and category write `1` (present) or `0` (absent); use
   `notes` freely.  Leave nothing blank.
3. Keep the filled forms unchanged as raw coder labels.  Record any later
   disagreement resolution in a separate file (for example `resolution.csv`
   written by `agreement(..., resolution_csv=...)`); never edit the raw forms.

Categories (researcher analysis categories; they were **never shown to the
agent** and are not part of any prompt, tool or schema):

- `episodic_log` - records of specific events or steps.
- `general_rule` - a generalization meant to apply beyond one event.
- `uncertainty` - explicit uncertainty, hypotheses or open questions.
- `counterexample` - a recorded exception to an earlier claim or rule.
- `revision` - an earlier statement corrected or updated.
- `executable_representation` - an expression/program meant to be evaluated.
- `incorrect_knowledge` - a statement that is false in this world (judged by
  the researcher after coding if needed; leave `0` if it cannot be judged).

## Status

No automated coding or suggestions are provided.  **No inter-rater agreement
statistic exists until both forms are completely filled**;
`dungeon_gourmet.interventions.coding.agreement` reports `pending` until then
and cannot verify that the forms were filled independently by two people.
Coding status at export: pending ({n_items} items, 0 coded).
"""


def _fence(text: str) -> str:
    longest = run = 0
    for ch in text:
        run = run + 1 if ch == "`" else 0
        longest = max(longest, run)
    return "`" * max(3, longest + 1)


def render_item(blind_id: str, files: dict[str, str]) -> str:
    """Markdown for one item: only the workspace's paths and contents."""
    lines = [f"# Coding item {blind_id}", "", f"Files: {len(files)}", ""]
    for path in sorted(files):
        text = files[path]
        fence = _fence(text)
        lines += [f"## File: `{path}`", "", fence + "text", text.rstrip("\n"), fence, ""]
    return "\n".join(lines)


def _form_filled(path: Path) -> bool:
    if not path.exists():
        return False
    with open(path, newline="", encoding="utf-8-sig") as fh:  # tolerate a BOM from spreadsheet tools
        for row in csv.DictReader(fh):
            if any((row.get(c) or "").strip() for c in CATEGORIES + ("notes",)):
                return True
    return False


def _population(db) -> tuple[list[dict], int]:
    from ..agent.runner import RunnerState

    items: list[dict] = []
    empty = 0
    seen: set[tuple[str, str]] = set()
    runs = [r for r in db.list_runs() if r["kind"] in PARENT_KINDS and r["condition"] == "self_organized"]
    for run in sorted(runs, key=lambda r: (r["seed"], r["run_id"])):
        for cp in sorted(db.list_checkpoints(run["run_id"]), key=lambda c: (c["actual_step"], c["terminal"], c["checkpoint_id"])):
            st = RunnerState.model_validate(db.snapshot_by_hash(cp["snapshot_hash"]))
            if st.memory.kind != "workspace":
                continue
            if not st.memory.manifest:
                empty += 1
                continue
            if (run["run_id"], st.memory.version) in seen:
                continue
            seen.add((run["run_id"], st.memory.version))
            items.append({"run": run, "cp": cp, "memory": st.memory})
    return items, empty


README_NOT_APPLICABLE = """# Memory-artifact coding: not applicable

Study type: {study_kind}; adapter: {adapter}.
{synthetic_line}

Status: `not_applicable: no_nonempty_artifacts`.  No `self_organized` checkpoint
snapshot of this study contains any file ({empty} empty snapshots), so there is
no artifact to code, no coding form, no inter-rater agreement statistic (`NA`)
and **no human coding action is required**.
"""


def export_coding(study_dir: Path, sample_size: int) -> dict[str, Any]:
    """Write the blinded sample, key, blank forms and README (see module docstring)."""
    from ..storage.db import StudyDB

    d = Path(study_dir)
    if not (d / "study.sqlite").exists():
        return {"ok": False, "error": f"{d} is not a study directory"}
    if sample_size < 1:
        return {"ok": False, "error": "sample_size must be at least 1"}
    out_dir = d / "coding"
    for name in ("coder_A.csv", "coder_B.csv"):
        if _form_filled(out_dir / name):
            return {"ok": False, "error": f"{out_dir / name} already contains coding; refusing to overwrite it"}
    db = StudyDB(d / "study.sqlite")
    try:
        meta = db.get_meta("manifest") or {}
        population, empty = _population(db)
        if not population:
            return _export_not_applicable(out_dir, meta, empty, sample_size)
        rng = random.Random(stable_int(SAMPLE_STREAM, meta.get("config", {}).get("config_hash"), len(population)))
        chosen = rng.sample(population, min(sample_size, len(population)))
        rng.shuffle(chosen)  # blind ids carry no run or checkpoint order
        (out_dir / "items").mkdir(parents=True, exist_ok=True)
        for old in (out_dir / "items").glob("*.md"):
            old.unlink()
        key_rows: list[dict] = []
        item_hashes: dict[str, str] = {}
        for i, it in enumerate(chosen, start=1):
            blind = f"C{i:03d}"
            files = {}
            for path, digest in sorted(it["memory"].manifest.items()):
                data = db.get_blob(digest)
                if sha256_hex(data) != digest:
                    raise RuntimeError(f"blob for {path!r} does not match its content address")
                files[path] = data.decode("utf-8")
            body = render_item(blind, files)
            (out_dir / "items" / f"{blind}.md").write_text(body, encoding="utf-8")
            item_hashes[blind] = sha256_hex(body)
            run, cp = it["run"], it["cp"]
            key_rows.append({
                "blind_id": blind, "run_id": run["run_id"], "run_kind": run["kind"], "seed": run["seed"],
                "condition": run["condition"], "checkpoint_id": cp["checkpoint_id"],
                "scheduled_step": cp["scheduled_step"], "actual_step": cp["actual_step"],
                "terminal": bool(cp["terminal"]), "memory_version": it["memory"].version,
                "n_files": len(files), "n_bytes": sum(len(t.encode("utf-8")) for t in files.values()),
            })
        key_rows.sort(key=lambda r: r["blind_id"])
        with open(out_dir / "key.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(KEY_COLUMNS))
            w.writeheader()
            w.writerows(key_rows)
        for name in ("coder_A.csv", "coder_B.csv"):
            with open(out_dir / name, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(FORM_COLUMNS))
                w.writeheader()
                for r in key_rows:
                    w.writerow({"blind_id": r["blind_id"]})
        synthetic = bool(meta.get("synthetic"))
        (out_dir / "README.md").write_text(
            README.format(
                study_kind=meta.get("study_kind"), adapter=meta.get("adapter"), n_items=len(key_rows),
                synthetic_line=("**SYNTHETIC development artifact (mock/replay adapter); not Luna output.**"
                                if synthetic else ""),
            ),
            encoding="utf-8",
        )
        export = {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "study_kind": meta.get("study_kind"),
            "adapter": meta.get("adapter"),
            "synthetic": synthetic,
            "unit": "self_organized checkpoint workspace snapshot (deduplicated per run and memory version)",
            "population_nonempty": len(population),
            "empty_snapshots_excluded": empty,
            "sample_size_requested": sample_size,
            "sample_size": len(key_rows),
            "rng": {"stream": SAMPLE_STREAM, "seed_parts": [SAMPLE_STREAM, meta.get("config", {}).get("config_hash"),
                                                            len(population)]},
            "categories": list(CATEGORIES),
            "item_sha256": item_hashes,
            "coding_status": "pending: no form has been filled; no agreement statistic exists",
            "automated_suggestions": None,
        }
        (out_dir / "export.json").write_text(json.dumps(export, indent=2, sort_keys=True), encoding="utf-8")
    finally:
        db.close()
    return {"ok": True, "coding_dir": str(out_dir), "items": len(key_rows), "population_nonempty": len(population),
            "empty_snapshots_excluded": empty, "synthetic": synthetic, "coding_status": "pending",
            "next": "two people fill coder_A.csv and coder_B.csv independently; then compute agreement()"}


def _export_not_applicable(out_dir: Path, meta: dict, empty: int, sample_size: int) -> dict[str, Any]:
    """Zero non-empty snapshots: record the status; write no forms (nothing to code)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Blank forms/items of an earlier export are stale (filled forms were refused by the caller).
    stale = [out_dir / "coder_A.csv", out_dir / "coder_B.csv", out_dir / "key.csv"]
    stale += sorted((out_dir / "items").glob("*.md"))
    for path in stale:
        if path.exists():
            path.unlink()
    synthetic = bool(meta.get("synthetic"))
    (out_dir / "README.md").write_text(
        README_NOT_APPLICABLE.format(
            study_kind=meta.get("study_kind"), adapter=meta.get("adapter"), empty=empty,
            synthetic_line=("**SYNTHETIC development artifact (mock/replay adapter); not Luna output.**"
                            if synthetic else ""),
        ),
        encoding="utf-8",
    )
    export = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "study_kind": meta.get("study_kind"),
        "adapter": meta.get("adapter"),
        "synthetic": synthetic,
        "unit": "self_organized checkpoint workspace snapshot (deduplicated per run and memory version)",
        "population_nonempty": 0,
        "empty_snapshots_excluded": empty,
        "sample_size_requested": sample_size,
        "sample_size": 0,
        "categories": list(CATEGORIES),
        "coding_status": NOT_APPLICABLE_NO_ARTIFACTS,
        "agreement": "NA",
        "automated_suggestions": None,
    }
    (out_dir / "export.json").write_text(json.dumps(export, indent=2, sort_keys=True), encoding="utf-8")
    return {"ok": True, "coding_dir": str(out_dir), "items": 0, "population_nonempty": 0,
            "empty_snapshots_excluded": empty, "synthetic": synthetic, "coding_status": NOT_APPLICABLE_NO_ARTIFACTS,
            "agreement": "NA", "next": None}


# --------------------------------------------------------------------------- agreement


def _read_form(path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    problems: list[str] = []
    rows: dict[str, dict[str, str]] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:  # tolerate a BOM from spreadsheet tools
        reader = csv.DictReader(fh)
        missing_cols = [c for c in FORM_COLUMNS if c not in (reader.fieldnames or [])]
        if missing_cols:
            problems.append(f"{path.name}: missing columns {missing_cols}")
        for row in reader:
            bid = (row.get("blind_id") or "").strip()
            if not bid:
                continue
            if bid in rows:
                problems.append(f"{path.name}: duplicate blind id {bid}")
            rows[bid] = {c: (row.get(c) or "").strip() for c in FORM_COLUMNS}
    return rows, problems


def cohen_kappa(pairs: list[tuple[int, int]]) -> dict[str, Any]:
    n = len(pairs)
    c = {"00": 0, "01": 0, "10": 0, "11": 0}
    for a, b in pairs:
        c[f"{a}{b}"] += 1
    po = (c["00"] + c["11"]) / n
    pa1 = (c["10"] + c["11"]) / n
    pb1 = (c["01"] + c["11"]) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    kappa = None if pe >= 1.0 else (po - pe) / (1 - pe)
    return {"n": n, "counts_A_B": c, "observed_agreement": po, "expected_agreement": pe, "kappa": kappa,
            "kappa_defined": kappa is not None,
            "note": None if kappa is not None else "undefined: both coders used one identical constant value"}


def agreement(coder_a_csv: Path | str, coder_b_csv: Path | str, *, resolution_csv: Path | str | None = None) -> dict:
    """Per-category Cohen's kappa, only when both forms are complete; else 'pending'."""
    pa, pb = Path(coder_a_csv), Path(coder_b_csv)
    export_json = pa.parent / "export.json"
    if not pa.exists() and not pb.exists() and export_json.exists():
        exp = json.loads(export_json.read_text(encoding="utf-8"))
        if exp.get("coding_status") == NOT_APPLICABLE_NO_ARTIFACTS:
            return {"status": NOT_APPLICABLE_NO_ARTIFACTS, "n_items": 0, "kappa": None, "agreement": "NA",
                    "message": "no non-empty artifact exists; no agreement statistic exists or is needed"}
    a, prob_a = _read_form(pa)
    b, prob_b = _read_form(pb)
    problems = prob_a + prob_b
    if set(a) != set(b):
        problems.append("the two forms cover different blind ids")
    key = pa.parent / "key.csv"
    exported: set[str] | None = None
    if key.exists():
        import csv as _csv

        with open(key, newline="", encoding="utf-8") as fh:
            exported = {row["blind_id"] for row in _csv.DictReader(fh)}
    invalid = []
    for name, rows in (("coder_A", a), ("coder_B", b)):
        for bid, row in rows.items():
            for cat in CATEGORIES:
                if row[cat] not in ("", "0", "1"):
                    invalid.append(f"{name} {bid} {cat}={row[cat]!r}")
    if invalid:
        problems.append("values must be 0 or 1: " + "; ".join(invalid[:10]))
    if problems:
        return {"status": "invalid", "problems": problems, "kappa": None}
    missing = {name: sum(1 for row in rows.values() for cat in CATEGORIES if row[cat] == "")
               for name, rows in (("coder_A", a), ("coder_B", b))}
    if exported is not None and not exported and not a and not b:
        return {"status": NOT_APPLICABLE_NO_ARTIFACTS, "n_items": 0, "kappa": None, "agreement": "NA",
                "message": "no non-empty artifact was exported; no agreement statistic exists or is needed"}
    if exported is not None and set(a) != exported:
        return {"status": "pending", "n_items": len(a), "n_exported": len(exported),
                "missing_items": sorted(exported - set(a))[:20],
                "message": "forms do not cover exactly the exported sample; no agreement statistic yet", "kappa": None}
    if any(missing.values()) or not a:
        return {"status": "pending", "n_items": len(a), "missing_values": missing,
                "message": "no agreement statistic until both forms are completely filled", "kappa": None}
    ids = sorted(a)
    per_cat = {}
    disagreements = []
    for cat in CATEGORIES:
        pairs = [(int(a[i][cat]), int(b[i][cat])) for i in ids]
        per_cat[cat] = cohen_kappa(pairs)
        disagreements += [{"blind_id": i, "category": cat, "coder_A": a[i][cat], "coder_B": b[i][cat]}
                          for i in ids if a[i][cat] != b[i][cat]]
    out = {
        "status": "complete",
        "n_items": len(ids),
        "categories": per_cat,
        "n_disagreements": len(disagreements),
        "disagreements": disagreements,
        "forms_sha256": {"coder_A": sha256_hex(pa.read_bytes()), "coder_B": sha256_hex(pb.read_bytes())},
        "independence_verified": False,
        "note": "Computed from two filled forms; this cannot verify that two different people coded independently.",
    }
    if canonical_json({i: {c: a[i][c] for c in CATEGORIES} for i in ids}) == canonical_json(
            {i: {c: b[i][c] for c in CATEGORIES} for i in ids}) and pa.read_bytes() == pb.read_bytes():
        out["warning"] = "the two forms are byte-identical; confirm they were filled independently"
    if resolution_csv is not None:
        with open(resolution_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["blind_id", "category", "coder_A", "coder_B", "resolved", "resolver",
                                               "notes"])
            w.writeheader()
            for row in disagreements:
                w.writerow(row)
        out["resolution_csv"] = str(resolution_csv)
    return out
