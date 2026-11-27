"""Shareable, offline-recomputable result bundle of one study (post-main A1).

``build_bundle(study_dir, out_dir)`` reads the authoritative ``study.sqlite``
of a (working copy of a) study directory and writes a bundle that supports
statistical re-computation and file-operation checks **without** the private
database, an API key or provider continuation material:

======================================  =====================================
``runs.csv``                            run-level trajectory/behaviour metrics
``predictions.csv``                     one row per scheduled prediction cell
``prediction_annotations.jsonl.gz``     nested evidence annotations + submitted
                                        prediction per branch
``memory_operations.csv``               every file-tool call
``snapshot_manifests.jsonl``            memory manifest per checkpoint
``interventions.csv``                   intervention records (may be empty)
``events.jsonl.gz``                     every tool event (public / researcher /
                                        simulator outcome)
``requests.jsonl.gz``                   request + attempt metadata, usage,
                                        cost; provider ids hashed
``processing_history.csv``              derived per-decision diagnostic of the
                                        public processing-history channel
``question_banks.jsonl``                stored fixed question banks (labels)
``study_manifest.json``                 resolved config, code hashes, commit,
                                        model request parameters
``ledger_summary.json``                 spend ledger totals
``audit.json``                          audit produced in the original-data
                                        environment (copied, if present)
``EXPORT.md`` / ``SHA256SUMS``          provenance and checksums
======================================  =====================================

Excluded: payload text, provider output items, ``turn_items``, encrypted
reasoning, the SQLite file and its blob store, ``.env``/credentials.  Provider
request/response ids are replaced by a one-way hash.  Absolute local paths in
free-text fields are replaced by ``<local-path>``; any API-key-like string
aborts the export.

Two verification tiers stay distinct: this bundle supports recomputation of the
reported statistics and file-operation checks; only the private database
supports the full payload-isolation audit (``dg audit``).  Checksums prove file
integrity, not the authenticity of the collection.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import shutil
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..util import canonical_json
from . import export as X
from . import metrics as M

BUNDLE_FORMAT = "dg-results-bundle/1"
ID_HASH_PREFIX = "dg-bundle-id:"
_PATH_RE = re.compile(
    r"(?:file:/{2,3}"  # file URIs
    r"|(?<![A-Za-z0-9?-])[A-Za-z]:[\\/]"  # Windows drive paths (not regex inline flags such as (?i:\b)
    r"|(?<![\\A-Za-z0-9])\\\\[A-Za-z0-9._$-]+\\[A-Za-z0-9._$-]+(?:[\\/]|(?=[\s\"'<>|,;:!)\]}`]|$))"  # \\server\share
    r"|(?<![\\A-Za-z0-9])\\{4}[A-Za-z0-9._$-]+\\{2}[A-Za-z0-9._$-]+"  # repr'd \\\\server\\share
    r"|(?<![A-Za-z0-9:/])//[A-Za-z0-9._$-]+/[A-Za-z0-9._$-]+"  # forward-slash UNC //server/share
    r"|(?<![A-Za-z0-9.:/])/[a-z]/(?=[^/\s]+/)"  # Git-Bash / MSYS drive mounts (/c/Users/...)
    r"|(?<![A-Za-z0-9.:/])/(?:Users|home|tmp|mnt|private|var|root|opt|srv)/)"
    r"[^\s\"'<>|,;)\]}`]*"
)
_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")


class SensitiveContentError(RuntimeError):
    pass


def hash_id(value: str | None) -> str | None:
    if not value:
        return value
    return "h:" + hashlib.sha256((ID_HASH_PREFIX + value).encode("utf-8")).hexdigest()[:20]


class Scrubber:
    """Replaces local paths/emails in free text; refuses key-like strings."""

    def __init__(self) -> None:
        self.paths = 0
        self.emails = 0

    def text(self, s: Any) -> Any:
        if not isinstance(s, str):
            return s
        if _KEY_RE.search(s):
            raise SensitiveContentError("an API-key-like string was found in exported text")
        s, n = _PATH_RE.subn("<local-path>", s)
        self.paths += n
        s, n = _EMAIL_RE.subn("<email>", s)
        self.emails += n
        return s

    def deep(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, list):
            return [self.deep(v) for v in obj]
        if isinstance(obj, tuple):
            return [self.deep(v) for v in obj]
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                k2 = self.text(k) if isinstance(k, str) else k
                if k2 in out:
                    raise SensitiveContentError("two scrubbed keys collide; inspect the source data")
                out[k2] = self.deep(v)
            return out
        return obj


# --------------------------------------------------------------------------- rows


def sanitized_requests(db, scrub: Scrubber) -> list[dict[str, Any]]:
    rows = []
    for r in X.request_rows(db):
        r = dict(r)
        r["provider_request_id"] = hash_id(r.get("provider_request_id"))
        r["response_id"] = hash_id(r.get("response_id"))
        atts = []
        for a in r.get("attempts") or []:
            a = dict(a)
            a["provider_request_id"] = hash_id(a.get("provider_request_id"))
            a["response_id"] = hash_id(a.get("response_id"))
            a["error"] = scrub.text(a.get("error"))
            atts.append(a)
        r["attempts"] = atts
        r["incomplete_reason"] = scrub.text(r.get("incomplete_reason"))
        rows.append(r)
    return rows


def prediction_annotation_rows(db) -> list[dict[str, Any]]:
    out = []
    for rec in db.list_records("prediction"):
        d = rec["data"]
        out.append({
            "branch_run_id": d.get("branch_run_id", rec["key"]),
            "kind": d.get("kind"),
            "seed": d.get("seed"),
            "condition": d.get("condition"),
            "scheduled_step": d.get("scheduled_step"),
            "question_id": d.get("question_id"),
            "final": bool(d.get("final")),
            "status": d.get("status"),
            "annotations": d.get("annotations"),
            "prediction": d.get("prediction"),
        })
    out.sort(key=lambda r: str(r["branch_run_id"]))
    return out


def question_bank_rows(db) -> list[dict[str, Any]]:
    rows = []
    for rec in db.list_records("question_bank"):
        d = rec["data"]
        rows.append({"world_seed": d.get("world_seed"), "bank_hash": d.get("bank_hash"),
                     "protocol_version": d.get("protocol_version"), "questions": d.get("questions"),
                     "selection_report": d.get("selection_report")})
    rows.sort(key=lambda r: int(r["world_seed"]))
    return rows


def processing_history_rows(db, history_budget: int) -> list[dict[str, Any]]:
    """Per exploration decision: how much processing history the observation shows
    and how much of it is no longer covered by the visible-history window.

    The observation lists every accessible item with each component's full
    sequence of past operations (``env/observation.py``).  For each decision
    start we take the committed runner snapshot (inventory and history blocks),
    reconstruct the step at which every displayed operation was performed from
    the run's own ``process`` events, and recompute the visible-history window
    with ``agent.context.select_history`` and the stored block token counts.
    An operation is *outside the window* when the history block of its
    ``process`` event is not among the selected blocks.
    """
    from ..agent.context import HistoryBlock, select_history

    out: list[dict[str, Any]] = []
    for run in M.exploration_runs(db):
        rid = run["run_id"]
        snaps = db._q("SELECT seq, snapshot_hash FROM snapshots WHERE run_id=? ORDER BY seq", (rid,))
        if not snaps:
            continue
        final = db.get_json(snaps[-1]["snapshot_hash"])
        blocks = [HistoryBlock.model_validate(b) for b in final.get("history", [])]
        proc_events = {}
        for e in db._q("SELECT event_id, tool_name, env_step_before, public_event FROM tool_events "
                       "WHERE run_id=? AND ok=1 AND is_env_action=1 ORDER BY seq", (rid,)):
            proc_events[e["event_id"]] = (e["tool_name"], e["env_step_before"],
                                          json.loads(e["public_event"]) if e["public_event"] else {})
        # item_id -> list (per component) of [(op, event_id, step)], maintained in event order
        comp_ops: dict[str, list[list[tuple[str, str, int]]]] = {}
        events_in_order = list(proc_events.items())
        ev_idx = 0
        seen_decisions: set[int] = set()
        for s in snaps:
            st = db.get_json(s["snapshot_hash"])
            d = int(st["decision_index"])
            if st.get("phase") != "exploration" or d in seen_decisions or st.get("status") != "running":
                continue
            step = int(st["env_state"]["step"])
            # apply all env events that happened before this decision's state
            while ev_idx < len(events_in_order) and int(events_in_order[ev_idx][1][1]) < step:
                eid, (tool, estep, pe) = events_in_order[ev_idx]
                _apply_event(comp_ops, tool, eid, int(estep), pe)
                ev_idx += 1
            seen_decisions.add(d)
            avail = [b for b in blocks if b.decision_index < d]
            selected = select_history(avail, history_budget)
            sel_ids = {b.block_id for b in selected}
            oldest_visible = min((b.env_step for b in selected), default=None)
            items = st["env_state"]["items"]
            n_ops = n_outside = n_comp_with_ops = max_ops = repeated = 0
            items_outside = 0
            oldest_age = None
            mismatch = 0
            for it in items:
                if it.get("kind") == "ration":
                    continue
                tracked = comp_ops.get(it["item_id"])
                any_out = False
                for ci, comp in enumerate(it["components"]):
                    ops = list(comp.get("ops") or [])
                    if not ops:
                        continue
                    n_comp_with_ops += 1
                    n_ops += len(ops)
                    max_ops = max(max_ops, len(ops))
                    if len(set(ops)) < len(ops):
                        repeated += 1
                    tops = tracked[ci] if tracked is not None and ci < len(tracked) else None
                    if tops is None or [o for o, _, _ in tops] != ops:
                        mismatch += 1
                        continue
                    for _op, eid, ostep in tops:
                        age = step - ostep
                        oldest_age = age if oldest_age is None else max(oldest_age, age)
                        if eid not in sel_ids:
                            n_outside += 1
                            any_out = True
                if any_out:
                    items_outside += 1
            out.append({
                "run_id": rid, "seed": run["seed"], "condition": run["condition"], "decision_index": d,
                "env_step": step, "history_blocks_available": len(avail), "history_blocks_visible": len(selected),
                "oldest_visible_history_step": oldest_visible,
                "items_shown": sum(1 for it in items if it.get("kind") != "ration"),
                "components_with_ops": n_comp_with_ops, "ops_shown": n_ops, "max_ops_on_component": max_ops,
                "components_with_repeated_op": repeated, "ops_outside_history": n_outside,
                "items_with_ops_outside_history": items_outside, "oldest_shown_op_age_steps": oldest_age,
                "reconstruction_mismatches": mismatch,
            })
    return out


def _apply_event(comp_ops: dict, tool: str, eid: str, step: int, pe: Mapping[str, Any]) -> None:
    if tool == "process":
        iid = pe.get("item_id")
        if iid is None:
            return
        comps = comp_ops.setdefault(iid, [])
        if not comps:
            comps.append([])  # a single ingredient (dish components exist from their combine)
        for c in comps:
            c.append((pe.get("operation"), eid, step))
    elif tool == "combine":
        a, b = (pe.get("action") or {}).get("item_id_a"), (pe.get("action") or {}).get("item_id_b")
        new = pe.get("new_item_id")
        if new is None or a is None or b is None:
            return
        a, b = sorted((a, b))  # canonical operand order, as in env.transition
        ca = comp_ops.pop(a, None) or [[]]
        cb = comp_ops.pop(b, None) or [[]]
        comp_ops[new] = [list(c) for c in ca] + [list(c) for c in cb]
    elif tool == "consume":
        comp_ops.pop(pe.get("item_id"), None)


# --------------------------------------------------------------------------- writing


def _gzip_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    n = 0
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz:
        for r in rows:
            gz.write((canonical_json(r) + "\n").encode("utf-8"))
            n += 1
    path.write_bytes(buf.getvalue())
    return n


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_bundle(study_dir: str | Path, out_dir: str | Path, *, label: str | None = None,
                 source_provenance: Mapping[str, Any] | None = None,
                 extra_files: Mapping[str, str | Path] | None = None) -> dict[str, Any]:
    """Write the bundle (see module docstring); returns counts and scrub statistics."""
    study_dir, out = Path(study_dir), Path(out_dir)
    if out.resolve() == study_dir.resolve() or (out / "study.sqlite").exists():
        raise ValueError(f"refusing to clear {out}: it is (or contains) a study directory")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():
        if old.is_file():
            old.unlink()
    scrub = Scrubber()
    db = M.open_study_db(study_dir)
    try:
        manifest = M.load_manifest(db)
        synthetic = M.is_synthetic(db)
        cfg = M.study_config(db)
        counts: dict[str, int] = {}
        counts["requests.jsonl.gz"] = _gzip_jsonl(out / "requests.jsonl.gz", sanitized_requests(db, scrub))
        counts["events.jsonl.gz"] = _gzip_jsonl(out / "events.jsonl.gz",
                                                ({**scrub.deep(r), "call_id": hash_id(r.get("call_id"))}
                                                 for r in X.event_rows(db)))
        runs = [{**scrub.deep(r), "synthetic": synthetic} for r in M.run_table(db)]
        counts["runs.csv"] = X.write_csv(out / "runs.csv", runs)
        preds = [{**scrub.deep({k: v for k, v in r.items() if k != "annotations"}), "synthetic": synthetic}
                 for r in M.prediction_table(db)]
        counts["predictions.csv"] = X.write_csv(out / "predictions.csv", preds)
        counts["prediction_annotations.jsonl.gz"] = _gzip_jsonl(out / "prediction_annotations.jsonl.gz",
                                                                scrub.deep(prediction_annotation_rows(db)))
        counts["memory_operations.csv"] = X.write_csv(out / "memory_operations.csv",
                                                      scrub.deep(X.memory_operation_rows(db)), X.MEMORY_OP_COLUMNS)
        counts["snapshot_manifests.jsonl"] = X.write_jsonl(out / "snapshot_manifests.jsonl",
                                                           scrub.deep(X.snapshot_manifest_rows(db)))
        iv = scrub.deep(X.intervention_rows(db))
        cols = list(X.INTERVENTION_COLUMNS)
        for r in iv:
            cols += [k for k in r if k not in cols]
        counts["interventions.csv"] = X.write_csv(out / "interventions.csv", iv, cols)
        counts["question_banks.jsonl"] = X.write_jsonl(out / "question_banks.jsonl",
                                                       scrub.deep(question_bank_rows(db)))
        ph = processing_history_rows(db, cfg.context.history_text_tokens)
        counts["processing_history.csv"] = X.write_csv(out / "processing_history.csv", scrub.deep(ph))
        (out / "study_manifest.json").write_text(
            json.dumps(scrub.deep(manifest), indent=2, sort_keys=True), encoding="utf-8", newline="\n")
        ledger = M.spend_summary(db)
        ledger["models_seen"] = M.models_seen(db)
        ledger["timing"] = M.timing_summary(db)
        ledger = scrub.deep(json.loads(json.dumps(ledger, default=str)))
        (out / "ledger_summary.json").write_text(json.dumps(ledger, indent=2, sort_keys=True, default=str),
                                                 encoding="utf-8", newline="\n")
    finally:
        db.close()
    copied = {}
    for name, src in (extra_files or {}).items():
        src = Path(src)
        if src.exists():
            (out / name).write_bytes(_scrubbed_copy(src, scrub))
            copied[name] = str(src.name)
    info = {
        "format": BUNDLE_FORMAT,
        "label": label or study_dir.name,
        "study_kind": manifest.get("study_kind"),
        "synthetic": synthetic,
        "collection_commit": (manifest.get("git") or {}).get("commit"),
        "protocol_hash": (manifest.get("protocol") or {}).get("hash"),
        "config_hash": (manifest.get("config") or {}).get("config_hash"),
        "counts": counts,
        "scrubbed_local_paths": scrub.paths,
        "scrubbed_emails": scrub.emails,
        "copied_files": copied,
        "processing_history_reconstruction_mismatches": sum(r["reconstruction_mismatches"] for r in ph),
        "source": dict(source_provenance or {}),
    }
    (out / "bundle_info.json").write_text(json.dumps(info, indent=2, sort_keys=True), encoding="utf-8",
                                          newline="\n")
    _write_export_md(out, info)
    write_checksums(out)
    return info


def _scrubbed_copy(src: Path, scrub: Scrubber) -> bytes:
    """Bytes of a sidecar file after scrubbing; byte-identical when nothing needs replacing.

    JSON files are scrubbed on their decoded string values (raw JSON text escapes backslashes, which
    would make regex text such as ``\\\\bif\\\\b`` look like a UNC path); other files as text.  The
    newline style of a text file is preserved.
    """
    raw = src.read_bytes()
    if src.suffix == ".json":
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            data = None
        if data is not None:
            clean = scrub.deep(data)
            if clean == data:
                return raw
            return (json.dumps(clean, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return scrub.text(raw.decode("utf-8")).encode("utf-8")


def _write_export_md(out: Path, info: Mapping[str, Any]) -> None:
    src = info.get("source") or {}
    lines = [
        f"# Result bundle `{info['label']}`",
        "",
        ("**SYNTHETIC development artifact - not Luna results.**" if info["synthetic"] else
         "Live GPT-6 Luna study data (study kind `%s`)." % info["study_kind"]),
        "",
        f"- format: `{info['format']}`",
        f"- collection commit: `{info['collection_commit']}`; protocol hash: `{info['protocol_hash']}`; "
        f"config hash: `{info['config_hash']}`",
        f"- source database sha256 (original, before any analysis): `{src.get('source_sqlite_sha256')}`",
        f"- backup sha256 (SQLite online-backup copy): `{src.get('backup_sqlite_sha256')}`",
        f"- exported with: `{src.get('exporter') or 'dungeon_gourmet.analysis.bundle.build_bundle'}` at analysis "
        f"commit `{src.get('export_commit')}`",
        "",
        "## Contents",
        "",
        "| file | rows |",
        "| --- | --- |",
    ]
    lines += [f"| `{k}` | {v} |" for k, v in sorted(info["counts"].items())]
    lines += [
        "",
        "## What was removed",
        "",
        "Request payload text, provider output items, `turn_items`, `reasoning.encrypted_content`, raw provider "
        "usage objects, the SQLite database and its blob store, and any credentials. Provider request, response and "
        f"function-call ids are one-way hashed (`h:` prefix). Local absolute paths replaced: {info['scrubbed_local_paths']}; "
        f"e-mail-like strings replaced: {info['scrubbed_emails']}. An API-key-like string aborts the export.",
        "",
        "## What this bundle supports",
        "",
        "- Recomputing every reported count, accuracy, paired difference and bootstrap interval "
        "(`scripts/reproduce_paper.py`), and checking file operations and trajectory metrics from the events.",
        "- It does **not** support the full payload-isolation audit, which needs the private database; "
        "`audit.json` is the audit produced in the original-data environment and is copied here verbatim "
        "(apart from path scrubbing).",
        "- `SHA256SUMS` verifies file integrity only; it does not independently prove the authenticity of the "
        "collection.",
        "",
        "`processing_history.csv` is a derived diagnostic (see `analysis/bundle.py::processing_history_rows`).",
        "",
    ]
    (out / "EXPORT.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_checksums(out: Path) -> None:
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    text = "".join(f"{_sha256(p)}  {p.name}\n" for p in files)
    (out / "SHA256SUMS").write_text(text, encoding="utf-8", newline="\n")


def verify_checksums(out: str | Path) -> list[str]:
    """Names of files whose checksum does not match (empty list: all match)."""
    out = Path(out)
    bad = []
    for line in (out / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        p = out / name
        if not p.exists() or _sha256(p) != digest:
            bad.append(name)
    return bad


def copy_figures(src_dir: Path, dst_dir: Path) -> list[str]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for p in sorted(Path(src_dir).glob("*.png")):
        shutil.copy2(p, dst_dir / p.name)
        names.append(p.name)
    return names
