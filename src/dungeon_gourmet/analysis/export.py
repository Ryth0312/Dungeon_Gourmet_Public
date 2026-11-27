"""Offline exports of a study directory (plan 10).

``export_all(study_dir)`` regenerates ``<study_dir>/exports/`` from the
authoritative SQLite database:

* ``requests.jsonl`` — one line per logical request: logical/attempt ids,
  payload hash, status, requested/actual model, usage, provider request and
  response ids, timing and every physical attempt with its ledger status.  It
  contains **no payload text, no output items and no encrypted reasoning**;
  the payload hash links each line to the private payload in the database.
* ``events.jsonl`` — one line per tool event with before/after references.
  Agent-visible fields sit under ``public``; researcher-only provenance under
  ``researcher_meta``; the simulator's hidden outcome under ``private``.
* ``runs.csv``, ``predictions.csv``, ``memory_operations.csv``,
  ``interventions.csv`` (header-only when there are no intervention records)
  and ``snapshot_manifests.jsonl`` (memory version per checkpoint).

Synthetic (mock/replay) studies carry ``synthetic=true`` in every export
header line/column so they cannot be mistaken for Luna results.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..storage.db import StudyDB
from ..util import canonical_json
from .metrics import FILE_TOOL_NAMES, is_synthetic, open_study_db, prediction_table, run_table

#: Leading columns (names follow ``interventions.runner`` records); any further
#: keys found in the records are appended after these.
INTERVENTION_COLUMNS = (
    "key",
    "run_id",
    "kind",
    "target_id",
    "proposal_hash",
    "manifest_hash",
    "audit_status",
    "included_as",
    "exploratory",
    "seed",
    "checkpoint_id",
    "variant",
    "repeat",
    "question_id",
    "branch_run_id",
    "status",
    "final",
    "action_eligible",
    "score_primary_correct",
    "prediction_p_harmful",
    "relevant_choice_reached",
    "first_relevant_step",
    "harmful_consumptions",
    "synthetic",
)

MEMORY_OP_COLUMNS = (
    "run_id",
    "run_kind",
    "seed",
    "condition",
    "event_id",
    "seq",
    "decision_index",
    "logical_id",
    "env_step",
    "tool_name",
    "op",
    "ok",
    "error_code",
    "path",
    "bytes",
    "created",
    "changed",
    "file_count",
    "total_bytes",
    "truncated",
    "returned_paths",
    "memory_version_before",
    "memory_version_after",
    "synthetic",
)


def _jsonable(v: Any) -> Any:
    if isinstance(v, (dict, list, tuple)):
        return canonical_json(v)
    return v


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str] | None = None) -> int:
    """Write rows (nested values as canonical JSON); returns the row count."""
    cols: list[str] = list(columns) if columns is not None else []
    if columns is None:
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _jsonable(r.get(k)) for k in cols})
    return len(rows)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(canonical_json(r) + "\n")
            n += 1
    return n


# --------------------------------------------------------------------------- rows


def request_rows(db: StudyDB) -> list[dict[str, Any]]:
    """Request/attempt metadata only (no payload text, outputs or reasoning)."""
    synthetic = is_synthetic(db)
    attempts: dict[str, list[dict]] = {}
    for a in db.all_attempts():
        attempts.setdefault(a["logical_id"], []).append(
            {
                "attempt_id": a["attempt_id"],
                "attempt_no": a["attempt_no"],
                "payload_hash": a["payload_hash"],
                "adapter": a["adapter"],
                "status": a["status"],
                "http_status": a["http_status"],
                "provider_request_id": a["provider_request_id"],
                "response_id": a["response_id"],
                "actual_model": a["actual_model"],
                "usage": _usage_counts(json.loads(a["usage"])) if a["usage"] else None,
                "reserved_nanousd": a["reserved_nanousd"],
                "cost_nanousd": a["cost_nanousd"],
                "cost_status": a["cost_status"],
                "error": a["error"],
                "latency_s": a["latency_s"],
                "started_at": a["started_at"],
                "ended_at": a["ended_at"],
            }
        )
    rows = []
    for r in db._q("SELECT * FROM requests ORDER BY created_at, logical_id"):
        res = None
        if r["status"] == "completed" and r["result_blob"]:
            try:
                res = db.get_json(r["result_blob"])
            except KeyError:
                res = None
        try:
            payload = db.get_json(r["payload_blob"])
            params = payload.get("params", {})
            n_items = len(payload.get("input_items", []))
            tool_names = [t.get("name") for t in payload.get("tools", [])]
        except KeyError:
            params, n_items, tool_names = {}, None, None
        rows.append(
            {
                "logical_id": r["logical_id"],
                "run_id": r["run_id"],
                "phase": r["phase"],
                "decision_index": r["decision_index"],
                "request_index": r["request_index"],
                "payload_hash": r["payload_hash"],
                "status": r["status"],
                "adapter": r["adapter"],
                "requested_model": params.get("model"),
                "n_input_items": n_items,
                "tools": tool_names,
                "created_at": r["created_at"],
                "completed_at": r["completed_at"],
                "response_status": res.get("status") if res else None,
                "incomplete_reason": res.get("incomplete_reason") if res else None,
                "actual_model": res.get("actual_model") if res else None,
                "response_id": res.get("response_id") if res else None,
                "provider_request_id": res.get("provider_request_id") if res else None,
                "usage": _usage_counts(res.get("usage")) if res else None,
                "latency_s": res.get("latency_s") if res else None,
                "tool_call_names": [tc.get("name") for tc in res.get("tool_calls", [])] if res else None,
                "attempts": attempts.get(r["logical_id"], []),
                "synthetic": synthetic,
            }
        )
    return rows


def _usage_counts(u: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Token counts only (the provider ``raw`` usage object is kept in the DB)."""
    if not u:
        return None
    return {k: u.get(k) for k in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens",
                                  "reasoning_tokens", "total_tokens")}


def event_rows(db: StudyDB) -> list[dict[str, Any]]:
    synthetic = is_synthetic(db)
    runs = {r["run_id"]: r for r in db.list_runs()}
    out = []
    for r in db._q("SELECT * FROM tool_events ORDER BY seq"):
        run = runs.get(r["run_id"], {})
        try:
            args = json.loads(r["args_json"]) if r["args_json"] is not None else None
        except json.JSONDecodeError:
            args = r["args_json"]
        out.append(
            {
                "seq": r["seq"],
                "event_id": r["event_id"],
                "run_id": r["run_id"],
                "run_kind": run.get("kind"),
                "seed": run.get("seed"),
                "condition": run.get("condition"),
                "decision_index": r["decision_index"],
                "logical_id": r["logical_id"],
                "call_id": r["call_id"],
                "created_at": r["created_at"],
                "public": {
                    "tool_name": r["tool_name"],
                    "arguments": args,
                    "ok": bool(r["ok"]),
                    "error_code": r["error_code"],
                    "result_text": r["result_text"],
                    "is_env_action": bool(r["is_env_action"]),
                    "public_event": json.loads(r["public_event"]) if r["public_event"] else None,
                },
                "refs": {
                    "env_step_before": r["env_step_before"],
                    "env_step_after": r["env_step_after"],
                    "state_hash_before": r["state_hash_before"],
                    "state_hash_after": r["state_hash_after"],
                    "memory_version_before": r["memory_version_before"],
                    "memory_version_after": r["memory_version_after"],
                },
                "researcher_meta": json.loads(r["result_meta"]) if r["result_meta"] else {},
                "private": json.loads(r["private_outcome"]) if r["private_outcome"] else None,
                "synthetic": synthetic,
            }
        )
    return out


def memory_operation_rows(db: StudyDB) -> list[dict[str, Any]]:
    synthetic = is_synthetic(db)
    runs = {r["run_id"]: r for r in db.list_runs()}
    placeholders = ",".join("?" for _ in FILE_TOOL_NAMES)
    out = []
    for r in db._q(f"SELECT * FROM tool_events WHERE tool_name IN ({placeholders}) ORDER BY seq", FILE_TOOL_NAMES):
        meta = json.loads(r["result_meta"]) if r["result_meta"] else {}
        run = runs.get(r["run_id"], {})
        returned = meta.get("listed_paths") or meta.get("returned_paths") or meta.get("paths") or []
        out.append(
            {
                "run_id": r["run_id"],
                "run_kind": run.get("kind"),
                "seed": run.get("seed"),
                "condition": run.get("condition"),
                "event_id": r["event_id"],
                "seq": r["seq"],
                "decision_index": r["decision_index"],
                "logical_id": r["logical_id"],
                "env_step": r["env_step_before"],
                "tool_name": r["tool_name"],
                "op": meta.get("op"),
                "ok": bool(r["ok"]),
                "error_code": r["error_code"],
                "path": meta.get("path"),
                "bytes": meta.get("bytes"),
                "created": meta.get("created"),
                "changed": meta.get("changed"),
                "file_count": meta.get("file_count"),
                "total_bytes": meta.get("total_bytes"),
                "truncated": meta.get("truncated"),
                "returned_paths": len(returned) if isinstance(returned, list) else None,
                "memory_version_before": r["memory_version_before"],
                "memory_version_after": r["memory_version_after"],
                "synthetic": synthetic,
            }
        )
    return out


def snapshot_manifest_rows(db: StudyDB) -> list[dict[str, Any]]:
    """Memory version and content-addressed manifest of every checkpoint."""
    synthetic = is_synthetic(db)
    out = []
    for cp in db.list_checkpoints():
        try:
            kind, manifest = db.memory_manifest(cp["memory_version"])
        except KeyError:
            snap = db.snapshot_by_hash(cp["snapshot_hash"]) if cp["snapshot_hash"] else {}
            mem = snap.get("memory") or {}
            kind, manifest = mem.get("kind"), mem.get("manifest") or {}
        sizes = {}
        for p, d in sorted(manifest.items()):
            try:
                sizes[p] = len(db.get_blob(d))
            except KeyError:
                sizes[p] = None
        out.append(
            {
                "checkpoint_id": cp["checkpoint_id"],
                "run_id": cp["run_id"],
                "scheduled_step": cp["scheduled_step"],
                "actual_step": cp["actual_step"],
                "terminal": bool(cp["terminal"]),
                "alive": bool(cp["alive"]),
                "snapshot_hash": cp["snapshot_hash"],
                "env_state_hash": cp["env_state_hash"],
                "history_hash": cp["history_hash"],
                "memory_version": cp["memory_version"],
                "memory_kind": kind,
                "files": len(manifest),
                "bytes": sum(v for v in sizes.values() if v is not None),
                "manifest": dict(sorted(manifest.items())),
                "file_bytes": sizes,
                "synthetic": synthetic,
            }
        )
    return out


def intervention_rows(db: StudyDB) -> list[dict[str, Any]]:
    """One row per intervention record; ``synthetic`` comes from the study
    manifest when the record does not carry its own label."""
    synthetic = is_synthetic(db)
    out = []
    for rec in db.list_records("intervention"):
        d = dict(rec["data"]) if isinstance(rec["data"], dict) else {"data": rec["data"]}
        row = {"key": rec["key"], "run_id": rec["run_id"], **d}
        if row.get("synthetic") is None:
            row["synthetic"] = synthetic
        out.append(row)
    return out


# --------------------------------------------------------------------------- entry point


def export_all(study_dir: str | Path, *, db: StudyDB | None = None) -> dict[str, Any]:
    """Regenerate every export under ``<study_dir>/exports``; returns paths and counts."""
    study_dir = Path(study_dir)
    own = db is None
    db = db or open_study_db(study_dir)
    try:
        out_dir = study_dir / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        synthetic = is_synthetic(db)
        counts: dict[str, int] = {}
        counts["requests.jsonl"] = write_jsonl(out_dir / "requests.jsonl", request_rows(db))
        counts["events.jsonl"] = write_jsonl(out_dir / "events.jsonl", event_rows(db))
        runs = [{**r, "synthetic": synthetic} for r in run_table(db)]
        counts["runs.csv"] = write_csv(out_dir / "runs.csv", runs)
        preds = [{**{k: v for k, v in r.items() if k != "annotations"}, "synthetic": synthetic}
                 for r in prediction_table(db)]
        counts["predictions.csv"] = write_csv(out_dir / "predictions.csv", preds)
        counts["memory_operations.csv"] = write_csv(out_dir / "memory_operations.csv", memory_operation_rows(db),
                                                    MEMORY_OP_COLUMNS)
        iv = intervention_rows(db)
        cols = list(INTERVENTION_COLUMNS)
        for r in iv:
            for k in r:
                if k not in cols:
                    cols.append(k)
        counts["interventions.csv"] = write_csv(out_dir / "interventions.csv", iv, cols)
        counts["snapshot_manifests.jsonl"] = write_jsonl(out_dir / "snapshot_manifests.jsonl", snapshot_manifest_rows(db))
        (out_dir / "README.txt").write_text(
            ("SYNTHETIC DEVELOPMENT ARTIFACT - not Luna results.\n" if synthetic else "")
            + "Regenerated offline from study.sqlite by `dg report`; no model calls.\n"
            "requests.jsonl carries payload hashes only (no payload text, outputs or encrypted reasoning).\n"
            "events.jsonl: 'public' = agent-visible, 'researcher_meta' = provenance, 'private' = hidden simulator outcome.\n",
            encoding="utf-8",
        )
        return {"dir": str(out_dir), "synthetic": synthetic, "counts": counts}
    finally:
        if own:
            db.close()
