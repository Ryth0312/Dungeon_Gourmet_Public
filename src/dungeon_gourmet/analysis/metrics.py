"""Offline metrics over a recorded study (plan 6.4, 7.3, 7.4, 9).

Every function here is a pure read of the study database (no model calls, no
writes), so every table and figure regenerates from saved data.

Scoring rules implemented here:

* **Run-level aggregation first.**  ``accuracy_by_run`` aggregates the fixed
  bank within one (world seed, condition) run at one scheduled checkpoint.
  With prediction repeats, repeats are averaged within a question first, then
  questions within the run.
* **Abstention is incorrect** (operational accuracy) and counted separately.
* **Infrastructure-missing is excluded.**  A non-final prediction record (the
  branch paused on transport/spend/counting problems) is never scored as an
  agent error; it is counted in ``n_missing`` and left out of the denominator.
* **The expected grid is explicit.**  ``prediction_table`` adds a
  ``no_record`` row for every scheduled cell (exploration run x scheduled
  checkpoint reached or terminal-substituted x stored-bank question x repeat,
  plus seed x question for the no-experience diagnostic) that has no stored
  record at all, so an interrupted or never-started branch is counted missing
  instead of silently vanishing from the denominator.
* **Empty subsets are NA.**  An empty stratum/coverage subset has accuracy
  ``None`` rendered ``"NA (n=0)"``, never 0.
* Exposure/coverage subsets are *diagnostics*; the fixed bank stays primary.
* Synthetic (mock/replay) studies are labelled from the manifest; their costs
  are offline accounting, never Luna spend.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Mapping, Sequence

from ..storage.db import StudyDB

#: Run kinds that are never exploration trajectories.
NON_EXPLORATION_KINDS = ("eval", "no_experience", "intervention", "intervention_prediction", "intervention_action")
PREFLIGHT_PROBE_RUN = "preflight-probe"
FILE_TOOL_NAMES = ("files_list", "files_read", "files_search", "files_write", "files_delete")
EVAL_PHASES = ("evaluation", "no_experience", "intervention_prediction")
PAUSE_STATUSES = ("paused_infrastructure", "paused_spend_cap", "paused_count_unavailable", "config_error")
NA = "NA (n=0)"


# --------------------------------------------------------------------------- basic access


def open_study_db(study_dir: str | Path) -> StudyDB:
    path = Path(study_dir) / "study.sqlite"
    if not path.exists():
        raise FileNotFoundError(f"{study_dir} has no study.sqlite")
    return StudyDB(path)


def load_manifest(db: StudyDB) -> dict[str, Any]:
    m = db.get_meta("manifest")
    if m is None:
        raise ValueError(f"{db.path} has no study manifest")
    return m


def study_config(db: StudyDB):
    from ..config import StudyFile

    return StudyFile.model_validate(load_manifest(db)["config"]["config"])


def is_synthetic(db: StudyDB) -> bool:
    m = db.get_meta("manifest") or {}
    return bool(m.get("synthetic", True))


def first_snapshot(db: StudyDB, run_id: str) -> dict | None:
    rows = db._q("SELECT snapshot_hash FROM snapshots WHERE run_id=? ORDER BY seq ASC LIMIT 1", (run_id,))
    return db.get_json(rows[0]["snapshot_hash"]) if rows else None


def latest_snapshot(db: StudyDB, run_id: str) -> dict | None:
    s = db.latest_snapshot(run_id)
    return s[1] if s else None


def effective_status(run_row: Mapping[str, Any], snap: Mapping[str, Any] | None) -> str:
    """A pause is recorded on the run row only (no snapshot is committed)."""
    if run_row.get("status") in PAUSE_STATUSES:
        return str(run_row["status"])
    if snap is not None:
        return str(snap.get("status"))
    return str(run_row.get("status"))


def exploration_runs(db: StudyDB) -> list[dict]:
    """Run rows of exploration trajectories (main/pilot/smoke/preflight exploration)."""
    out = []
    for r in db.list_runs():
        if r["kind"] in NON_EXPLORATION_KINDS or r["run_id"].startswith(PREFLIGHT_PROBE_RUN):
            continue
        first = first_snapshot(db, r["run_id"])
        if first is not None and first.get("phase") != "exploration":
            continue  # e.g. a preflight evaluation branch
        out.append(r)
    return out


def scheduled_seeds(manifest: Mapping[str, Any]) -> list[int]:
    """World seeds scheduled for the study kind: ``main_seeds`` for main,
    ``pilot_seeds`` for pilot/smoke, none otherwise (preflight)."""
    if not manifest:
        return []
    kind = manifest.get("study_kind")
    study = manifest["config"]["config"]["study"]
    if kind == "main":
        return [int(s) for s in study["main_seeds"]]
    if kind in ("pilot", "smoke"):
        return [int(s) for s in study["pilot_seeds"]]
    return []


def scheduled_checkpoints(manifest: Mapping[str, Any]) -> list[int]:
    """Scheduled evaluation checkpoints: ``checkpoints`` for main, ``pilot_checkpoints`` otherwise."""
    if not manifest:
        return []
    kind = manifest.get("study_kind")
    study = manifest["config"]["config"]["study"]
    if kind == "main":
        return sorted(int(s) for s in study["checkpoints"])
    if kind in ("pilot", "smoke"):
        return sorted(int(s) for s in study["pilot_checkpoints"])
    return []


def expected_run_ids(manifest: Mapping[str, Any]) -> list[tuple[str, int, str]]:
    """Scheduled (run_id, seed, condition) for the study kind (empty for preflight)."""
    from ..agent.study import main_run_id

    kind = manifest.get("study_kind")
    study = manifest["config"]["config"]["study"]
    return [(main_run_id(str(kind), s, c), s, c) for s in scheduled_seeds(manifest) for c in study["conditions"]]


def _blob_size(db: StudyDB, digest: str, cache: dict[str, int]) -> int:
    if digest not in cache:
        try:
            cache[digest] = len(db.get_blob(digest))
        except KeyError:
            cache[digest] = 0
    return cache[digest]


# --------------------------------------------------------------------------- run table


def _run_metrics(db: StudyDB, run: dict, blob_sizes: dict[str, int]) -> dict[str, Any]:
    rid = run["run_id"]
    snap = latest_snapshot(db, rid)
    events = db.tool_events(rid)
    row: dict[str, Any] = {
        "run_id": rid,
        "kind": run["kind"],
        "seed": run["seed"],
        "condition": run["condition"],
        "status": effective_status(run, snap),
        "status_detail": run.get("status_detail") or (snap or {}).get("status_detail"),
        "db_status": run["status"],
    }
    env = (snap or {}).get("env_state") or {}
    counters = (snap or {}).get("counters") or {}
    row.update(
        {
            "horizon": (snap or {}).get("horizon_step"),
            "env_steps": env.get("step"),
            "alive": (not env.get("dead")) if snap else None,
            "final_health": env.get("health"),
            "final_satiety": env.get("satiety"),
            "final_room": env.get("room"),
        }
    )
    moves = harmful = damage = repeated = rations = invalid = water = fuel = 0
    consumed_sigs: set[str] = set()
    distinct_meals = 0
    file_counts = {f"{t}_calls": 0 for t in FILE_TOOL_NAMES}
    file_ok = {f"{t}_ok": 0 for t in FILE_TOOL_NAMES}
    first_write_step = None
    overwrites = deletes = 0
    for ev in events:
        name = ev["tool_name"]
        if ev["is_env_action"]:
            if not ev["ok"]:
                invalid += 1
                continue
            pe = ev["public_event"] or {}
            po = ev["private_outcome"] or {}
            et = pe.get("event_type")
            if et == "move":
                moves += 1
            elif et == "process":
                wb, wa = pe.get("water_before"), pe.get("water_after")
                fb, fa = pe.get("fuel_before"), pe.get("fuel_after")
                if wb is not None and wa is not None:
                    water += max(0, wb - wa)
                if fb is not None and fa is not None:
                    fuel += max(0, fb - fa)
            elif et == "consume":
                if po.get("consumed_recipe") is None:
                    rations += 1
                else:
                    d = int(po.get("intrinsic_damage") or 0)
                    damage += d
                    if d > 0:
                        harmful += 1
                    sig = po.get("consumed_signature")
                    if sig is not None:
                        if sig in consumed_sigs:
                            repeated += 1
                        else:
                            consumed_sigs.add(sig)
                            distinct_meals += 1
        elif name in FILE_TOOL_NAMES:
            file_counts[f"{name}_calls"] += 1
            if ev["ok"]:
                file_ok[f"{name}_ok"] += 1
                if name == "files_write":
                    if first_write_step is None:
                        first_write_step = ev["env_step_before"]
                    if ev["result_meta"].get("created") is False:
                        overwrites += 1
                elif name == "files_delete":
                    deletes += 1
    row.update(
        {
            "new_rooms_entered": moves,
            "harmful_consumptions": harmful,
            "total_toxin_damage": damage,
            "distinct_consumed_recipes": distinct_meals,
            "repeated_consumed_recipes": repeated,
            "rations_eaten": rations,
            "invalid_env_actions": invalid,
            "water_used": water,
            "fuel_used": fuel,
            "model_requests": counters.get("model_requests"),
            "input_tokens": counters.get("input_tokens"),
            "output_tokens": counters.get("output_tokens"),
            "reasoning_tokens": counters.get("reasoning_tokens"),
            "incomplete_responses": counters.get("incomplete_responses"),
            "no_call_responses": counters.get("no_call_responses"),
            "tool_errors": counters.get("tool_errors"),
            "tool_calls": dict(sorted((counters.get("tool_calls") or {}).items())),
            **file_counts,
            **file_ok,
            "first_write_step": first_write_step,
            "overwrites": overwrites,
            "deletes": deletes,
        }
    )
    mem = (snap or {}).get("memory") or {}
    manifest = mem.get("manifest") or {}
    kind = mem.get("kind")
    sizes = [_blob_size(db, d, blob_sizes) for d in manifest.values()]
    row.update(
        {
            "memory_kind": kind,
            "memory_version": mem.get("version"),
            "workspace_files": len(manifest) if kind == "workspace" else 0,
            "workspace_bytes": sum(sizes) if kind == "workspace" else 0,
            "archive_records": len(manifest) if kind == "archive" else 0,
            "archive_bytes": sum(sizes) if kind == "archive" else 0,
        }
    )
    return row


def run_table(db: StudyDB) -> list[dict[str, Any]]:
    """One row per exploration run, plus a ``missing`` row per scheduled run never started."""
    blob_sizes: dict[str, int] = {}
    rows = [_run_metrics(db, r, blob_sizes) for r in exploration_runs(db)]
    have = {r["run_id"] for r in rows}
    manifest = db.get_meta("manifest") or {}
    if manifest:
        for rid, seed, cond in expected_run_ids(manifest):
            if rid not in have:
                rows.append({"run_id": rid, "kind": manifest.get("study_kind"), "seed": seed, "condition": cond,
                             "status": "missing", "status_detail": "scheduled run has no record in the study",
                             "db_status": None})
    rows.sort(key=lambda r: (r.get("seed") if r.get("seed") is not None else -1, str(r.get("condition")),
                             r["run_id"]))
    return rows


# --------------------------------------------------------------------------- predictions


_ANNOTATION_FIELDS = (
    "exact_outcome_seen",
    "recipe_constructed",
    "new_species",
    "prior_identifiable",
    "posterior_identifiable",
    "experience_identified",
    "support_in_current_context",
    "context_identifiable",
    "first_evidence_step",
    "last_evidence_step",
    "remaining_candidates",
    "usable_evidence",
    "ignored_evidence",
)

_SCORE_FIELDS = (
    "label_harmful",
    "submitted_harmful",
    "health_delta",
    "satiety_delta",
    "health_exact",
    "satiety_exact",
    "health_abs_error",
    "satiety_abs_error",
    "p_harmful",
    "p_harmful_valid",
    "brier",
    "inconsistent_label_probability",
)


def _stored_banks(db: StudyDB) -> dict[int, dict[str, Any]]:
    """Stored question banks by seed (raw records, so banks of older generators stay readable)."""
    out: dict[int, dict[str, Any]] = {}
    for rec in db.list_records("question_bank"):
        try:
            seed = int(rec["key"])
        except (TypeError, ValueError):
            continue
        data = rec["data"] if isinstance(rec["data"], dict) else {}
        out[seed] = {"questions": list(data.get("questions") or []), "bank_hash": data.get("bank_hash")}
    return out


def _bank_strata(db: StudyDB) -> dict[str, str]:
    out: dict[str, str] = {}
    for bank in _stored_banks(db).values():
        for q in bank["questions"]:
            out[q["question_id"]] = q["stratum"]
    return out


def _cell_key(kind: Any, seed: Any, condition: Any, scheduled_step: Any, question_id: Any, repeat: Any) -> tuple:
    return (str(kind), seed, str(condition), scheduled_step, str(question_id), int(repeat or 0))


def expected_prediction_cells(db: StudyDB, manifest: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Every prediction branch the protocol schedules, given what the study reached.

    * checkpoint cells: every scheduled exploration run that exists x every
      scheduled checkpoint it reached (``<run>:cpNNN``) or that a terminal
      snapshot substitutes for (terminal ``actual_step`` < scheduled step) x
      every question of the world's **stored** bank x every configured repeat;
    * no-experience cells: every scheduled seed with a stored bank x question.

    A checkpoint the run has not reached (paused or still running) schedules no
    cell; the paired analysis reports that world as excluded with the run
    status instead.  Branch ids follow ``evaluation.runner``.
    """
    manifest = manifest if manifest is not None else (db.get_meta("manifest") or {})
    if not manifest or manifest.get("study_kind") not in ("main", "pilot", "smoke"):
        return []
    cfg = manifest["config"]["config"]
    repeats = max(1, int((cfg.get("evaluation") or {}).get("prediction_repeats") or 1))
    steps = scheduled_checkpoints(manifest)
    banks = _stored_banks(db)
    cells: list[dict[str, Any]] = []

    def cell(**kw: Any) -> dict[str, Any]:
        return {"parent_run_id": None, "checkpoint_id": None, "terminal_substitute": False, "parent_alive": True,
                "repeat": 0, **kw}

    for seed in scheduled_seeds(manifest):
        bank = banks.get(seed)
        if bank is None:
            continue
        for q in bank["questions"]:
            cells.append(cell(kind="no_experience", branch_run_id=f"noexp/s{seed}/{q['question_id']}", seed=seed,
                              condition="no_experience", scheduled_step=0, actual_step=0,
                              question_id=q["question_id"], stratum=q.get("stratum"), bank_hash=bank["bank_hash"]))
    for run_id, seed, cond in expected_run_ids(manifest):
        bank = banks.get(seed)
        if bank is None or db.get_run(run_id) is None:
            continue
        for step in steps:
            cp, substitute = db.get_checkpoint(f"{run_id}:cp{step:03d}"), False
            if cp is None:
                term = db.get_checkpoint(f"{run_id}:terminal")
                if term is not None and int(term["actual_step"]) < step:
                    cp, substitute = term, True
            if cp is None:
                continue
            for q in bank["questions"]:
                for rep in range(repeats):
                    cells.append(cell(kind="checkpoint", branch_run_id=f"eval/{run_id}/cp{step:03d}/{q['question_id']}/r{rep}",
                                      parent_run_id=run_id, seed=seed, condition=cond, checkpoint_id=cp["checkpoint_id"],
                                      scheduled_step=step, actual_step=int(cp["actual_step"]),
                                      terminal_substitute=substitute, parent_alive=bool(cp["alive"]), repeat=rep,
                                      question_id=q["question_id"], stratum=q.get("stratum"),
                                      bank_hash=bank["bank_hash"]))
    return cells


def _no_record_row(db: StudyDB, cell: Mapping[str, Any]) -> dict[str, Any]:
    """A missing row for a scheduled cell without any stored prediction record."""
    from ..evaluation.eligibility import COVERAGE_SUBSETS

    branch = db.get_run(cell["branch_run_id"])
    if branch is None:
        branch_status, detail = None, "no prediction record; the branch never started"
    else:
        branch_status = effective_status(branch, latest_snapshot(db, cell["branch_run_id"]))
        detail = f"no prediction record; branch run status {branch_status}"
    row: dict[str, Any] = {
        **{k: cell.get(k) for k in ("branch_run_id", "kind", "parent_run_id", "seed", "condition", "checkpoint_id",
                                    "scheduled_step", "actual_step", "terminal_substitute", "parent_alive", "repeat",
                                    "question_id", "stratum")},
        "status": "no_record",
        "status_detail": detail,
        "branch_status": branch_status,
        "has_record": False,
        "final": False,
        "missing": True,
        "primary_correct": None,
        "abstained": None,
        **{k: None for k in _SCORE_FIELDS},
        "latency_s": None,
        "wall_s": None,
        "provider_latency_s": None,
        "resumed_after_pause": None,
        "model_requests": None,
        "input_tokens": None,
        "output_tokens": None,
        "reasoning_tokens": None,
        "tool_calls_total": None,
        "tool_calls": {},
        "tool_errors": None,
        "adapter": None,
        "bank_hash": cell.get("bank_hash"),
        "annotations": None,
    }
    for f in _ANNOTATION_FIELDS:
        row[f"ann_{f}"] = None
    for s in COVERAGE_SUBSETS:
        row[f"cov_{s}"] = None
    return row


def coverage_flags(annotations: Mapping[str, Any] | None) -> dict[str, bool] | None:
    """Coverage-subset membership via ``evaluation.eligibility.coverage_subset``."""
    if not annotations:
        return None
    from ..evaluation.eligibility import Annotations, coverage_subset

    return coverage_subset(Annotations.model_validate(dict(annotations)))


def prediction_table(db: StudyDB) -> list[dict[str, Any]]:
    """One flat row per stored prediction record (checkpoint and no-experience
    branches), plus one ``no_record`` missing row per scheduled cell that has no
    stored record (``expected_prediction_cells``)."""
    from ..evaluation.eligibility import COVERAGE_SUBSETS

    strata = _bank_strata(db)
    rows = []
    for rec in db.list_records("prediction"):
        d = rec["data"]
        final = bool(d.get("final"))
        ann = d.get("annotations")
        qid = d.get("question_id")
        if qid is None:  # a paused record stores only meta; the id is in the branch id
            parts = str(d.get("branch_run_id", rec["key"])).split("/")
            qid = next((p for p in parts if p.startswith("q") and len(p) == 11), None)
        tc = d.get("tool_calls") or {}
        row: dict[str, Any] = {
            "branch_run_id": d.get("branch_run_id", rec["key"]),
            "kind": d.get("kind"),
            "parent_run_id": d.get("parent_run_id"),
            "seed": d.get("seed"),
            "condition": d.get("condition"),
            "checkpoint_id": d.get("checkpoint_id"),
            "scheduled_step": d.get("scheduled_step"),
            "actual_step": d.get("actual_step"),
            "terminal_substitute": d.get("terminal_substitute"),
            "parent_alive": d.get("parent_alive"),
            "repeat": d.get("repeat"),
            "question_id": qid,
            "stratum": d.get("stratum") or strata.get(qid or ""),
            "status": d.get("status"),
            "status_detail": d.get("status_detail"),
            "branch_status": d.get("status"),
            "has_record": True,
            "final": final,
            "missing": not final,
            "primary_correct": bool(d.get("score_primary_correct")) if final else None,
            "abstained": bool(d.get("score_abstained")) if final else None,
            **{k: d.get(f"score_{k}") for k in _SCORE_FIELDS},
            "latency_s": d.get("latency_s"),
            "wall_s": d.get("wall_s"),
            "provider_latency_s": d.get("provider_latency_s"),
            "resumed_after_pause": d.get("resumed_after_pause"),
            "model_requests": d.get("model_requests"),
            "input_tokens": d.get("input_tokens"),
            "output_tokens": d.get("output_tokens"),
            "reasoning_tokens": d.get("reasoning_tokens"),
            "tool_calls_total": sum(tc.values()) if tc else (0 if final else None),
            "tool_calls": dict(sorted(tc.items())),
            "tool_errors": d.get("tool_errors"),
            "adapter": d.get("adapter"),
            "bank_hash": d.get("bank_hash"),
            "annotations": ann,
        }
        for f in _ANNOTATION_FIELDS:
            row[f"ann_{f}"] = ann.get(f) if ann else None
        flags = coverage_flags(ann)
        for s in COVERAGE_SUBSETS:
            row[f"cov_{s}"] = flags[s] if flags else None
        rows.append(row)
    have = {_cell_key(r["kind"], r["seed"], r["condition"], r["scheduled_step"], r["question_id"], r["repeat"])
            for r in rows}
    for cell in expected_prediction_cells(db):
        key = _cell_key(cell["kind"], cell["seed"], cell["condition"], cell["scheduled_step"], cell["question_id"],
                        cell["repeat"])
        if key not in have:
            rows.append(_no_record_row(db, cell))
            have.add(key)
    rows.sort(key=lambda r: (str(r["kind"]), r["seed"] if r["seed"] is not None else -1, str(r["condition"]),
                             r["scheduled_step"] if r["scheduled_step"] is not None else -1,
                             str(r["question_id"]), r["repeat"] if r["repeat"] is not None else 0))
    return rows


# --------------------------------------------------------------------------- formatting


def fmt_acc(n_correct: int, n: int) -> str:
    """``k/n (0.xxx)`` with its denominator, or ``NA (n=0)``."""
    if not n:
        return NA
    return f"{n_correct}/{n} ({n_correct / n:.3f})"


def fmt_num(x: Any, digits: int = 3) -> str:
    if x is None:
        return "NA"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if math.isnan(x):
            return "NA"
        return f"{x:.{digits}f}"
    return str(x)


def describe(values: Iterable[Any]) -> dict[str, Any]:
    """n / mean / median / p90 / min / max of the non-missing numeric values."""
    xs = sorted(float(v) for v in values if v is not None and not isinstance(v, bool))
    if not xs:
        return {"n": 0, "mean": None, "median": None, "p90": None, "min": None, "max": None}
    k = (len(xs) - 1) * 0.9
    lo, hi = math.floor(k), math.ceil(k)
    p90 = xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
    return {"n": len(xs), "mean": mean(xs), "median": median(xs), "p90": p90, "min": xs[0], "max": xs[-1]}


# --------------------------------------------------------------------------- accuracy


def _checkpoint_rows(pred_rows: Iterable[Mapping], checkpoint: int | None, kind: str = "checkpoint") -> list[Mapping]:
    return [r for r in pred_rows if r.get("kind") == kind and (checkpoint is None or r.get("scheduled_step") == checkpoint)]


def _aggregate(rows: Sequence[Mapping]) -> dict[str, Any]:
    """Question-level means first (repeats), then the mean over questions."""
    by_q: dict[Any, list[bool]] = defaultdict(list)
    n_missing = n_abstained = 0
    for r in rows:
        if not r.get("final"):
            n_missing += 1
            continue
        if r.get("abstained"):
            n_abstained += 1
        by_q[r.get("question_id")].append(bool(r.get("primary_correct")))
    q_acc = [sum(v) / len(v) for v in by_q.values()]
    n_scored = sum(len(v) for v in by_q.values())
    n_correct = sum(sum(v) for v in by_q.values())
    return {
        "n_rows": len(rows),
        "n_questions": len({r.get("question_id") for r in rows}),
        "n_scored": n_scored,
        "n_correct": n_correct,
        "n_missing": n_missing,
        "n_abstained": n_abstained,
        "accuracy": (sum(q_acc) / len(q_acc)) if q_acc else None,
    }


def accuracy_by_run(pred_rows: Iterable[Mapping], checkpoint: int, *, kind: str = "checkpoint") -> list[dict[str, Any]]:
    """Fixed-bank primary-label accuracy per (seed, condition) at one scheduled checkpoint.

    Abstentions count as incorrect; non-final (infrastructure-missing) rows are
    excluded from the denominator and counted in ``n_missing``.
    """
    groups: dict[tuple, list[Mapping]] = defaultdict(list)
    for r in _checkpoint_rows(pred_rows, checkpoint, kind):
        groups[(r.get("seed"), r.get("condition"))].append(r)
    out = []
    for (seed, cond), rows in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        agg = _aggregate(rows)
        agg.update(
            {
                "seed": seed,
                "condition": cond,
                "scheduled_step": checkpoint,
                "actual_steps": sorted({r.get("actual_step") for r in rows if r.get("actual_step") is not None}),
                "terminal_substitute": any(bool(r.get("terminal_substitute")) for r in rows),
                "parent_alive": all(r.get("parent_alive") is not False for r in rows),
                "display": fmt_acc(agg["n_correct"], agg["n_scored"]),
            }
        )
        out.append(agg)
    return out


def checkpoint_steps(pred_rows: Iterable[Mapping]) -> list[int]:
    return sorted({int(r["scheduled_step"]) for r in pred_rows if r.get("kind") == "checkpoint"
                   and r.get("scheduled_step") is not None})


def accuracy_by_condition(pred_rows: Sequence[Mapping]) -> list[dict[str, Any]]:
    """Per (condition, checkpoint): mean/median of per-run accuracies plus pooled counts."""
    out = []
    for cp in checkpoint_steps(pred_rows):
        per_run = accuracy_by_run(pred_rows, cp)
        by_cond: dict[str, list[dict]] = defaultdict(list)
        for r in per_run:
            by_cond[str(r["condition"])].append(r)
        for cond, rs in sorted(by_cond.items()):
            accs = [r["accuracy"] for r in rs if r["accuracy"] is not None]
            n_scored = sum(r["n_scored"] for r in rs)
            n_correct = sum(r["n_correct"] for r in rs)
            out.append(
                {
                    "condition": cond,
                    "scheduled_step": cp,
                    "n_runs": len(rs),
                    "n_runs_scored": len(accs),
                    "mean_run_accuracy": mean(accs) if accs else None,
                    "median_run_accuracy": median(accs) if accs else None,
                    "n_scored": n_scored,
                    "n_correct": n_correct,
                    "n_missing": sum(r["n_missing"] for r in rs),
                    "n_abstained": sum(r["n_abstained"] for r in rs),
                    "pooled": fmt_acc(n_correct, n_scored),
                    "terminal_substitute_runs": sum(1 for r in rs if r["terminal_substitute"]),
                }
            )
    return out


def accuracy_by_stratum(pred_rows: Sequence[Mapping], checkpoint: int | None = None) -> list[dict[str, Any]]:
    """Per (condition, checkpoint, design stratum) with explicit denominators."""
    from ..evaluation.questions import STRATA

    rows = _checkpoint_rows(pred_rows, checkpoint)
    out = []
    keys = sorted({(str(r.get("condition")), r.get("scheduled_step")) for r in rows}, key=lambda k: (k[1], k[0]))
    for cond, cp in keys:
        for stratum in STRATA:
            sel = [r for r in rows if str(r.get("condition")) == cond and r.get("scheduled_step") == cp
                   and r.get("stratum") == stratum]
            per_run: dict[Any, list] = defaultdict(list)
            for r in sel:
                per_run[r.get("seed")].append(r)
            run_accs = [a["accuracy"] for a in (_aggregate(v) for v in per_run.values()) if a["accuracy"] is not None]
            agg = _aggregate(sel)
            out.append(
                {
                    "condition": cond,
                    "scheduled_step": cp,
                    "stratum": stratum,
                    "n_runs": len(per_run),
                    "n_scored": agg["n_scored"],
                    "n_correct": agg["n_correct"],
                    "n_missing": agg["n_missing"],
                    "n_abstained": agg["n_abstained"],
                    "pooled_accuracy": (agg["n_correct"] / agg["n_scored"]) if agg["n_scored"] else None,
                    "mean_run_accuracy": mean(run_accs) if run_accs else None,
                    "display": fmt_acc(agg["n_correct"], agg["n_scored"]),
                }
            )
    return out


def accuracy_by_coverage(
    pred_rows: Sequence[Mapping], checkpoint: int | None = None, *, kind: str = "checkpoint"
) -> list[dict[str, Any]]:
    """Coverage-subset accuracy (observed, supported_unseen, supported_transfer,
    unsupported, prior_identifiable) per (condition, checkpoint).

    ``denominator`` counts every row of the (condition, checkpoint) cell,
    including missing rows.  ``n_members`` is the number of annotated rows in
    the subset; a member that is not final (paused) counts in ``n_missing``.
    Rows without annotations (older paused records, ``no_record`` cells) have
    unknown membership: they stay in the denominator and are counted in
    ``n_unannotated`` (always missing), never silently dropped.  Accuracy is
    over the final (scored) members only.  Subsets are condition-specific and
    therefore descriptive.
    """
    from ..evaluation.eligibility import COVERAGE_SUBSETS

    rows = _checkpoint_rows(pred_rows, checkpoint, kind)
    out = []
    keys = sorted({(str(r.get("condition")), r.get("scheduled_step")) for r in rows}, key=lambda k: (k[1], k[0]))
    for cond, cp in keys:
        sel = [r for r in rows if str(r.get("condition")) == cond and r.get("scheduled_step") == cp]
        unannotated = [r for r in sel if not r.get("annotations")]
        for subset in COVERAGE_SUBSETS:
            members = [r for r in sel if r.get("annotations") and r.get(f"cov_{subset}")]
            scored = [r for r in members if r.get("final")]
            n_correct = sum(1 for r in scored if r.get("primary_correct"))
            coverage = f"{len(members)}/{len(sel)}"
            if unannotated:
                coverage += f" (+{len(unannotated)} unannotated missing)"
            out.append(
                {
                    "condition": cond,
                    "scheduled_step": cp,
                    "subset": subset,
                    "n_members": len(members),
                    "denominator": len(sel),
                    "n_annotated": len(sel) - len(unannotated),
                    "n_unannotated": len(unannotated),
                    "n_scored": len(scored),
                    "n_correct": n_correct,
                    "n_missing": len(members) - len(scored),
                    "accuracy": (n_correct / len(scored)) if scored else None,
                    "display": fmt_acc(n_correct, len(scored)),
                    "coverage": coverage,
                }
            )
    return out


def no_experience_baseline(pred_rows: Sequence[Mapping]) -> list[dict[str, Any]]:
    """Per world: accuracy of the pre-learning diagnostic (not a fourth condition)."""
    rows = [r for r in pred_rows if r.get("kind") == "no_experience"]
    by_seed: dict[Any, list] = defaultdict(list)
    for r in rows:
        by_seed[r.get("seed")].append(r)
    out = []
    for seed, rs in sorted(by_seed.items(), key=lambda kv: kv[0]):
        agg = _aggregate(rs)
        agg.update({"seed": seed, "display": fmt_acc(agg["n_correct"], agg["n_scored"])})
        out.append(agg)
    return out


def numeric_accuracy(pred_rows: Sequence[Mapping], kind: str = "checkpoint") -> list[dict[str, Any]]:
    """Supplementary numerical-delta exactness and calibration per (condition, checkpoint)."""
    rows = [r for r in pred_rows if r.get("kind") == kind and r.get("final")]
    keys = sorted({(str(r.get("condition")), r.get("scheduled_step")) for r in rows}, key=lambda k: (k[1], k[0]))
    out = []
    for cond, cp in keys:
        sel = [r for r in rows if str(r.get("condition")) == cond and r.get("scheduled_step") == cp]
        answered = [r for r in sel if not r.get("abstained")]
        he = [r for r in answered if r.get("health_exact") is not None]
        se = [r for r in answered if r.get("satiety_exact") is not None]
        both = [r for r in answered if r.get("health_exact") is not None and r.get("satiety_exact") is not None]
        brier = [r["brier"] for r in answered if r.get("brier") is not None]
        out.append(
            {
                "condition": cond,
                "scheduled_step": cp,
                "n_answered": len(answered),
                "health_exact": fmt_acc(sum(1 for r in he if r["health_exact"]), len(he)),
                "satiety_exact": fmt_acc(sum(1 for r in se if r["satiety_exact"]), len(se)),
                "both_exact": fmt_acc(sum(1 for r in both if r["health_exact"] and r["satiety_exact"]), len(both)),
                "health_exact_rate": (sum(1 for r in he if r["health_exact"]) / len(he)) if he else None,
                "satiety_exact_rate": (sum(1 for r in se if r["satiety_exact"]) / len(se)) if se else None,
                "mean_health_abs_error": describe(r.get("health_abs_error") for r in he)["mean"],
                "mean_satiety_abs_error": describe(r.get("satiety_abs_error") for r in se)["mean"],
                "n_probability": len(brier),
                "brier": mean(brier) if brier else None,
                "inconsistent_label_probability": sum(1 for r in answered if r.get("inconsistent_label_probability")),
                "invalid_probability": sum(1 for r in answered if r.get("p_harmful_valid") is False),
            }
        )
    return out


def prediction_distributions(pred_rows: Sequence[Mapping]) -> list[dict[str, Any]]:
    """Latency, requests, tokens and tool calls per (kind, condition, checkpoint).

    Latency distributions (``latency_s``, ``wall_s``, ``provider_latency_s``)
    use final branches that were **not** resumed after an infrastructure pause:
    a resumed branch's timing covers only its last invocation (or, for the
    provider sum, spans the outage), so it is excluded and counted in
    ``n_resumed_excluded`` instead.  Request/token/tool-call counts use every
    final branch.
    """
    keys = sorted({(str(r.get("kind")), str(r.get("condition")), r.get("scheduled_step")) for r in pred_rows},
                  key=lambda k: (k[0], k[2] if k[2] is not None else -1, k[1]))
    out = []
    for kind, cond, cp in keys:
        sel = [r for r in pred_rows if str(r.get("kind")) == kind and str(r.get("condition")) == cond
               and r.get("scheduled_step") == cp and r.get("final")]
        timed = [r for r in sel if not r.get("resumed_after_pause")]
        out.append(
            {
                "kind": kind,
                "condition": cond,
                "scheduled_step": cp,
                "n_final": len(sel),
                "n_resumed_excluded": len(sel) - len(timed),
                "latency_s": describe(r.get("latency_s") for r in timed),
                "wall_s": describe(r.get("wall_s") for r in timed),
                "provider_latency_s": describe(r.get("provider_latency_s") for r in timed),
                "model_requests": describe(r.get("model_requests") for r in sel),
                "input_tokens": describe(r.get("input_tokens") for r in sel),
                "output_tokens": describe(r.get("output_tokens") for r in sel),
                "tool_calls": describe(r.get("tool_calls_total") for r in sel),
            }
        )
    return out


def exploration_summary(run_rows: Sequence[Mapping]) -> list[dict[str, Any]]:
    """Per condition: distributions of gameplay, usage and memory metrics over runs."""
    fields = ("env_steps", "new_rooms_entered", "harmful_consumptions", "total_toxin_damage",
              "repeated_consumed_recipes", "invalid_env_actions", "water_used", "fuel_used", "rations_eaten",
              "model_requests", "input_tokens", "output_tokens", "reasoning_tokens")
    rows = [r for r in run_rows if r.get("status") != "missing"]
    out = []
    for cond in sorted({str(r.get("condition")) for r in rows}):
        sel = [r for r in rows if str(r.get("condition")) == cond]
        entry: dict[str, Any] = {"condition": cond, "n_runs": len(sel),
                                 "alive": sum(1 for r in sel if r.get("alive"))}
        for f in fields:
            entry[f] = describe(r.get(f) for r in sel)
        out.append(entry)
    return out


def memory_summary(run_rows: Sequence[Mapping]) -> list[dict[str, Any]]:
    """Per condition: file-tool use, final storage and first voluntary write."""
    rows = [r for r in run_rows if r.get("status") != "missing"]
    out = []
    for cond in sorted({str(r.get("condition")) for r in rows}):
        sel = [r for r in rows if str(r.get("condition")) == cond]
        writers = [r for r in sel if r.get("files_write_ok")]
        entry: dict[str, Any] = {
            "condition": cond,
            "n_runs": len(sel),
            "runs_with_successful_write": len(writers),
            "first_write_step": describe(r.get("first_write_step") for r in writers),
        }
        for t in FILE_TOOL_NAMES:
            entry[f"{t}_calls"] = sum(int(r.get(f"{t}_calls") or 0) for r in sel)
            entry[f"{t}_ok"] = sum(int(r.get(f"{t}_ok") or 0) for r in sel)
        entry["overwrites"] = sum(int(r.get("overwrites") or 0) for r in sel)
        entry["deletes"] = sum(int(r.get("deletes") or 0) for r in sel)
        entry["workspace_files"] = describe(r.get("workspace_files") for r in sel)
        entry["workspace_bytes"] = describe(r.get("workspace_bytes") for r in sel)
        entry["archive_records"] = describe(r.get("archive_records") for r in sel)
        entry["archive_bytes"] = describe(r.get("archive_bytes") for r in sel)
        out.append(entry)
    return out


# --------------------------------------------------------------------------- spend and timing


def _usd(nano: int | None) -> str | None:
    if nano is None:
        return None
    return f"{Decimal(int(nano)) / Decimal(10**9):.6f}"


def spend_summary(db: StudyDB) -> dict[str, Any]:
    """Ledger totals from the attempts table (integer nano-USD; USD strings for display).

    ``retries`` counts physical attempts beyond the first for each logical
    request.  For a synthetic study every amount is offline accounting.
    """
    attempts = db.all_attempts()
    phases = {r["logical_id"]: (r["phase"], r["run_id"]) for r in db._q("SELECT logical_id, phase, run_id FROM requests")}
    per_logical: dict[str, int] = defaultdict(int)
    by_status: dict[str, dict[str, int]] = defaultdict(lambda: {"attempts": 0, "nanousd": 0})
    by_phase: dict[str, dict[str, int]] = defaultdict(lambda: {"attempts": 0, "charged_nanousd": 0})
    reconciled = unknown = reserved_open = 0
    released = 0
    errors: dict[str, int] = defaultdict(int)
    for a in attempts:
        per_logical[a["logical_id"]] += 1
        st = a["cost_status"]
        by_status[st]["attempts"] += 1
        if st == "reconciled":
            reconciled += int(a["cost_nanousd"] or 0)
            by_status[st]["nanousd"] += int(a["cost_nanousd"] or 0)
        elif st == "unknown":
            unknown += int(a["cost_nanousd"] or a["reserved_nanousd"] or 0)
            by_status[st]["nanousd"] += int(a["cost_nanousd"] or a["reserved_nanousd"] or 0)
        elif st == "released":
            released += 1
        elif st == "reserved":
            reserved_open += int(a["reserved_nanousd"] or 0)
            by_status[st]["nanousd"] += int(a["reserved_nanousd"] or 0)
        if a.get("status") not in (None, "ok"):
            errors[str(a["status"])] += 1
        phase = phases.get(a["logical_id"], ("unrecorded", None))[0]
        by_phase[phase]["attempts"] += 1
        if st in ("reconciled", "unknown"):
            by_phase[phase]["charged_nanousd"] += int(a["cost_nanousd"] or 0)
    ledger = db.ledger_status()
    pricing = db.get_meta("pricing") or {}
    return {
        "synthetic": is_synthetic(db),
        "price_model": pricing.get("model"),
        "price": pricing.get("price"),
        "reservation_nanousd": pricing.get("reservation_nanousd"),
        "cap_nanousd": ledger.get("cap_nanousd"),
        "cap_usd": _usd(ledger.get("cap_nanousd")),
        "attempts": len(attempts),
        "logical_requests_attempted": len(per_logical),
        "retries": sum(max(0, n - 1) for n in per_logical.values()),
        "reconciled_nanousd": reconciled,
        "unknown_nanousd": unknown,
        "reserved_open_nanousd": reserved_open,
        "released_attempts": released,
        "reconciled_usd": _usd(reconciled),
        "unknown_usd": _usd(unknown),
        "reserved_open_usd": _usd(reserved_open),
        "charged_upper_bound_usd": _usd(reconciled + unknown),
        "by_cost_status": {k: dict(v) for k, v in sorted(by_status.items())},
        "by_phase": {k: {**v, "charged_usd": _usd(v["charged_nanousd"])} for k, v in sorted(by_phase.items())},
        "attempt_errors": dict(sorted(errors.items())),
        "ledger_status": ledger,
    }


def timing_summary(db: StudyDB) -> dict[str, Any]:
    """Provider attempt latency per phase and request wall-clock (created -> completed)."""
    phase_of = {r["logical_id"]: r["phase"] for r in db._q("SELECT logical_id, phase FROM requests")}
    lat: dict[str, list[float]] = defaultdict(list)
    for a in db.all_attempts():
        if a.get("latency_s") is not None:
            lat[phase_of.get(a["logical_id"], "unrecorded")].append(float(a["latency_s"]))
    wall: dict[str, list[float]] = defaultdict(list)
    first = last = None
    for r in db._q("SELECT phase, created_at, completed_at FROM requests"):
        if r["completed_at"] is not None:
            wall[r["phase"]].append(float(r["completed_at"]) - float(r["created_at"]))
        first = r["created_at"] if first is None else min(first, r["created_at"])
        if r["completed_at"] is not None:
            last = r["completed_at"] if last is None else max(last, r["completed_at"])
    return {
        "provider_latency_s": {k: describe(v) for k, v in sorted(lat.items())},
        "request_wall_s": {k: describe(v) for k, v in sorted(wall.items())},
        "collection_span_s": (last - first) if (first is not None and last is not None) else None,
    }


def models_seen(db: StudyDB) -> dict[str, Any]:
    """Requested model(s) in payload params and actual models reported per attempt."""
    actual: dict[str, int] = defaultdict(int)
    for a in db.all_attempts():
        if a.get("actual_model"):
            actual[str(a["actual_model"])] += 1
    requested: dict[str, int] = defaultdict(int)
    for r in db._q("SELECT payload_blob FROM requests"):
        try:
            req = db.get_json(r["payload_blob"])
            requested[str(req.get("params", {}).get("model"))] += 1
        except KeyError:
            requested["<missing payload>"] += 1
    return {"requested": dict(sorted(requested.items())), "actual": dict(sorted(actual.items()))}


def failures_summary(db: StudyDB, run_rows: Sequence[Mapping], pred_rows: Sequence[Mapping]) -> dict[str, Any]:
    paused_runs = [r for r in run_rows if str(r.get("status")).startswith("paused") or r.get("status") == "config_error"]
    missing_runs = [r for r in run_rows if r.get("status") == "missing"]
    not_final = [r for r in pred_rows if not r.get("final")]
    abstained = [r for r in pred_rows if r.get("final") and r.get("abstained")]
    pending = db._q("SELECT logical_id, run_id FROM requests WHERE status != 'completed'")
    recoveries = db.list_records("recovery")
    return {
        "paused_runs": [{"run_id": r["run_id"], "status": r["status"], "detail": r.get("status_detail")} for r in paused_runs],
        "missing_runs": [r["run_id"] for r in missing_runs],
        "early_terminations": [
            {"run_id": r["run_id"], "status": r["status"], "env_steps": r.get("env_steps"), "detail": r.get("status_detail")}
            for r in run_rows
            if r.get("status") not in ("horizon", "missing", "running") and r not in paused_runs
        ],
        "missing_predictions": [
            {"branch_run_id": r["branch_run_id"], "status": r["status"], "detail": r.get("status_detail")} for r in not_final
        ],
        "missing_predictions_by_status": dict(sorted(Counter(str(r.get("status")) for r in not_final).items())),
        "abstentions": len(abstained),
        "terminal_substitute_predictions": sum(1 for r in pred_rows if r.get("terminal_substitute")),
        "pending_requests": [dict(r) for r in pending],
        "recovery_records": [r["data"] for r in recoveries],
    }


def coding_summary(study_dir: str | Path | None, db: StudyDB | None = None) -> dict[str, Any] | None:
    """Status of the human memory-coding export, checked against the current study.

    ``coding_status_at_export`` is what ``export.json`` recorded.  ``coding_status`` is the live status:
    ``stale`` when the study's non-empty/empty snapshot counts no longer match the export (re-export
    needed), otherwise the result of ``agreement()`` on the current forms when they exist, otherwise the
    exported status.  The not-applicable wording is used only while the live status is still not applicable.
    """
    if study_dir is None:
        return None
    d = Path(study_dir) / "coding"
    p = d / "export.json"
    if not p.exists():
        return None
    try:
        exp = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"coding_status": f"unreadable export.json: {exc}"}
    out = {k: exp.get(k) for k in ("population_nonempty", "empty_snapshots_excluded", "sample_size", "agreement")}
    out["coding_status_at_export"] = exp.get("coding_status")
    live = exp.get("coding_status")
    if db is not None:
        from ..interventions.coding import _population, agreement

        pop, empty = _population(db)
        if len(pop) != (exp.get("population_nonempty") or 0) or empty != exp.get("empty_snapshots_excluded"):
            live = "stale: export.json predates the current snapshots; re-run `dg coding export`"
        elif (d / "coder_A.csv").exists() and (d / "coder_B.csv").exists():
            try:
                res = agreement(d / "coder_A.csv", d / "coder_B.csv")
            except Exception as exc:  # noqa: BLE001 - an unreadable form (encoding, CSV) must not break the report
                live = f"unreadable coding form ({type(exc).__name__}); save coder_A.csv/coder_B.csv as UTF-8 CSV"
            else:
                live = res.get("status")
                if res.get("status") == "complete":
                    out["agreement"] = {c: v.get("kappa") for c, v in (res.get("categories") or {}).items()}
    out["coding_status"] = live
    return out


def interventions_summary(db: StudyDB, study_dir: str | Path | None = None) -> dict[str, Any]:
    """Audit status of intervention targets and recorded intervention branches.

    Reads ``<study_dir>/intervention_manifest.json`` when present (targets with
    an audit status) and records of kind ``intervention``.  Only ``audited``
    targets belong to the confirmed causal analysis; unaudited semantic edits
    stay outside it.
    """
    status_counts: dict[str, int] = defaultdict(int)
    targets: list[dict] = []
    state: dict[str, Any] | None = None
    manifest_path = Path(study_dir) / "intervention_manifest.json" if study_dir is not None else None
    manifest_present = bool(manifest_path and manifest_path.exists())
    if manifest_present:
        try:
            man = json.loads(manifest_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
        except (OSError, json.JSONDecodeError) as exc:
            man = {"_error": str(exc)}
        raw_targets = man.get("targets", []) if isinstance(man, dict) else []
        for t in raw_targets if isinstance(raw_targets, list) else []:
            if not isinstance(t, dict):
                continue
            audit = t.get("audit_status")
            if audit is None and isinstance(t.get("audit"), dict):
                audit = t["audit"].get("status")
            if audit is None and isinstance(t.get("audit"), str):
                audit = t["audit"]
            audit = str(audit or "unaudited")
            status_counts[audit] += 1
            targets.append({"target_id": t.get("target_id"), "audit_status": audit, "run_id": t.get("run_id"),
                            "checkpoint_id": t.get("checkpoint_id")})
        if isinstance(man, dict) and "_error" not in man:
            from ..interventions.manifests import review_state
            from ..interventions.runner import records_for_manifest, summary_effect

            state = review_state(man)
            if not str(state["status"]).startswith(("invalid_manifest", "not_applicable")):
                # the effect line must agree with intervention_summary.json for the same manifest and records
                state = {**state, "effect": summary_effect(man, [d for _, d in records_for_manifest(db, man)])}
    records = db.list_records("intervention")
    by_variant: dict[str, int] = defaultdict(int)
    by_kind: dict[str, int] = defaultdict(int)
    by_inclusion: dict[str, int] = defaultdict(int)
    for r in records:
        d = r["data"] if isinstance(r["data"], dict) else {}
        by_variant[str(d.get("variant"))] += 1
        by_kind[str(d.get("kind"))] += 1
        by_inclusion[str(d.get("included_as") or d.get("audit_status") or "unknown")] += 1
    return {
        "manifest_present": manifest_present,
        "review_state": state,
        "targets": targets,
        "audit_status_counts": dict(sorted(status_counts.items())),
        "records": len(records),
        "records_by_variant": dict(sorted(by_variant.items())),
        "records_by_kind": dict(sorted(by_kind.items())),
        "records_by_inclusion": dict(sorted(by_inclusion.items())),
    }
