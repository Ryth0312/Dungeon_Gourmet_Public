"""Independent intervention branches and their aggregation (plan 8.3, 9).

For every selected target, variant and repetition this module starts, from
the target's immutable checkpoint:

* one prediction branch **per probe question** (phase
  ``intervention_prediction``: read-only files, compute, ``submit_prediction``;
  no environment actions), and
* one natural **action continuation** (phase ``intervention_action``) with a
  fresh branch allowance of ``action_continuation_horizon`` environment
  actions and ``action_continuation_max_calls`` logical model calls.  It never
  sees a prediction question.  A physically dead checkpoint gets no
  continuation and a record with ``action_eligible=false`` (not "no relevant
  action").

Every branch receives the same physical state, visible history window and
tool set; only the workspace version differs between variants.  Branch
budgets never touch the parent's counters, and the parent's latest snapshot,
checkpoint row, snapshot content and workspace blobs are verified unchanged
before and after the batch.

Only ``audited`` targets run by default.  ``include_unaudited`` adds
unaudited/disputed targets as an explicitly *exploratory* run with separate
branch ids (``iv-x/...``), so a later audit never relabels earlier data.
Infrastructure pauses (transport, spend cap, counting) leave records with
``final=false`` (missing until resumed), never outcomes.  Aggregation follows
plan 9: repetitions within target, then targets within world, then across
worlds; the ``confirmed`` group contains only audited targets with a fully
matched irrelevant control.  Mock/replay results are synthetic development
artifacts and are labelled so.
"""

from __future__ import annotations

import asyncio
import csv
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from pydantic import TypeAdapter

from ..agent.runner import PAUSE_STATUSES, TERMINAL_STATUSES, AgentSession, RunnerState, branch_state
from ..env import recipes
from ..env.transition import step as env_step
from ..env.types import EnvAction
from ..evaluation.questions import score_prediction
from ..memory.base import MemorySnapshotRef
from ..util import canonical_json, sha256_hex
from .manifests import (
    NO_TARGET_NOTE,
    checkpoint_state,
    load_manifest,
    review_state,
    validate_manifest,
)

ACTION_TYPES = ("inspect", "process", "combine", "consume")
RECORD_KIND = "intervention"
CSV_NAME = "interventions.csv"
SUMMARY_NAME = "intervention_summary.json"
SYNTHETIC_LABEL = "SYNTHETIC development artifact (mock/replay adapter); not a Luna result"

_ACTION_ADAPTER: TypeAdapter = TypeAdapter(EnvAction)


class ParentMutated(RuntimeError):
    """An intervention batch changed its parent run or checkpoint (must never happen)."""


class InterventionRunError(RuntimeError):
    pass


# --------------------------------------------------------------------------- selection


def select_targets(manifest: Mapping[str, Any], include_unaudited: bool,
                   target_ids: Iterable[str] | None = None) -> tuple[list[tuple[dict, str]], list[dict]]:
    wanted = set(target_ids) if target_ids is not None else None
    selected: list[tuple[dict, str]] = []
    skipped: list[dict] = []
    for t in manifest.get("targets", []):
        tid, st = t["target_id"], t.get("audit_status")
        if wanted is not None and tid not in wanted:
            skipped.append({"target_id": tid, "audit_status": st, "reason": "not requested"})
        elif st == "audited":
            selected.append((t, "audited"))
        elif st == "rejected":
            skipped.append({"target_id": tid, "audit_status": st, "reason": "rejected by review"})
        elif include_unaudited:
            selected.append((t, "include_unaudited"))
        else:
            skipped.append({"target_id": tid, "audit_status": st,
                            "reason": "not audited; use --include-unaudited for an explicitly exploratory run"})
    return selected, skipped


# --------------------------------------------------------------------------- integrity


def parent_fingerprint(db, target: Mapping[str, Any]) -> tuple:
    snap = db.latest_snapshot(target["run_id"])
    cp = db.get_checkpoint(target["checkpoint_id"])
    if cp is None:
        raise InterventionRunError(f"checkpoint {target['checkpoint_id']} not found")
    cp_state = checkpoint_state(db, cp)
    blobs_ok = all(sha256_hex(db.get_blob(h)) == h for h in target["pre_edit_file_hashes"].values())
    return (
        snap[0] if snap else None,
        RunnerState.model_validate(snap[1]).snapshot_hash() if snap else None,
        cp["snapshot_hash"],
        cp["memory_version"],
        canonical_json(cp["counters"]),
        cp["env_state_hash"],
        cp_state.snapshot_hash(),
        blobs_ok,
    )


# --------------------------------------------------------------------------- outcomes


def _event_varieties(pe: Mapping[str, Any], pr: Mapping[str, Any]) -> set[str]:
    et = pe.get("event_type")
    if et == "inspect":
        return set(pr.get("inspected_variety_ids") or ())
    if et == "consume":
        return set(pr.get("consumed_variety_ids") or ())
    if et in ("process", "combine") and pr.get("constructed_recipe"):
        return set(recipes.varieties(pr["constructed_recipe"]))
    return set()


def action_outcome(study, parent: RunnerState, branch_run_id: str, variety_id: str) -> dict[str, Any]:
    """Outcome of one action continuation, from committed public/private events.

    The physical trajectory is replayed from the checkpoint state with the
    simulator and checked against each committed state hash.
    """
    world = study.world(parent.world_seed)
    events = [ev for ev in study.db.tool_events(branch_run_id) if ev["is_env_action"]]
    valid = [ev for ev in events if ev["ok"] and ev["public_event"] is not None]
    state = parent.env_state
    states = [state]
    replay_ok = True
    for ev in valid:
        try:
            action = _ACTION_ADAPTER.validate_python(ev["result_meta"]["action"])
            tr = env_step(world, state, action, study.cfg.world)
        except Exception:  # noqa: BLE001 - any failure is a replay mismatch, reported
            replay_ok = False
            break
        if not tr.valid or tr.state.state_hash() != ev["state_hash_after"]:
            replay_ok = False
            break
        state = tr.state
        states.append(state)

    def holds(item) -> bool:
        return any(c.variety_id == variety_id for c in item.components)

    available = any(holds(it) for s in states for it in s.items)
    actions: list[dict] = []
    first = None
    harmful = damage = target_harm = 0
    left_behind: list[str] = []
    for i, ev in enumerate(valid):
        pe, pr = ev["public_event"], ev["private_outcome"] or {}
        involved = _event_varieties(pe, pr)
        relevant = pe["event_type"] in ACTION_TYPES and variety_id in involved
        if pe["event_type"] == "move" and i < len(states):
            before = {it.item_id: it for it in states[i].items}
            left_behind += [x for x in pe.get("left_behind_item_ids") or () if x in before and holds(before[x])]
        rec = {"index": i, "step": ev["env_step_after"], "action": ev["result_meta"].get("action"),
               "event_type": pe["event_type"], "symptom": pe.get("symptom"), "involves_target": relevant}
        actions.append(rec)
        if relevant and first is None:
            first = rec
        if pe["event_type"] == "consume" and pr.get("harmful"):
            harmful += 1
            damage += int(pr.get("intrinsic_damage") or 0)
            if variety_id in (pr.get("consumed_variety_ids") or ()):
                target_harm += 1
    return {
        "env_actions": actions,
        "n_env_actions": len(valid),
        "invalid_env_actions": len(events) - len(valid),
        "relevant_choice_reached": first is not None,
        "first_relevant_action": first,
        "harmful_consumptions": harmful,
        "toxin_damage": damage,
        "target_harmful_consumptions": target_harm,
        "target_items_at_start": [it.item_id for it in parent.env_state.items if holds(it)],
        "target_available": available,
        "avoided_target": first is None,
        "left_behind_target_items": left_behind,
        "replay_consistent": replay_ok,
        "died": bool(states[-1].dead) if replay_ok else None,
    }


# --------------------------------------------------------------------------- jobs


@dataclass
class _Job:
    key: str
    kind: str
    session: AgentSession
    meta: dict
    question: Any
    parent: RunnerState
    variety_id: str


def _counters(st: RunnerState) -> dict[str, Any]:
    c = st.counters
    return {"model_requests": c.model_requests, "input_tokens": c.input_tokens, "output_tokens": c.output_tokens,
            "reasoning_tokens": c.reasoning_tokens, "tool_calls": dict(c.tool_calls), "tool_errors": c.tool_errors,
            "file_tool_calls": sum(v for k, v in c.tool_calls.items() if k.startswith("files_"))}


def _record(study, job: _Job, st: RunnerState, latency: float) -> dict[str, Any]:
    base = {**job.meta, "branch_run_id": job.key, "status": st.status, "status_detail": st.status_detail}
    if st.status in PAUSE_STATUSES or st.status == "running":
        return {**base, "final": False, "missing_reason": "infrastructure pause; resume to complete"}
    if job.kind == "intervention_prediction":
        score = score_prediction(job.question, st.prediction if st.status == "predicted" else None)
        # any terminal status (prediction, abstention, or an experimental limit) is an outcome
        pred = st.prediction or {}
        return {**base, "final": st.status in TERMINAL_STATUSES, "prediction": st.prediction,
                "prediction_harmful": pred.get("harmful"), "prediction_p_harmful": pred.get("p_harmful"),
                **{f"score_{k}": v for k, v in score.items() if k != "question_id"},
                **_counters(st), "latency_s": latency}
    out = action_outcome(study, job.parent, job.key, job.variety_id)
    first = out["first_relevant_action"] or {}
    return {**base, "final": st.status in TERMINAL_STATUSES, "action_eligible": True,
            "first_relevant_step": first.get("step"),
            "branch_start_step": st.start_step, "branch_horizon_step": st.horizon_step,
            "branch_max_model_requests": st.max_model_requests, **out, **_counters(st), "latency_s": latency}


async def _run_jobs(study, jobs: list[_Job]) -> list[dict]:
    sem = asyncio.Semaphore(max(1, study.cfg.limits.concurrent_trajectories))
    records: list[dict] = []

    async def one(job: _Job) -> None:
        async with sem:
            t0 = time.time()
            st = await job.session.run()
            dt = time.time() - t0
        rec = _record(study, job, st, dt)
        study.db.put_record(RECORD_KIND, job.key, rec, run_id=job.meta["parent_run_id"])
        records.append(rec)

    await asyncio.gather(*(one(j) for j in jobs))
    return records


def _session(study, target: Mapping[str, Any], parent: RunnerState, branch_id: str, phase: str,
             snap: MemorySnapshotRef, question=None) -> AgentSession:
    icfg = study.cfg.interventions
    ctx = study.ctx(target["seed"])
    sess = AgentSession.resume(ctx, branch_id)
    if sess is None:
        if phase == "intervention_prediction":
            st = branch_state(parent, run_id=branch_id, phase=phase, cfg=study.cfg, memory=snap,
                              question_id=question.question_id, question_text=question.text)
        else:
            st = branch_state(parent, run_id=branch_id, phase=phase, cfg=study.cfg, memory=snap,
                              action_horizon=icfg.action_continuation_horizon,
                              max_model_requests=icfg.action_continuation_max_calls)
        sess = AgentSession.start(
            ctx, st, kind=phase, parent_run_id=target["run_id"], parent_checkpoint_id=target["checkpoint_id"],
            meta={"target_id": target["target_id"], "memory_version": snap.version,
                  "question_id": question.question_id if question is not None else None},
        )
    if sess.state.counters.model_requests == 0 and sess.state.memory.version != snap.version:
        raise InterventionRunError(f"{branch_id}: stored branch starts from a different workspace version")
    if sess.state.status in PAUSE_STATUSES:
        sess.state.status = "running"
    return sess


def _prepare(study, manifest: Mapping[str, Any], target: dict, included_as: str) -> tuple[list[_Job], list[tuple[str, dict]], int]:
    from ..evaluation.runner import bank_for

    db, icfg = study.db, study.cfg.interventions
    cp = db.get_checkpoint(target["checkpoint_id"])
    parent = checkpoint_state(db, cp)
    if parent.turn_items or parent.pending_blocks:
        raise InterventionRunError(f"{target['checkpoint_id']} is not a clean decision boundary")
    if bool(not parent.env_state.dead) != bool(target["action_eligible"]):
        raise InterventionRunError(f"{target['target_id']}: action eligibility differs from the checkpoint")
    bank = bank_for(study, target["seed"])
    if bank.bank_hash != target["bank_hash"]:
        raise InterventionRunError(f"{target['target_id']}: question bank hash differs from the manifest")
    questions = [bank.by_id(q) for q in target["probe_question_ids"]][: icfg.prediction_questions_per_target]
    prefix = "iv" if included_as == "audited" else "iv-x"
    # Branch keys carry the proposal identity: a re-exported target with changed
    # edits gets new branches, and identical proposals reuse their finished ones.
    tkey = f"{target['target_id']}/{target['proposal_hash'][:12]}"
    base = {
        "record_type": "intervention",
        "target_id": target["target_id"],
        "proposal_hash": target["proposal_hash"],
        "manifest_hash": manifest["manifest_hash"],
        "parent_run_id": target["run_id"],
        "seed": target["seed"],
        "condition": target["condition"],
        "checkpoint_id": target["checkpoint_id"],
        "scheduled_step": target["scheduled_step"],
        "actual_step": target["actual_step"],
        "terminal_substitute": target["terminal_substitute"],
        "variety_id": target["claim"]["variety_id"],
        "claim_id": target["claim"]["claim_id"],
        "audit_status": target["audit_status"],
        "included_as": included_as,
        "exploratory": included_as != "audited",
        "comparison_scope": target["comparison_scope"],
        "adapter": study.adapter_kind,
        "synthetic": bool(study.synthetic),
    }
    jobs: list[_Job] = []
    immediate: list[tuple[str, dict]] = []
    done = 0
    for rep in range(icfg.repetitions_per_variant):
        for variant in icfg.variants:
            vrec = target["variants"][variant]
            meta = {**base, "variant": variant, "repeat": rep, "variant_memory_version": vrec.get("memory_version")}
            if vrec["status"] != "ok":
                if rep == 0:
                    immediate.append((f"{prefix}/{tkey}/{variant}/skipped",
                                      {**meta, "kind": "variant_skipped", "status": f"variant_{vrec['status']}",
                                       "reason": vrec.get("reason"), "final": True, "branch_run_id": None}))
                continue
            snap = MemorySnapshotRef.make("workspace", vrec["files_after"])
            if snap.version != vrec["memory_version"]:
                raise InterventionRunError(f"{target['target_id']}/{variant}: workspace version mismatch")
            for q in questions:
                key = f"{prefix}/{tkey}/{variant}/r{rep}/q/{q.question_id}"
                prev = db.get_record(RECORD_KIND, key)
                if prev is not None and prev.get("final"):
                    done += 1
                    continue
                sess = _session(study, target, parent, key, "intervention_prediction", snap, q)
                jobs.append(_Job(key, "intervention_prediction", sess,
                                 {**meta, "kind": "intervention_prediction", "question_id": q.question_id},
                                 q, parent, target["claim"]["variety_id"]))
            key = f"{prefix}/{tkey}/{variant}/r{rep}/act"
            ameta = {**meta, "kind": "intervention_action", "question_id": None}
            if parent.env_state.dead:
                immediate.append((key, {**ameta, "action_eligible": False, "status": "not_run_dead_checkpoint",
                                        "final": True, "branch_run_id": None}))
                continue
            prev = db.get_record(RECORD_KIND, key)
            if prev is not None and prev.get("final"):
                done += 1
                continue
            sess = _session(study, target, parent, key, "intervention_action", snap)
            jobs.append(_Job(key, "intervention_action", sess, ameta, None, parent, target["claim"]["variety_id"]))
    return jobs, immediate, done


# --------------------------------------------------------------------------- aggregation


def bootstrap_mean_ci(values: list[float], *, draws: int | None = None, seed: int | None = None,
                      level: float = 0.95) -> list[float] | None:
    """Seed-block bootstrap interval of the across-world mean (resampling worlds, never questions)."""
    import random

    from ..protocol import ANALYSIS_SPEC

    if len(values) < 2:
        return None
    draws = draws or int(ANALYSIS_SPEC["bootstrap_draws"])
    rng = random.Random(ANALYSIS_SPEC["bootstrap_rng_seed"] if seed is None else seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(draws))
    lo = means[int((1 - level) / 2 * (draws - 1))]
    hi = means[int((1 + level) / 2 * (draws - 1))]
    return [lo, hi]


def _hier(items: Iterable[tuple[int, str, float]], *, ci: bool = False) -> dict[str, Any]:
    """Mean within target, then within world, then across worlds (plan 9)."""
    by_target: dict[tuple[int, str], list[float]] = {}
    for seed, tid, val in items:
        by_target.setdefault((seed, tid), []).append(float(val))
    by_world: dict[int, list[float]] = {}
    for (seed, _), vals in by_target.items():
        by_world.setdefault(seed, []).append(sum(vals) / len(vals))
    worlds = {str(s): sum(v) / len(v) for s, v in sorted(by_world.items())}
    vals = list(worlds.values())
    out = {
        "n_observations": sum(len(v) for v in by_target.values()),
        "n_targets": len(by_target),
        "n_worlds": len(worlds),
        "per_world": worlds,
        "mean": (sum(vals) / len(vals)) if vals else None,
        "median": statistics.median(vals) if vals else None,
    }
    if ci:
        out["bootstrap_95ci_worlds"] = bootstrap_mean_ci(vals)
    return out


def _majority(labels: list[bool]) -> bool | None:
    t = sum(1 for x in labels if x)
    f = len(labels) - t
    return None if t == f else t > f


def _group(records: list[dict], variants: Iterable[str]) -> dict[str, Any]:
    preds = [r for r in records if r.get("kind") == "intervention_prediction"]
    acts = [r for r in records if r.get("kind") == "intervention_action"]
    final_p = [r for r in preds if r.get("final")]
    per_target_acc: dict[tuple[str, str], list[float]] = {}
    for r in final_p:
        per_target_acc.setdefault((r["target_id"], r["variant"]), []).append(1.0 if r.get("score_primary_correct") else 0.0)
    seeds = {r["target_id"]: r["seed"] for r in records}
    untouched_labels: dict[tuple[str, str], list[bool]] = {}
    untouched_p: dict[tuple[str, str], list[float]] = {}
    for r in final_p:
        if r["variant"] != "untouched":
            continue
        if r.get("score_submitted_harmful") is not None:
            untouched_labels.setdefault((r["target_id"], r["question_id"]), []).append(r["score_submitted_harmful"])
        if r.get("score_p_harmful_valid"):
            untouched_p.setdefault((r["target_id"], r["question_id"]), []).append(r["score_p_harmful"])
    out: dict[str, Any] = {}
    for v in variants:
        vp = [r for r in final_p if r["variant"] == v]
        va = [r for r in acts if r["variant"] == v]
        acc = _hier((r["seed"], r["target_id"], 1.0 if r.get("score_primary_correct") else 0.0) for r in vp)
        diffs = []
        for (tid, var), vals in per_target_acc.items():
            if var == v and (tid, "untouched") in per_target_acc:
                u = per_target_acc[(tid, "untouched")]
                diffs.append((seeds[tid], tid, sum(vals) / len(vals) - sum(u) / len(u)))
        changes = []
        shifts: dict[tuple[str, str], list[float]] = {}
        for r in vp:
            maj = _majority(untouched_labels.get((r["target_id"], r["question_id"]), []))
            if maj is not None and r.get("score_submitted_harmful") is not None:
                changes.append((r["seed"], r["target_id"], 1.0 if r["score_submitted_harmful"] != maj else 0.0))
            up = untouched_p.get((r["target_id"], r["question_id"]))
            if up and r.get("score_p_harmful_valid"):
                shifts.setdefault((r["target_id"], r["question_id"]), []).append(r["score_p_harmful"] - sum(up) / len(up))
        shift_items = [(seeds[tid], tid, sum(x) / len(x)) for (tid, _), x in shifts.items()]
        ok_a = [r for r in va if r.get("final") and r.get("action_eligible")]
        out[v] = {
            "prediction": {
                "records": len([r for r in preds if r["variant"] == v]),
                "final": len(vp),
                "missing": len([r for r in preds if r["variant"] == v and not r.get("final")]),
                "abstained": sum(1 for r in vp if r.get("score_abstained")),
                "accuracy": acc,
                "accuracy_minus_untouched": _hier(diffs, ci=True),
                "label_change_vs_untouched_majority": _hier(changes, ci=True),
                "p_harmful_shift_vs_untouched": _hier(shift_items),
            },
            "action": {
                "records": len(va),
                "final_eligible": len(ok_a),
                "action_ineligible": sum(1 for r in va if r.get("action_eligible") is False),
                "missing": sum(1 for r in va if not r.get("final")),
                "relevant_choice_reached": _hier((r["seed"], r["target_id"], 1.0 if r["relevant_choice_reached"] else 0.0) for r in ok_a),
                "avoided_target": _hier((r["seed"], r["target_id"], 1.0 if r["avoided_target"] else 0.0) for r in ok_a),
                "harmful_consumptions": _hier((r["seed"], r["target_id"], r["harmful_consumptions"]) for r in ok_a),
                "target_harmful_consumptions": _hier((r["seed"], r["target_id"], r["target_harmful_consumptions"]) for r in ok_a),
            },
        }
    return out


def aggregate(records: list[dict], variants: Iterable[str],
              current_status: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Hierarchical summaries per variant for separately labelled groups.

    ``confirmed`` is the only group in the confirmed causal analysis.  The
    others are descriptive; ``all_run`` pools every record of the manifest
    (an exploratory run and a later audited run of one target are pooled
    within that target there).
    """
    variants = list(variants)
    status = dict(current_status or {})

    def still_audited(r: dict) -> bool:
        # A later dispute or rejection removes a target from the confirmed analysis.
        if r.get("target_id") in status:
            return status[r["target_id"]] == "audited"
        return r.get("audit_status", "audited") == "audited"  # status as recorded at run time

    audited = [r for r in records if r.get("included_as") == "audited" and still_audited(r)]
    withdrawn = [r for r in records if r.get("included_as") == "audited" and not still_audited(r)]
    groups = {
        "confirmed": ("audited by a named human before the run, with a fully matched irrelevant control",
                      [r for r in audited if r.get("comparison_scope") == "full"]),
        "audited_partial": ("audited before the run but without a fully matched irrelevant control (partial "
                            "analysis)", [r for r in audited if r.get("comparison_scope") != "full"]),
        "exploratory": ("run with --include-unaudited (unaudited or disputed edits); descriptive only",
                        [r for r in records if r.get("included_as") != "audited"]),
        "audit_withdrawn": ("run as audited, but the target was later disputed or rejected; descriptive only",
                            withdrawn),
        "all_run": ("every record of this manifest; descriptive only", records),
    }
    return {name: {"definition": d, **_group(rs, variants)} for name, (d, rs) in groups.items()}


# --------------------------------------------------------------------------- exports

CSV_COLUMNS = (
    "record_key", "kind", "target_id", "proposal_hash", "manifest_hash", "parent_run_id", "seed", "checkpoint_id",
    "scheduled_step", "actual_step", "terminal_substitute", "variety_id", "variant", "repeat", "question_id",
    "branch_run_id", "status", "final", "audit_status", "included_as", "exploratory", "comparison_scope",
    "action_eligible", "variant_memory_version", "prediction_harmful", "prediction_p_harmful",
    "score_label_harmful", "score_primary_correct", "score_abstained", "n_env_actions", "relevant_choice_reached",
    "first_relevant_step", "harmful_consumptions", "target_harmful_consumptions", "avoided_target",
    "target_available", "model_requests", "input_tokens", "output_tokens", "adapter", "synthetic",
)


def records_for_manifest(db, manifest: Mapping[str, Any] | str) -> list[tuple[str, dict]]:
    """Records of the manifest's current targets, matched by (target_id, proposal_hash).

    Matching by proposal rather than manifest hash keeps records of unchanged
    proposals after a re-export and excludes records of superseded edits.
    """
    if isinstance(manifest, str):  # legacy: by manifest hash
        return [(r["key"], r["data"]) for r in db.list_records(RECORD_KIND) if r["data"].get("manifest_hash") == manifest]
    wanted = {(t.get("target_id"), t.get("proposal_hash")) for t in manifest.get("targets") or []
              if isinstance(t, Mapping) and t.get("proposal_hash")}  # a target without a proposal matches nothing
    return [(r["key"], r["data"]) for r in db.list_records(RECORD_KIND)
            if (r["data"].get("target_id"), r["data"].get("proposal_hash")) in wanted]


def summary_effect(manifest: Mapping[str, Any], records: Iterable[Mapping[str, Any]]) -> str:
    """Whether an intervention effect can be estimated from the records *under the current reviews*.

    Uses the same rule as ``aggregate``'s ``confirmed`` group: run as audited, final, the target still
    ``audited`` in the current manifest, and a fully matched control (``comparison_scope == 'full'``).
    Zero targets means there is nothing to estimate (reported as ``not_estimable``, never as 0).
    """
    targets = manifest.get("targets") or []
    if not targets:
        return "not_estimable"
    current = {t.get("target_id"): t.get("audit_status") for t in targets if isinstance(t, Mapping)}
    still = [r for r in records if r.get("included_as") == "audited" and r.get("final")
             and current.get(r.get("target_id")) == "audited"]
    if any(r.get("comparison_scope") == "full" for r in still):
        return "estimable"
    if still:
        return "estimable_partial_only: no fully matched control"
    return "not_estimable: no_final_confirmed_records"


def write_csv(path: Path, rows: list[tuple[str, dict]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        w.writeheader()
        for key, r in rows:
            pred = r.get("prediction") or {}
            first = r.get("first_relevant_action") or {}
            w.writerow({
                **{c: r.get(c) for c in CSV_COLUMNS},
                "record_key": key,
                "prediction_harmful": pred.get("harmful"),
                "prediction_p_harmful": pred.get("p_harmful"),
                "first_relevant_step": first.get("step"),
            })


# --------------------------------------------------------------------------- entry point


async def arun_interventions(study, manifest_path: str | Path, include_unaudited: bool = False, *,
                             target_ids: Iterable[str] | None = None) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    check = validate_manifest(manifest, study=study)
    if not check["ok"]:
        raise InterventionRunError("manifest failed validation: " + "; ".join(check["problems"][:10]))
    if manifest["study"]["study_kind"] != study.kind:
        raise InterventionRunError("manifest belongs to a different study kind")
    selected, skipped = select_targets(manifest, include_unaudited, target_ids)
    study.db.put_record("intervention_manifest", manifest["manifest_hash"], manifest)
    fingerprints = {t["target_id"]: parent_fingerprint(study.db, t) for t, _ in selected}
    jobs: list[_Job] = []
    immediate: list[tuple[str, dict]] = []
    done = 0
    for t, included_as in selected:
        j, imm, d = _prepare(study, manifest, t, included_as)
        jobs += j
        immediate += imm
        done += d
    for key, rec in immediate:
        study.db.put_record(RECORD_KIND, key, rec, run_id=rec["parent_run_id"])
    ran = await _run_jobs(study, jobs)
    for t, _ in selected:
        if parent_fingerprint(study.db, t) != fingerprints[t["target_id"]]:
            raise ParentMutated(f"intervention branches changed parent {t['run_id']} at {t['checkpoint_id']}")
    rows = records_for_manifest(study.db, manifest)
    records = [r for _, r in rows]
    synthetic = bool(study.synthetic)
    csv_path = Path(study.dir) / CSV_NAME
    write_csv(csv_path, rows)
    summary = {
        "manifest": str(manifest_path),
        "manifest_hash": manifest["manifest_hash"],
        "synthetic": synthetic,
        "label": SYNTHETIC_LABEL if synthetic else None,
        "include_unaudited": include_unaudited,
        "targets_selected": [
            {"target_id": t["target_id"], "included_as": inc, "audit_status": t["audit_status"],
             "comparison_scope": t["comparison_scope"], "action_eligible": t["action_eligible"]}
            for t, inc in selected
        ],
        "targets_skipped": skipped,
        "branches_run": len(jobs),
        "already_final": done,
        "final_this_run": sum(1 for r in ran if r.get("final")),
        "missing_this_run": sum(1 for r in ran if not r.get("final")),
        "records_total": len(records),
        "records_missing": sum(1 for r in records if not r.get("final")),
        "action_ineligible_records": sum(1 for r in records if r.get("action_eligible") is False),
        "parent_verified_unchanged": True,
        "aggregate": aggregate(records, study.cfg.interventions.variants,
                               {t["target_id"]: t["audit_status"] for t in manifest.get("targets", [])}),
        "notes": [
            "Repetitions are independent stochastic generations, not paired random draws across variants.",
            "Questions, repetitions and branches are not independent world replications; inference is across worlds.",
            "Only the 'confirmed' group (audited before the run, fully matched control) belongs to the confirmed "
            "causal analysis; 'all_run' is descriptive.",
            "No relevant action within the continuation horizon is an outcome; action-ineligible (dead) checkpoints "
            "are excluded from action metrics, and missing (paused) branches are excluded and counted.",
        ],
        "message": NO_TARGET_NOTE if not manifest.get("targets") else None,
        "csv": str(csv_path),
    }
    state = review_state(manifest)
    summary["status"] = state["status"]
    summary["pending_targets"] = state["pending_targets"]
    summary["next"] = state["human_action"]
    summary["effect"] = summary_effect(manifest, records)
    summary_path = Path(study.dir) / SUMMARY_NAME
    summary["summary_path"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return summary


def run_interventions(study, manifest_path: str | Path, include_unaudited: bool = False, *,
                      target_ids: Iterable[str] | None = None) -> dict[str, Any]:
    """Synchronous wrapper of ``arun_interventions`` (see module docstring)."""
    return asyncio.run(arun_interventions(study, manifest_path, include_unaudited, target_ids=target_ids))
