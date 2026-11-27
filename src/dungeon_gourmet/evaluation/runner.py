"""Isolated checkpoint prediction probes (plan 7).

* Every condition and checkpoint receives the same complete fixed bank.
* One question is one branch started from the checkpoint's clean decision
  boundary (same history window, memory snapshot read-only, same environment
  state).  Nothing flows back: no label, answer or workspace change reaches the
  next question or the main run.  Parent snapshot/checkpoint hashes are
  verified before and after each batch.
* Early-terminated runs are evaluated on their frozen terminal snapshot for
  later scheduled checkpoints, marked ``terminal_substitute``.
* Exposure/evidence annotations are computed from the main trajectory's
  committed public events before any answer is scored.
* Abstention (budget exhausted without a valid prediction) counts as
  incorrect; infrastructure pauses are *missing* until resumed, never errors
  of the agent.
"""

from __future__ import annotations

import time
from typing import Any

from ..agent.context import select_history
from ..agent.runner import (
    PAUSE_STATUSES,
    AgentSession,
    RunnerState,
    branch_state,
    initial_exploration_state,
    run_sessions,
)
from ..agent.study import Study, main_run_id
from ..env.types import PrivateOutcome, PublicEvent
from ..memory.base import MemorySnapshotRef
from .eligibility import EvidenceBase, TrajectoryEvent, annotate
from .questions import QuestionBank, generate_question_bank, score_prediction

# Every explicit terminal status is final.  Anything other than "predicted"
# (budget exhausted, input overflow, token limits) is an abstention: incorrect in
# operational accuracy and reported by its own status.  Only pauses are missing.
FINAL_EVAL_STATUSES = (
    "predicted", "abstained", "working_input_overflow", "input_token_limit", "output_token_limit",
    "request_limit", "decision_budget_exhausted",
)


class ParentMutated(RuntimeError):
    """An evaluation batch changed its parent run (must never happen)."""


def bank_for(study: Study, seed: int, expected_hash: str | None = None) -> QuestionBank:
    """Deterministic bank for a world; stored once and hash-verified on reuse.

    ``expected_hash`` (from a frozen protocol) must match exactly.
    """
    bank = _bank_for(study, seed)
    if expected_hash is not None and bank.bank_hash != expected_hash:
        raise RuntimeError(f"question bank for seed {seed} differs from the frozen protocol's bank")
    return bank


def _bank_for(study: Study, seed: int) -> QuestionBank:
    rec = study.db.get_record("question_bank", str(seed))
    if rec is not None:
        bank = QuestionBank.model_validate(rec)
        if not bank.verify_hash():
            raise RuntimeError(f"stored question bank for seed {seed} fails its hash check")
        fresh = generate_question_bank(study.world(seed), study.cfg.evaluation, study.cfg.world)
        if fresh.bank_hash != bank.bank_hash:
            raise RuntimeError(f"question bank for seed {seed} is no longer reproducible from the generator")
        return bank
    bank = generate_question_bank(study.world(seed), study.cfg.evaluation, study.cfg.world)
    study.db.put_record("question_bank", str(seed), bank.model_dump(mode="json"))
    return bank


def trajectory_events(study: Study, run_id: str, upto_step: int) -> list[TrajectoryEvent]:
    out = []
    for ev in study.db.tool_events(run_id):
        if not ev["is_env_action"] or not ev["ok"] or ev["public_event"] is None:
            continue
        if ev["env_step_after"] > upto_step:
            continue
        out.append(
            TrajectoryEvent(
                event_id=ev["event_id"],
                step=ev["env_step_after"],
                event=PublicEvent.model_validate(ev["public_event"]),
                private=PrivateOutcome.model_validate(ev["private_outcome"] or {}),
            )
        )
    return out


def resolve_checkpoint(study: Study, run_id: str, scheduled_step: int) -> tuple[dict, bool] | None:
    cp = study.db.get_checkpoint(f"{run_id}:cp{scheduled_step:03d}")
    if cp is not None:
        return cp, False
    term = study.db.get_checkpoint(f"{run_id}:terminal")
    if term is not None and term["actual_step"] < scheduled_step:
        return term, True
    return None


def _parent_fingerprint(study: Study, run_id: str, checkpoint_id: str) -> tuple:
    snap = study.db.latest_snapshot(run_id)
    cp = study.db.get_checkpoint(checkpoint_id)
    return (snap[0] if snap else None, RunnerState.model_validate(snap[1]).snapshot_hash() if snap else None,
            cp["snapshot_hash"] if cp else None, cp["memory_version"] if cp else None)


def _record(
    *,
    branch_id: str,
    state: RunnerState,
    question,
    annotations,
    meta: dict[str, Any],
    latency_s: dict[str, Any],
) -> dict[str, Any]:
    score = score_prediction(question, state.prediction if state.status == "predicted" else None)
    c = state.counters
    return {
        **meta,
        "branch_run_id": branch_id,
        "question_id": question.question_id,
        "stratum": question.stratum,
        "status": state.status,
        "status_detail": state.status_detail,
        "final": state.status in FINAL_EVAL_STATUSES,
        "prediction": state.prediction,
        **{f"score_{k}": v for k, v in score.items() if k != "question_id"},
        "annotations": annotations.model_dump(mode="json") if annotations is not None else None,
        "model_requests": c.model_requests,
        "input_tokens": c.input_tokens,
        "output_tokens": c.output_tokens,
        "reasoning_tokens": c.reasoning_tokens,
        "tool_calls": dict(c.tool_calls),
        "tool_errors": c.tool_errors,
        **latency_s,
    }


async def _run_timed(sess: AgentSession) -> tuple[RunnerState, dict[str, Any]]:
    """Run a branch and measure latency (plan 9).

    ``latency_s`` starts when the branch's first generation request is sent
    and ends at the valid prediction or declared termination, including
    retrieval/tool time and retries.  ``wall_s`` additionally includes the
    complete-input counting calls that precede each generation request.
    ``provider_latency_s`` sums the adapter-reported provider time.
    """
    t0 = time.time()
    st = await sess.run()
    t1 = time.time()
    timing = [r["data"] for r in sess.ctx.db.list_records_for_run("timing", st.run_id)]
    # A branch resumed after an infrastructure pause must not count the outage:
    # latency covers this invocation only and the record is flagged.
    earlier = [t for t in timing if t["sent"] < t0]
    current = [t for t in timing if t["sent"] >= t0]
    first_sent = min((t["sent"] for t in current), default=None)
    return st, {
        "latency_s": (t1 - first_sent) if first_sent is not None else None,
        "wall_s": t1 - t0,
        "provider_latency_s": sum(t.get("provider_latency_s") or 0.0 for t in timing),
        "resumed_after_pause": bool(earlier),
    }


async def _run_batch(study: Study, jobs: list[dict]) -> list[dict]:
    """Run prepared branch jobs with the study's fixed concurrency; store records."""
    import asyncio

    sem = asyncio.Semaphore(max(1, study.cfg.limits.concurrent_trajectories))
    records: list[dict] = []

    async def one(job: dict) -> None:
        async with sem:
            st, dt = await _run_timed(job["session"])
        if st.status in PAUSE_STATUSES:
            rec = {**job["meta"], "branch_run_id": job["branch_id"], "question_id": job["question"].question_id,
                   "stratum": job["question"].stratum, "status": st.status, "final": False,
                   "status_detail": st.status_detail,
                   "annotations": job["annotations"].model_dump(mode="json") if job["annotations"] is not None else None}
        else:
            rec = _record(branch_id=job["branch_id"], state=st, question=job["question"],
                          annotations=job["annotations"], meta=job["meta"], latency_s=dt)
        study.db.put_record("prediction", job["branch_id"], rec, run_id=job["meta"].get("parent_run_id"))
        records.append(rec)

    await asyncio.gather(*(one(j) for j in jobs))
    return records


def _prepare_checkpoint_jobs(
    study: Study, run_id: str, scheduled_step: int, bank: QuestionBank, repeats: int, condition: str, seed: int
) -> tuple[list[dict], tuple | None, str | None]:
    resolved = resolve_checkpoint(study, run_id, scheduled_step)
    if resolved is None:
        return [], None, None
    cp, substituted = resolved
    parent = RunnerState.model_validate(study.db.snapshot_by_hash(cp["snapshot_hash"]))
    world = study.world(seed)
    events = trajectory_events(study, run_id, cp["actual_step"])
    evidence = EvidenceBase.from_events(world, events, upto_step=cp["actual_step"])
    visible = select_history(parent.history, study.cfg.context.history_text_tokens)
    visible_ids = {b.public_event_id for b in visible if b.public_event_id}
    fingerprint = _parent_fingerprint(study, run_id, cp["checkpoint_id"])
    jobs = []
    for q in bank.questions:
        ann = annotate(world, q, evidence, visible_ids, study.cfg.world, study.cfg.evaluation)
        for rep in range(repeats):
            branch_id = f"eval/{run_id}/cp{scheduled_step:03d}/{q.question_id}/r{rep}"
            prev = study.db.get_record("prediction", branch_id)
            if prev is not None and prev.get("final"):
                continue
            ctx = study.ctx(seed)
            sess = AgentSession.resume(ctx, branch_id)
            if sess is None:
                st = branch_state(parent, run_id=branch_id, phase="evaluation", cfg=study.cfg,
                                  question_id=q.question_id, question_text=q.text)
                sess = AgentSession.start(ctx, st, kind="eval", parent_run_id=run_id,
                                          parent_checkpoint_id=cp["checkpoint_id"],
                                          meta={"question_id": q.question_id, "scheduled_step": scheduled_step})
            if sess.state.status in PAUSE_STATUSES:
                sess.state.status = "running"
            jobs.append(
                {
                    "session": sess,
                    "branch_id": branch_id,
                    "question": q,
                    "annotations": ann,
                    "meta": {
                        "kind": "checkpoint",
                        "parent_run_id": run_id,
                        "seed": seed,
                        "condition": condition,
                        "checkpoint_id": cp["checkpoint_id"],
                        "scheduled_step": scheduled_step,
                        "actual_step": cp["actual_step"],
                        "terminal_substitute": substituted,
                        "parent_alive": bool(cp["alive"]),
                        "repeat": rep,
                        "adapter": study.adapter_kind,
                        "bank_hash": bank.bank_hash,
                    },
                }
            )
    return jobs, fingerprint, cp["checkpoint_id"]


async def evaluate_study(
    study: Study,
    *,
    seeds: list[int],
    scheduled_steps: list[int],
    repeats: int | None = None,
    conditions: list[str] | None = None,
    include_no_experience: bool = True,
    run_kind: str | None = None,
    frozen_bank_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate every available checkpoint of every run with the fixed bank.

    Jobs are queued question-major and round-robin across conditions so the
    fixed concurrency slots (and any pause point) are shared evenly.
    """
    repeats = repeats or study.cfg.evaluation.prediction_repeats
    conds = list(conditions or study.cfg.study.conditions)
    kind = run_kind or study.kind
    all_jobs: list[dict] = []
    fingerprints: list[tuple[str, str, tuple]] = []
    skipped: list[dict] = []
    for seed in seeds:
        bank = bank_for(study, seed, (frozen_bank_hashes or {}).get(str(seed)))
        if include_no_experience:
            all_jobs.extend(_prepare_no_experience_jobs(study, seed, bank))
        for step in scheduled_steps:
            per_condition: list[list[dict]] = []
            for cond in conds:
                rid = main_run_id(kind, seed, cond)
                if study.db.get_run(rid) is None:
                    skipped.append({"run_id": rid, "scheduled_step": step, "reason": "run not found"})
                    continue
                jobs, fp, cp_id = _prepare_checkpoint_jobs(study, rid, step, bank, repeats, cond, seed)
                if fp is None:
                    skipped.append({"run_id": rid, "scheduled_step": step, "reason": "checkpoint not reached yet"})
                    continue
                fingerprints.append((rid, cp_id, fp))  # type: ignore[arg-type]
                per_condition.append(jobs)
            # round-robin interleave: q1/c1, q1/c2, q1/c3, q2/c1, ...
            for i in range(max((len(j) for j in per_condition), default=0)):
                for jobs in per_condition:
                    if i < len(jobs):
                        all_jobs.append(jobs[i])
    records = await _run_batch(study, all_jobs)
    for rid, cp_id, fp in fingerprints:
        if _parent_fingerprint(study, rid, cp_id) != fp:
            raise ParentMutated(f"evaluation changed parent run {rid} at {cp_id}")
    return {
        "branches_run": len(all_jobs),
        "final": sum(1 for r in records if r.get("final")),
        "paused": sum(1 for r in records if not r.get("final")),
        "skipped": skipped,
    }


def _prepare_no_experience_jobs(study: Study, seed: int, bank: QuestionBank) -> list[dict]:
    """Pre-learning diagnostic: same questions, no experience, no memory, no feedback."""
    world = study.world(seed)
    root = initial_exploration_state(run_id=f"noexp-root-s{seed}", condition="no_memory", world=world,
                                     cfg=study.cfg, horizon=0, checkpoint_steps=[])
    evidence = EvidenceBase.from_events(world, [], upto_step=0)
    jobs = []
    for q in bank.questions:
        branch_id = f"noexp/s{seed}/{q.question_id}"
        prev = study.db.get_record("prediction", branch_id)
        if prev is not None and prev.get("final"):
            continue
        ctx = study.ctx(seed)
        sess = AgentSession.resume(ctx, branch_id)
        if sess is None:
            st = branch_state(root, run_id=branch_id, phase="no_experience", cfg=study.cfg,
                              condition="no_experience", memory=MemorySnapshotRef.make("none", {}), history=[],
                              question_id=q.question_id, question_text=q.text)
            sess = AgentSession.start(ctx, st, kind="no_experience", meta={"question_id": q.question_id})
        if sess.state.status in PAUSE_STATUSES:
            sess.state.status = "running"
        ann = annotate(world, q, evidence, set(), study.cfg.world, study.cfg.evaluation)
        jobs.append(
            {
                "session": sess,
                "branch_id": branch_id,
                "question": q,
                "annotations": ann,
                "meta": {
                    "kind": "no_experience",
                    "parent_run_id": None,
                    "seed": seed,
                    "condition": "no_experience",
                    "checkpoint_id": None,
                    "scheduled_step": 0,
                    "actual_step": 0,
                    "terminal_substitute": False,
                    "parent_alive": True,
                    "repeat": 0,
                    "adapter": study.adapter_kind,
                    "bank_hash": bank.bank_hash,
                },
            }
        )
    return jobs


def prediction_records(study: Study) -> list[dict]:
    return [r["data"] for r in study.db.list_records("prediction")]
