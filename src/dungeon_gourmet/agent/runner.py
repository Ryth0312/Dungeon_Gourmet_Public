"""Decision-episode runner with durable recovery (plan 5.3, 6.2, 6.3, 7.1).

One ``AgentSession`` drives one branch: a main/pilot exploration run, an
isolated evaluation question, a no-experience question, or an intervention
branch.  The loop is:

    decision start  -> freeze base prefix (instructions, history suffix, current text)
    request         -> count complete input; record request; generate (ledger per attempt);
                       durably save the result BEFORE acting on it
    process         -> validate the single tool call; execute it; commit tool event +
                       memory version + runner snapshot (+ checkpoint) in ONE transaction
    boundary        -> a valid environment action (or prediction) ends the decision; opaque
                       continuation items are discarded; visible blocks are committed

Recovery: ``AgentSession.resume`` reloads the latest committed snapshot; if the
next logical request already has a saved result it is processed from storage
(the model is not asked again) and its tool runs exactly once.  Transport,
spend-cap and counting failures *pause* the branch without consuming the
agent's decision allowance.  Experimental limits terminate it with an explicit
status and a normalized terminal checkpoint.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field

from ..config import StudyFile
from ..env.generator import reset_world
from ..env.narration import narrate_event, render_observation
from ..env.observation import public_observation
from ..env.transition import canonical_action, step as env_step
from ..env.types import (
    CombineAction,
    ConsumeAction,
    EnvState,
    InspectAction,
    MoveAction,
    ProcessAction,
    PublicEvent,
    WorldSpec,
)
from ..memory.base import MemorySnapshotRef, PublicToolResult
from ..models.base import (
    AttemptRecorder,
    InputCountUnavailable,
    ModelAdapter,
    ModelConfigurationError,
    ModelInfrastructureError,
    ModelRequest,
    ModelResult,
    Phase,
    SpendCapExceeded,
)
from ..storage.db import StudyDB
from ..tools.dispatch import run_compute, run_file_tool
from ..util import canonical_json, hash_obj
from . import prompts
from . import tool_schemas as ts
from .context import (
    HistoryBlock,
    build_base_items,
    function_output_item,
    history_hash,
    make_block,
    render_call,
    replayable_items,
    select_history,
)

EVAL_PHASES = ("evaluation", "no_experience", "intervention_prediction")
EXPLORATION_PHASES = ("exploration", "intervention_action")

TERMINAL_STATUSES = (
    "dead",
    "horizon",
    "decision_budget_exhausted",
    "working_input_overflow",
    "request_limit",
    "input_token_limit",
    "output_token_limit",
    "predicted",
    "abstained",
)
PAUSE_STATUSES = ("paused_infrastructure", "paused_spend_cap", "paused_count_unavailable", "config_error")


class Counters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_requests: int = 0  # logical generations admitted to the branch
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    env_actions: int = 0
    invalid_env_actions: int = 0
    tool_errors: int = 0
    incomplete_responses: int = 0
    no_call_responses: int = 0
    tool_calls: dict[str, int] = Field(default_factory=dict)


class RunnerState(BaseModel):
    """Everything needed to continue a branch exactly; committed after every tool event."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    phase: Phase
    condition: str
    world_seed: int
    env_state: EnvState
    last_event: PublicEvent | None = None
    memory: MemorySnapshotRef
    history: list[HistoryBlock] = Field(default_factory=list)
    decision_index: int = 0
    decision_requests: int = 0
    decision_base: list[dict[str, Any]] | None = None
    decision_history_ids: list[str] = Field(default_factory=list)
    turn_items: list[dict[str, Any]] = Field(default_factory=list)
    pending_blocks: list[HistoryBlock] = Field(default_factory=list)
    counters: Counters = Field(default_factory=Counters)
    status: str = "running"
    status_detail: str | None = None
    start_step: int = 0
    horizon_step: int
    max_model_requests: int
    max_requests_per_decision: int
    max_input_tokens: int
    max_output_tokens: int
    checkpoint_steps: list[int] = Field(default_factory=list)
    event_seq: int = 0
    question_id: str | None = None
    question_text: str | None = None
    prediction: dict[str, Any] | None = None

    def snapshot_hash(self) -> str:
        return hash_obj(self.model_dump(mode="json"))


@dataclass
class SessionContext:
    db: StudyDB
    adapter: ModelAdapter
    recorder: AttemptRecorder
    cfg: StudyFile
    world: WorldSpec
    config_hash: str
    timing_sink: Callable[[str, dict], None] | None = None


def memory_kind_for(condition: str) -> str:
    return {"self_organized": "workspace", "raw_archive": "archive"}.get(condition, "none")


def initial_exploration_state(
    *,
    run_id: str,
    condition: str,
    world: WorldSpec,
    cfg: StudyFile,
    horizon: int,
    checkpoint_steps: list[int],
) -> RunnerState:
    env = reset_world(world, cfg.world)
    return RunnerState(
        run_id=run_id,
        phase="exploration",
        condition=condition,
        world_seed=world.seed,
        env_state=env,
        last_event=PublicEvent(event_type="start", step=0),
        memory=MemorySnapshotRef.make(memory_kind_for(condition), {}),
        horizon_step=horizon,
        max_model_requests=cfg.limits.max_model_requests_per_main_run,
        max_requests_per_decision=cfg.context.max_requests_per_decision,
        max_input_tokens=cfg.limits.max_input_tokens_per_main_run,
        max_output_tokens=cfg.limits.max_output_tokens_per_main_run,
        checkpoint_steps=sorted(checkpoint_steps),
    )


def branch_state(
    parent: RunnerState,
    *,
    run_id: str,
    phase: Phase,
    cfg: StudyFile,
    memory: MemorySnapshotRef | None = None,
    history: list[HistoryBlock] | None = None,
    condition: str | None = None,
    question_id: str | None = None,
    question_text: str | None = None,
    action_horizon: int | None = None,
    max_model_requests: int | None = None,
) -> RunnerState:
    """A fresh branch starting at a clean decision boundary of ``parent``.

    Parent counters are not inherited (each branch has its own budget); the
    visible history, environment state and memory are copied by value.
    """
    if parent.turn_items or parent.pending_blocks:
        raise ValueError("branches must start from a clean decision boundary")
    if phase in EVAL_PHASES:
        per_decision = cfg.evaluation.max_requests_per_question
        max_req = max_model_requests or cfg.evaluation.max_requests_per_question
        horizon = parent.env_state.step
    else:
        per_decision = cfg.context.max_requests_per_decision
        max_req = max_model_requests or cfg.interventions.action_continuation_max_calls
        horizon = parent.env_state.step + (action_horizon or cfg.interventions.action_continuation_horizon)
    return RunnerState(
        run_id=run_id,
        phase=phase,
        condition=condition or parent.condition,
        world_seed=parent.world_seed,
        env_state=parent.env_state,
        last_event=parent.last_event,
        memory=memory if memory is not None else parent.memory,
        history=list(parent.history if history is None else history),
        start_step=parent.env_state.step,
        horizon_step=horizon,
        max_model_requests=max_req,
        max_requests_per_decision=per_decision,
        max_input_tokens=cfg.limits.max_input_tokens_per_main_run,
        max_output_tokens=cfg.limits.max_output_tokens_per_main_run,
        checkpoint_steps=[],
        question_id=question_id,
        question_text=question_text,
    )


def _env_action(name: str, args) -> Any:
    if name == "inspect":
        return InspectAction(item_id=args.item_id)
    if name == "process":
        return ProcessAction(item_id=args.item_id, operation=args.operation)
    if name == "combine":
        return CombineAction(item_id_a=args.item_id_a, item_id_b=args.item_id_b)
    if name == "consume":
        return ConsumeAction(item_id=args.item_id)
    if name == "move":
        return MoveAction(carry_item_ids=tuple(args.carry_item_ids))
    raise ValueError(name)


def archive_record_text(world: WorldSpec, cfg: StudyFile, event: PublicEvent, state_after: EnvState) -> str:
    """Canonical raw-archive record: only the validated action and public results."""
    obs = public_observation(world, state_after, None, cfg.world)
    return (
        f"step: {event.step}\n"
        f"action: {canonical_json(event.action)}\n"
        f"result: {narrate_event(event)}\n"
        f"observation after the action:\n{render_observation(obs)}\n"
    )


class AgentSession:
    def __init__(self, ctx: SessionContext, state: RunnerState):
        self.ctx = ctx
        self.state = state
        self.cfg = ctx.cfg

    # ------------------------------------------------------------------ construction
    @classmethod
    def resume(cls, ctx: SessionContext, run_id: str) -> "AgentSession | None":
        snap = ctx.db.latest_snapshot(run_id)
        if snap is None:
            return None
        return cls(ctx, RunnerState.model_validate(snap[1]))

    @classmethod
    def start(cls, ctx: SessionContext, state: RunnerState, *, kind: str, meta: dict | None = None,
              parent_run_id: str | None = None, parent_checkpoint_id: str | None = None) -> "AgentSession":
        """Create the run row and commit its initial snapshot (idempotent)."""
        created = ctx.db.create_run(
            state.run_id,
            kind=kind,
            seed=state.world_seed,
            condition=state.condition,
            parent_run_id=parent_run_id,
            parent_checkpoint_id=parent_checkpoint_id,
            config_hash=ctx.config_hash,
            meta=meta or {},
        )
        if created or ctx.db.latest_snapshot(state.run_id) is None:
            # Register the starting memory version too, so every checkpoint's
            # memory_version resolves even if the run never mutates its files.
            mem = state.memory
            ctx.db.commit_step(state.run_id, snapshot=state.model_dump(mode="json"), env_step=state.env_state.step,
                               status=state.status, memory_versions=[(mem.version, mem.kind, dict(mem.manifest))])
            return cls(ctx, state)
        resumed = cls.resume(ctx, state.run_id)
        assert resumed is not None
        return resumed

    # ------------------------------------------------------------------ helpers
    @property
    def tools(self) -> tuple[str, ...]:
        return ts.EVALUATION_TOOLS if self.state.phase in EVAL_PHASES else ts.EXPLORATION_TOOLS

    @property
    def instructions(self) -> str:
        return prompts.EVALUATION_INSTRUCTIONS if self.state.phase in EVAL_PHASES else prompts.EXPLORATION_INSTRUCTIONS

    def _capability(self) -> str:
        return "read_only" if self.state.phase in EVAL_PHASES else "read_write"

    def _backend(self):
        from ..memory.archive import ArchiveBackend
        from ..memory.none import NoMemoryBackend
        from ..memory.workspace import WorkspaceBackend

        s, lim, ctxc = self.state, self.cfg.limits, self.cfg.context
        if s.memory.kind == "workspace":
            return WorkspaceBackend(
                self.ctx.db,
                max_files=lim.max_workspace_files,
                max_file_bytes=lim.max_file_bytes,
                max_total_bytes=lim.max_workspace_bytes,
                result_token_budget=ctxc.max_memory_result_text_tokens,
                manifest=dict(s.memory.manifest),
                capability=self._capability(),  # type: ignore[arg-type]
            )
        if s.memory.kind == "archive":
            return ArchiveBackend(
                self.ctx.db, result_token_budget=ctxc.max_memory_result_text_tokens, manifest=dict(s.memory.manifest)
            )
        return NoMemoryBackend()

    def _current_text(self) -> str:
        s = self.state
        cap = prompts.capability_block(s.condition, s.phase)
        if s.phase in EVAL_PHASES:
            return (
                (s.question_text or "")
                + "\n\n"
                + cap
                + "\n"
                + prompts.question_budget_block(max_calls=s.max_requests_per_decision)
            )
        obs = public_observation(self.ctx.world, s.env_state, s.last_event, self.cfg.world)
        budget = prompts.budget_block(
            remaining_actions=s.horizon_step - s.env_state.step,
            horizon=s.horizon_step - s.start_step,
            remaining_calls=s.max_model_requests - s.counters.model_requests,
            call_limit=s.max_model_requests,
        )
        return render_observation(obs) + "\n\n" + cap + "\n" + budget

    def _start_decision(self) -> None:
        s = self.state
        hist = [] if s.phase == "no_experience" else select_history(s.history, self.cfg.context.history_text_tokens)
        s.decision_history_ids = [b.block_id for b in hist]
        s.decision_base = build_base_items(
            instructions=self.instructions, history=hist, current_text=self._current_text()
        )

    def build_request(self, logical_id: str) -> ModelRequest:
        from ..models.params import build_request_params

        s = self.state
        assert s.decision_base is not None
        return ModelRequest(
            logical_id=logical_id,
            run_id=s.run_id,
            phase=s.phase,
            input_items=list(s.decision_base) + list(s.turn_items),
            tools=ts.tool_list(self.tools),
            params=build_request_params(self.cfg.model),
            model_config_hash=hash_obj(self.cfg.model.model_dump(mode="json")),
        )

    def _logical_id(self) -> str:
        s = self.state
        return f"{s.run_id}/d{s.decision_index:04d}/r{s.decision_requests}"

    def _limit_reached(self) -> str | None:
        s = self.state
        if s.decision_requests >= s.max_requests_per_decision:
            return "abstained" if s.phase in EVAL_PHASES else "decision_budget_exhausted"
        if s.counters.model_requests >= s.max_model_requests:
            return "abstained" if s.phase in EVAL_PHASES else "request_limit"
        if s.counters.output_tokens >= s.max_output_tokens:
            return "output_token_limit"
        if s.counters.input_tokens >= s.max_input_tokens:
            return "input_token_limit"
        return None

    def _next_event_id(self) -> str:
        s = self.state
        eid = f"{s.run_id}:e{s.event_seq:05d}"
        s.event_seq += 1
        return eid

    def _checkpoint_row(self, checkpoint_id: str, scheduled_step: int | None, terminal: bool) -> dict:
        s = self.state
        return {
            "checkpoint_id": checkpoint_id,
            "scheduled_step": scheduled_step,
            "actual_step": s.env_state.step,
            "terminal": terminal,
            "alive": not s.env_state.dead,
            "env_state_hash": s.env_state.state_hash(),
            "history_hash": history_hash(s.history),
            "memory_version": s.memory.version,
            "counters": s.counters.model_dump(mode="json"),
            "config_hash": self.ctx.config_hash,
        }

    def _commit(self, events: list[dict] | None = None, memory_versions: list | None = None,
                checkpoints: list[dict] | None = None) -> None:
        s = self.state
        self.ctx.db.commit_step(
            s.run_id,
            snapshot=s.model_dump(mode="json"),
            env_step=s.env_state.step,
            status=s.status,
            events=events or [],
            memory_versions=memory_versions or [],
            checkpoints=checkpoints or [],
        )

    def _terminate(self, status: str, detail: str | None = None) -> None:
        """Normalize the boundary and record an explicit terminal status."""
        s = self.state
        s.history.extend(s.pending_blocks)
        s.pending_blocks = []
        s.turn_items = []
        s.decision_base = None
        s.decision_history_ids = []
        s.status = status
        s.status_detail = detail
        cps = []
        if s.phase == "exploration":
            cps.append(self._checkpoint_row(f"{s.run_id}:terminal", None, True))
        self._commit(checkpoints=cps)

    def _pause(self, status: str, detail: str) -> None:
        # Nothing is committed: the last snapshot stays the resume point and no
        # decision allowance is consumed.
        self.ctx.db.set_run_status(self.state.run_id, status, detail[:2000])
        self.state.status = status
        self.state.status_detail = detail

    # ------------------------------------------------------------------ main loop
    async def run(self) -> RunnerState:
        s = self.state
        while s.status == "running":
            if s.decision_base is None:
                self._start_decision()
            logical_id = self._logical_id()
            result = self.ctx.db.get_result(logical_id)
            if result is None:
                limit = self._limit_reached()
                if limit:
                    self._terminate(limit)
                    break
                request = self.build_request(logical_id)
                try:
                    n_in = await self.ctx.adapter.count_input_tokens(request)
                except InputCountUnavailable as exc:
                    self._pause("paused_count_unavailable", str(exc))
                    break
                except ModelConfigurationError as exc:
                    self._pause("config_error", str(exc))
                    break
                self.ctx.db.put_record(
                    "input_count", logical_id, {"input_tokens": n_in, "payload_hash": request.payload_hash()},
                    run_id=s.run_id,
                )
                if n_in > self.cfg.context.max_request_input_tokens:
                    self._terminate(
                        "working_input_overflow",  # same explicit status in every phase (scored as abstention in eval)
                        f"complete input {n_in} tokens > cap {self.cfg.context.max_request_input_tokens}",
                    )
                    break
                if s.counters.input_tokens + n_in > s.max_input_tokens:
                    self._terminate("input_token_limit", f"next request would bring input to {s.counters.input_tokens + n_in}")
                    break
                self.ctx.db.record_request(request, decision_index=s.decision_index, request_index=s.decision_requests)
                t0 = time.time()
                try:
                    result = await self.ctx.adapter.generate(request, self.ctx.recorder)
                except SpendCapExceeded as exc:
                    self._pause("paused_spend_cap", str(exc))
                    break
                except ModelInfrastructureError as exc:
                    self._pause("paused_infrastructure", str(exc))
                    break
                except ModelConfigurationError as exc:
                    self._pause("config_error", str(exc))
                    break
                if self.ctx.timing_sink is not None:
                    self.ctx.timing_sink(s.run_id, {"logical_id": logical_id, "sent": t0, "received": time.time(),
                                                   "provider_latency_s": result.latency_s})
                self.ctx.db.complete_request(result)
            self._process(result)
        return s

    # ------------------------------------------------------------------ processing
    def _process(self, result: ModelResult) -> None:
        s = self.state
        u = result.usage
        s.decision_requests += 1
        c = s.counters
        c.model_requests += 1
        c.input_tokens += u.input_tokens
        c.output_tokens += u.output_tokens
        c.reasoning_tokens += u.reasoning_tokens
        if result.status != "completed":
            c.incomplete_responses += 1
        admitted = replayable_items(result.output_items, result.status)
        calls = [tc for tc in result.tool_calls if tc.complete] if result.status == "completed" else []
        # Replay only function calls that will receive an output; a non-executable
        # call item without a matching function_call_output would make the next
        # request invalid.
        answered = {tc.call_id for tc in calls}
        admitted = [it for it in admitted if it.get("type") != "function_call" or it.get("call_id") in answered]
        if not calls:
            c.no_call_responses += 1
            s.turn_items.extend(admitted)
            self._commit()
            return
        s.turn_items.extend(admitted)
        events: list[dict] = []
        mem_versions: list = []
        checkpoints: list[dict] = []
        decision_ended = False
        for k, call in enumerate(calls):
            event_id = self._next_event_id()
            c.tool_calls[call.name] = c.tool_calls.get(call.name, 0) + 1
            step_before = s.env_state.step
            state_hash_before = s.env_state.state_hash()
            mem_before = s.memory.version
            public_event = None
            private_outcome = None
            is_env = False
            tr = None
            prediction = None
            if k > 0:
                res = PublicToolResult(ok=False, text="Error (not_executed): only one tool call is executed per response.",
                                       error_code="not_executed")
            else:
                res, tr, prediction, is_env = self._execute(call)
                if tr is not None:
                    public_event = tr.event.model_dump(mode="json")
                    private_outcome = tr.private.model_dump(mode="json")
            if not res.ok:
                c.tool_errors += 1
            block = make_block(
                block_id=event_id,
                decision_index=s.decision_index,
                env_step=step_before,
                tool_name=call.name,
                call_text=render_call(call.name, call.arguments_json, call.arguments),
                result_text=res.text,
                visible_text=result.visible_text if k == 0 else "",
                public_event_id=event_id if (is_env and res.ok) else None,
            )
            if k == 0 and is_env and res.ok:
                # valid environment action: commit state, end the decision episode
                s.env_state = tr.state  # type: ignore[union-attr]
                s.last_event = tr.event  # type: ignore[union-attr]
                c.env_actions += 1
                if s.memory.kind == "archive":
                    arch = self._backend()
                    snap = arch.append_record(  # type: ignore[attr-defined]
                        s.env_state.step, archive_record_text(self.ctx.world, self.cfg, tr.event, s.env_state)  # type: ignore[union-attr]
                    )
                    s.memory = snap
                    mem_versions.append((snap.version, snap.kind, snap.manifest))
                s.history.extend(s.pending_blocks + [block])
                s.pending_blocks = []
                decision_ended = True
            else:
                if k == 0 and isinstance(res.meta.get("snapshot"), MemorySnapshotRef):
                    snap = res.meta.pop("snapshot")
                    if snap.version != s.memory.version:
                        s.memory = snap
                        mem_versions.append((snap.version, snap.kind, snap.manifest))
                s.turn_items.append(function_output_item(call.call_id, res.text))
                s.pending_blocks.append(block)
                if k == 0 and prediction is not None:
                    s.prediction = prediction
                    s.status = "predicted"
            events.append(
                {
                    "event_id": event_id,
                    "decision_index": s.decision_index,
                    "logical_id": result.logical_id,
                    "call_id": call.call_id,
                    "tool_name": call.name,
                    "args_json": call.arguments_json,
                    "ok": res.ok,
                    "error_code": res.error_code,
                    "result_text": res.text,
                    "result_meta": {k2: v for k2, v in res.meta.items() if k2 != "snapshot"},
                    "is_env_action": is_env,
                    "env_step_before": step_before,
                    "env_step_after": s.env_state.step,
                    "state_hash_before": state_hash_before,
                    "state_hash_after": s.env_state.state_hash(),
                    "memory_version_before": mem_before,
                    "memory_version_after": s.memory.version,
                    "public_event": public_event,
                    "private_outcome": private_outcome,
                }
            )
        if decision_ended:
            # Calls after the executed environment action (answered "not_executed")
            # belong to the decision that just ended: commit them now so the next
            # boundary (and any checkpoint taken at it) is clean.
            s.history.extend(s.pending_blocks)
            s.pending_blocks = []
            s.turn_items = []
            s.decision_base = None
            s.decision_history_ids = []
            s.decision_index += 1
            s.decision_requests = 0
            if s.env_state.step in s.checkpoint_steps:
                checkpoints.append(self._checkpoint_row(f"{s.run_id}:cp{s.env_state.step:03d}", s.env_state.step, False))
            if s.env_state.dead:
                s.status = "dead"
            elif s.env_state.step >= s.horizon_step:
                s.status = "horizon"
            if s.status != "running" and s.phase == "exploration":
                checkpoints.append(self._checkpoint_row(f"{s.run_id}:terminal", None, True))
        self._commit(events, mem_versions, checkpoints)

    def _execute(self, call):
        """Returns (PublicToolResult, TransitionResult|None, prediction|None, is_env_action)."""
        name = call.name
        if call.parse_error is not None or call.arguments is None:
            return (
                PublicToolResult(ok=False, text="Error (invalid_arguments): arguments are not a valid JSON object.",
                                 error_code="invalid_arguments"),
                None, None, False,
            )
        if name not in self.tools:
            return (
                PublicToolResult(ok=False, text="Error (unknown_tool): no tool with that name is available here.",
                                 error_code="unknown_tool"),
                None, None, False,
            )
        try:
            args = ts.validate_args(name, call.arguments)
        except ts.ArgumentError as exc:
            return (
                PublicToolResult(ok=False, text=f"Error (invalid_arguments): {exc}.", error_code="invalid_arguments"),
                None, None, name in ts.ENV_TOOLS,
            )
        if name in ts.ENV_TOOLS:
            action = _env_action(name, args)
            tr = env_step(self.ctx.world, self.state.env_state, action, self.cfg.world)
            text = narrate_event(tr.event)
            if not tr.valid:
                self.state.counters.invalid_env_actions += 1
                return PublicToolResult(ok=False, text=text, error_code=tr.event.error_code,
                                        meta={"action": canonical_action(action)}), tr, None, True
            return PublicToolResult(ok=True, text=text, meta={"action": canonical_action(action)}), tr, None, True
        if name in ts.FILE_TOOLS:
            backend = self._backend()
            res = run_file_tool(backend, name, args)
            res.meta["snapshot"] = backend.snapshot()
            return res, None, None, False
        if name == ts.COMPUTE_TOOL:
            res = run_compute(
                args,  # type: ignore[arg-type]
                max_operations=self.cfg.limits.max_compute_operations,
                result_token_budget=self.cfg.context.max_compute_result_text_tokens,
            )
            return res, None, None, False
        if name == ts.PREDICTION_TOOL:
            pred = args.model_dump(mode="json")
            return PublicToolResult(ok=True, text="Prediction recorded.", meta={"prediction": pred}), None, pred, False
        raise AssertionError(name)


# ---------------------------------------------------------------------- orchestration


async def run_sessions(sessions: list[AgentSession], concurrency: int) -> list[RunnerState]:
    """Run sessions with a fixed concurrency policy (interleaved in list order)."""
    sem = asyncio.Semaphore(max(1, concurrency))

    async def one(sess: AgentSession) -> RunnerState:
        async with sem:
            return await sess.run()

    return list(await asyncio.gather(*(one(x) for x in sessions)))
