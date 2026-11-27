"""Crash recovery and local exactly-once tool effects (plan 6.3, 6.4; M3 acceptance).

Each scenario injects a crash at a precise point of the durability sequence
(request recorded -> attempt reserved -> result saved -> step committed),
"restarts" by closing and reopening the study directory, resumes the branch,
and compares everything against an uninterrupted run of the same scripted
policy.  The policy counts generations per logical request id, so a model
call repeated after its response was durably saved is detected directly.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

from dungeon_gourmet.agent.runner import AgentSession, RunnerState, initial_exploration_state
from dungeon_gourmet.agent.study import open_study
from dungeon_gourmet.models.base import (
    InputCountUnavailable,
    ModelInfrastructureError,
    ModelRequest,
    SpendCapExceeded,
)
from dungeon_gourmet.models.mock import MockAdapter, MockTurn
from dungeon_gourmet.models.pricing import load_price, reservation_nanousd

from study_helpers import small_config

RUN = "run"
CFG = small_config(horizon=12, checkpoints=(6, 12))


class SimulatedCrash(RuntimeError):
    """Stands in for the process dying at an exact point."""


def di(logical_id: str) -> tuple[int, int]:
    d, r = logical_id.split("/")[-2:]
    return int(d[1:]), int(r[1:])


def _turn(name: str, **args) -> MockTurn:
    return MockTurn(tool_calls=[(name, args)])


SCRIPT = {
    (0, 0): _turn("files_write", path="log.txt", content="first"),
    (0, 1): _turn("consume", item_id="r0a"),
    (1, 0): _turn("compute", expression="2+2", bindings_json=None),
    (1, 1): _turn("inspect", item_id="r0b"),
    (2, 0): _turn("files_write", path="log.txt", content="second"),
    (2, 1): _turn("process", item_id="r0c", operation="soak"),
    (3, 0): _turn("move", carry_item_ids=["ration-1"]),
}


class CountingPolicy:
    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()

    def __call__(self, request: ModelRequest) -> MockTurn:
        self.calls[request.logical_id] += 1
        return SCRIPT[di(request.logical_id)]


def _open(d: Path, adapter, cap_usd: str = "1000"):
    return open_study(d, CFG, kind="smoke", adapter_kind="mock", cap_usd=Decimal(cap_usd), adapter=adapter)


def _start(study) -> AgentSession:
    seed = study.cfg.study.pilot_seeds[0]
    st = initial_exploration_state(run_id=RUN, condition="self_organized", world=study.world(seed), cfg=study.cfg,
                                   horizon=4, checkpoint_steps=[2, 4])
    return AgentSession.start(study.ctx(seed), st, kind=study.kind)


def _resume(study) -> RunnerState:
    sess = AgentSession.resume(study.ctx(study.cfg.study.pilot_seeds[0]), RUN)
    assert sess is not None
    return asyncio.run(sess.run())


def _signature(study) -> list[tuple]:
    return [
        (e["event_id"], e["logical_id"], e["tool_name"], e["ok"], e["result_text"], e["state_hash_before"],
         e["state_hash_after"], e["memory_version_before"], e["memory_version_after"])
        for e in study.db.tool_events(RUN)
    ]


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    pol = CountingPolicy()
    study = _open(tmp_path_factory.mktemp("baseline"), MockAdapter(pol))
    final = asyncio.run(_start(study).run())
    assert final.status == "horizon" and final.env_state.step == 4
    out = {
        "hash": final.snapshot_hash(),
        "events": _signature(study),
        "requests": sorted(r["logical_id"] for r in study.db.run_requests(RUN)),
        "checkpoints": [(c["checkpoint_id"], c["snapshot_hash"]) for c in study.db.list_checkpoints(RUN)],
        "model_requests": final.counters.model_requests,
    }
    study.close()
    assert set(pol.calls.values()) == {1} and len(pol.calls) == 7
    return out


def _assert_matches_baseline(study, final: RunnerState, pol: CountingPolicy, baseline) -> None:
    assert final.snapshot_hash() == baseline["hash"]
    sig = _signature(study)
    assert sig == baseline["events"]
    assert len({s[0] for s in sig}) == len(sig)  # no duplicated tool event
    assert [s[2] for s in sig].count("consume") == 1 and [s[2] for s in sig].count("files_write") == 2
    for prev, cur in zip(sig, sig[1:]):  # every effect applied exactly once, in sequence
        assert cur[5] == prev[6] and cur[7] == prev[8]
    rows = study.db.run_requests(RUN)
    assert sorted(r["logical_id"] for r in rows) == baseline["requests"]
    assert all(r["status"] == "completed" for r in rows)
    assert [(c["checkpoint_id"], c["snapshot_hash"]) for c in study.db.list_checkpoints(RUN)] == baseline["checkpoints"]
    assert all(n == 1 for n in pol.calls.values()), pol.calls  # never asked twice


# --------------------------------------------------------------------------- crash points


@pytest.mark.parametrize("target", ["run/d0000/r0", "run/d0000/r1", "run/d0002/r0"])
def test_crash_after_saved_response_resumes_from_storage_without_a_new_request(tmp_path, baseline, target):
    pol = CountingPolicy()
    study = _open(tmp_path, MockAdapter(pol))
    db = study.db
    real_complete, real_commit = db.complete_request, db.commit_step
    armed = {"on": False}

    def complete(result):
        real_complete(result)
        if result.logical_id == target:
            armed["on"] = True

    def commit(*args, **kwargs):
        if armed["on"]:
            armed["on"] = False
            raise SimulatedCrash("process died after the response was saved")
        return real_commit(*args, **kwargs)

    db.complete_request, db.commit_step = complete, commit
    with pytest.raises(SimulatedCrash):
        asyncio.run(_start(study).run())
    # the response is durable but its effect is not
    assert db.get_result(target) is not None
    assert not [e for e in db.tool_events(RUN) if e["logical_id"] == target]
    resume_point = RunnerState.model_validate(db.latest_snapshot(RUN)[1])
    assert (resume_point.decision_index, resume_point.decision_requests) == di(target)
    study.close()

    study2 = _open(tmp_path, MockAdapter(pol))
    final = _resume(study2)
    _assert_matches_baseline(study2, final, pol, baseline)
    assert len([e for e in study2.db.tool_events(RUN) if e["logical_id"] == target]) == 1
    study2.close()


def test_crash_after_commit_before_next_request_resumes_cleanly(tmp_path, baseline):
    pol = CountingPolicy()
    study = _open(tmp_path, MockAdapter(pol))
    db = study.db
    real_commit = db.commit_step
    fired = {"n": 0}

    def commit(*args, **kwargs):
        seq = real_commit(*args, **kwargs)
        events = kwargs.get("events") or []
        if any(e["logical_id"] == "run/d0001/r1" for e in events) and not fired["n"]:
            fired["n"] += 1
            raise SimulatedCrash("process died right after the action transaction committed")
        return seq

    db.commit_step = commit
    with pytest.raises(SimulatedCrash):
        asyncio.run(_start(study).run())
    st = RunnerState.model_validate(db.latest_snapshot(RUN)[1])
    assert st.env_state.step == 2 and st.decision_base is None  # committed boundary after the action
    assert db.get_request("run/d0002/r0") is None
    study.close()

    study2 = _open(tmp_path, MockAdapter(pol))
    final = _resume(study2)
    _assert_matches_baseline(study2, final, pol, baseline)
    study2.close()


def test_crash_while_a_request_was_in_flight_reissues_the_same_logical_request(tmp_path, baseline):
    target = "run/d0002/r0"
    pol = CountingPolicy()
    inner = MockAdapter(pol)

    class DiesInFlight:
        name = "mock"

        async def count_input_tokens(self, request):
            return await inner.count_input_tokens(request)

        async def generate(self, request, recorder):
            if request.logical_id == target:
                recorder.begin_attempt(request, 1)  # reservation made, request "sent", then the process dies
                raise SimulatedCrash("process died with an attempt in flight")
            return await inner.generate(request, recorder)

    study = _open(tmp_path, DiesInFlight())
    with pytest.raises(SimulatedCrash):
        asyncio.run(_start(study).run())
    row = study.db.get_request(target)
    assert row["status"] == "pending"
    first_hash = row["payload_hash"]
    (att,) = study.db.attempts_for(target)
    assert att["cost_status"] == "reserved"
    reservation = att["reserved_nanousd"]
    assert reservation == reservation_nanousd(16384, 2048, load_price("mock"))
    study.close()

    study2 = _open(tmp_path, MockAdapter(pol))  # reopening reconciles the interrupted attempt
    (att,) = study2.db.attempts_for(target)
    assert (att["cost_status"], att["cost_nanousd"], att["reserved_nanousd"]) == ("unknown", reservation, reservation)
    assert study2.db.ledger_status()["unknown_nanousd"] == reservation
    final = _resume(study2)
    _assert_matches_baseline(study2, final, pol, baseline)
    attempts = study2.db.attempts_for(target)
    assert [a["cost_status"] for a in attempts] == ["unknown", "reconciled"]
    assert {a["payload_hash"] for a in attempts} == {first_hash} == {study2.db.get_request(target)["payload_hash"]}
    assert study2.db.ledger_status()["unknown_nanousd"] == reservation  # never released as zero cost
    study2.close()


def test_recover_inflight_attempts_marks_reserved_as_unknown_and_keeps_the_charge(tmp_path):
    study = _open(tmp_path, MockAdapter(CountingPolicy()))
    req = ModelRequest(logical_id="x/d0000/r0", run_id="x", phase="exploration", input_items=[], tools=[],
                       params={"model": "mock"}, model_config_hash="h")
    aid = study.recorder.begin_attempt(req, 1)
    before = study.db.ledger_status()
    assert before["reserved_nanousd"] == study.recorder.reservation and before["unknown_nanousd"] == 0
    assert study.db.recover_inflight_attempts() == 1
    after = study.db.ledger_status()
    assert after["reserved_nanousd"] == 0 and after["unknown_nanousd"] == study.recorder.reservation
    (row,) = [a for a in study.db.all_attempts() if a["attempt_id"] == aid]
    assert row["status"] == "interrupted" and row["ended_at"] is not None
    assert study.db.recover_inflight_attempts() == 0  # idempotent
    study.close()


# --------------------------------------------------------------------------- pauses


class FailsOnce:
    """Adapter wrapper raising an infrastructure-type exception once at ``target``."""

    name = "mock"

    def __init__(self, inner, target: str, exc: Exception, where: str):
        self.inner, self.target, self.exc, self.where = inner, target, exc, where
        self.fired = False

    def _maybe(self, request, where):
        if where == self.where and request.logical_id == self.target and not self.fired:
            self.fired = True
            raise self.exc

    async def count_input_tokens(self, request):
        self._maybe(request, "count")
        return await self.inner.count_input_tokens(request)

    async def generate(self, request, recorder):
        self._maybe(request, "generate")
        return await self.inner.generate(request, recorder)


@pytest.mark.parametrize(
    "exc,where,status",
    [
        (ModelInfrastructureError("transport retries exhausted"), "generate", "paused_infrastructure"),
        (InputCountUnavailable("counting endpoint unavailable"), "count", "paused_count_unavailable"),
    ],
)
def test_infrastructure_pauses_do_not_consume_the_decision_allowance(tmp_path, baseline, exc, where, status):
    target = "run/d0001/r1"
    pol = CountingPolicy()
    adapter = FailsOnce(MockAdapter(pol), target, exc, where)
    study = _open(tmp_path, adapter)
    paused = asyncio.run(_start(study).run())
    assert paused.status == status and str(exc) in paused.status_detail
    assert study.db.get_run(RUN)["status"] == status
    resume_point = RunnerState.model_validate(study.db.latest_snapshot(RUN)[1])
    assert resume_point.status == "running"
    assert (resume_point.decision_index, resume_point.decision_requests) == (1, 1)
    assert resume_point.counters.model_requests == 3  # d0/r0, d0/r1, d1/r0 only
    assert study.db.get_result(target) is None
    assert pol.calls[target] == 0
    final = _resume(study)  # the infrastructure problem is gone
    _assert_matches_baseline(study, final, pol, baseline)
    assert final.counters.model_requests == baseline["model_requests"]
    study.close()


def test_spend_cap_pause_resumes_after_an_explicit_cap_raise(tmp_path, baseline):
    pol = CountingPolicy()
    reservation = reservation_nanousd(16384, 2048, load_price("mock"))
    cap_usd = str(Decimal(reservation + 1000) / Decimal(10**9))  # one reservation fits, two never do
    study = _open(tmp_path, MockAdapter(pol), cap_usd=cap_usd)
    paused = asyncio.run(_start(study).run())
    assert paused.status == "paused_spend_cap"
    assert dict(pol.calls) == {"run/d0000/r0": 1}
    led = study.db.ledger_status()
    assert led["attempts"] == 1 and led["reserved_nanousd"] == 0
    assert led["reconciled_nanousd"] + led["unknown_nanousd"] + reservation > led["cap_nanousd"]
    resume_point = RunnerState.model_validate(study.db.latest_snapshot(RUN)[1])
    assert resume_point.counters.model_requests == 1 and resume_point.decision_requests == 1
    assert study.db.get_request("run/d0000/r1")["status"] == "pending"
    spent_before = led["reconciled_nanousd"]
    study.close()

    with pytest.raises(SpendCapExceeded):  # a later command never raises the cap implicitly
        _open(tmp_path, MockAdapter(pol), cap_usd="1000")
    study2 = open_study(tmp_path, CFG, kind="smoke", adapter_kind="mock", cap_usd=Decimal("1000"),
                        allow_raise_cap=True, adapter=MockAdapter(pol))
    assert study2.db.ledger_status()["reconciled_nanousd"] == spent_before  # spent is never reset
    final = _resume(study2)
    _assert_matches_baseline(study2, final, pol, baseline)
    study2.close()
