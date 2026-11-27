"""Decision-episode runner acceptance tests (plan 5.1, 5.3, 6.2, 6.3, 7.1; M2-M3).

Scripted offline policies (``MockAdapter``) drive real sessions against the
real simulator, memory backends and SQLite store.  Assertions read back what
was durably recorded: provider payloads, tool events, snapshots and
checkpoints.  Mock output is a development artifact, never a Luna result.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from dungeon_gourmet.agent import prompts
from dungeon_gourmet.agent.context import history_hash
from dungeon_gourmet.agent.runner import (
    AgentSession,
    RunnerState,
    branch_state,
    initial_exploration_state,
)
from dungeon_gourmet.evaluation.questions import generate_question_bank
from dungeon_gourmet.memory.archive import ARCHIVE_READ_ONLY_TEXT
from dungeon_gourmet.memory.workspace import PERMISSION_READ_ONLY_TEXT, PERMISSION_UNAVAILABLE_TEXT
from dungeon_gourmet.models.base import ModelRequest
from dungeon_gourmet.models.mock import MockAdapter, MockTurn
from dungeon_gourmet.util import canonical_json, hash_obj

from study_helpers import make_smoke_study, open_mock_study, small_config

CHAIN_TYPES = {"reasoning", "function_call", "function_call_output"}
SEED = 7
CANARY_SEED = 31337  # cannot collide with any step, room, health or budget number


# --------------------------------------------------------------------------- helpers


def di(logical_id: str) -> tuple[int, int]:
    d, r = logical_id.split("/")[-2:]
    return int(d[1:]), int(r[1:])


class Keyed:
    """Policy keyed by (decision, request) parsed from the logical request id."""

    def __init__(self, script: Callable[[int, int, ModelRequest], MockTurn]):
        self.script = script
        self.calls: Counter[str] = Counter()

    def __call__(self, request: ModelRequest) -> MockTurn:
        self.calls[request.logical_id] += 1
        d, r = di(request.logical_id)
        return self.script(d, r, request)


def call(name: str, **args) -> MockTurn:
    return MockTurn(tool_calls=[(name, args)])


def inspect_(item: str) -> MockTurn:
    return call("inspect", item_id=item)


def write(path: str, content: str) -> MockTurn:
    return call("files_write", path=path, content=content)


def compute(expr: str) -> MockTurn:
    return call("compute", expression=expr, bindings_json=None)


ROOM0 = ["r0a", "r0b", "r0c", "r0d"]


def new_study(tmp: Path, script, cfg=None):
    pol = Keyed(script)
    study = open_mock_study(tmp, cfg or small_config(horizon=12, checkpoints=(6, 12)), adapter=MockAdapter(pol))
    return study, pol


def run(study, *, condition="self_organized", horizon=4, checkpoints=(), run_id="run") -> RunnerState:
    seed = study.cfg.study.pilot_seeds[0]
    st = initial_exploration_state(run_id=run_id, condition=condition, world=study.world(seed), cfg=study.cfg,
                                   horizon=horizon, checkpoint_steps=list(checkpoints))
    return asyncio.run(AgentSession.start(study.ctx(seed), st, kind=study.kind).run())


def payloads(study, run_id="run") -> dict[tuple[int, int], ModelRequest]:
    out = {}
    for row in study.db.run_requests(run_id):
        out[(row["decision_index"], row["request_index"])] = study.db.get_request_payload(row["logical_id"])
    return out


def text_of(item: dict) -> str:
    return item["content"][0]["text"]


def chain(req: ModelRequest) -> list[dict]:
    return [it for it in req.input_items if it.get("type") in CHAIN_TYPES or it.get("role") == "assistant"]


def events(study, run_id="run") -> list[dict]:
    return study.db.tool_events(run_id)


# --------------------------------------------------------------------------- continuation chains


def test_same_decision_chain_replays_reasoning_call_and_output_in_order(tmp_path):
    def script(d, r, req):
        if d == 0 and r == 0:
            return MockTurn(tool_calls=[("compute", {"expression": "6*7", "bindings_json": None})], text="aloud")
        if d == 0 and r == 1:
            return write("a.txt", "alpha")
        return inspect_(ROOM0[d % 4])

    study, _ = new_study(tmp_path, script)
    final = run(study, horizon=2)
    assert final.status == "horizon"
    reqs = payloads(study)
    res0 = study.db.get_result("run/d0000/r0")
    res1 = study.db.get_result("run/d0000/r1")
    c1 = chain(reqs[(0, 1)])
    assert [it.get("type") for it in c1] == ["reasoning", "message", "function_call", "function_call_output"]
    assert c1[:3] == res0.output_items  # replayed verbatim, opaque reasoning included
    assert c1[3]["call_id"] == c1[2]["call_id"] == res0.tool_calls[0].call_id
    assert c1[3]["output"] == "result: 42"
    c2 = chain(reqs[(0, 2)])
    assert c2[:4] == c1  # the chain only grows within the decision
    assert [it.get("type") for it in c2[4:]] == ["reasoning", "function_call", "function_call_output"]
    assert c2[4:6] == res1.output_items and c2[6]["call_id"] == res1.tool_calls[0].call_id
    assert c2[6]["output"] == events(study)[1]["result_text"]


def test_next_decision_boundary_drops_every_opaque_item_of_the_previous_decision(tmp_path):
    def script(d, r, req):
        if r == 0 and d < 2:
            return MockTurn(tool_calls=[("compute", {"expression": "1+1", "bindings_json": None})], text="visible")
        return inspect_(ROOM0[d % 4])

    study, _ = new_study(tmp_path, script)
    run(study, horizon=3)
    reqs = payloads(study)
    for d in (1, 2):
        first = reqs[(d, 0)]
        assert chain(first) == []
        prev_ids = set()
        for (dd, rr), req in reqs.items():
            if dd < d:
                res = study.db.get_result(req.logical_id)
                for it in res.output_items:
                    prev_ids.update(v for k, v in it.items() if k in ("id", "call_id", "encrypted_content"))
        blob = canonical_json(first.payload())
        assert prev_ids and not any(x in blob for x in prev_ids)
        # visible text and tool results survive as committed history text
        assert "You wrote: visible" in blob and "result: 2" in blob


# --------------------------------------------------------------------------- invalid / malformed / truncated


def test_invalid_env_action_keeps_the_step_costs_a_request_and_returns_the_fixed_error(tmp_path):
    def script(d, r, req):
        if d == 0 and r == 0:
            return call("consume", item_id="no-such-item")
        if d == 0 and r == 1:
            return call("process", item_id="r0a", operation="fry")
        if d == 0 and r == 2:
            return MockTurn(tool_calls=[("inspect", '{"item_id": ')])  # malformed JSON in a completed response
        return inspect_("r0a")

    study, _ = new_study(tmp_path, script)
    final = run(study, horizon=1)
    ev = events(study)
    assert [e["tool_name"] for e in ev] == ["consume", "process", "inspect", "inspect"]
    rejected = ev[0]
    assert rejected["ok"] == 0 and rejected["error_code"] == "unknown_item"
    assert rejected["result_text"] == "Action rejected (unknown_item): No accessible item has that id."
    for e in ev[:3]:
        assert e["env_step_before"] == e["env_step_after"] == 0
        assert e["state_hash_before"] == e["state_hash_after"]
        assert e["public_event"] is None or e["public_event"]["event_type"] == "invalid"
    assert ev[1]["error_code"] == "invalid_arguments" and "operation" in ev[1]["result_text"]
    assert ev[2]["error_code"] == "invalid_arguments" and ev[2]["result_text"].startswith("Error (invalid_arguments)")
    assert ev[3]["ok"] == 1 and ev[3]["env_step_after"] == 1
    c = final.counters
    assert c.model_requests == 4 and c.env_actions == 1 and c.invalid_env_actions == 1 and c.tool_errors == 3
    assert final.env_state.satiety == 59  # only the one valid inspect cost satiety
    outputs = [it["output"] for it in chain(payloads(study)[(0, 3)]) if it.get("type") == "function_call_output"]
    assert outputs == [e["result_text"] for e in ev[:3]]


def test_truncated_or_incomplete_calls_are_never_executed_or_replayed(tmp_path):
    def script(d, r, req):
        if r == 0:
            return MockTurn(tool_calls=[("files_write", {"path": "t.txt", "content": "TRUNCATED-CANARY"})],
                            truncated_call=True)
        if r == 1:
            return MockTurn(tool_calls=[("inspect", {"item_id": "r0a"})], status="incomplete",
                            incomplete_reason="max_output_tokens")
        return inspect_("r0b")

    study, _ = new_study(tmp_path, script)
    final = run(study, horizon=1)
    ev = events(study)
    assert [(e["tool_name"], json.loads(e["args_json"])) for e in ev] == [("inspect", {"item_id": "r0b"})]
    assert final.memory.manifest == {}
    reqs = payloads(study)
    assert len(reqs) == 3
    assert reqs[(0, 1)].input_items == reqs[(0, 0)].input_items  # nothing of the truncated response replayed
    assert reqs[(0, 2)].input_items == reqs[(0, 0)].input_items
    assert "TRUNCATED-CANARY" not in canonical_json(reqs[(0, 2)].payload())
    c = final.counters
    assert c.model_requests == 3 and c.incomplete_responses == 2 and c.no_call_responses == 2
    assert c.output_tokens >= 2 * study.cfg.model.max_output_tokens  # length stops still consume usage
    assert ev[0]["public_event"]["item_id"] == "r0b"


def test_only_the_first_of_two_calls_is_executed_and_both_are_answered(tmp_path):
    def script(d, r, req):
        if d == 0 and r == 0:
            return MockTurn(tool_calls=[("files_write", {"path": "a.txt", "content": "A"}),
                                        ("files_write", {"path": "b.txt", "content": "B"})])
        if d == 0:
            return inspect_("r0a")
        if d == 1:
            return MockTurn(tool_calls=[("inspect", {"item_id": "r0b"}),
                                        ("files_write", {"path": "c.txt", "content": "C"})])
        return inspect_("r0c")

    study, _ = new_study(tmp_path, script)
    final = run(study, horizon=3, checkpoints=(2,))
    assert sorted(final.memory.manifest) == ["a.txt"]
    ev = events(study)
    assert [(e["tool_name"], e["ok"], e["error_code"]) for e in ev] == [
        ("files_write", 1, None), ("files_write", 0, "not_executed"), ("inspect", 1, None),
        ("inspect", 1, None), ("files_write", 0, "not_executed"), ("inspect", 1, None),
    ]
    assert ev[1]["result_text"] == "Error (not_executed): only one tool call is executed per response."
    assert ev[1]["memory_version_before"] == ev[1]["memory_version_after"]
    c = chain(payloads(study)[(0, 1)])
    assert [it["type"] for it in c] == ["reasoning", "function_call", "function_call", "function_call_output",
                                       "function_call_output"]
    assert [c[3]["call_id"], c[4]["call_id"]] == [c[1]["call_id"], c[2]["call_id"]]
    # an env action followed by an extra call still leaves a clean, branchable boundary
    cp = study.db.get_checkpoint("run:cp002")
    at_cp = RunnerState.model_validate(study.db.snapshot_by_hash(cp["snapshot_hash"]))
    assert at_cp.pending_blocks == [] and at_cp.turn_items == []
    assert [(b.decision_index, b.tool_name) for b in at_cp.history][-2:] == [(1, "inspect"), (1, "files_write")]
    branch_state(at_cp, run_id="b", phase="evaluation", cfg=study.cfg, question_id="q", question_text="?")


# --------------------------------------------------------------------------- explicit limits


def test_decision_budget_exhaustion_normalizes_the_boundary(tmp_path):
    def script(d, r, req):
        if r == 0:
            return write("keep.txt", "JUST-WRITTEN")
        return compute(f"{r}+0")

    study, pol = new_study(tmp_path, script)
    final = run(study, horizon=5)
    assert final.status == "decision_budget_exhausted"
    assert sum(pol.calls.values()) == 6 == final.counters.model_requests  # no seventh request
    assert final.env_state.step == 0
    assert final.turn_items == [] and final.pending_blocks == [] and final.decision_base is None
    assert [b.tool_name for b in final.history] == ["files_write"] + ["compute"] * 5
    assert "keep.txt" in final.memory.manifest
    cps = study.db.list_checkpoints("run")
    assert [(c["checkpoint_id"], c["actual_step"], c["terminal"], c["alive"]) for c in cps] == [
        ("run:terminal", 0, 1, 1)
    ]
    term = RunnerState.model_validate(study.db.snapshot_by_hash(cps[0]["snapshot_hash"]))
    assert term.snapshot_hash() == final.snapshot_hash()
    assert study.db.get_run("run")["status"] == "decision_budget_exhausted"


def test_run_level_request_limit_is_an_explicit_status(tmp_path):
    cfg = small_config(horizon=12, checkpoints=(6, 12), limits={"max_model_requests_per_main_run": 3})
    study, pol = new_study(tmp_path, lambda d, r, req: inspect_(ROOM0[d % 4]), cfg)
    final = run(study, horizon=10)
    assert final.status == "request_limit" and final.env_state.step == 3
    assert sum(pol.calls.values()) == 3
    budget_lines = [re.search(r"Remaining model calls: (\d+) of (\d+)", text_of(p.input_items[-1])).groups()
                    for _, p in sorted(payloads(study).items())]
    assert budget_lines == [("3", "3"), ("2", "3"), ("1", "3")]
    assert study.db.get_checkpoint("run:terminal")["actual_step"] == 3


def test_working_input_overflow_terminates_instead_of_sending(tmp_path):
    big = " ".join(f"word{i}" for i in range(300))
    script = lambda d, r, req: write("big.txt", big) if r == 0 else inspect_("r0a")  # noqa: E731
    probe, _ = new_study(tmp_path / "probe", script)
    seed = probe.cfg.study.pilot_seeds[0]
    st = initial_exploration_state(run_id="run", condition="self_organized", world=probe.world(seed),
                                   cfg=probe.cfg, horizon=3, checkpoint_steps=[])
    sess = AgentSession(probe.ctx(seed), st)
    sess._start_decision()
    first_count = asyncio.run(probe.adapter.count_input_tokens(sess.build_request("run/d0000/r0")))
    probe.close()

    cap = first_count + 50
    study, pol = new_study(tmp_path / "real", script,
                           small_config(horizon=12, checkpoints=(6, 12), context={"max_request_input_tokens": cap}))
    final = run(study, horizon=3)
    assert final.status == "working_input_overflow"
    assert sum(pol.calls.values()) == 1  # the overflowing second request was never generated
    assert study.db.get_record("input_count", "run/d0000/r0")["input_tokens"] == first_count
    assert study.db.get_record("input_count", "run/d0000/r1")["input_tokens"] > cap
    assert study.db.get_request("run/d0000/r1") is None
    assert "big.txt" in final.memory.manifest and [b.tool_name for b in final.history] == ["files_write"]
    assert study.db.get_checkpoint("run:terminal")["actual_step"] == 0


def test_horizon_and_death_are_distinct_terminal_outcomes(tmp_path):
    study, _ = new_study(tmp_path / "h", lambda d, r, req: inspect_(ROOM0[d % 4]))
    final = run(study, horizon=3)
    assert final.status == "horizon" and final.env_state.step == 3 and not final.env_state.dead
    t = study.db.get_checkpoint("run:terminal")
    assert t["actual_step"] == 3 and t["alive"] == 1

    lethal = small_config(horizon=12, checkpoints=(6, 12), world={"health_init": 5, "satiety_init": 0})
    study2, pol = new_study(tmp_path / "d", lambda d, r, req: inspect_("r0a"), lethal)
    final2 = run(study2, horizon=10)
    assert final2.status == "dead" and final2.env_state.dead and final2.env_state.step == 1
    assert final2.env_state.health == 0 and sum(pol.calls.values()) == 1
    t2 = study2.db.get_checkpoint("run:terminal")
    assert t2["actual_step"] == 1 and t2["alive"] == 0


def test_scheduled_checkpoints_reference_the_committed_boundary_snapshot(tmp_path):
    def script(d, r, req):
        if d == 1 and r == 0:
            return write("n.txt", "x")
        return inspect_(ROOM0[d % 4])

    study, _ = new_study(tmp_path, script)
    final = run(study, horizon=4, checkpoints=(2, 4))
    rows = {c["checkpoint_id"]: c for c in study.db.list_checkpoints("run")}
    assert set(rows) == {"run:cp002", "run:cp004", "run:terminal"}
    snaps = study.db._q("SELECT seq, snapshot_hash, env_step FROM snapshots WHERE run_id='run' ORDER BY seq")
    for cid, step in (("run:cp002", 2), ("run:cp004", 4)):
        cp = rows[cid]
        st = RunnerState.model_validate(study.db.snapshot_by_hash(cp["snapshot_hash"]))
        assert cp["scheduled_step"] == cp["actual_step"] == st.env_state.step == step
        assert st.decision_base is None and st.turn_items == [] and st.pending_blocks == []
        assert cp["env_state_hash"] == st.env_state.state_hash()
        assert cp["history_hash"] == history_hash(st.history)
        assert cp["memory_version"] == st.memory.version
        assert cp["counters"] == st.counters.model_dump(mode="json")
        first_at_step = next(s for s in snaps if s["env_step"] == step)
        assert first_at_step["snapshot_hash"] == cp["snapshot_hash"]
    assert rows["run:cp004"]["snapshot_hash"] == rows["run:terminal"]["snapshot_hash"]
    assert final.snapshot_hash() == rows["run:terminal"]["snapshot_hash"]


# --------------------------------------------------------------------------- memory isolation


@pytest.mark.parametrize("condition,denial", [("raw_archive", ARCHIVE_READ_ONLY_TEXT),
                                              ("no_memory", PERMISSION_UNAVAILABLE_TEXT)])
def test_writes_are_denied_without_changing_the_memory_version(tmp_path, condition, denial):
    def script(d, r, req):
        if d == 0 and r == 0:
            return write("x.txt", "WRITE-CANARY")
        if d == 1 and r == 0:
            return call("files_delete", path="steps/step_0001.txt")
        if d == 1 and r == 1:
            return write("steps/step_0001.txt", "OVERWRITE-CANARY")
        return inspect_(ROOM0[d % 4])

    study, _ = new_study(tmp_path, script)
    final = run(study, condition=condition, horizon=2)
    file_events = [e for e in events(study) if e["tool_name"].startswith("files_")]
    assert len(file_events) == 3
    for e in file_events:
        assert e["ok"] == 0 and e["error_code"] == "permission_denied" and e["result_text"] == denial
        assert e["memory_version_before"] == e["memory_version_after"]
    blobs = [study.db.get_blob(h).decode() for h in final.memory.manifest.values()]
    assert not any("CANARY" in b for b in blobs)
    if condition == "no_memory":
        assert final.memory.manifest == {}
    else:
        assert sorted(final.memory.manifest) == ["steps/step_0001.txt", "steps/step_0002.txt"]


def test_raw_archive_records_only_canonical_validated_actions(tmp_path):
    def script(d, r, req):
        if d == 0:
            return [
                MockTurn(tool_calls=[("consume", {"item_id": "ITEM-CANARY write this down"})], text="PROSE-CANARY"),
                compute('"COMPUTE-CANARY"'),
                write("notes.txt", "WRITE-CANARY"),
                call("files_search", query="SEARCH-CANARY", limit=None),
                call("process", item_id="r0a", operation="soak"),
            ][r]
        return call("move", carry_item_ids=["r0a", "ration-1"])

    study, _ = new_study(tmp_path, script)
    final = run(study, condition="raw_archive", horizon=2)
    assert final.status == "horizon"
    valid_env = [e for e in events(study) if e["is_env_action"] and e["ok"]]
    assert [e["tool_name"] for e in valid_env] == ["process", "move"]
    paths = sorted(final.memory.manifest)
    assert paths == ["steps/step_0001.txt", "steps/step_0002.txt"]
    texts = [study.db.get_blob(final.memory.manifest[p]).decode("utf-8") for p in paths]
    for e, text in zip(valid_env, texts):
        assert text.startswith(f"step: {e['env_step_after']}\n")
        assert f"action: {canonical_json(e['public_event']['action'])}\n" in text
        assert e["result_text"] in text
    joined = "\n".join(texts)
    assert "CANARY" not in joined and "write this down" not in joined
    assert '"carry_item_ids":["r0a","ration-1"]' in texts[1]  # canonical (sorted) arguments


def test_self_organized_files_persist_across_decisions_beyond_the_window(tmp_path):
    def script(d, r, req):
        if req.phase == "evaluation":
            return [write("facts.txt", "EVAL-OVERWRITE"),
                    call("files_read", path="facts.txt", start_line=None, max_lines=None),
                    call("submit_prediction", harmful=False, health_delta=6, satiety_delta=5, p_harmful=None)][r]
        if d == 0 and r == 0:
            return write("facts.txt", "PERSIST-CANARY")
        if d == 3 and r == 0:
            return call("files_read", path="facts.txt", start_line=None, max_lines=None)
        return inspect_(ROOM0[d % 4])

    cfg = small_config(horizon=12, checkpoints=(6, 12), context={"history_text_tokens": 150})
    study, _ = new_study(tmp_path, script, cfg)
    final = run(study, horizon=4)
    reqs = payloads(study)
    assert "PERSIST-CANARY" in canonical_json(reqs[(1, 0)].payload())  # still in the window at d1
    assert "PERSIST-CANARY" not in canonical_json(reqs[(3, 0)].payload())  # left the visible window
    read_out = [it["output"] for it in chain(reqs[(3, 1)]) if it.get("type") == "function_call_output"]
    assert read_out == ["facts.txt, lines 1-1 of 1:\n1| PERSIST-CANARY"]
    assert study.db.get_blob(final.memory.manifest["facts.txt"]).decode() == "PERSIST-CANARY"

    # evaluation branches read the same files but cannot write them
    before = study.db.latest_snapshot("run")
    br = branch_state(final, run_id="evalb", phase="evaluation", cfg=study.cfg, question_id="q",
                      question_text="Question text.")
    est = asyncio.run(AgentSession.start(study.ctx(SEED), br, kind="eval", parent_run_id="run").run())
    assert est.status == "predicted"
    bev = events(study, "evalb")
    assert (bev[0]["ok"], bev[0]["result_text"]) == (0, PERMISSION_READ_ONLY_TEXT)
    assert bev[1]["result_text"].endswith("1| PERSIST-CANARY")
    assert est.memory == final.memory
    assert study.db.latest_snapshot("run") == before


# --------------------------------------------------------------------------- whole-study payload checks


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    study = make_smoke_study(tmp_path_factory.mktemp("runner_smoke"), small_config(seeds=(CANARY_SEED,)))
    yield study
    study.close()


def _all_requests(study) -> list[tuple[dict, ModelRequest]]:
    out = []
    for run_row in study.db.list_runs():
        for row in study.db.run_requests(run_row["run_id"]):
            out.append((run_row, study.db.get_request_payload(row["logical_id"])))
    return out


def test_tool_schemas_and_params_are_identical_across_exploration_conditions(smoke):
    reqs = _all_requests(smoke)
    explo = [(r, p) for r, p in reqs if p.phase == "exploration"]
    assert {r["condition"] for r, _ in explo} == {"self_organized", "raw_archive", "no_memory"}
    assert len({hash_obj(p.tools) for _, p in explo}) == 1
    assert len({hash_obj(p.params) for _, p in reqs}) == 1  # one model configuration everywhere
    evals = [p for r, p in reqs if p.phase in ("evaluation", "no_experience")]
    assert evals and len({hash_obj(p.tools) for p in evals}) == 1
    names = [t["name"] for t in explo[0][1].tools]
    assert "submit_prediction" not in names and {"files_write", "compute", "move"} <= set(names)
    # the first request of each condition differs only in the factual capability block
    firsts = {r["condition"]: p for r, p in explo if p.logical_id.endswith("/d0000/r0")}
    normalized = set()
    for cond, p in firsts.items():
        cur = text_of(p.input_items[-1])
        cap = prompts.capability_block(cond, "exploration")
        assert cap in cur
        normalized.add(canonical_json(p.input_items[:-1]) + cur.replace(cap, "<CAP>"))
    assert len(normalized) == 1


VARIETY_ID = re.compile(r"\bv(0[1-9]|1[0-2])\b")
HIDDEN_WORDS = re.compile(
    r"\b(overheated|unprotected|protected|triggered\w*|detoxed|inactive|protect_op|trigger_op|activate_op|"
    r"detox_op|protect|trigger|activate|detox|neutrali[sz]\w*|hidden_class|cue_to_class|is_transfer|"
    r"rules_hash|world_config_hash)\b",
    re.IGNORECASE,
)
HEX64 = re.compile(r"\b[0-9a-f]{64}\b")


def _leaks(text: str, world, banks) -> list[str]:
    found = []
    if m := VARIETY_ID.search(text):
        found.append(f"variety id {m.group(0)}")
    if m := HIDDEN_WORDS.search(text):
        found.append(f"hidden word {m.group(0)}")
    if "cooked:" in text:
        found.append("status cooked:")
    if world.rules_hash() in text or world.world_config_hash in text:
        found.append("rules/config hash")
    if HEX64.search(text):
        found.append("64-hex digest")
    if re.search(rf"\b{world.seed}\b", text):
        found.append("seed")
    if "study.sqlite" in text or "researcher" in text.lower():
        found.append("researcher storage")
    for q in banks:
        if q.signature in text or q.question_id in text:
            found.append("question signature/id")
    return found


def test_hidden_state_canaries_never_reach_a_payload_or_tool_error(smoke):
    world = smoke.world(CANARY_SEED)
    bank = generate_question_bank(world, smoke.cfg.evaluation, smoke.cfg.world).questions
    reqs = _all_requests(smoke)
    assert len(reqs) > 200
    phases = Counter(p.phase for _, p in reqs)
    assert phases["exploration"] and phases["evaluation"] and phases["no_experience"]
    leaks = []
    for _, p in reqs:
        leaks += [f"{p.logical_id}: {x}" for x in _leaks(canonical_json(p.payload()), world, bank)]
        stack = list(p.input_items)
        while stack:  # no researcher-only key anywhere in the input items
            obj = stack.pop()
            if isinstance(obj, dict):
                bad = {"label", "stratum", "signature", "recipe", "variety_id", "seed"} & set(obj)
                leaks += [f"{p.logical_id}: key {k}" for k in bad]
                stack.extend(obj.values())
            elif isinstance(obj, list):
                stack.extend(obj)
    for run_row in smoke.db.list_runs():
        for e in smoke.db.tool_events(run_row["run_id"]):
            if not e["ok"]:
                leaks += [f"tool error {e['event_id']}: {x}" for x in _leaks(e["result_text"], world, bank)]
    assert not leaks, leaks[:20]
