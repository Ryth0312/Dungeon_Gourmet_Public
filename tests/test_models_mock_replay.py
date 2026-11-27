"""Mock and replay adapters: determinism, no network, attempt accounting,
non-executable truncated calls, replay payload guarding, and the offline
heuristic development policy driven against the real simulator.
"""

from __future__ import annotations

import asyncio
import json
import socket
from typing import Any

import pytest
from pydantic import TypeAdapter

from dungeon_gourmet.config import ModelConfig, WorldConfig
from dungeon_gourmet.env.generator import generate_world, reset_world
from dungeon_gourmet.env.narration import narrate_event, render_observation
from dungeon_gourmet.env.observation import public_observation
from dungeon_gourmet.env.transition import step
from dungeon_gourmet.env.types import EnvAction
from dungeon_gourmet.models.base import (
    AttemptOutcome,
    ModelConfigurationError,
    ModelRequest,
    ModelResult,
)
from dungeon_gourmet.models.mock import HeuristicPolicy, MockAdapter, MockTurn, ScriptedPolicy, ScriptExhausted
from dungeon_gourmet.models.params import build_request_params
from dungeon_gourmet.models.replay import ReplayAdapter, ReplayMismatch
from dungeon_gourmet.tokens import count_tokens
from dungeon_gourmet.util import canonical_json

RW = "File access: read/write. You have a private file store for this run."
RO = "File access: read-only. The file store contains automatic records."
NONE = "File access: unavailable in this run."


class Recorder:
    """Strict recorder: every begun attempt must be ended exactly once."""

    def __init__(self) -> None:
        self.begun: list[tuple[str, int]] = []
        self.ended: dict[str, AttemptOutcome] = {}

    def begin_attempt(self, request: ModelRequest, attempt_no: int) -> str:
        aid = f"{request.logical_id}#{attempt_no}"
        assert aid not in {a for a, _ in self.begun}
        self.begun.append((aid, attempt_no))
        return aid

    def end_attempt(self, attempt_id: str, outcome: AttemptOutcome) -> None:
        assert attempt_id in {a for a, _ in self.begun}
        assert attempt_id not in self.ended, "attempt ended twice"
        self.ended[attempt_id] = outcome


def _fn(name: str, props: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "name": name,
        "strict": True,
        "parameters": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False},
    }


S = {"type": "string"}
NS = {"type": ["string", "null"]}
NI = {"type": ["integer", "null"]}
ENV_TOOLS = [
    _fn("inspect", {"item_id": S}),
    _fn("process", {"item_id": S, "operation": {"type": "string", "enum": ["soak", "grind", "roast", "boil"]}}),
    _fn("combine", {"item_id_a": S, "item_id_b": S}),
    _fn("consume", {"item_id": S}),
    _fn("move", {"carry_item_ids": {"type": "array", "items": S}}),
]
FILE_TOOLS = [
    _fn("files_list", {"prefix": NS}),
    _fn("files_read", {"path": S, "start_line": NI, "max_lines": NI}),
    _fn("files_search", {"query": S, "limit": NI}),
    _fn("files_write", {"path": S, "content": S}),
    _fn("files_delete", {"path": S}),
    _fn("compute", {"expression": S, "bindings_json": NS}),
]
PREDICT_TOOL = _fn(
    "submit_prediction",
    {"harmful": {"type": "boolean"}, "health_delta": {"type": "integer"}, "satiety_delta": {"type": "integer"},
     "p_harmful": {"type": ["number", "null"]}},
)
SCHEMA_PROPS = {t["name"]: set(t["parameters"]["properties"]) for t in ENV_TOOLS + FILE_TOOLS + [PREDICT_TOOL]}


def _msg(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "content": [{"type": "input_text", "text": text}]}


def _request(
    input_items: list[dict[str, Any]] | None = None,
    *,
    logical_id: str = "run0/d0/c0",
    tools: list[dict[str, Any]] | None = None,
    params: dict[str, Any] | None = None,
    run_id: str = "run0",
) -> ModelRequest:
    return ModelRequest(
        logical_id=logical_id,
        run_id=run_id,
        phase="exploration",
        input_items=input_items if input_items is not None else [_msg("developer", "Explore."), _msg("user", "Hi")],
        tools=tools if tools is not None else ENV_TOOLS + FILE_TOOLS,
        params=params if params is not None else build_request_params(ModelConfig()),
        model_config_hash="cfg",
    )


def _run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------- mock adapter


def test_mock_is_deterministic_and_ids_depend_only_on_logical_id() -> None:
    turn = MockTurn(tool_calls=[("inspect", {"item_id": "r1a"})], text="thinking aloud")
    req = _request()
    a = _run(MockAdapter(lambda r: turn).generate(req, Recorder()))
    b = _run(MockAdapter(lambda r: turn).generate(req, Recorder()))
    assert a.model_dump() == b.model_dump()
    c = _run(MockAdapter(lambda r: turn).generate(_request(logical_id="run0/d0/c1"), Recorder()))
    assert c.response_id != a.response_id
    assert c.tool_calls[0].call_id != a.tool_calls[0].call_id


def test_mock_output_shape_usage_and_single_attempt() -> None:
    req = _request()
    rec = Recorder()
    res = _run(MockAdapter(lambda r: MockTurn(tool_calls=[("process", {"item_id": "r1a", "operation": "soak"})], text="ok")).generate(req, rec))
    kinds = [it["type"] for it in res.output_items]
    assert kinds == ["reasoning", "message", "function_call"]
    assert res.output_items[0]["encrypted_content"].startswith("mock-enc-")
    fc = res.output_items[2]
    assert fc["status"] == "completed" and json.loads(fc["arguments"]) == {"item_id": "r1a", "operation": "soak"}
    cand = res.tool_calls[0]
    assert cand.complete and cand.arguments == {"item_id": "r1a", "operation": "soak"} and cand.call_id == fc["call_id"]
    assert res.visible_text == "ok"
    assert res.status == "completed" and res.requested_model == "gpt-6-luna" and res.actual_model == "mock:gpt-6-luna"
    # Input usage is the local count of the complete canonical payload.
    assert res.usage.input_tokens == count_tokens(canonical_json(req.payload()))
    assert _run(MockAdapter(lambda r: MockTurn()).count_input_tokens(req)) == res.usage.input_tokens
    assert res.usage.reasoning_tokens <= res.usage.output_tokens
    assert res.usage.total_tokens == res.usage.input_tokens + res.usage.output_tokens
    assert len(rec.begun) == 1 and len(rec.ended) == 1
    outcome = next(iter(rec.ended.values()))
    assert outcome.status == "ok" and outcome.charge == "usage" and outcome.usage == res.usage


def test_truncated_mock_call_is_never_executable() -> None:
    req = _request()
    res = _run(MockAdapter(lambda r: MockTurn(tool_calls=[("consume", {"item_id": "r1a"})], truncated_call=True)).generate(req, Recorder()))
    assert res.status == "incomplete" and res.incomplete_reason == "max_output_tokens"
    (cand,) = res.tool_calls
    assert cand.complete is False
    assert cand.arguments is None and cand.parse_error
    assert res.output_items[-1]["status"] == "incomplete"
    with pytest.raises(json.JSONDecodeError):
        json.loads(res.output_items[-1]["arguments"])
    # A length stop consumes the full output allowance.
    assert res.usage.output_tokens == req.params["max_output_tokens"]


def test_malformed_raw_arguments_are_reported_not_repaired() -> None:
    res = _run(MockAdapter(lambda r: MockTurn(tool_calls=[("move", '{"carry_item_ids": [')])).generate(_request(), Recorder()))
    (cand,) = res.tool_calls
    assert cand.arguments is None and cand.parse_error and cand.arguments_json == '{"carry_item_ids": ['
    res2 = _run(MockAdapter(lambda r: MockTurn(tool_calls=[("move", "[1, 2]")])).generate(_request(), Recorder()))
    assert res2.tool_calls[0].arguments is None and "not a JSON object" in res2.tool_calls[0].parse_error


def test_mock_rejects_model_override_before_any_attempt() -> None:
    rec = Recorder()
    params = {**build_request_params(ModelConfig()), "model": "gpt-6-luna-mini"}
    with pytest.raises(ModelConfigurationError, match="silent model override"):
        _run(MockAdapter(lambda r: MockTurn(), model_name="gpt-6-luna").generate(_request(params=params), rec))
    assert rec.begun == []


def test_mock_rejects_cache_breakpoints() -> None:
    items = [{"role": "user", "content": [{"type": "input_text", "text": "x", "prompt_cache_breakpoint": {}}]}]
    with pytest.raises(ModelConfigurationError, match="prompt_cache_breakpoint"):
        _run(MockAdapter(lambda r: MockTurn()).generate(_request(items), Recorder()))


def test_policy_failure_ends_the_attempt_and_propagates() -> None:
    rec = Recorder()
    policy = ScriptedPolicy([MockTurn(tool_calls=[("inspect", {"item_id": "a"})])])
    adapter = MockAdapter(policy)
    first = _run(adapter.generate(_request(logical_id="x1"), rec))
    assert first.tool_calls[0].arguments == {"item_id": "a"}
    assert policy.remaining == 0
    with pytest.raises(ScriptExhausted):
        _run(adapter.generate(_request(logical_id="x2"), rec))
    assert len(rec.begun) == 2 and set(rec.ended) == {"x1#1", "x2#1"}
    assert rec.ended["x2#1"].charge == "none"


def test_mock_generation_opens_no_socket(monkeypatch) -> None:
    attempts: list[Any] = []

    async def body() -> ModelResult:
        # Patch inside the running loop (the loop's own self-pipe already exists).
        monkeypatch.setattr(socket.socket, "connect", lambda self, addr: attempts.append(addr))
        monkeypatch.setattr(socket, "create_connection", lambda *a, **k: attempts.append(a))
        adapter = MockAdapter(HeuristicPolicy(seed=3))
        req = _request(_exploration_items(_first_observation_text(), RW))
        await adapter.count_input_tokens(req)
        return await adapter.generate(req, Recorder())

    res = asyncio.run(body())
    assert res.tool_calls
    assert attempts == []


# --------------------------------------------------------------------------- replay adapter


def test_replay_returns_recorded_result_unchanged_with_no_charge() -> None:
    req = _request()
    original = _run(MockAdapter(lambda r: MockTurn(tool_calls=[("inspect", {"item_id": "r1a"})])).generate(req, Recorder()))
    replay = ReplayAdapter.from_pairs([(req, original)])
    rec = Recorder()
    again = _run(replay.generate(_request(), rec))  # equal payload, fresh object
    assert again == original
    assert len(rec.begun) == 1
    outcome = rec.ended[f"{req.logical_id}#1"]
    assert outcome.charge == "none" and outcome.status == "ok"
    assert _run(replay.count_input_tokens(req)) == original.usage.input_tokens


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.model_copy(update={"input_items": r.input_items + [_msg("user", "extra")]}),
        lambda r: r.model_copy(update={"tools": r.tools[:-1]}),
        lambda r: r.model_copy(update={"params": {**r.params, "max_output_tokens": 4096}}),
        lambda r: r.model_copy(update={"logical_id": "unknown"}),
    ],
    ids=["history", "tools", "params", "missing-id"],
)
def test_replay_detects_any_payload_divergence(mutate) -> None:
    req = _request()
    original = _run(MockAdapter(lambda r: MockTurn()).generate(req, Recorder()))
    replay = ReplayAdapter.from_pairs([(req, original)])
    rec = Recorder()
    with pytest.raises(ReplayMismatch) as info:
        _run(replay.generate(mutate(req), rec))
    assert isinstance(info.value, ModelConfigurationError)
    assert rec.begun == []
    with pytest.raises(ReplayMismatch):
        _run(replay.count_input_tokens(mutate(req)))


def test_replay_rejects_inconsistent_recordings() -> None:
    req = _request()
    res = _run(MockAdapter(lambda r: MockTurn()).generate(req, Recorder()))
    with pytest.raises(ValueError):
        ReplayAdapter({"other-id": (req.payload_hash(), res)})
    with pytest.raises(ValueError):
        ReplayAdapter.from_pairs([(req, res), (req, res)])


# --------------------------------------------------------------------------- heuristic policy


WORLD_CFG = WorldConfig()


def _first_observation_text(seed: int = 101) -> str:
    world = generate_world(seed, WORLD_CFG, "dg-v1-draft")
    state = reset_world(world, WORLD_CFG)
    return render_observation(public_observation(world, state, None, WORLD_CFG))


def _exploration_items(observation: str, capability: str, chain: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    return [_msg("developer", "Explore this dungeon."), _msg("user", observation + "\n\n" + capability)] + (chain or [])


def _accessible_ids(observation: str) -> set[str]:
    ids = set()
    for line in observation.split("Accessible items", 1)[1].splitlines()[1:]:
        if not line.startswith("- "):
            break
        if ":" in line:
            ids.add(line[2:].split(":", 1)[0])
    return ids


def _decide(policy: HeuristicPolicy, items: list[dict[str, Any]], tools=None) -> MockTurn:
    return policy(_request(items, tools=tools))


def _assert_conforms(name: str, args: dict[str, Any]) -> None:
    assert set(args) == SCHEMA_PROPS[name], (name, args)


def test_heuristic_uses_only_accessible_ids_and_conforms_to_schemas() -> None:
    obs = _first_observation_text()
    ids = _accessible_ids(obs)
    assert ids
    for seed in range(4):
        turn = _decide(HeuristicPolicy(seed), _exploration_items(obs, NONE))
        ((name, args),) = turn.tool_calls
        _assert_conforms(name, args)
        mentioned = {v for k, v in args.items() if k.startswith("item_id")} | set(args.get("carry_item_ids") or [])
        assert mentioned <= ids


def test_heuristic_is_a_pure_function_of_the_public_payload() -> None:
    items = _exploration_items(_first_observation_text(), RW)
    p = HeuristicPolicy(seed=5)
    a = p(_request(items, logical_id="a", run_id="r1"))
    b = HeuristicPolicy(seed=5)(_request(items, logical_id="zzz", run_id="other"))
    assert a == b


def test_heuristic_cycles_through_inspect_process_consume_move() -> None:
    obs = _first_observation_text()
    names = set()
    for k in range(4):
        shifted = obs.replace("Step 0.", f"Step {k}.", 1)
        assert f"Step {k}." in shifted
        turn = _decide(HeuristicPolicy(0), _exploration_items(shifted, NONE))
        names.add(turn.tool_calls[0][0])
    assert {"inspect", "process", "move"} <= names
    assert names & {"consume", "combine"}


def test_heuristic_tries_a_different_action_after_an_error() -> None:
    obs = _first_observation_text()
    policy = HeuristicPolicy(1)
    chain: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i in range(6):
        turn = _decide(policy, _exploration_items(obs, NONE, chain))
        ((name, args),) = turn.tool_calls
        key = name + canonical_json(args)
        assert key not in seen, "repeated a rejected action"
        seen.add(key)
        call_id = f"c{i}"
        chain += [
            {"type": "function_call", "call_id": call_id, "name": name, "arguments": canonical_json(args), "status": "completed"},
            {"type": "function_call_output", "call_id": call_id, "output": "Action rejected (insufficient_water): Not enough water for that operation."},
        ]


def test_heuristic_move_carries_at_most_four_single_unit_ingredients() -> None:
    obs = _first_observation_text()
    for k in range(8):
        turn = _decide(HeuristicPolicy(0), _exploration_items(obs.replace("Step 0.", f"Step {k}.", 1), NONE))
        name, args = turn.tool_calls[0]
        if name == "move":
            carried = [i for i in args["carry_item_ids"] if not i.startswith("ration")]
            assert len(carried) <= 4
            assert set(args["carry_item_ids"]) <= _accessible_ids(obs)
            return
    pytest.fail("no move chosen within one cycle")


def test_heuristic_file_use_respects_stated_capability() -> None:
    obs = _first_observation_text()
    used: dict[str, set[str]] = {"rw": set(), "ro": set(), "none": set()}
    for label, cap in (("rw", RW), ("ro", RO), ("none", NONE)):
        for k in range(40):
            turn = _decide(HeuristicPolicy(2), _exploration_items(obs.replace("Step 0.", f"Step {k}.", 1), cap))
            name, args = turn.tool_calls[0]
            _assert_conforms(name, args)
            used[label].add(name)
    assert "files_write" in used["rw"]
    assert "files_write" not in used["ro"] and "files_search" in used["ro"]
    assert not any(n.startswith("files_") for n in used["none"])


def test_heuristic_does_not_repeat_memory_tool_within_a_decision() -> None:
    obs = _first_observation_text()
    for k in range(40):
        text = obs.replace("Step 0.", f"Step {k}.", 1)
        turn = _decide(HeuristicPolicy(2), _exploration_items(text, RW))
        name, args = turn.tool_calls[0]
        if name == "files_write":
            chain = [
                {"type": "function_call", "call_id": "w", "name": name, "arguments": canonical_json(args), "status": "completed"},
                {"type": "function_call_output", "call_id": "w", "output": "Wrote notes."},
            ]
            nxt = _decide(HeuristicPolicy(2), _exploration_items(text, RW, chain))
            assert nxt.tool_calls[0][0] in {"inspect", "process", "combine", "consume", "move"}
            return
    pytest.fail("policy never wrote a file")


def test_heuristic_prediction_searches_at_most_once_then_submits_valid_answer() -> None:
    tools = FILE_TOOLS + [PREDICT_TOOL]
    for q in range(12):
        question = f"Question {q}: you eat a dish of Vellum Root after soak then roast. Is it harmful?"
        items = [_msg("developer", "Evaluation."), _msg("user", question + "\n" + RO)]
        turn = _decide(HeuristicPolicy(0), items, tools)
        name, args = turn.tool_calls[0]
        if name == "files_search":
            items += [
                {"type": "function_call", "call_id": "s", "name": name, "arguments": canonical_json(args), "status": "completed"},
                {"type": "function_call_output", "call_id": "s", "output": "No matches."},
            ]
            name, args = _decide(HeuristicPolicy(0), items, tools).tool_calls[0]
        assert name == "submit_prediction"
        _assert_conforms(name, args)
        assert isinstance(args["harmful"], bool)
        assert isinstance(args["health_delta"], int) and isinstance(args["satiety_delta"], int)
        assert args["p_harmful"] is None or 0.0 <= args["p_harmful"] <= 1.0


def test_heuristic_drives_the_real_simulator_offline() -> None:
    """Closed loop: adapter output -> validated action -> simulator -> new observation."""
    world = generate_world(202, WORLD_CFG, "dg-v1-draft")
    state = reset_world(world, WORLD_CFG)
    adapter = MockAdapter(HeuristicPolicy(seed=7))
    action_adapter = TypeAdapter(EnvAction)
    last_event = None
    valid = invalid = memory_calls = 0
    rooms = {state.room}
    for decision in range(40):
        if state.dead:
            break
        obs_text = render_observation(public_observation(world, state, last_event, WORLD_CFG))
        chain: list[dict[str, Any]] = []
        for call_no in range(6):
            req = _request(_exploration_items(obs_text, RW, chain), logical_id=f"d{decision}/c{call_no}")
            res = _run(adapter.generate(req, Recorder()))
            (cand,) = res.tool_calls
            assert cand.complete and cand.arguments is not None
            if cand.name.startswith("files_"):
                memory_calls += 1
                output = "Wrote file."
            else:
                action = action_adapter.validate_python({"kind": cand.name, **cand.arguments})
                tr = step(world, state, action, WORLD_CFG)
                if tr.valid:
                    valid += 1
                    state, last_event = tr.state, tr.event
                    rooms.add(state.room)
                    break
                invalid += 1
                output = narrate_event(tr.event)
            chain += [it for it in res.output_items if it["type"] != "message"]
            chain.append({"type": "function_call_output", "call_id": cand.call_id, "output": output})
    assert valid >= 20
    assert len(rooms) >= 3
    assert memory_calls >= 1
    assert invalid <= valid
