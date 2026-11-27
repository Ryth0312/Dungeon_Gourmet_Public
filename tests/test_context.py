"""Visible-history window and request construction (plan 5.3, 6.2; M2 acceptance).

Expectations are derived independently of ``agent.context``: the window rule
is re-implemented by brute force over every suffix, and request contents are
read back from the recorded provider payloads, i.e. exactly what an adapter
would send.
"""

from __future__ import annotations

import asyncio
import random

import pytest

from dungeon_gourmet.agent import prompts
from dungeon_gourmet.agent.context import SEP, SEP_TOKENS, HistoryBlock, make_block, select_history
from dungeon_gourmet.agent.runner import AgentSession, RunnerState, initial_exploration_state
from dungeon_gourmet.models.base import ModelRequest
from dungeon_gourmet.models.mock import MockAdapter, MockTurn
from dungeon_gourmet.tokens import count_tokens

from study_helpers import open_mock_study, small_config

CHAIN_TYPES = {"reasoning", "function_call", "function_call_output"}
ITEMS = ["r0a", "r0b", "r0c", "r0d"]


# --------------------------------------------------------------------------- helpers


def _di(logical_id: str) -> tuple[int, int]:
    d, r = logical_id.split("/")[-2:]
    return int(d[1:]), int(r[1:])


def _text(item: dict) -> str:
    return item["content"][0]["text"]


def _payloads(study, run_id: str) -> list[ModelRequest]:
    rows = sorted(study.db.run_requests(run_id), key=lambda r: (r["decision_index"], r["request_index"]))
    return [study.db.get_request_payload(r["logical_id"]) for r in rows]


def _block(i: int, tokens: int) -> HistoryBlock:
    return HistoryBlock(block_id=f"b{i}", decision_index=i, env_step=i, tool_name="compute", text=f"t{i}",
                        tokens=tokens)


def _brute_force_suffix(blocks: list[HistoryBlock], budget: int) -> list[HistoryBlock]:
    """Longest suffix whose cost sum(tokens) + (n-1)*sep fits the budget (budget >= 0)."""
    sep = count_tokens("\n\n")

    def cost(n: int) -> int:
        return sum(b.tokens for b in blocks[len(blocks) - n:]) + max(0, n - 1) * sep

    n = max(k for k in range(len(blocks) + 1) if cost(k) <= budget)
    return blocks[len(blocks) - n:] if n else []


def compute_then_inspect(request: ModelRequest) -> MockTurn:
    """Two requests per decision: a compute call, then an inspect action."""
    d, r = _di(request.logical_id)
    if r == 0:
        return MockTurn(tool_calls=[("compute", {"expression": f"{d}*1000+7", "bindings_json": None})])
    return MockTurn(tool_calls=[("inspect", {"item_id": ITEMS[d % 4]})])


def _run(study, *, horizon: int, condition: str = "self_organized", run_id: str = "ctx-run") -> RunnerState:
    seed = study.cfg.study.pilot_seeds[0]
    st = initial_exploration_state(run_id=run_id, condition=condition, world=study.world(seed), cfg=study.cfg,
                                   horizon=horizon, checkpoint_steps=[])
    return asyncio.run(AgentSession.start(study.ctx(seed), st, kind=study.kind).run())


# --------------------------------------------------------------------------- unit rules


def test_separator_cost_matches_the_pinned_tokenizer():
    assert SEP == "\n\n"
    assert SEP_TOKENS == count_tokens("\n\n")


def test_select_history_is_the_longest_fitting_suffix_on_random_inputs():
    rng = random.Random(20261126)
    for _ in range(400):
        blocks = [_block(i, rng.randint(1, 60)) for i in range(rng.randint(0, 12))]
        budget = rng.randint(0, 400)
        got = select_history(blocks, budget)
        assert got == _brute_force_suffix(blocks, budget)
        # it is a true suffix of the very same (unsplit, unmodified) block objects
        assert all(a is b for a, b in zip(got, blocks[len(blocks) - len(got):]))


def test_select_history_never_skips_over_a_block_that_does_not_fit():
    blocks = [_block(0, 5), _block(1, 100), _block(2, 5), _block(3, 5)]
    # [b0, b2, b3] would fit 20 tokens, but it is not a suffix: b1 breaks contiguity
    assert [b.block_id for b in select_history(blocks, 20)] == ["b2", "b3"]


def test_select_history_budget_boundaries():
    blocks = [_block(0, 10), _block(1, 10), _block(2, 10)]
    exact = 30 + 2 * SEP_TOKENS
    assert [b.block_id for b in select_history(blocks, exact)] == ["b0", "b1", "b2"]
    assert [b.block_id for b in select_history(blocks, exact - 1)] == ["b1", "b2"]
    assert select_history(blocks, 9) == []  # the newest block alone does not fit
    assert select_history(blocks, 0) == []
    assert select_history([_block(0, 1)], 0) == []
    assert select_history([], 100) == []


def test_make_block_keeps_call_and_result_together_and_counts_its_own_text():
    b = make_block(block_id="e1", decision_index=3, env_step=7, tool_name="files_read",
                   call_text='> files_read({"path":"a"})', result_text="a, lines 1-1 of 1:\n1| x",
                   visible_text="  thinking  ")
    assert b.text == '[step 7]\nYou wrote: thinking\n> files_read({"path":"a"})\na, lines 1-1 of 1:\n1| x'
    assert b.tokens == count_tokens(b.text)


# --------------------------------------------------------------------------- integration


@pytest.fixture(scope="module")
def windowed(tmp_path_factory):
    """8 decisions x (compute, inspect) with a 150-token history allowance."""
    cfg = small_config(horizon=8, checkpoints=(4, 8), context={"history_text_tokens": 150})
    study = open_mock_study(tmp_path_factory.mktemp("ctx_window"), cfg, adapter=MockAdapter(compute_then_inspect))
    final = _run(study, horizon=8)
    yield study, final, _payloads(study, "ctx-run")
    study.close()


def test_every_decision_starts_with_the_expected_history_suffix(windowed):
    study, final, payloads = windowed
    assert final.status == "horizon" and final.env_state.step == 8
    assert len(final.history) == 16  # every visible exchange was committed
    budget = study.cfg.context.history_text_tokens
    firsts = [p for p in payloads if _di(p.logical_id)[1] == 0]
    assert len(firsts) == 8
    for p in firsts:
        d = _di(p.logical_id)[0]
        before = [b for b in final.history if b.decision_index < d]
        expected = _brute_force_suffix(before, budget)
        users = [_text(it) for it in p.input_items if it.get("role") == "user"]
        if expected:
            assert len(users) == 2
            assert users[0] == prompts.HISTORY_HEADER + "\n\n" + "\n\n".join(b.text for b in expected)
        else:
            assert len(users) == 1 and prompts.HISTORY_HEADER not in users[0]
        assert users[-1].startswith(f"Step {d}.")  # current observation is last


def test_old_blocks_leave_the_window_as_history_grows(windowed):
    _, final, payloads = windowed
    first_block = final.history[0]  # decision 0's compute exchange
    assert "0*1000+7" in first_block.text
    by_decision = {_di(p.logical_id)[0]: p for p in payloads if _di(p.logical_id)[1] == 0}
    assert first_block.text in _text(by_decision[1].input_items[1])  # still visible one decision later
    last = by_decision[7]
    hist_text = _text(last.input_items[1])
    assert "0*1000+7" not in str(last.payload())  # gone from the complete payload, not merely the window
    assert first_block.text not in hist_text
    shown = sum(1 for b in final.history if b.decision_index < 7 and b.text in hist_text)
    assert 0 < shown < 14  # window is non-empty but strictly smaller than the full history


def test_base_prefix_is_frozen_within_a_decision_and_the_chain_only_appends(windowed):
    _, _, payloads = windowed
    by_decision: dict[int, list[ModelRequest]] = {}
    for p in payloads:
        by_decision.setdefault(_di(p.logical_id)[0], []).append(p)
    for d, reqs in by_decision.items():
        r0, r1 = reqs
        assert r1.input_items[: len(r0.input_items)] == r0.input_items
        added = r1.input_items[len(r0.input_items):]
        assert [it["type"] for it in added] == ["reasoning", "function_call", "function_call_output"]
        assert r0.tools == r1.tools and r0.params == r1.params


def test_zero_history_ablation_keeps_only_instructions_observation_and_current_chain(tmp_path):
    cfg = small_config(horizon=4, checkpoints=(2, 4), context={"history_text_tokens": 0})
    study = open_mock_study(tmp_path, cfg, adapter=MockAdapter(compute_then_inspect))
    final = _run(study, horizon=4)
    assert final.status == "horizon"
    assert len(final.history) == 8  # visible blocks are still committed; they are just not shown
    payloads = _payloads(study, "ctx-run")
    assert len(payloads) == 8
    for p in payloads:
        d, r = _di(p.logical_id)
        items = p.input_items
        assert items[0]["role"] == "developer" and _text(items[0]) == prompts.EXPLORATION_INSTRUCTIONS
        assert items[1]["role"] == "user" and _text(items[1]).startswith(f"Step {d}.")
        rest = items[2:]
        assert all(it.get("type") in CHAIN_TYPES for it in rest)
        assert len(rest) == 3 * r  # exactly this decision's replayable chain
        assert prompts.HISTORY_HEADER not in str(p.payload())
        own_call_ids = {it["call_id"] for it in rest if it["type"] == "function_call"}
        assert {it["call_id"] for it in rest if it["type"] == "function_call_output"} == own_call_ids
    study.close()
