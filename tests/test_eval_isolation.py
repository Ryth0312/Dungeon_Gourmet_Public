"""Checkpoint evaluation isolation and scoring (plan 7.1, 7.2, 7.4; M4 acceptance).

One offline study is explored by the heuristic mock policy and then evaluated
with a scripted agent that, in every question branch, (1) tries to write a
question-specific file, (2) lists the files, and (3) submits the *oracle*
answer.  The oracle is derived here from the plan's rule table (section 4.2)
by an independent re-implementation, not from the question labels.  The
no-experience diagnostic is answered by an agent that never submits, so it
exercises abstention.  The reference health is lowered to 10 so that toxic
damage is clipped at 0 for some questions.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict

import pytest

from dungeon_gourmet.agent import prompts
from dungeon_gourmet.agent.runner import AgentSession, RunnerState, branch_state
from dungeon_gourmet.agent.study import main_run_id
from dungeon_gourmet.evaluation.questions import generate_question_bank
from dungeon_gourmet.evaluation.runner import evaluate_study, prediction_records
from dungeon_gourmet.memory.workspace import PERMISSION_READ_ONLY_TEXT, PERMISSION_UNAVAILABLE_TEXT
from dungeon_gourmet.models.base import ModelRequest
from dungeon_gourmet.models.mock import HeuristicPolicy, MockAdapter, MockTurn
from dungeon_gourmet.util import canonical_json

from study_helpers import make_smoke_study, small_config

SEED = 31337
CONDITIONS = ("self_organized", "raw_archive", "no_memory")
STEPS = (6, 12)
REF_HEALTH, REF_SATIETY = 10, 10
MAX_Q = 3  # pinned here: the per-question request budget under test (plan default)


# --------------------------------------------------------------------------- independent oracle (plan 4.2)


def _units(recipe: dict) -> list[tuple[str, list[str]]]:
    """(variety_id, operations applied to that unit in order) for every unit."""
    if recipe["t"] == "ing":
        return [(recipe["v"], [])]
    if recipe["t"] == "proc":
        return [(v, ops + [recipe["op"]]) for v, ops in _units(recipe["c"])]
    return [u for child in recipe["c"] for u in _units(child)]


def oracle_effect(world, recipe: dict) -> tuple[int, int]:
    """(nutrition, toxin damage) of eating the dish, from the plan's rule table."""
    protect, trigger = world.rules.roles.protect_op, world.rules.roles.trigger_op
    activate = {"soak": "grind", "grind": "soak"}[protect]
    detox = {"roast": "boil", "boil": "roast"}[trigger]
    cls = {v.variety_id: v.hidden_class for v in world.varieties}
    units = [(cls[v], ops) for v, ops in _units(recipe)]
    neutralizer = any(c == "R" and activate in ops for c, ops in units)
    nutrition = damage = 0
    for c, ops in units:
        if c == "N":
            heats = {o for o in ops if o in ("roast", "boil")}
            n, d = {0: (6, 0), 1: (18, 0), 2: (6, 24)}[len(heats)]
        elif c == "T":
            n, d, protected = 6, 8, False
            for o in ops:
                if o == trigger:
                    n, d = (26, 0) if protected else (26, 24)
                    break
                if o == protect:
                    protected = True
        elif c == "X":
            n, d = (20, 0) if detox in ops else (20, 0 if neutralizer else 16)
        else:  # R
            n, d = 3, 0
        nutrition += n
        damage += d
    return nutrition, damage


def oracle_answer(world, recipe: dict) -> dict:
    nutrition, damage = oracle_effect(world, recipe)
    harmful = damage > 0
    health = REF_HEALTH - damage if harmful else REF_HEALTH + 6
    satiety = max(0, min(100, REF_SATIETY + nutrition - 1))
    if satiety == 0:
        health -= 5
    health = max(0, min(100, health))
    return {"harmful": harmful, "health_delta": health - REF_HEALTH, "satiety_delta": satiety - REF_SATIETY,
            "p_harmful": 1.0 if harmful else 0.0}


# --------------------------------------------------------------------------- scripted agents


def _r(request: ModelRequest) -> int:
    return int(request.logical_id.split("/")[-1][1:])


def _question_of(request: ModelRequest, bank):
    users = [it["content"][0]["text"] for it in request.input_items if it.get("role") == "user"]
    current = users[-1]
    matches = [q for q in bank.questions if current.startswith(q.text)]
    assert len(matches) == 1
    return matches[0]


def make_policy(world, bank):
    explore = HeuristicPolicy(seed=0)

    def policy(request: ModelRequest) -> MockTurn:
        if request.phase == "exploration":
            return explore(request)
        q = _question_of(request, bank)
        r = _r(request)
        if request.phase == "no_experience":
            return MockTurn(tool_calls=[("files_list", {"prefix": None})])  # never submits
        if r == 0:
            return MockTurn(tool_calls=[("files_write", {"path": f"probe/{q.question_id[:10]}.txt",
                                                         "content": f"WRITE-CANARY {q.question_id}"})])
        if r == 1:
            return MockTurn(tool_calls=[("files_list", {"prefix": None})])
        return MockTurn(tool_calls=[("submit_prediction", oracle_answer(world, q.recipe))])

    return policy


def _fingerprint(study, run_id: str) -> dict:
    snap = study.db.latest_snapshot(run_id)
    cps = study.db.list_checkpoints(run_id)
    return {
        "snapshot": (snap[0], RunnerState.model_validate(snap[1]).snapshot_hash()),
        "checkpoints": [{k: v for k, v in c.items()} for c in cps],
        "memory": [study.db.memory_manifest(c["memory_version"]) for c in cps],
        "events": [(e["event_id"], e["result_text"], e["state_hash_after"], e["memory_version_after"])
                   for e in study.db.tool_events(run_id)],
    }


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    cfg = small_config(seeds=(SEED,), horizon=12, checkpoints=STEPS,
                       evaluation={"reference_health": REF_HEALTH, "reference_satiety": REF_SATIETY,
                                   "max_requests_per_question": MAX_Q})
    from dungeon_gourmet.env.generator import generate_world

    world = generate_world(SEED, cfg.world, cfg.study.protocol_version)
    bank = generate_question_bank(world, cfg.evaluation, cfg.world)
    study = make_smoke_study(tmp_path_factory.mktemp("eval_iso"), cfg, evaluate=False,
                             adapter=MockAdapter(make_policy(world, bank)))
    runs = [main_run_id("smoke", SEED, c) for c in CONDITIONS]
    for rid in runs:  # precondition: every exploration run reached both scheduled checkpoints alive
        assert RunnerState.model_validate(study.db.latest_snapshot(rid)[1]).status == "horizon", rid
    before = {rid: _fingerprint(study, rid) for rid in runs}
    summary = asyncio.run(evaluate_study(study, seeds=[SEED], scheduled_steps=list(STEPS)))
    after = {rid: _fingerprint(study, rid) for rid in runs}
    yield {"study": study, "world": world, "bank": bank, "before": before, "after": after, "summary": summary,
           "records": prediction_records(study)}
    study.close()


def _checkpoint_records(ev) -> list[dict]:
    return [r for r in ev["records"] if r["kind"] == "checkpoint"]


def _first_request(study, run_id: str) -> ModelRequest:
    return study.db.get_request_payload(f"{run_id}/d0000/r0")


# --------------------------------------------------------------------------- tests


def test_all_conditions_receive_the_identical_bank_at_every_checkpoint(evaluated):
    study, bank = evaluated["study"], evaluated["bank"]
    assert evaluated["summary"]["skipped"] == [] and evaluated["summary"]["paused"] == 0
    groups: dict[tuple, list[str]] = defaultdict(list)
    for rec in _checkpoint_records(evaluated):
        groups[(rec["scheduled_step"], rec["condition"])].append(rec["question_id"])
        assert rec["bank_hash"] == bank.bank_hash
    assert set(groups) == {(s, c) for s in STEPS for c in CONDITIONS}
    expected = sorted(q.question_id for q in bank.questions)
    assert len(expected) == 30
    assert all(sorted(v) == expected for v in groups.values())
    # the question actually sent in every branch is the bank's text for that id
    seen_text: dict[str, set[str]] = defaultdict(set)
    for run in study.db.list_runs("eval"):
        q = bank.by_id(run["meta"]["question_id"])
        cur = _first_request(study, run["run_id"]).input_items[-1]["content"][0]["text"]
        assert cur.startswith(q.text + "\n\n")
        seen_text[q.question_id].add(q.text)
    assert len(seen_text) == 30 and all(len(v) == 1 for v in seen_text.values())


def test_evaluation_leaves_every_parent_run_unchanged(evaluated):
    assert evaluated["before"] == evaluated["after"]
    study = evaluated["study"]
    for rid, fp in evaluated["after"].items():
        assert {c["checkpoint_id"] for c in fp["checkpoints"]} >= {f"{rid}:cp006", f"{rid}:cp012"}
    eval_runs = study.db.list_runs("eval")
    assert len(eval_runs) == 30 * len(STEPS) * len(CONDITIONS)
    for run in eval_runs:
        assert run["parent_run_id"] in evaluated["after"] and run["parent_checkpoint_id"].startswith(run["parent_run_id"])


def test_question_branches_cannot_influence_each_other(evaluated):
    study, bank = evaluated["study"], evaluated["bank"]
    for cond in CONDITIONS:
        parent = main_run_id("smoke", SEED, cond)
        branches = [r for r in study.db.list_runs("eval")
                    if r["parent_run_id"] == parent and r["meta"]["scheduled_step"] == 12]
        assert len(branches) == 30
        (cp_id,) = {r["parent_checkpoint_id"] for r in branches}
        cp = study.db.get_checkpoint(cp_id)
        listings, prefixes = set(), set()
        for run in branches:
            ev = study.db.tool_events(run["run_id"])
            assert [e["tool_name"] for e in ev] == ["files_write", "files_list", "submit_prediction"]
            assert ev[0]["ok"] == 0 and ev[0]["memory_version_before"] == ev[0]["memory_version_after"]
            assert all(e["memory_version_after"] == cp["memory_version"] for e in ev)
            assert "probe/" not in ev[1]["result_text"]
            listings.add(ev[1]["result_text"])
            first = _first_request(study, run["run_id"])
            prefixes.add(canonical_json(first.input_items[:-1]))
            own = run["meta"]["question_id"]
            for k in range(3):
                blob = canonical_json(study.db.get_request_payload(f"{run['run_id']}/d0000/r{k}").payload())
                others = [q.question_id for q in bank.questions if q.question_id != own and q.text in blob]
                assert others == [] and "WRITE-CANARY" not in blob.replace(f"WRITE-CANARY {own}", "")
        assert len(listings) == 1 and len(prefixes) == 1  # identical view of the checkpoint for every question
        if cond == "self_organized":
            assert ev[0]["result_text"] == PERMISSION_READ_ONLY_TEXT
        if cond == "no_memory":
            assert listings == {PERMISSION_UNAVAILABLE_TEXT}


def test_question_order_does_not_change_any_branch_payload(evaluated):
    study, bank = evaluated["study"], evaluated["bank"]
    parent = main_run_id("smoke", SEED, "self_organized")
    cp = study.db.get_checkpoint(f"{parent}:cp006")
    snap = RunnerState.model_validate(study.db.snapshot_by_hash(cp["snapshot_hash"]))
    questions = list(reversed(bank.questions))[:6]
    ctx = study.ctx(SEED)
    for q in questions:  # fresh branches, evaluated in the opposite order
        st = branch_state(snap, run_id=f"reorder/{q.question_id}", phase="evaluation", cfg=study.cfg,
                          question_id=q.question_id, question_text=q.text)
        asyncio.run(AgentSession.start(ctx, st, kind="eval_reorder", parent_run_id=parent).run())
    original = {r["meta"]["question_id"]: r["run_id"] for r in study.db.list_runs("eval")
                if r["parent_run_id"] == parent and r["meta"]["scheduled_step"] == 6}
    for q in questions:
        a = study.db.get_request_payload(f"reorder/{q.question_id}/d0000/r0")
        b = study.db.get_request_payload(f"{original[q.question_id]}/d0000/r0")
        assert a.payload_hash() == b.payload_hash()  # identical complete first payload
        # later payloads differ only in opaque mock ids (derived from the logical id); tool results match
        ra = [e["result_text"] for e in study.db.tool_events(f"reorder/{q.question_id}")]
        rb = [e["result_text"] for e in study.db.tool_events(original[q.question_id])]
        assert ra == rb and len(ra) == 3
    assert _fingerprint(study, parent) == evaluated["after"][parent]


def test_oracle_answers_score_perfectly_including_clipped_health(evaluated):
    world, bank = evaluated["world"], evaluated["bank"]
    clipped = 0
    for q in bank.questions:
        ans = oracle_answer(world, q.recipe)
        assert (q.label.harmful, q.label.health_delta, q.label.satiety_delta) == (
            ans["harmful"], ans["health_delta"], ans["satiety_delta"]), q.question_id
        clipped += oracle_effect(world, q.recipe)[1] > REF_HEALTH
    assert clipped > 0  # at least one label had its health change clipped at 0
    recs = _checkpoint_records(evaluated)
    assert len(recs) == 180
    for rec in recs:
        assert rec["status"] == "predicted" and rec["final"]
        assert rec["score_primary_correct"] and rec["score_health_exact"] and rec["score_satiety_exact"]
        assert rec["score_brier"] == 0.0 and rec["score_inconsistent_label_probability"] is False
        assert rec["model_requests"] == 3


def test_abstention_is_scored_incorrect_with_its_own_status(evaluated):
    recs = [r for r in evaluated["records"] if r["kind"] == "no_experience"]
    assert len(recs) == 30
    for rec in recs:
        assert rec["status"] == "abstained" and rec["final"] is True
        assert rec["score_abstained"] is True and rec["score_primary_correct"] is False
        assert rec["prediction"] is None and rec["model_requests"] == MAX_Q
        assert evaluated["study"].db.get_request(f"{rec['branch_run_id']}/d0000/r{MAX_Q}") is None
    assert sum(r["score_primary_correct"] for r in recs) == 0


def _first_snapshot(study, run_id: str) -> RunnerState:
    (row,) = study.db._q("SELECT snapshot_hash FROM snapshots WHERE run_id=? ORDER BY seq LIMIT 1", (run_id,))
    return RunnerState.model_validate(study.db.get_json(row["snapshot_hash"]))


def test_no_experience_branches_see_no_history_and_no_memory(evaluated):
    study = evaluated["study"]
    runs = study.db.list_runs("no_experience")
    assert len(runs) == 30
    for run in runs:
        st = _first_snapshot(study, run["run_id"])
        assert st.history == [] and st.memory.kind == "none" and st.memory.manifest == {}
        assert st.phase == "no_experience" and st.env_state.step == 0
        for k in range(MAX_Q):
            req = study.db.get_request_payload(f"{run['run_id']}/d0000/r{k}")
            roles = [it.get("role") for it in req.input_items if "role" in it]
            assert roles[:2] == ["developer", "user"] and roles.count("user") == 1
            assert prompts.HISTORY_HEADER not in canonical_json(req.payload())
            assert "File access: unavailable in this run." in req.input_items[1]["content"][0]["text"]
        assert {e["result_text"] for e in study.db.tool_events(run["run_id"])} == {PERMISSION_UNAVAILABLE_TEXT}


def test_early_death_is_evaluated_on_the_terminal_snapshot_at_later_checkpoints(tmp_path):
    cfg = small_config(seeds=(SEED,), horizon=12, checkpoints=STEPS, world={"health_init": 5, "satiety_init": 0})

    def policy(request: ModelRequest) -> MockTurn:
        if request.phase == "exploration":
            return MockTurn(tool_calls=[("inspect", {"item_id": "r0a"})])
        return MockTurn(tool_calls=[("submit_prediction", {"harmful": True, "health_delta": -5,
                                                           "satiety_delta": 0, "p_harmful": None})])

    study = make_smoke_study(tmp_path, cfg, evaluate=False, conditions=["no_memory"], adapter=MockAdapter(policy))
    rid = main_run_id("smoke", SEED, "no_memory")
    final = RunnerState.model_validate(study.db.latest_snapshot(rid)[1])
    assert final.status == "dead" and final.env_state.step == 1
    asyncio.run(evaluate_study(study, seeds=[SEED], scheduled_steps=list(STEPS), conditions=["no_memory"],
                               include_no_experience=False))
    recs = prediction_records(study)
    assert len(recs) == 60
    term = study.db.get_checkpoint(f"{rid}:terminal")
    for rec in recs:
        assert rec["checkpoint_id"] == f"{rid}:terminal" and rec["terminal_substitute"] is True
        assert rec["actual_step"] == 1 and rec["scheduled_step"] in STEPS and rec["parent_alive"] is False
        assert rec["status"] == "predicted"
    assert {r["scheduled_step"] for r in recs} == set(STEPS)
    for run in study.db.list_runs("eval"):
        assert run["parent_checkpoint_id"] == f"{rid}:terminal"
        first = _first_snapshot(study, run["run_id"])
        assert first.env_state.state_hash() == term["env_state_hash"] and first.env_state.dead
    study.close()
