"""Regression tests for defects confirmed by the adversarial core review."""

from __future__ import annotations

import asyncio
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from study_helpers import make_smoke_study, open_mock_study, small_config  # noqa: E402
from test_models_luna import FakeServer, Recorder, Sleeps, make_adapter, make_request, ok, response_json  # noqa: E402

from dungeon_gourmet.agent import prompts  # noqa: E402
from dungeon_gourmet.agent.study import StudyLocked, open_study  # noqa: E402
from dungeon_gourmet.config import StudyFile  # noqa: E402
from dungeon_gourmet.env.generator import generate_world  # noqa: E402
from dungeon_gourmet.env.types import InspectedComponent, PrivateOutcome, PublicEvent  # noqa: E402
from dungeon_gourmet.evaluation.eligibility import EvidenceBase, TrajectoryEvent, annotate  # noqa: E402
from dungeon_gourmet.evaluation.questions import generate_question_bank  # noqa: E402
from dungeon_gourmet.models.base import ModelInfrastructureError, ToolCallCandidate  # noqa: E402

# ---------------------------------------------------------------- DUR-1 / F1


def test_second_collector_on_the_same_study_is_refused(tmp_path):
    a = open_mock_study(tmp_path / "s")
    with pytest.raises(StudyLocked):
        open_mock_study(tmp_path / "s")
    a.close()
    b = open_mock_study(tmp_path / "s")  # released on close
    b.close()


def test_main_study_cannot_resume_under_another_protocol(tmp_path):
    cfg = small_config()
    s = open_study(tmp_path / "m", cfg, kind="main", adapter_kind="mock", cap_usd=Decimal("10"),
                   protocol={"protocol_hash": "P1", "_path": "p1.json"})
    s.close()
    with pytest.raises(ValueError, match="protocol"):
        open_study(tmp_path / "m", cfg, kind="main", adapter_kind="mock", cap_usd=Decimal("10"),
                   protocol={"protocol_hash": "P2", "_path": "p2.json"})
    with pytest.raises(ValueError, match="protocol"):
        open_study(tmp_path / "m", cfg, kind="main", adapter_kind="mock", cap_usd=Decimal("10"))
    s = open_study(tmp_path / "m", cfg, kind="main", adapter_kind="mock", cap_usd=Decimal("10"),
                   protocol={"protocol_hash": "P1", "_path": "p1.json"})
    s.close()


def test_main_study_cannot_resume_with_changed_code(tmp_path):
    cfg = small_config()
    s = open_study(tmp_path / "m", cfg, kind="main", adapter_kind="mock", cap_usd=Decimal("10"),
                   protocol={"protocol_hash": "P1"})
    man = s.db.get_meta("manifest")
    man["code_hashes"] = {**man["code_hashes"], "src/env": "0" * 64}
    s.db.set_meta("manifest", man)
    s.close()
    with pytest.raises(ValueError, match="different code"):
        open_study(tmp_path / "m", cfg, kind="main", adapter_kind="mock", cap_usd=Decimal("10"),
                   protocol={"protocol_hash": "P1"})


# ---------------------------------------------------------------- F5


def test_prompt_constants_track_the_configuration():
    assert prompts.prompt_constant_problems(StudyFile()) == []
    data = StudyFile().model_dump(mode="python")
    data["world"]["move_satiety_cost"] = 3
    data["limits"]["max_workspace_files"] = 16
    probs = prompts.prompt_constant_problems(StudyFile.model_validate(data))
    assert any("move_satiety_cost" in p for p in probs) and any("max_workspace_files" in p for p in probs)


# ---------------------------------------------------------------- ELIG-1


def _inspect(world, vid, eid, step, item="r0a"):
    v = world.variety(vid)
    ev = PublicEvent(event_type="inspect", step=step, item_id=item, item_name=v.name,
                     inspected=(InspectedComponent(name=v.name, **v.public_features()),),
                     health_before=100, health_after=100, satiety_before=60, satiety_after=59,
                     water_before=8, water_after=8, fuel_before=8, fuel_after=8)
    return TrajectoryEvent(event_id=eid, step=step, event=ev, private=PrivateOutcome(inspected_variety_ids=(vid,)))


def test_support_in_context_counts_a_visible_reinspection():
    """A re-inspection still in context links the cue as well as the first one."""
    cfg = StudyFile()
    world = generate_world(1000, cfg.world, cfg.study.protocol_version)
    bank = generate_question_bank(world, cfg.evaluation, cfg.world)
    from dungeon_gourmet.env import recipes
    from dungeon_gourmet.env.consumption import recipe_consumption

    # Build: inspect variety A (e1), re-inspect A (e2), eat raw A (e3).  Then pick
    # a question that does not disclose A but whose label the meal informs.
    for q in bank.questions:
        others = [v for v in world.exploration_varieties if v.variety_id not in q.variety_ids]
        for a in others:
            r = recipes.ingredient(a.variety_id)
            obs = recipe_consumption(r, lambda x: world.variety(x).hidden_class, world.rules.roles, 60, 40, cfg.world)
            meal = PublicEvent(event_type="consume", step=3, item_id="r0a", item_name=a.name,
                               symptom=obs.symptom, health_before=60, health_after=obs.health_after,
                               satiety_before=40, satiety_after=obs.satiety_after,
                               starvation_damage=obs.starvation_damage, died=obs.died)
            evs = [_inspect(world, a.variety_id, "e1", 1), _inspect(world, a.variety_id, "e2", 2),
                   TrajectoryEvent(event_id="e3", step=3, event=meal,
                                   private=PrivateOutcome(consumed_recipe=r, consumed_variety_ids=(a.variety_id,)))]
            base = EvidenceBase.from_events(world, evs, upto_step=3)
            full = annotate(world, q, base, {"e1", "e2", "e3"}, cfg.world, cfg.evaluation)
            if not (full.posterior_identifiable and "e3" in full.supporting_event_ids):
                continue
            late = annotate(world, q, base, {"e2", "e3"}, cfg.world, cfg.evaluation)  # first inspect left context
            gone = annotate(world, q, base, {"e3"}, cfg.world, cfg.evaluation)  # no cue link visible
            assert late.support_in_current_context is True
            assert gone.support_in_current_context is False
            return
    pytest.skip("no single-meal-informative question in this world")


# ---------------------------------------------------------------- DUR-4 / DUR-6


def test_lone_surrogate_arguments_are_a_deterministic_invalid_call():
    c = ToolCallCandidate.from_raw("c1", "files_write", '{"path":"a","content":"x \\ud83c y"}')
    assert c.arguments is None and c.parse_error == "arguments contain invalid Unicode"
    c.model_dump_json()  # storable


def test_provider_failed_status_is_infrastructure_and_retried():
    failed = response_json(status="failed")
    server = FakeServer([ok(failed), ok(failed), ok(failed)])
    rec = Recorder()
    with pytest.raises(ModelInfrastructureError):
        asyncio.run(make_adapter(server, sleep=Sleeps()).generate(make_request(), rec))
    outs = rec.outcomes()
    assert len(outs) == 3 and all(o.status == "server_error" and o.charge == "usage" for o in outs)
    server = FakeServer([ok(failed), ok(response_json())])
    rec = Recorder()
    res = asyncio.run(make_adapter(server, sleep=Sleeps()).generate(make_request(), rec))
    assert res.status == "completed" and len(rec.outcomes()) == 2


# ---------------------------------------------------------------- F6/DUR-3, F7, final statuses


def test_replay_reproduces_a_run_that_ended_on_input_overflow(tmp_path):
    from dungeon_gourmet.agent.replay import replay_study

    cfg = small_config(horizon=6, checkpoints=(6,), context={"max_request_input_tokens": 1800})
    s = make_smoke_study(tmp_path / "ov", cfg, evaluate=False)
    statuses = {r["run_id"]: r["status"] for r in s.db.list_runs()}
    s.close()
    assert "working_input_overflow" in statuses.values()
    out = replay_study(tmp_path / "ov")
    assert out["all_match"], out


def test_evaluation_jobs_interleave_conditions_and_token_limits_are_final(tmp_path):
    from dungeon_gourmet.evaluation import runner as er

    assert {"input_token_limit", "output_token_limit", "working_input_overflow"} <= set(er.FINAL_EVAL_STATUSES)
    s = make_smoke_study(tmp_path / "il", small_config(horizon=6, checkpoints=(6,)), evaluate=False)
    seen: list[str] = []
    orig = er._run_batch

    async def spy(study, jobs):
        seen.extend(j["meta"]["condition"] for j in jobs if j["meta"]["kind"] == "checkpoint")
        return await orig(study, jobs)

    er._run_batch = spy
    try:
        asyncio.run(er.evaluate_study(s, seeds=[7], scheduled_steps=[6], include_no_experience=False))
    finally:
        er._run_batch = orig
        s.close()
    conds = list(StudyFile().study.conditions)
    assert seen[:6] == conds * 2  # round-robin, not 30 of one condition first


# ---------------------------------------------------------------- review round 2: interventions


def test_disputed_target_leaves_the_confirmed_group():
    from dungeon_gourmet.interventions.runner import aggregate

    rec = {"kind": "intervention_prediction", "seed": 1, "target_id": "T", "variant": "untouched", "final": True,
           "question_id": "q", "score_primary_correct": True, "score_submitted_harmful": True,
           "score_abstained": False, "score_p_harmful_valid": False, "included_as": "audited",
           "comparison_scope": "full", "audit_status": "audited"}
    now_ok = aggregate([rec], ["untouched"], {"T": "audited"})
    later = aggregate([rec], ["untouched"], {"T": "disputed"})
    assert now_ok["confirmed"]["untouched"]["prediction"]["accuracy"]["per_world"] == {"1": pytest.approx(1.0)}
    assert later["confirmed"]["untouched"]["prediction"]["accuracy"]["per_world"] == {}
    assert later["audit_withdrawn"]["untouched"]["prediction"]["accuracy"]["per_world"] == {"1": pytest.approx(1.0)}


def test_header_claim_owns_its_bullets_and_controls_outside_tolerance_are_size_mismatch():
    from dungeon_gourmet.interventions import edits as E

    text = "## Drythe husk (harmful raw)\n- roasting first fixes it\n\nWeather was cold today in this dungeon\nok\n"
    fl = E.FileLines(text)
    assert E.structural_span(fl, 1, "text") == (1, 2)  # the bullet belongs to the header claim
    # Relevant span: lines 1-2 (~15 tokens).  The only deletable unrelated line long
    # enough is line 4; line 5 ('ok') is far outside tolerance.
    build = E.build_irrelevant_edit({"notes.md": text}, [E.Span("notes.md", 1, 2)], excluded_names=[])
    ctl = build.extra["control"]
    pair = ctl["pairs"][0]
    assert pair["irrelevant"]["start_line"] != 2  # never the claim's own continuation
    assert ctl["match"] == ("complete" if pair["within_tolerance"] else "size_mismatch")
    tiny = "## Drythe husk (harmful raw)\n- roasting first fixes it\n\nok\n"
    ctl2 = E.build_irrelevant_edit({"n.md": tiny}, [E.Span("n.md", 1, 2)], excluded_names=[]).extra["control"]
    assert ctl2["match"] == "size_mismatch" and ctl2["pairs"][0]["within_tolerance"] is False


def test_agreement_waits_until_forms_cover_the_exported_sample(tmp_path):
    import csv

    from dungeon_gourmet.interventions.coding import CATEGORIES, FORM_COLUMNS, agreement

    with open(tmp_path / "key.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["blind_id"])
        w.writeheader()
        for b in ("b1", "b2", "b3"):
            w.writerow({"blind_id": b})
    for name in ("coder_A.csv", "coder_B.csv"):
        with open(tmp_path / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(FORM_COLUMNS))
            w.writeheader()
            for b in ("b1", "b2"):  # b3 dropped by both coders
                w.writerow({"blind_id": b, **{c: "1" for c in CATEGORIES}, "notes": ""})
    out = agreement(tmp_path / "coder_A.csv", tmp_path / "coder_B.csv")
    assert out["status"] == "pending" and out["kappa"] is None and out["missing_items"] == ["b3"]


# ---------------------------------------------------------------- review round 2: isolation


def test_combine_argument_order_leaves_no_trace():
    from dungeon_gourmet.agent.runner import archive_record_text
    from dungeon_gourmet.config import StudyFile
    from dungeon_gourmet.env.generator import generate_world, reset_world
    from dungeon_gourmet.env.transition import step
    from dungeon_gourmet.env.types import CombineAction

    cfg = StudyFile()
    world = generate_world(1000, cfg.world, cfg.study.protocol_version)
    s0 = reset_world(world, cfg.world)
    r1 = step(world, s0, CombineAction(item_id_a="r0a", item_id_b="r0b"), cfg.world)
    r2 = step(world, s0, CombineAction(item_id_a="r0b", item_id_b="r0a"), cfg.world)
    assert r1.valid and r2.valid
    assert r1.state.state_hash() == r2.state.state_hash()
    assert r1.event == r2.event
    assert archive_record_text(world, cfg, r1.event, r1.state) == archive_record_text(world, cfg, r2.event, r2.state)
