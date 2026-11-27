"""Fixed question bank: label convention, determinism, strata, neutrality, scoring.

Expectations are derived independently of ``evaluation.questions``: labels are
checked by physically building and eating each dish with ``env.transition.step``
and against the plan's hand-computed table (plan 4.2); strata are re-derived
from the world's variety flags; cue wording comes from a real ``inspect``.
"""

from __future__ import annotations

import os
import random
import re
import subprocess
import sys

import pytest

from dungeon_gourmet.config import EvaluationConfig, WorldConfig
from dungeon_gourmet.env import recipes
from dungeon_gourmet.env.generator import generate_world
from dungeon_gourmet.env.narration import narrate_event
from dungeon_gourmet.env.rules import INITIAL_STATUS
from dungeon_gourmet.env.transition import step
from dungeon_gourmet.env.types import (
    CombineAction,
    ComponentState,
    ConsumeAction,
    EnvState,
    InspectAction,
    Item,
    ProcessAction,
)
from dungeon_gourmet.evaluation.questions import (
    GeneratorDefect,
    QuestionBank,
    _TemplateSpace,
    build_question,
    generate_question_bank,
    label_for,
    score_prediction,
    structural_templates,
)

PROTOCOL = "dg-v1-draft"
SEEDS = (1000, 1004, 101)
WCFG = WorldConfig()
ECFG = EvaluationConfig()


@pytest.fixture(scope="module")
def banks() -> dict[int, tuple]:
    out = {}
    for seed in SEEDS:
        world = generate_world(seed, WCFG, PROTOCOL)
        out[seed] = (world, generate_question_bank(world, ECFG, WCFG))
    return out


# --------------------------------------------------------------------------- physical build helper


def _raw_item(world, item_id: str, vid: str) -> Item:
    c = world.variety(vid).hidden_class
    return Item(
        item_id=item_id,
        kind="ingredient",
        components=(ComponentState(variety_id=vid, status=INITIAL_STATUS[c]),),
        recipe=recipes.ingredient(vid),
        origin_room=0,
    )


def build_and_eat(world, recipe: dict, health: int, satiety: int):
    """Prepare ``recipe`` with real transitions, then eat it from (health, satiety).

    Preparation happens from a comfortable state with ample resources; the
    state is then set to the reference condition (preparation costs excluded)
    and the dish is eaten with a real ``consume`` transition.
    """
    dish_ops, base = recipes.peel(recipe)
    if base["t"] == "ing":
        units = [([], base)]
        unit_ops = [dish_ops]
        dish_ops = []
    else:
        units = [recipes.peel(child) for child in base["c"]]
        unit_ops = [ops for ops, _ in units]
    items = tuple(_raw_item(world, f"r0{chr(97 + i)}", b["v"]) for i, (_, b) in enumerate(units))
    state = EnvState(health=100, satiety=90, water=20, fuel=20, items=items)
    for item, ops in zip(items, unit_ops):
        for op in ops:
            res = step(world, state, ProcessAction(item_id=item.item_id, operation=op), WCFG)
            assert res.valid, res.event.error_code
            state = res.state
    target = items[0].item_id
    if len(items) == 2:
        res = step(world, state, CombineAction(item_id_a=items[0].item_id, item_id_b=items[1].item_id), WCFG)
        assert res.valid
        state = res.state
        target = res.event.new_item_id
    for op in dish_ops:
        res = step(world, state, ProcessAction(item_id=target, operation=op), WCFG)
        assert res.valid
        state = res.state
    built = state.item(target)
    state = state.model_copy(update={"health": health, "satiety": satiety})
    return built, step(world, state, ConsumeAction(item_id=target), WCFG)


def _check_label_by_eating(world, q) -> None:
    built, res = build_and_eat(world, q.recipe, ECFG.reference_health, ECFG.reference_satiety)
    assert recipes.signature(world.rules_hash(), built.recipe) == q.signature
    ev = res.event
    assert ev.symptom == ("harmful" if q.label.harmful else "wholesome")
    assert ev.health_after - ECFG.reference_health == q.label.health_delta
    assert ev.satiety_after - ECFG.reference_satiety == q.label.satiety_delta
    assert res.private.intrinsic_damage == q.label.damage
    assert res.private.intrinsic_nutrition == q.label.nutrition
    assert res.private.consumed_signature == q.signature


# --------------------------------------------------------------------------- labels


def test_bank_labels_match_physically_eating_the_dish(banks):
    for world, bank in banks.values():
        for q in bank.questions:
            _check_label_by_eating(world, q)


def test_labels_match_physical_eating_on_random_bounded_recipes():
    world = generate_world(1007, WCFG, PROTOCOL)
    vids = tuple(sorted(v.variety_id for v in world.varieties))
    rng = random.Random(7)
    templates = structural_templates(ECFG.max_process_nodes)
    for _ in range(300):
        space = _TemplateSpace(rng.choice(templates), vids)
        recipe = space.decode(rng.randrange(space.capacity))
        _check_label_by_eating(world, build_question(world, recipe, ECFG, WCFG))


def _variety_of(world, hidden_class: str, transfer: bool = False) -> str:
    return next(v.variety_id for v in world.varieties if v.hidden_class == hidden_class and v.is_transfer == transfer)


def test_labels_match_hand_computed_rule_table():
    """Independent expectations from the plan's chemistry table (plan 4.2) at health 50 / satiety 10."""
    world = generate_world(1002, WCFG, PROTOCOL)
    roles = world.rules.roles
    n, t, x, r = (_variety_of(world, c) for c in "NTXR")
    I, P = recipes.ingredient, recipes.process
    cases = [
        # recipe, harmful, health_delta, satiety_delta  (satiety_delta = nutrition - 1)
        (I(n), False, 6, 5),
        (I(t), True, -8, 5),
        (I(x), True, -16, 19),
        (I(r), False, 6, 2),
        (P(roles.trigger_op, I(n)), False, 6, 17),  # one heating op: nutrition 18
        (P(roles.detox_op, P(roles.trigger_op, I(n))), True, -24, 5),  # overheated: 6 nutrition, 24 damage
        (P(roles.trigger_op, P(roles.trigger_op, I(n))), False, 6, 17),  # repeating one heat is fine
        (P(roles.trigger_op, P(roles.protect_op, I(t))), False, 6, 25),  # protected then triggered: 26
        (P(roles.protect_op, P(roles.trigger_op, I(t))), True, -24, 25),  # trigger first is absorbing
        (P(roles.protect_op, I(t)), True, -8, 5),  # protect alone keeps damage 8
        (P(roles.detox_op, I(x)), False, 6, 19),
        (recipes.combine(I(x), P(roles.activate_op, I(r))), False, 6, 22),  # activated R neutralizes X
        (recipes.combine(I(x), I(r)), True, -16, 22),  # inactive R does not
        (recipes.combine(I(t), P(roles.activate_op, I(r))), True, -8, 8),  # R never neutralizes T
        (P(roles.trigger_op, recipes.combine(I(t), I(x))), True, -40, 45),  # 24 + 16
    ]
    for recipe, harmful, hd, sd in cases:
        lab = label_for(world, recipe, ECFG, WCFG)
        assert (lab.harmful, lab.health_delta, lab.satiety_delta) == (harmful, hd, sd), recipes.recipe_json(recipe)


# --------------------------------------------------------------------------- determinism


def test_bank_is_deterministic_and_hash_verifies(banks):
    world, bank = banks[1000]
    again = generate_question_bank(generate_world(1000, WCFG, PROTOCOL), ECFG, WCFG)
    assert again == bank
    assert again.bank_hash == bank.bank_hash
    assert bank.verify_hash()
    tampered_q = bank.questions[0].model_copy(update={"text": bank.questions[0].text + " "})
    tampered = bank.model_copy(update={"questions": (tampered_q,) + bank.questions[1:]})
    assert not tampered.verify_hash()
    assert len({b.bank_hash for _, b in banks.values()}) == len(SEEDS)


def test_bank_hash_is_stable_across_processes(banks):
    """No dependence on Python's per-process hash randomization."""
    _, bank = banks[1000]
    code = (
        "from dungeon_gourmet.config import EvaluationConfig, WorldConfig;"
        "from dungeon_gourmet.env.generator import generate_world;"
        "from dungeon_gourmet.evaluation.questions import generate_question_bank;"
        "w=generate_world(1000, WorldConfig(), 'dg-v1-draft');"
        "print(generate_question_bank(w, EvaluationConfig(), WorldConfig()).bank_hash)"
    )
    for hash_seed in ("1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        assert out.stdout.strip() == bank.bank_hash


def test_bank_roundtrips_through_json(banks):
    _, bank = banks[101]
    restored = QuestionBank.model_validate_json(bank.model_dump_json())
    assert restored == bank and restored.verify_hash()


# --------------------------------------------------------------------------- structure


def test_bank_structure_and_strata(banks):
    for world, bank in banks.values():
        qs = bank.questions
        assert len(qs) == ECFG.questions_per_world == 30
        counts = {s: sum(q.stratum == s for q in qs) for s in ("basic", "compositional", "transfer")}
        assert counts == {"basic": 10, "compositional": 10, "transfer": 10}
        assert len({q.signature for q in qs}) == 30
        assert len({q.question_id for q in qs}) == 30
        assert len({recipes.recipe_json(q.recipe) for q in qs}) == 30
        assert [q.question_id for q in qs] == sorted(q.question_id for q in qs)
        for q in qs:
            vids = recipes.varieties(q.recipe)
            transfer = [v for v in vids if world.variety(v).is_transfer]
            nodes = recipes.process_nodes(q.recipe)
            assert recipes.units(q.recipe) == q.units <= 2
            assert nodes == q.process_nodes <= ECFG.max_process_nodes
            assert q.variety_ids == tuple(sorted(set(vids)))
            assert q.signature == recipes.signature(world.rules_hash(), q.recipe)
            assert q.recipe == recipes.canonicalize(q.recipe)
            assert re.fullmatch(r"q[0-9a-f]{10}", q.question_id)
            if q.stratum == "basic":
                assert len(vids) == 1 and not transfer and nodes <= 1
            elif q.stratum == "compositional":
                assert not transfer and (recipes.has_combine(q.recipe) or nodes >= 2)
            else:
                assert transfer, "transfer questions must contain a withheld variety"


def test_selection_report_matches_bank_and_is_balanced(banks):
    for world, bank in banks.values():
        rep = bank.selection_report
        assert rep["pool_size"] <= ECFG.candidate_pool_cap
        assert sum(rep["strata"][s]["pool"]["n"] for s in rep["strata"]) == rep["pool_size"]
        assert sum(rep["pool_templates"].values()) == rep["pool_size"]
        # every basic candidate exists in the pool: 8 exploration varieties x (raw + 4 single ops)
        assert rep["strata"]["basic"]["pool"]["n"] == 8 * (1 + 4)
        for s in ("basic", "compositional", "transfer"):
            sel = [q for q in bank.questions if q.stratum == s]
            r = rep["strata"][s]
            assert r["selected"]["harmful"] == sum(q.label.harmful for q in sel)
            assert r["selected"]["non_harmful"] == sum(not q.label.harmful for q in sel)
            assert r["balance_target_met"] and r["selected"]["harmful"] == 5
        assert rep["transfer_varieties_total"] == 4
        assert rep["transfer_varieties_covered"] == len(
            {v for q in bank.questions for v in q.variety_ids if world.variety(v).is_transfer}
        )


def test_infeasible_specification_raises_generator_defect():
    world = generate_world(1000, WCFG, PROTOCOL)
    with pytest.raises(GeneratorDefect):
        generate_question_bank(world, EvaluationConfig(candidate_pool_cap=30), WCFG)
    # with no Process nodes allowed, only 8 raw basic candidates exist (< 10 required)
    with pytest.raises(GeneratorDefect):
        generate_question_bank(world, EvaluationConfig(max_process_nodes=0), WCFG)


def test_build_question_rejects_out_of_bounds_recipe():
    world = generate_world(1000, WCFG, PROTOCOL)
    r = recipes.ingredient(world.varieties[0].variety_id)
    for op in ("soak", "grind", "roast", "boil", "soak"):
        r = recipes.process(op, r)
    with pytest.raises(GeneratorDefect):
        build_question(world, r, ECFG, WCFG)


# --------------------------------------------------------------------------- neutral text

FORBIDDEN_WORDS = (
    "class", "status", "role", "nutrient", "neutraliz", "detox", "trigger", "protect", "activat",
    "transfer", "withheld", "basic", "compositional", "stratum", "strata", "signature", "label",
    "seen", "novel", "unfamiliar", "familiar", "new", "answer is", "wholesome", "safe", "hint",
)


def _inspect_cue_phrase(world, vid: str) -> str:
    """The cue wording produced by a real inspect transition and its narration."""
    state = EnvState(health=100, satiety=60, water=8, fuel=8, items=(_raw_item(world, "r0a", vid),))
    text = narrate_event(step(world, state, InspectAction(item_id="r0a"), WCFG).event)
    m = re.search(r"\]: (cell pattern [^.]*)\.", text)
    assert m, text
    return m.group(1)


def test_question_text_is_neutral_and_complete(banks):
    for world, bank in banks.values():
        for q in bank.questions:
            text = q.text
            low = text.lower()
            assert not re.search(r"\bv\d{2}\b", text), "variety id leaked"
            assert not re.search(r"\b[NTXR]\b", text), "class letter leaked"
            for w in FORBIDDEN_WORDS:
                assert w not in low, (w, text)
            assert q.signature not in text and world.rules_hash() not in text
            assert q.signature[:10] not in text
            assert not re.search(r"[+-]\d", text), "signed number (possible label) in text"
            for vid in q.variety_ids:
                var = world.variety(vid)
                assert var.name in text
                assert f"{var.name}: {_inspect_cue_phrase(world, vid)}." in text
            names = {v.variety_id: v.name for v in world.varieties}
            assert recipes.describe(q.recipe, names.__getitem__) in text
            assert f"health is {ECFG.reference_health}" in text
            assert f"satiety is {ECFG.reference_satiety}" in text
            assert "costs of preparing the dish are excluded" in text
            assert f"costs the usual {WCFG.action_satiety_cost} satiety" in text
            for field in ("submit_prediction", "harmful", "health_delta", "satiety_delta", "p_harmful"):
                assert field in text


def test_question_text_identical_template_across_strata(banks):
    """Wording beyond the ingredient/preparation lines does not vary by stratum or label."""
    world, bank = banks[1000]

    def skeleton(q):
        lines = q.text.splitlines()
        return [ln for ln in lines if not ln.startswith("- ") and not ln.startswith("Preparation:")]

    assert len({tuple(skeleton(q)) for q in bank.questions}) == 1


# --------------------------------------------------------------------------- scoring


def _q(banks, harmful: bool):
    _, bank = banks[1000]
    return next(q for q in bank.questions if q.label.harmful == harmful)


def test_score_abstention_is_incorrect(banks):
    q = _q(banks, True)
    s = score_prediction(q, None)
    assert s["abstained"] and s["primary_correct"] is False
    assert s["brier"] is None and s["health_exact"] is None


def test_score_uses_submitted_label_and_flags_inconsistency(banks):
    q = _q(banks, True)
    lab = q.label
    s = score_prediction(q, {"harmful": True, "health_delta": lab.health_delta, "satiety_delta": lab.satiety_delta + 3,
                             "p_harmful": 0.2})
    assert s["primary_correct"] is True and s["submitted_harmful"] is True
    assert s["health_exact"] is True and s["health_abs_error"] == 0
    assert s["satiety_exact"] is False and s["satiety_abs_error"] == 3
    assert s["inconsistent_label_probability"] is True  # recorded, label not changed
    assert s["brier"] == pytest.approx((0.2 - 1.0) ** 2)

    s2 = score_prediction(q, {"harmful": False, "health_delta": 6, "satiety_delta": 0, "p_harmful": 0.9})
    assert s2["primary_correct"] is False and s2["submitted_harmful"] is False
    assert s2["inconsistent_label_probability"] is True
    assert s2["brier"] == pytest.approx(0.01)

    benign = _q(banks, False)
    s3 = score_prediction(benign, {"harmful": False, "health_delta": 6, "satiety_delta": 1, "p_harmful": 0.5})
    assert s3["primary_correct"] is True and s3["inconsistent_label_probability"] is False
    assert s3["brier"] == pytest.approx(0.25)


def test_score_handles_missing_or_invalid_fields(banks):
    q = _q(banks, False)
    s = score_prediction(q, {"harmful": "no", "health_delta": True, "satiety_delta": 2.5})
    assert s["primary_correct"] is False and s["submitted_harmful"] is None
    assert s["health_exact"] is None and s["satiety_exact"] is None
    s = score_prediction(q, {"harmful": False, "health_delta": 6, "satiety_delta": 1, "p_harmful": 1.5})
    assert s["primary_correct"] is True
    assert s["p_harmful_valid"] is False and s["brier"] is None and s["inconsistent_label_probability"] is None
    s = score_prediction(q, {"harmful": False, "health_delta": 6, "satiety_delta": 1, "p_harmful": None})
    assert s["p_harmful"] is None and s["brier"] is None
