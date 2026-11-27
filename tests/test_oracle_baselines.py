"""Oracle labels (plan 7.2), oracle solvability and blind baselines (plan 4.3, M1).

Assertions are limited to facts the design guarantees; the baseline table is
printed (run with ``-s``) as a diagnostic, never checked against a desired
ranking.
"""

from __future__ import annotations

import random

import pytest
from pydantic import ValidationError

from dungeon_gourmet.config import StudyConfig, WorldConfig
from dungeon_gourmet.env import recipes
from dungeon_gourmet.env.baselines import (
    PolicyStats,
    all_four_ops,
    all_four_ops_permutations,
    all_role_mappings,
    always_move,
    baseline_report,
    blind_consume,
    default_policies,
    format_baseline_summary,
    harmless_classes,
    max_harmless_classes,
    rations_only,
    rollout,
    run_policy,
    universal_safe_sequences,
)
from dungeon_gourmet.env.generator import enumerate_rule_family, generate_world, reset_world
from dungeon_gourmet.env.oracle import (
    ProbeState,
    build_recipe_actions,
    evaluate_recipe,
    oracle_policy,
    simulate_recipe,
    staged_state,
)
from dungeon_gourmet.env.types import OPERATIONS, ConsumeAction, InspectAction, MoveAction

CFG = WorldConfig()
PV = StudyConfig().protocol_version
VALIDATION_SEEDS = list(StudyConfig().validation_seeds)
HORIZON = StudyConfig().main_horizon
OTHER = {"soak": "grind", "grind": "soak", "roast": "boil", "boil": "roast"}
REF = ProbeState.reference()

WORLD = generate_world(5150, CFG, PV)
ROLES = WORLD.rules.roles
PROTECT, TRIGGER = ROLES.protect_op, ROLES.trigger_op
ACTIVATE, DETOX = OTHER[PROTECT], OTHER[TRIGGER]


def vid(cls: str, transfer: bool = False) -> str:
    return next(v.variety_id for v in WORLD.varieties if v.hidden_class == cls and v.is_transfer == transfer)


def chain(v: str, *ops: str) -> dict:
    r = recipes.ingredient(v)
    for op in ops:
        r = recipes.process(op, r)
    return r


# --------------------------------------------------------------------------- label convention


def test_reference_probe_is_health_50_satiety_10():
    assert (REF.health, REF.satiety) == (50, 10)


@pytest.mark.parametrize(
    "name,recipe,harmful,health_after,satiety_after",
    [
        # Values from plan 4.2/4.3: safe food +6 health; satiety += nutrition - 1 (consume cost).
        ("cooked N", lambda: chain(vid("N"), "roast"), False, 56, 10 + 18 - 1),
        ("raw N", lambda: chain(vid("N")), False, 56, 10 + 6 - 1),
        ("raw X", lambda: chain(vid("X")), True, 50 - 16, 10 + 20 - 1),
        ("detoxed X", lambda: chain(vid("X"), DETOX), False, 56, 10 + 20 - 1),
        ("safe T", lambda: chain(vid("T"), PROTECT, TRIGGER), False, 56, 10 + 26 - 1),
        ("toxic T", lambda: chain(vid("T"), TRIGGER, PROTECT), True, 50 - 24, 10 + 26 - 1),
        ("protected T", lambda: chain(vid("T"), PROTECT), True, 50 - 8, 10 + 6 - 1),
        ("overheated N", lambda: chain(vid("N"), "boil", "roast"), True, 50 - 24, 10 + 6 - 1),
        ("X+active R", lambda: recipes.combine(chain(vid("X")), chain(vid("R"), ACTIVATE)), False, 56, 10 + 23 - 1),
        ("X+inactive R", lambda: recipes.combine(chain(vid("X")), chain(vid("R"))), True, 50 - 16, 10 + 23 - 1),
        ("transfer T safe", lambda: chain(vid("T", True), PROTECT, TRIGGER), False, 56, 10 + 26 - 1),
    ],
)
def test_reference_labels(name, recipe, harmful, health_after, satiety_after):
    out = evaluate_recipe(WORLD, recipe(), REF, CFG)
    assert out.harmful is harmful
    assert out.symptom == ("harmful" if harmful else "wholesome")
    assert (out.health_after, out.satiety_after) == (health_after, satiety_after)
    assert out.health_delta == health_after - 50
    assert out.satiety_delta == satiety_after - 10
    assert out.starvation_damage == 0 and out.died is False


def test_clipping_edge_cases_keep_intrinsic_label():
    safe = chain(vid("N"), "roast")
    full = evaluate_recipe(WORLD, safe, ProbeState(health=100, satiety=100), CFG)
    assert (full.health_delta, full.satiety_delta, full.harmful) == (0, 0, False)
    near = evaluate_recipe(WORLD, safe, ProbeState(health=98, satiety=90), CFG)
    assert (near.health_after, near.health_delta, near.satiety_after) == (100, 2, 100)
    lethal = evaluate_recipe(WORLD, chain(vid("N"), "roast", "boil"), ProbeState(health=10, satiety=10), CFG)
    assert (lethal.health_after, lethal.health_delta, lethal.died, lethal.harmful) == (0, -10, True, True)
    # At satiety 0 even the least nutritious food (R, 3) prevents starvation:
    # harmfulness is never caused by starvation.
    starving = evaluate_recipe(WORLD, chain(vid("R")), ProbeState(health=50, satiety=0), CFG)
    assert (starving.starvation_damage, starving.satiety_after, starving.harmful) == (0, 2, False)


def test_probe_validation():
    with pytest.raises(ValidationError):
        ProbeState(health=0, satiety=10)
    with pytest.raises(ValidationError):
        ProbeState(health=10, satiety=-1)
    with pytest.raises(ValueError):
        evaluate_recipe(WORLD, chain(vid("N")), ProbeState(health=101, satiety=10), CFG)
    with pytest.raises(ValueError):
        evaluate_recipe(WORLD, chain(vid("N")), ProbeState(health=50, satiety=101), CFG)
    with pytest.raises(KeyError):
        evaluate_recipe(WORLD, recipes.ingredient("v99"), REF, CFG)


def _random_recipe(rng: random.Random, vids: list[str]) -> dict:
    budget = rng.randint(0, 4)

    def c(v: str, k: int) -> dict:
        return chain(v, *(rng.choice(OPERATIONS) for _ in range(k)))

    if rng.random() < 0.4:
        return c(rng.choice(vids), budget)
    ka = rng.randint(0, budget)
    kb = rng.randint(0, budget - ka)
    dish = recipes.combine(c(rng.choice(vids), ka), c(rng.choice(vids), kb))
    for _ in range(budget - ka - kb):
        dish = recipes.process(rng.choice(OPERATIONS), dish)
    return dish


@pytest.mark.parametrize("seed", VALIDATION_SEEDS[:3])
def test_labels_match_physical_execution(seed):
    """Every recipe program executes in the simulator and matches its label."""
    world = generate_world(seed, CFG, PV)
    vids = [v.variety_id for v in world.varieties]
    rng = random.Random(seed)
    for _ in range(120):
        recipe = _random_recipe(rng, vids)
        probe = ProbeState(health=rng.randint(1, 100), satiety=rng.randint(0, 100))
        assert evaluate_recipe(world, recipe, probe, CFG) == simulate_recipe(world, recipe, probe, CFG)


def test_true_rule_via_cues_reproduces_labels_and_candidates_differ():
    rng = random.Random(7)
    vids = [v.variety_id for v in WORLD.varieties]
    recipes_ = [_random_recipe(rng, vids) for _ in range(150)]
    truth = [evaluate_recipe(WORLD, r, REF, CFG) for r in recipes_]
    for r, t in zip(recipes_, truth):
        assert evaluate_recipe(WORLD, r, REF, CFG, rules=WORLD.rules) == t
    differing = 0
    for cand in enumerate_rule_family():
        if cand.key() == WORLD.rules.key():
            continue
        if any(evaluate_recipe(WORLD, r, REF, CFG, rules=cand).harmful != t.harmful for r, t in zip(recipes_, truth)):
            differing += 1
    assert differing == 95  # every wrong candidate is refuted by some recipe in a rich sample


def test_build_recipe_actions_uses_distinct_fresh_units_and_is_pure():
    v = vid("X")
    state = staged_state(WORLD, CFG, [v])
    dish = recipes.combine(chain(v), chain(v, DETOX))
    assert build_recipe_actions(WORLD, state, dish) is None  # needs two units, only one present
    state2 = staged_state(WORLD, CFG, [v, v])
    before = state2.state_hash()
    prog = build_recipe_actions(WORLD, state2, dish)
    assert prog is not None and state2.state_hash() == before
    used = {getattr(a, "item_id", None) for a in prog.actions} | {
        x for a in prog.actions for x in (getattr(a, "item_id_a", None), getattr(a, "item_id_b", None))
    }
    assert {"p1", "p2"} <= used
    assert prog.item_id == "d1"
    assert build_recipe_actions(WORLD, state2, chain(vid("R"))) is None


# --------------------------------------------------------------------------- blind sequences


@pytest.mark.parametrize("roles", all_role_mappings(), ids=lambda r: f"{r.protect_op}-{r.trigger_op}")
def test_no_universal_safe_sequence(roles):
    assert universal_safe_sequences(roles, max_len=4) == []
    assert universal_safe_sequences(roles, max_len=6) == []  # not an artifact of the length bound
    # Each single requirement is satisfiable, just not jointly (derived from plan 4.2):
    p, t = roles.protect_op, roles.trigger_op
    assert harmless_classes((p, t), roles) == {"N", "T", "R"}  # X still toxic
    assert harmless_classes((OTHER[t],), roles) == {"N", "X", "R"}  # T still damage 8
    assert harmless_classes((p, t, OTHER[t]), roles) == {"T", "X", "R"}  # N overheated
    assert max_harmless_classes(roles) == 3


def test_there_are_exactly_four_role_mappings():
    assert {(r.protect_op, r.trigger_op) for r in all_role_mappings()} == {
        ("soak", "roast"), ("soak", "boil"), ("grind", "roast"), ("grind", "boil")
    }


# --------------------------------------------------------------------------- rollouts


def test_run_policy_counts_invalid_attempts_without_advancing():
    world = generate_world(VALIDATION_SEEDS[0], CFG, PV)

    def always_invalid(w, s, c):
        return ConsumeAction(item_id="nothing")

    stats = run_policy(world, always_invalid, 50, CFG, max_attempts=17)
    assert (stats.steps, stats.invalid_actions, stats.stop_reason, stats.alive) == (0, 17, "attempt_limit", True)
    assert (stats.final_health, stats.final_satiety) == (CFG.health_init, CFG.satiety_init)

    flip = {"n": 0}

    def alternating(w, s, c):
        flip["n"] += 1
        return InspectAction(item_id="nothing") if flip["n"] % 2 else MoveAction(carry_item_ids=())

    stats = run_policy(world, alternating, 6, CFG)
    assert (stats.steps, stats.invalid_actions, stats.rooms_reached, stats.stop_reason) == (6, 6, 6, "horizon")


def _starve_by_moving(satiety: int, health: int, rations: int = 0) -> tuple[int, int]:
    """Independent arithmetic from plan 4.3: (steps survived, rations eaten)."""
    steps = eaten = 0
    while health > 0:
        if rations and satiety <= CFG.move_satiety_cost:
            rations -= 1
            eaten += 1
            satiety = min(CFG.satiety_max, satiety + CFG.ration_nutrition - CFG.action_satiety_cost)
        else:
            satiety = max(0, satiety - CFG.move_satiety_cost)
        if satiety == 0:
            health -= CFG.starvation_damage
        steps += 1
    return steps, eaten


def test_always_move_starves_on_schedule():
    expected_steps, _ = _starve_by_moving(CFG.satiety_init, CFG.health_init)
    assert expected_steps == 31  # 12 moves to empty satiety, then 19 more at -5 health
    for s in VALIDATION_SEEDS:
        stats = run_policy(generate_world(s, CFG, PV), always_move, HORIZON, CFG)
        assert (stats.steps, stats.rooms_reached, stats.alive, stats.consumptions) == (31, 31, False, 0)
        assert stats.starvation_damage == CFG.health_init


def test_rations_only_extends_survival_by_exactly_the_rations():
    expected_steps, eaten = _starve_by_moving(CFG.satiety_init, CFG.health_init, rations=CFG.rations)
    for s in VALIDATION_SEEDS:
        stats = run_policy(generate_world(s, CFG, PV), rations_only, HORIZON, CFG)
        assert (stats.steps, stats.rations_eaten, stats.alive) == (expected_steps, eaten, False)
        assert stats.rooms_reached == expected_steps - eaten
        assert stats.harmful_consumptions == 0


def test_blind_consume_eats_harmful_food_on_every_world():
    # Room 0 holds one unit of every class; raw T (8) and raw X (16) are harmful.
    for s in VALIDATION_SEEDS:
        stats = run_policy(generate_world(s, CFG, PV), blind_consume, HORIZON, CFG)
        assert stats.harmful_consumptions >= 2
        assert stats.total_damage >= 8 + 16


def test_every_all_four_ops_order_overheats_the_first_room_n():
    # Room 0: four units, each processed with soak+grind+roast+boil costs 2 water
    # and 2 fuel, exactly the initial 8/8; the N then has both heating ops.
    perms = all_four_ops_permutations()
    assert len(perms) == 24 and len({p.ops for p in perms}) == 24
    assert all_four_ops.ops == ("soak", "grind", "roast", "boil")
    for s in VALIDATION_SEEDS:
        world = generate_world(s, CFG, PV)
        n_item = next(it.item_id for it in reset_world(world, CFG).items
                      if it.kind == "ingredient" and world.variety(it.components[0].variety_id).hidden_class == "N")
        for pol in perms:
            harmful_n = False
            for res in rollout(world, pol, HORIZON, CFG):
                if res.valid and res.event.event_type == "consume" and res.event.item_id == n_item:
                    harmful_n = bool(res.private.harmful)
                    break
            assert harmful_n, (s, pol.name)


def _blinded(state):
    """A copy of ``state`` with every researcher-only item field destroyed."""
    items = tuple(
        it.model_copy(update={
            "recipe": None,
            "components": tuple(c.model_copy(update={"status": "?", "variety_id": "?"}) for c in it.components),
        })
        for it in state.items
    )
    return state.model_copy(update={"items": items})


class _PoisonWorld:
    def __getattr__(self, name):
        raise AssertionError(f"baseline read world.{name}")


@pytest.mark.parametrize("name", ["always_move", "rations_only", "blind_consume", "fixed[roast]",
                                  "fixed[soak>roast]", "fixed[soak>grind>roast>boil]",
                                  "fixed[soak>roast]@hungry<=50", "fixed[boil>grind>soak>roast]@hungry<=50"])
def test_baselines_are_blind_to_hidden_state(name):
    policy = default_policies()[name]
    world = generate_world(VALIDATION_SEEDS[1], CFG, PV)
    for res in rollout(world, policy, 80, CFG):
        if res.state.dead:
            break
        assert policy(_PoisonWorld(), _blinded(res.state), CFG) == policy(world, res.state, CFG)


# --------------------------------------------------------------------------- oracle


def test_oracle_solves_validation_worlds():
    rows = []
    for s in VALIDATION_SEEDS:
        stats = run_policy(generate_world(s, CFG, PV), oracle_policy, HORIZON, CFG)
        rows.append((s, stats))
        assert stats.alive and stats.steps == HORIZON and stats.stop_reason == "horizon"
        assert stats.harmful_consumptions == 0 and stats.total_damage == 0
        assert stats.invalid_actions == 0 and stats.starvation_damage == 0
        # Solvability floor: one forward move per four steps on average.
        assert stats.rooms_reached >= HORIZON // 4
    print("\noracle on validation seeds:")
    for s, st in rows:
        print(f"  seed {s}: rooms {st.rooms_reached}, consumptions {st.consumptions}, "
              f"health {st.final_health}, satiety {st.final_satiety}, rations {st.rations_eaten}")


def test_oracle_never_eats_harmful_food_on_other_worlds():
    for s in (1, 2, 3, 4, 5, 6):
        stats = run_policy(generate_world(s, CFG, PV), oracle_policy, 120, CFG)
        assert stats.harmful_consumptions == 0 and stats.invalid_actions == 0 and stats.alive


# --------------------------------------------------------------------------- report


def test_baseline_report_diagnostic():
    policies = default_policies(max_fixed_len=2)
    report = baseline_report(VALIDATION_SEEDS, HORIZON, CFG, policies=policies)
    assert len(report["rows"]) == len(policies) * len(VALIDATION_SEEDS)
    assert [r["policy"] for r in report["summary"]] == list(policies)
    for row in report["rows"]:
        assert set(PolicyStats.__dataclass_fields__) <= set(row)
        if row["policy"] == "oracle":
            assert row["harmful_consumptions"] == 0 and row["alive"]
        if row["policy"] == "blind_consume":
            assert row["harmful_consumptions"] >= 2
    for entry in report["blind_sequences"].values():
        assert entry["universal_safe_sequences"] == [] and entry["max_harmless_classes"] == 3
    table = format_baseline_summary(report)
    assert "oracle" in table and "fixed[soak>grind>roast>boil]" in table
    print("\n" + table)  # visible with `pytest -s`
