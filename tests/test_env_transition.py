"""Deterministic transitions (plan 4.2-4.4) and boundary cases.

Expected values are derived from the plan's parameter table (section 4.3) and
its ordering rule: transformation, resource costs and food effects; then the
action's satiety cost; clipping of satiety/resources; starvation damage if
satiety ends at zero; final health clipping to [0, 100]; terminal check.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys

import pytest

from dungeon_gourmet.config import WorldConfig
from dungeon_gourmet.env import recipes
from dungeon_gourmet.env.consumption import recipe_consumption
from dungeon_gourmet.env.generator import generate_world, reset_world, room_supply
from dungeon_gourmet.env.oracle import build_recipe_actions
from dungeon_gourmet.env.rules import INITIAL_STATUS
from dungeon_gourmet.env.transition import ERROR_MESSAGES, step
from dungeon_gourmet.env.types import (
    OPERATIONS,
    CombineAction,
    ComponentState,
    ConsumeAction,
    EnvState,
    InspectAction,
    Item,
    MoveAction,
    ProcessAction,
)
from dungeon_gourmet.util import hash_obj

CFG = WorldConfig()
PV = "dg-v1-draft"
WORLD = generate_world(777, CFG, PV)
BY_CLASS: dict[str, list[str]] = {}
for _v in WORLD.varieties:
    BY_CLASS.setdefault(_v.hidden_class, []).append(_v.variety_id)

# Resource cost table from plan 4.3: (water, fuel).
COST = {"soak": (1, 0), "grind": (0, 0), "roast": (0, 1), "boil": (1, 1)}


def unit(vid: str, item_id: str) -> Item:
    c = WORLD.variety(vid).hidden_class
    return Item(
        item_id=item_id,
        kind="ingredient",
        components=(ComponentState(variety_id=vid, status=INITIAL_STATUS[c]),),
        recipe=recipes.ingredient(vid),
    )


def ration(k: int = 1) -> Item:
    return Item(item_id=f"ration-{k}", kind="ration")


def mk(items=(), *, health=50, satiety=50, water=5, fuel=5, **kw) -> EnvState:
    return EnvState(health=health, satiety=satiety, water=water, fuel=fuel, items=tuple(items), **kw)


def ok(state: EnvState, action):
    res = step(WORLD, state, action, CFG)
    assert res.valid, (action, res.event.error_code)
    return res


N0, T0, X0, R0 = BY_CLASS["N"][0], BY_CLASS["T"][0], BY_CLASS["X"][0], BY_CLASS["R"][0]


# --------------------------------------------------------------------------- invalid actions


def _with_dish() -> EnvState:
    s = mk([unit(N0, "a"), unit(R0, "b"), unit(T0, "c")])
    return ok(s, CombineAction(item_id_a="a", item_id_b="b")).state  # dish d1 + c


INVALID_CASES = [
    ("inspect-unknown", lambda: mk([unit(N0, "a")]), InspectAction(item_id="zz"), "unknown_item"),
    ("process-unknown", lambda: mk([unit(N0, "a")]), ProcessAction(item_id="zz", operation="soak"), "unknown_item"),
    ("consume-unknown", lambda: mk([unit(N0, "a")]), ConsumeAction(item_id="zz"), "unknown_item"),
    ("combine-unknown", lambda: mk([unit(N0, "a")]), CombineAction(item_id_a="a", item_id_b="zz"), "unknown_item"),
    ("process-ration", lambda: mk([ration()]), ProcessAction(item_id="ration-1", operation="grind"), "not_processable"),
    ("combine-self", lambda: mk([unit(N0, "a")]), CombineAction(item_id_a="a", item_id_b="a"), "not_combinable"),
    ("combine-ration", lambda: mk([unit(N0, "a"), ration()]),
     CombineAction(item_id_a="a", item_id_b="ration-1"), "not_combinable"),
    ("combine-dish", _with_dish, CombineAction(item_id_a="d1", item_id_b="c"), "not_combinable"),
    ("soak-no-water", lambda: mk([unit(N0, "a")], water=0), ProcessAction(item_id="a", operation="soak"),
     "insufficient_water"),
    ("boil-no-water", lambda: mk([unit(N0, "a")], water=0, fuel=5), ProcessAction(item_id="a", operation="boil"),
     "insufficient_water"),
    ("boil-no-fuel", lambda: mk([unit(N0, "a")], water=5, fuel=0), ProcessAction(item_id="a", operation="boil"),
     "insufficient_fuel"),
    ("roast-no-fuel", lambda: mk([unit(N0, "a")], fuel=0), ProcessAction(item_id="a", operation="roast"),
     "insufficient_fuel"),
    ("move-duplicate", lambda: mk([unit(N0, "a")]), MoveAction(carry_item_ids=("a", "a")), "duplicate_item"),
    ("move-unknown", lambda: mk([unit(N0, "a")]), MoveAction(carry_item_ids=("zz",)), "unknown_item"),
    ("move-over-capacity", lambda: mk([unit(N0, f"u{k}") for k in range(7)]),
     MoveAction(carry_item_ids=tuple(f"u{k}" for k in range(7))), "over_capacity"),
    ("dead", lambda: mk([unit(N0, "a")], health=0, dead=True), InspectAction(item_id="a"), "dead"),
]


@pytest.mark.parametrize("name,build,action,code", INVALID_CASES, ids=[c[0] for c in INVALID_CASES])
def test_invalid_action_changes_nothing(name, build, action, code):
    state = build()
    res = step(WORLD, state, action, CFG)
    assert res.valid is False
    assert res.event.event_type == "invalid"
    assert res.event.error_code == code
    assert code in ERROR_MESSAGES
    assert res.state == state and res.state.state_hash() == state.state_hash()
    assert res.event.step == state.step
    # No physical fields are reported for a rejected action.
    assert res.event.health_after is None and res.event.satiety_after is None
    # Deterministic: the same rejection gives the identical public event.
    assert step(WORLD, state, action, CFG).event == res.event


def test_grind_is_free_and_exact_resources_suffice():
    s = mk([unit(N0, "a")], water=0, fuel=0)
    res = ok(s, ProcessAction(item_id="a", operation="grind"))
    assert (res.state.water, res.state.fuel) == (0, 0)
    res = ok(mk([unit(N0, "a")], water=1, fuel=1), ProcessAction(item_id="a", operation="boil"))
    assert (res.state.water, res.state.fuel) == (0, 0)
    res = ok(mk([unit(N0, "a")], water=1, fuel=0), ProcessAction(item_id="a", operation="soak"))
    assert (res.state.water, res.state.fuel) == (0, 0)


# --------------------------------------------------------------------------- costs


@pytest.mark.parametrize("op", OPERATIONS)
def test_processing_costs(op):
    s = mk([unit(R0, "a")], water=5, fuel=5, satiety=50)
    res = ok(s, ProcessAction(item_id="a", operation=op))
    w, f = COST[op]
    assert (res.state.water, res.state.fuel) == (5 - w, 5 - f)
    assert res.state.satiety == 49
    assert res.state.step == 1
    assert res.state.item("a").components[0].ops == (op,)


def test_inspect_combine_move_costs():
    s = mk([unit(R0, "a"), unit(N0, "b")], water=5, fuel=5, satiety=50)
    r1 = ok(s, InspectAction(item_id="a"))
    assert (r1.state.satiety, r1.state.water, r1.state.fuel, r1.state.health) == (49, 5, 5, 50)
    r2 = ok(r1.state, CombineAction(item_id_a="a", item_id_b="b"))
    assert r2.state.satiety == 48 and r2.state.item("d1").units == 2
    r3 = ok(r2.state, MoveAction(carry_item_ids=("d1",)))
    assert (r3.state.satiety, r3.state.water, r3.state.fuel, r3.state.room) == (43, 6, 6, 1)


def test_single_consumption_and_neutralizer_not_reusable():
    s = mk([unit(X0, "x"), unit(R0, "r"), unit(X0, "x2")], satiety=50)
    s = ok(s, CombineAction(item_id_a="x", item_id_b="r")).state
    # Components are now inside the dish; the R unit cannot be reused.
    for gone in ("x", "r"):
        assert step(WORLD, s, ConsumeAction(item_id=gone), CFG).event.error_code == "unknown_item"
    assert step(WORLD, s, CombineAction(item_id_a="x2", item_id_b="r"), CFG).event.error_code == "unknown_item"
    res = ok(s, ConsumeAction(item_id="d1"))
    assert res.state.item("d1") is None
    again = step(WORLD, res.state, ConsumeAction(item_id="d1"), CFG)
    assert again.event.error_code == "unknown_item"


# --------------------------------------------------------------------------- moving


def test_move_capacity_counts_units_not_items():
    six = [unit(N0, f"u{k}") for k in range(6)]
    res = ok(mk(six + [ration(1), ration(2)]),
             MoveAction(carry_item_ids=tuple(f"u{k}" for k in range(6)) + ("ration-1", "ration-2")))
    assert sum(it.units for it in res.state.items if it.origin_room == 0) == 6

    # Three two-unit dishes are exactly six units.
    s = mk([unit(N0, f"u{k}") for k in range(7)])
    for a, b in (("u0", "u1"), ("u2", "u3"), ("u4", "u5")):
        s = ok(s, CombineAction(item_id_a=a, item_id_b=b)).state
    ok(s, MoveAction(carry_item_ids=("d1", "d2", "d3")))
    bad = step(WORLD, s, MoveAction(carry_item_ids=("d1", "d2", "d3", "u6")), CFG)
    assert bad.event.error_code == "over_capacity"


def test_move_left_behind_items_become_inaccessible():
    s = mk([unit(N0, "a"), unit(T0, "b"), ration(1)])
    res = ok(s, MoveAction(carry_item_ids=("b",)))
    assert res.event.left_behind_item_ids == ("a", "ration-1")
    assert res.event.carried_item_ids == ("b",)
    for gone in ("a", "ration-1"):
        assert step(WORLD, res.state, ConsumeAction(item_id=gone), CFG).event.error_code == "unknown_item"
    assert res.state.item("b") == s.item("b")  # carried item keeps its processing state


def test_move_new_room_items_exactly_room_supply():
    s = reset_world(WORLD, CFG)
    for room in range(1, 12):
        res = ok(s, MoveAction(carry_item_ids=()))
        floor = [it for it in res.state.items if it.origin_room == room]
        assert [it.components[0].variety_id for it in floor] == room_supply(WORLD, room, CFG)
        assert len(floor) == CFG.items_per_room
        assert all(it.components[0].ops == () for it in floor)
        assert tuple(it.item_id for it in floor) == res.event.new_room_item_ids
        s = res.state.model_copy(update={"satiety": 100})  # keep alive


def test_move_refill_is_clipped_at_maximum():
    for before, after in ((20, 20), (19, 20), (3, 4)):
        res = ok(mk(water=before, fuel=before), MoveAction(carry_item_ids=()))
        assert (res.state.water, res.state.fuel) == (after, after)


def test_no_room_revisits():
    s = reset_world(WORLD, CFG)
    rooms = [s.room]
    for _ in range(5):
        s = ok(s, MoveAction(carry_item_ids=())).state
        rooms.append(s.room)
    assert rooms == list(range(6))


# --------------------------------------------------------------------------- clipping/starvation


def test_starvation_boundaries():
    # Satiety 2 -> 1 after an action: no starvation.
    r = ok(mk([unit(R0, "a")], satiety=2, health=50), InspectAction(item_id="a"))
    assert (r.state.satiety, r.state.health, r.event.starvation_damage) == (1, 50, 0)
    # Satiety 1 -> 0: starvation of exactly 5.
    r = ok(mk([unit(R0, "a")], satiety=1, health=50), InspectAction(item_id="a"))
    assert (r.state.satiety, r.state.health, r.event.starvation_damage) == (0, 45, 5)
    # Satiety 0 stays clipped at 0 (never negative) and starves again.
    r = ok(mk([unit(R0, "a")], satiety=0, health=45), InspectAction(item_id="a"))
    assert (r.state.satiety, r.state.health) == (0, 40)
    # A move costs 5: from 6 no starvation, from 5 starvation.
    assert ok(mk(satiety=6), MoveAction(carry_item_ids=())).state.satiety == 1
    r = ok(mk(satiety=5, health=50), MoveAction(carry_item_ids=()))
    assert (r.state.satiety, r.state.health, r.event.starvation_damage) == (0, 45, 5)


def test_eating_prevents_starvation_on_the_consume_step():
    # Nutrition is added before the consume cost: at satiety 0 or 1 eating raw R
    # (nutrition 3) ends at 2 or 3, so no starvation applies.
    for sat in (0, 1):
        r = ok(mk([unit(R0, "a")], satiety=sat, health=50), ConsumeAction(item_id="a"))
        assert r.state.satiety == sat + 3 - 1
        assert r.event.starvation_damage == 0
        assert r.state.health == 56
    r = ok(mk([ration()], satiety=0, health=50), ConsumeAction(item_id="ration-1"))
    assert (r.state.satiety, r.state.health) == (19, 56)


def test_health_clipping_hides_restoration():
    for before, after in ((100, 100), (97, 100), (94, 100), (93, 99)):
        r = ok(mk([ration()], health=before), ConsumeAction(item_id="ration-1"))
        assert r.state.health == after
        assert (r.event.health_before, r.event.health_after) == (before, after)


def test_satiety_clipped_at_maximum():
    r = ok(mk([ration()], satiety=95), ConsumeAction(item_id="ration-1"))
    assert r.state.satiety == 100


def test_harmful_food_reduces_health_by_damage_and_can_kill():
    # Raw X: damage 16, nutrition 20.
    r = ok(mk([unit(X0, "a")], health=17, satiety=10), ConsumeAction(item_id="a"))
    assert (r.state.health, r.state.dead, r.event.symptom) == (1, False, "harmful")
    assert r.state.satiety == 29
    r = ok(mk([unit(X0, "a")], health=16, satiety=10), ConsumeAction(item_id="a"))
    assert (r.state.health, r.state.dead, r.event.died) == (0, True, True)
    r = ok(mk([unit(X0, "a")], health=5, satiety=10), ConsumeAction(item_id="a"))
    assert r.state.health == 0  # clipped, never negative


def test_starvation_death_and_no_actions_after_death():
    r = ok(mk([unit(R0, "a")], satiety=0, health=6), InspectAction(item_id="a"))
    assert (r.state.health, r.state.dead) == (1, False)
    r = ok(mk([unit(R0, "a"), ration()], satiety=0, health=5), InspectAction(item_id="a"))
    assert (r.state.health, r.state.dead, r.event.died) == (0, True, True)
    dead = r.state
    for action in (
        InspectAction(item_id="a"),
        ProcessAction(item_id="a", operation="grind"),
        ConsumeAction(item_id="ration-1"),
        CombineAction(item_id_a="a", item_id_b="ration-1"),
        MoveAction(carry_item_ids=()),
    ):
        res = step(WORLD, dead, action, CFG)
        assert res.valid is False and res.event.error_code == "dead"
        assert res.state == dead


# --------------------------------------------------------------------------- invariants on random play


def random_action(rng: random.Random, state: EnvState):
    ids = [it.item_id for it in state.items]
    roll = rng.random()
    if roll < 0.04:
        return ConsumeAction(item_id="nope")  # invalid on purpose
    if not ids or roll < 0.22:
        k = rng.randint(0, min(3, len(ids)))
        return MoveAction(carry_item_ids=tuple(rng.sample(ids, k)))
    if roll < 0.40:
        return InspectAction(item_id=rng.choice(ids))
    if roll < 0.70:
        return ProcessAction(item_id=rng.choice(ids), operation=rng.choice(OPERATIONS))
    if roll < 0.82 and len(ids) >= 2:
        a, b = rng.sample(ids, 2)
        return CombineAction(item_id_a=a, item_id_b=b)
    return ConsumeAction(item_id=rng.choice(ids))


def trajectory(seed: int, rng_seed: int, n: int):
    world = generate_world(seed, CFG, PV)
    state = reset_world(world, CFG)
    rng = random.Random(rng_seed)
    out = []
    for _ in range(n):
        if state.dead:
            break
        action = random_action(rng, state)
        res = step(world, state, action, CFG)
        out.append((state, action, res))
        state = res.state
    return world, out


def _units(state: EnvState) -> int:
    return sum(it.units for it in state.items)


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_resource_and_unit_conservation_on_random_play(seed):
    world, steps = trajectory(seed, rng_seed=seed * 7, n=400)
    assert any(res.valid for _, _, res in steps) and any(not res.valid for _, _, res in steps)
    for before, action, res in steps:
        after = res.state
        if not res.valid:
            assert after == before
            continue
        assert after.step == before.step + 1
        w, f = 0, 0
        units = _units(before)
        satiety_cost = CFG.action_satiety_cost
        nutrition = 0
        if isinstance(action, ProcessAction):
            w, f = COST[action.operation]
            w, f = -w, -f
        elif isinstance(action, MoveAction):
            w, f = 1, 1
            satiety_cost = CFG.move_satiety_cost
            units = sum(before.item(i).units for i in action.carry_item_ids) + len(room_supply(world, after.room, CFG))
        elif isinstance(action, ConsumeAction):
            units -= before.item(action.item_id).units
            nutrition = res.private.intrinsic_nutrition
        assert after.water == min(CFG.water_max, before.water + w)
        assert after.fuel == min(CFG.fuel_max, before.fuel + f)
        assert after.satiety == max(0, min(CFG.satiety_max, before.satiety + nutrition - satiety_cost))
        assert _units(after) == units


def test_deterministic_replay_same_seed_and_actions():
    _, a = trajectory(31, 5, 300)
    _, b = trajectory(31, 5, 300)
    assert [r.state.state_hash() for _, _, r in a] == [r.state.state_hash() for _, _, r in b]
    assert [r.event for _, _, r in a] == [r.event for _, _, r in b]
    # Replaying only the recorded actions reproduces the same states.
    world = generate_world(31, CFG, PV)
    state = reset_world(world, CFG)
    for before, action, res in a:
        assert state == before
        state = step(world, state, action, CFG).state
    assert state.state_hash() == a[-1][2].state.state_hash()


_SUBPROCESS = """
import json, random, sys
sys.path[:0] = {paths!r}
from test_env_transition import trajectory
_, steps = trajectory(31, 5, 150)
print(json.dumps([r.state.state_hash() for _, _, r in steps]))
"""


def test_replay_is_stable_across_processes_and_hash_seeds():
    """Python's process-randomized hash() must never influence the simulator."""
    _, steps = trajectory(31, 5, 150)
    expected = [r.state.state_hash() for _, _, r in steps]
    here = os.path.dirname(os.path.abspath(__file__))
    code = _SUBPROCESS.format(paths=[here])
    for hash_seed in ("0", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
        assert out.returncode == 0, out.stderr
        assert json.loads(out.stdout.strip().splitlines()[-1]) == expected


# --------------------------------------------------------------------------- consumption.py == transition


def random_recipe(rng: random.Random, vids: list[str], max_proc: int = 4) -> dict:
    budget = rng.randint(0, max_proc)

    def chain(vid: str, k: int) -> dict:
        r = recipes.ingredient(vid)
        for _ in range(k):
            r = recipes.process(rng.choice(OPERATIONS), r)
        return r

    if rng.random() < 0.4:
        return chain(rng.choice(vids), budget)
    ka = rng.randint(0, budget)
    kb = rng.randint(0, budget - ka)
    dish = recipes.combine(chain(rng.choice(vids), ka), chain(rng.choice(vids), kb))
    for _ in range(budget - ka - kb):
        dish = recipes.process(rng.choice(OPERATIONS), dish)
    return dish


@pytest.mark.parametrize("seed", [21, 22, 23, 24])
def test_recipe_consumption_matches_physical_transition(seed):
    world = generate_world(seed, CFG, PV)
    vids = [v.variety_id for v in world.varieties]  # transfer varieties included
    rng = random.Random(seed)
    class_of = lambda v: world.variety(v).hidden_class  # noqa: E731
    seen_harmful = seen_safe = 0
    for _ in range(150):
        recipe = random_recipe(rng, vids)
        assert recipes.process_nodes(recipe) <= 4 and recipes.units(recipe) <= 2
        items = []
        for k, vid in enumerate(recipes.varieties(recipe)):
            c = world.variety(vid).hidden_class
            items.append(Item(item_id=f"s{k}", kind="ingredient",
                              components=(ComponentState(variety_id=vid, status=INITIAL_STATUS[c]),),
                              recipe=recipes.ingredient(vid)))
        state = EnvState(health=100, satiety=100, water=20, fuel=20, items=tuple(items))
        program = build_recipe_actions(world, state, recipe)
        assert program is not None
        for action in program.actions:
            res = step(world, state, action, CFG)
            assert res.valid
            state = res.state
        # The physically built item carries exactly the requested recipe.
        assert recipes.recipe_json(state.item(program.item_id).recipe) == recipes.recipe_json(recipe)
        health, satiety = rng.randint(1, 100), rng.randint(0, 100)
        state = state.model_copy(update={"health": health, "satiety": satiety})
        res = step(world, state, ConsumeAction(item_id=program.item_id), CFG)
        expected = recipe_consumption(recipe, class_of, world.rules.roles, health, satiety, CFG)
        ev = res.event
        assert (ev.symptom, ev.health_after, ev.satiety_after, ev.starvation_damage, ev.died) == expected.public_key()
        assert (res.private.intrinsic_damage, res.private.intrinsic_nutrition) == (expected.damage, expected.nutrition)
        assert res.private.consumed_signature == recipes.signature(world.rules_hash(), recipe)
        seen_harmful += expected.damage > 0
        seen_safe += expected.damage == 0
    assert seen_harmful > 10 and seen_safe > 10  # both label classes exercised


def test_physical_combine_order_gives_identical_dish():
    a, b = mk([unit(X0, "p"), unit(R0, "q")]), mk([unit(X0, "p"), unit(R0, "q")])
    da = ok(a, CombineAction(item_id_a="p", item_id_b="q")).state.item("d1")
    db = ok(b, CombineAction(item_id_a="q", item_id_b="p")).state.item("d1")
    assert recipes.recipe_json(da.recipe) == recipes.recipe_json(db.recipe)
    assert hash_obj(sorted(c.model_dump_json() for c in da.components)) == hash_obj(
        sorted(c.model_dump_json() for c in db.components)
    )
