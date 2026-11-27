"""Hidden food chemistry (plan 4.2), checked against the plan's rule table.

Expected numbers come from the table in plan 4.2, not from ``env/rules.py``:

    N  6 raw; 18 after one distinct heating op; both distinct heating ops -> damage 24 (nutrition 6)
    T  damage 8 / nutrition 6 before trigger; protect -> trigger: safe, 26;
       trigger before protect: damage 24 (nutrition 26); trigger outcomes absorbing
    X  nutrition 20, damage 16; detox removes it (absorbing); active R in dish neutralizes it
    R  nutrition 3, harmless; activate gives neutralizing power (persists), never for T or N

Every rule is checked under all four operation-role mappings, both through the
pure recipe evaluator and (for the key cases) through physical env transitions.
"""

from __future__ import annotations

import pytest

from dungeon_gourmet.config import WorldConfig
from dungeon_gourmet.env import recipes
from dungeon_gourmet.env.generator import generate_world
from dungeon_gourmet.env.rules import INITIAL_STATUS, apply_op
from dungeon_gourmet.env.transition import step
from dungeon_gourmet.env.types import (
    CombineAction,
    ComponentState,
    ConsumeAction,
    EnvState,
    Item,
    ProcessAction,
    RoleMapping,
)

CFG = WorldConfig()
OTHER = {"soak": "grind", "grind": "soak", "roast": "boil", "boil": "roast"}
ROLE_MAPPINGS = [RoleMapping(protect_op=p, trigger_op=t) for p in ("soak", "grind") for t in ("roast", "boil")]


class Roles:
    """Role names derived independently of RoleMapping's properties."""

    def __init__(self, rm: RoleMapping) -> None:
        self.rm = rm
        self.protect = rm.protect_op
        self.activate = OTHER[rm.protect_op]
        self.trigger = rm.trigger_op
        self.detox = OTHER[rm.trigger_op]


@pytest.fixture(params=ROLE_MAPPINGS, ids=lambda r: f"protect={r.protect_op},trigger={r.trigger_op}")
def roles(request) -> Roles:
    return Roles(request.param)


# Variety ids used by the pure evaluator in this file: one per class.
CLASS_OF = {"n": "N", "t": "T", "x": "X", "r": "R", "n2": "N", "x2": "X", "t2": "T"}.__getitem__


def chain(vid: str, ops) -> dict:
    r = recipes.ingredient(vid)
    for op in ops:
        r = recipes.process(op, r)
    return r


def food(recipe: dict, roles: Roles) -> tuple[int, int]:
    out = recipes.outcome(recipe, CLASS_OF, roles.rm)
    return out.nutrition, out.damage


# --------------------------------------------------------------------------- T


def test_t_protect_then_trigger_is_safe_and_nutritious(roles):
    assert food(chain("t", [roles.protect, roles.trigger]), roles) == (26, 0)


def test_t_trigger_then_protect_is_toxic_24(roles):
    assert food(chain("t", [roles.trigger, roles.protect]), roles) == (26, 24)
    assert food(chain("t", [roles.trigger]), roles) == (26, 24)


def test_t_trigger_outcomes_are_absorbing(roles):
    # A correctly protected T cannot be made toxic by later processing ...
    for later in ("soak", "grind", "roast", "boil"):
        assert food(chain("t", [roles.protect, roles.trigger, later]), roles) == (26, 0)
        assert food(chain("t", [roles.protect, roles.trigger, later, later]), roles) == (26, 0)
    # ... and an unprotected trigger cannot be repaired.
    assert food(chain("t", [roles.trigger, roles.protect, roles.trigger]), roles) == (26, 24)
    assert food(chain("t", [roles.trigger, roles.detox, roles.activate]), roles) == (26, 24)


def test_t_protection_without_trigger_keeps_initial_damage(roles):
    assert food(chain("t", []), roles) == (6, 8)
    assert food(chain("t", [roles.protect]), roles) == (6, 8)
    assert food(chain("t", [roles.protect, roles.protect]), roles) == (6, 8)
    # Non-role operations neither protect nor trigger.
    assert food(chain("t", [roles.activate, roles.detox]), roles) == (6, 8)
    # Protection persists through non-role operations until the trigger.
    assert food(chain("t", [roles.protect, roles.detox, roles.activate, roles.trigger]), roles) == (26, 0)


# --------------------------------------------------------------------------- N


def test_n_raw_and_single_heating(roles):
    assert food(chain("n", []), roles) == (6, 0)
    for heat in ("roast", "boil"):
        assert food(chain("n", [heat]), roles) == (18, 0)
        assert food(chain("n", [heat, heat]), roles) == (18, 0)
        assert food(chain("n", [heat, heat, heat]), roles) == (18, 0)
    # Preparation operations neither cook nor harm N.
    assert food(chain("n", ["soak", "grind"]), roles) == (6, 0)
    assert food(chain("n", ["soak", "roast", "grind"]), roles) == (18, 0)


def test_n_both_heating_ops_overheat_irreversibly(roles):
    assert food(chain("n", ["roast", "boil"]), roles) == (6, 24)
    assert food(chain("n", ["boil", "roast"]), roles) == (6, 24)
    for later in ("soak", "grind", "roast", "boil"):
        assert food(chain("n", ["roast", "boil", later]), roles) == (6, 24)


def test_n_overheating_not_neutralized_by_active_r(roles):
    hot_n = chain("n", ["roast", "boil"])
    active_r = chain("r", [roles.activate])
    assert food(recipes.combine(hot_n, active_r), roles) == (6 + 3, 24)


# --------------------------------------------------------------------------- X / R


def test_x_detox_is_absorbing(roles):
    assert food(chain("x", []), roles) == (20, 16)
    assert food(chain("x", [roles.detox]), roles) == (20, 0)
    for later in ("soak", "grind", "roast", "boil"):
        assert food(chain("x", [roles.detox, later]), roles) == (20, 0)
    for non_detox in (roles.protect, roles.activate, roles.trigger):
        assert food(chain("x", [non_detox]), roles) == (20, 16)


def test_r_is_harmless_low_nutrition(roles):
    for ops in ([], [roles.activate], [roles.activate, roles.trigger], ["soak", "grind", "roast", "boil"]):
        assert food(chain("r", ops), roles) == (3, 0)


def test_activated_r_neutralizes_toxic_x_in_same_dish(roles):
    x = chain("x", [])
    assert food(recipes.combine(x, chain("r", [roles.activate])), roles) == (23, 0)


def test_inactive_r_does_not_neutralize(roles):
    x = chain("x", [])
    assert food(recipes.combine(x, chain("r", [])), roles) == (23, 16)
    for not_activate in (roles.protect, roles.trigger, roles.detox):
        assert food(recipes.combine(x, chain("r", [not_activate])), roles) == (23, 16)


def test_active_r_never_neutralizes_t(roles):
    active_r = chain("r", [roles.activate])
    assert food(recipes.combine(chain("t", []), active_r), roles) == (9, 8)
    assert food(recipes.combine(chain("t", [roles.trigger]), active_r), roles) == (29, 24)


def test_r_activation_persists(roles):
    r_then_more = chain("r", [roles.activate, roles.protect, roles.trigger, roles.detox])
    assert food(recipes.combine(chain("x", []), r_then_more), roles) == (23, 0)


def test_dish_of_two_toxic_x_sums_damage_until_detoxed(roles):
    # A dish of two X has no neutralizer and sums both damages; dish-level
    # detox processing reaches both components.
    assert food(recipes.combine(chain("x", []), chain("x2", [])), roles) == (40, 32)
    assert food(recipes.process(roles.detox, recipes.combine(chain("x", []), chain("x2", []))), roles) == (40, 0)


def test_processing_a_dish_recomputes_interactions(roles):
    raw_pair = recipes.combine(chain("x", []), chain("r", []))
    assert food(raw_pair, roles) == (23, 16)
    # Activating the R *inside* the dish makes the neutralizer work.
    assert food(recipes.process(roles.activate, raw_pair), roles) == (23, 0)
    # A dish of T and N: dish-level protect then trigger makes T safe and cooks N;
    # an extra detox op then overheats the N.
    tn = recipes.combine(chain("t", []), chain("n", []))
    prepared = recipes.process(roles.trigger, recipes.process(roles.protect, tn))
    assert food(prepared, roles) == (26 + 18, 0)
    assert food(recipes.process(roles.detox, prepared), roles) == (26 + 6, 24)


def test_combine_is_commutative_in_signature_and_outcome(roles):
    a = chain("x", [roles.protect])
    b = chain("r", [roles.activate])
    ab, ba = recipes.combine(a, b), recipes.combine(b, a)
    assert recipes.signature("h", ab) == recipes.signature("h", ba)
    assert food(ab, roles) == food(ba, roles)


def test_processing_order_is_not_commutative(roles):
    pt = chain("t", [roles.protect, roles.trigger])
    tp = chain("t", [roles.trigger, roles.protect])
    assert recipes.signature("h", pt) != recipes.signature("h", tp)
    assert food(pt, roles) != food(tp, roles)
    # Same final effect, different op sequence: still distinct recipes (plan 4.6).
    n1, n2 = chain("n", ["soak", "roast"]), chain("n", ["roast", "soak"])
    assert food(n1, roles) == food(n2, roles)
    assert recipes.signature("h", n1) != recipes.signature("h", n2)


def test_state_machine_rejects_unknown_status():
    with pytest.raises(ValueError):
        apply_op("N", "toxic", "roast", ROLE_MAPPINGS[0])


# --------------------------------------------------------------------------- physical checks


def _world_and_ids():
    world = generate_world(4242, CFG, "dg-v1-draft")
    by_class: dict[str, list[str]] = {}
    for v in world.varieties:
        by_class.setdefault(v.hidden_class, []).append(v.variety_id)
    return world, by_class


def _state(world, vids: list[str], health: int = 50, satiety: int = 50) -> EnvState:
    items = []
    for k, vid in enumerate(vids):
        c = world.variety(vid).hidden_class
        items.append(
            Item(
                item_id=f"i{k}",
                kind="ingredient",
                components=(ComponentState(variety_id=vid, status=INITIAL_STATUS[c]),),
                recipe=recipes.ingredient(vid),
            )
        )
    return EnvState(health=health, satiety=satiety, water=20, fuel=20, items=tuple(items))


def _run(world, state, actions):
    for a in actions:
        res = step(world, state, a, CFG)
        assert res.valid, res.event.error_code
        state = res.state
    return state, res


def test_physical_t_order_sensitivity():
    world, ids = _world_and_ids()
    r = Roles(world.rules.roles)
    t = ids["T"][0]
    _, safe = _run(world, _state(world, [t]), [
        ProcessAction(item_id="i0", operation=r.protect),
        ProcessAction(item_id="i0", operation=r.trigger),
        ConsumeAction(item_id="i0"),
    ])
    assert safe.event.symptom == "wholesome"
    assert safe.event.health_after == 50 + 6
    _, toxic = _run(world, _state(world, [t]), [
        ProcessAction(item_id="i0", operation=r.trigger),
        ProcessAction(item_id="i0", operation=r.protect),
        ConsumeAction(item_id="i0"),
    ])
    assert toxic.event.symptom == "harmful"
    assert toxic.event.health_after == 50 - 24


def test_physical_neutralizer_pairing_and_dish_processing():
    world, ids = _world_and_ids()
    r = Roles(world.rules.roles)
    x, rr = ids["X"][0], ids["R"][0]
    # Inactive R combined, then the dish is activated: neutralized.
    _, res = _run(world, _state(world, [x, rr]), [
        CombineAction(item_id_a="i0", item_id_b="i1"),
        ProcessAction(item_id="d1", operation=r.activate),
        ConsumeAction(item_id="d1"),
    ])
    assert res.event.symptom == "wholesome"
    assert res.private.intrinsic_nutrition == 23
    # Inactive R only: harmful 16.
    _, res = _run(world, _state(world, [x, rr]), [
        CombineAction(item_id_a="i1", item_id_b="i0"),
        ConsumeAction(item_id="d1"),
    ])
    assert res.event.symptom == "harmful"
    assert res.event.health_after == 50 - 16
