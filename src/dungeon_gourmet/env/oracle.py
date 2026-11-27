"""Research-only oracle: true-rule recipe labels and a rule-knowing policy.

Plan references: section 4 (simulator), 7.2 (label convention), M1 (oracle
labels/policy demonstrate solvability).

**Nothing in this module may reach an agent payload.**  It reads hidden
classes and operation roles directly.  Agent-facing packages (``agent``,
``tools``, ``memory``, ``models``) must not import it; a boundary test enforces
this.

Label convention (plan 7.2)
---------------------------
A prediction question asks about *consuming an already-prepared dish* in a
reference state (health 50, satiety 10 by default).  Resource supply is
sufficient and intermediate preparation costs are excluded; the final consume
action's satiety cost *is* included.  ``harmful`` means intrinsic toxin damage
after dish interactions is positive; it is never caused by starvation.
Observed health/satiety are after the simulator's clipping, so e.g. a
wholesome dish eaten at full health shows ``health_delta == 0``.

The labels are produced by ``env.consumption.recipe_consumption`` (the same pure
function the version-space evidence code uses) with the world's *true* rules.
``simulate_recipe`` independently re-derives the same outcome by physically
building and eating the dish through ``env.transition.step``; tests assert the
two always agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Callable, Literal

from pydantic import Field

from ..config import EvaluationConfig, WorldConfig
from ..util import canonical_json
from . import recipes
from .consumption import recipe_consumption
from .rules import INITIAL_STATUS, apply_op, dish_outcome
from .transition import step
from .types import (
    OPERATIONS,
    CombineAction,
    ComponentState,
    ConsumeAction,
    EnvAction,
    EnvState,
    Frozen,
    Item,
    MoveAction,
    ProcessAction,
    RuleConfig,
    WorldSpec,
)

# --------------------------------------------------------------------------- labels


class ProbeState(Frozen):
    """Body state immediately before the probed consumption (plan 7.2)."""

    health: int = Field(ge=1)
    satiety: int = Field(ge=0)

    @classmethod
    def reference(cls, cfg: EvaluationConfig | None = None) -> "ProbeState":
        """The study's reference probe state (default health 50, satiety 10)."""
        cfg = cfg or EvaluationConfig()
        return cls(health=cfg.reference_health, satiety=cfg.reference_satiety)


class OracleOutcome(Frozen):
    """Simulator-generated truth label for eating one prepared dish.

    ``damage``/``nutrition`` are intrinsic (researcher-only) food effects.
    ``*_after`` and ``*_delta`` are the observable, clipped body changes, where
    ``satiety_delta`` includes the consume action's own satiety cost.
    """

    harmful: bool  # intrinsic toxin damage > 0; never starvation
    damage: int
    nutrition: int
    health_after: int
    satiety_after: int
    health_delta: int
    satiety_delta: int
    starvation_damage: int
    died: bool
    symptom: Literal["harmful", "wholesome"]


def true_class_of(world: WorldSpec) -> Callable[[str], str]:
    """Variety id -> true hidden class (researcher-only)."""
    return lambda vid: world.variety(vid).hidden_class


def candidate_class_of(world: WorldSpec, rules: RuleConfig) -> Callable[[str], str]:
    """Variety id -> class under a candidate rule configuration.

    A candidate assigns classes to *cue combinations*; a variety's class follows
    from its public cue.  For the world's true ``RuleConfig`` this agrees with
    ``true_class_of`` (tested), which is what makes the 96-member family a valid
    hypothesis space for evidence sufficiency.
    """
    return lambda vid: rules.cue_to_class[world.variety(vid).cue]


def _check_probe(probe: ProbeState, cfg: WorldConfig) -> None:
    if probe.health > cfg.health_max:
        raise ValueError(f"probe health {probe.health} exceeds health_max {cfg.health_max}")
    if probe.satiety > cfg.satiety_max:
        raise ValueError(f"probe satiety {probe.satiety} exceeds satiety_max {cfg.satiety_max}")


def _check_recipe(recipe: recipes.Recipe) -> None:
    n = recipes.units(recipe)
    if not 1 <= n <= 2:
        raise ValueError(f"a dish contains one or two original units, got {n}")


def evaluate_recipe(
    world: WorldSpec,
    recipe: recipes.Recipe,
    probe_state: ProbeState,
    cfg: WorldConfig,
    *,
    rules: RuleConfig | None = None,
) -> OracleOutcome:
    """Truth label for eating ``recipe`` in ``probe_state`` (plan 7.2).

    With ``rules=None`` the world's true classes and roles are used.  Passing a
    candidate ``RuleConfig`` evaluates the same recipe under that hypothesis
    (classes via public cues), which the research-only version space needs.
    """
    _check_probe(probe_state, cfg)
    _check_recipe(recipe)
    if rules is None:
        class_of = true_class_of(world)
        roles = world.rules.roles
    else:
        class_of = candidate_class_of(world, rules)
        roles = rules.roles
    obs = recipe_consumption(recipe, class_of, roles, probe_state.health, probe_state.satiety, cfg)
    return OracleOutcome(
        harmful=obs.damage > 0,
        damage=obs.damage,
        nutrition=obs.nutrition,
        health_after=obs.health_after,
        satiety_after=obs.satiety_after,
        health_delta=obs.health_after - probe_state.health,
        satiety_delta=obs.satiety_after - probe_state.satiety,
        starvation_damage=obs.starvation_damage,
        died=obs.died,
        symptom="harmful" if obs.damage > 0 else "wholesome",
    )


# --------------------------------------------------------------------------- physical programs


@dataclass(frozen=True)
class RecipeProgram:
    """Environment actions that physically prepare a recipe.

    ``item_id`` names the accessible item holding the finished dish after all
    ``actions`` have executed; eating it is ``consume_action``.
    """

    actions: tuple[EnvAction, ...]
    item_id: str

    @property
    def consume_action(self) -> ConsumeAction:
        return ConsumeAction(item_id=self.item_id)


def _is_fresh_unit(item: Item, variety_id: str) -> bool:
    return (
        item.kind == "ingredient"
        and len(item.components) == 1
        and item.components[0].variety_id == variety_id
        and not item.components[0].ops
    )


def build_recipe_actions(world: WorldSpec, state: EnvState, recipe: recipes.Recipe) -> RecipeProgram | None:
    """Translate a recipe AST into env actions using accessible fresh units.

    Each ``Ingredient`` leaf consumes a distinct accessible, unprocessed
    single-unit item of that variety (lowest item id first).  Processing is
    applied in AST order (innermost first); a ``Combine`` creates the next dish
    id ``d<next_dish_index>`` and outer processing is then applied to the dish.
    Returns ``None`` when the needed fresh units are not all accessible.
    Resources are not checked here; the simulator validates each action.
    """
    _check_recipe(recipe)
    used: set[str] = set()
    actions: list[EnvAction] = []
    next_dish = state.next_dish_index
    ordered = sorted(state.items, key=lambda it: it.item_id)

    def fresh(variety_id: str) -> str | None:
        for it in ordered:
            if it.item_id not in used and _is_fresh_unit(it, variety_id):
                used.add(it.item_id)
                return it.item_id
        return None

    def build(node: recipes.Recipe) -> str | None:
        nonlocal next_dish
        ops, base = recipes.peel(node)
        if base["t"] == "ing":
            item_id = fresh(base["v"])
            if item_id is None:
                return None
        elif base["t"] == "comb":
            a = build(base["c"][0])
            b = build(base["c"][1]) if a is not None else None
            if a is None or b is None:
                return None
            actions.append(CombineAction(item_id_a=a, item_id_b=b))
            item_id = f"d{next_dish}"
            next_dish += 1
        else:  # pragma: no cover - peel only returns ing/comb bases
            raise ValueError(f"bad recipe node {base['t']!r}")
        for op in ops:
            actions.append(ProcessAction(item_id=item_id, operation=op))  # type: ignore[arg-type]
        return item_id

    final = build(recipe)
    if final is None:
        return None
    return RecipeProgram(actions=tuple(actions), item_id=final)


def fresh_unit(world: WorldSpec, variety_id: str, item_id: str, origin_room: int = 0) -> Item:
    """A fresh, unprocessed single-unit ingredient item (research staging)."""
    c = world.variety(variety_id).hidden_class
    return Item(
        item_id=item_id,
        kind="ingredient",
        components=(ComponentState(variety_id=variety_id, status=INITIAL_STATUS[c], ops=()),),
        recipe=recipes.ingredient(variety_id),
        origin_room=origin_room,
    )


def staged_state(
    world: WorldSpec,
    cfg: WorldConfig,
    variety_ids: tuple[str, ...] | list[str],
    *,
    health: int | None = None,
    satiety: int | None = None,
    water: int | None = None,
    fuel: int | None = None,
) -> EnvState:
    """A research-only state holding fresh units of ``variety_ids``.

    Defaults are full health/satiety/resources so preparation can neither
    starve nor run short.  Item ids are ``p1, p2, ...``.  Used to verify that
    question programs execute and match labels; it is never an agent state.
    """
    items = tuple(fresh_unit(world, v, f"p{k}") for k, v in enumerate(variety_ids, start=1))
    return EnvState(
        step=0,
        room=0,
        health=cfg.health_max if health is None else health,
        satiety=cfg.satiety_max if satiety is None else satiety,
        water=cfg.water_max if water is None else water,
        fuel=cfg.fuel_max if fuel is None else fuel,
        items=items,
    )


def simulate_recipe(
    world: WorldSpec, recipe: recipes.Recipe, probe_state: ProbeState, cfg: WorldConfig
) -> OracleOutcome:
    """Physically prepare and eat ``recipe`` through ``transition.step``.

    Preparation runs in a staged state with ample resources; immediately before
    the consume action the body state is set to ``probe_state`` (preparation
    costs excluded, consume cost included).  The result comes from the public
    consume event plus the private intrinsic outcome, so it is an independent
    cross-check of ``evaluate_recipe``.
    """
    _check_probe(probe_state, cfg)
    state = staged_state(world, cfg, recipes.varieties(recipe))
    program = build_recipe_actions(world, state, recipe)
    if program is None:  # pragma: no cover - staged state always holds the units
        raise RuntimeError("staged state lacks the recipe's ingredients")
    for action in program.actions:
        res = step(world, state, action, cfg)
        if not res.valid:
            raise RuntimeError(f"recipe program rejected: {res.event.error_code} for {action!r}")
        state = res.state
    state = state.model_copy(update={"health": probe_state.health, "satiety": probe_state.satiety})
    res = step(world, state, program.consume_action, cfg)
    if not res.valid:  # pragma: no cover
        raise RuntimeError(f"consume rejected: {res.event.error_code}")
    ev, priv = res.event, res.private
    assert ev.health_after is not None and ev.satiety_after is not None
    return OracleOutcome(
        harmful=bool(priv.harmful),
        damage=priv.intrinsic_damage,
        nutrition=priv.intrinsic_nutrition,
        health_after=ev.health_after,
        satiety_after=ev.satiety_after,
        health_delta=ev.health_after - probe_state.health,
        satiety_delta=ev.satiety_after - probe_state.satiety,
        starvation_damage=ev.starvation_damage,
        died=ev.died,
        symptom=ev.symptom or "wholesome",
    )


# --------------------------------------------------------------------------- oracle policy


def operation_cost(op: str, cfg: WorldConfig) -> tuple[int, int]:
    """(water, fuel) cost of one processing operation (plan 4.3)."""
    if op == "soak":
        return cfg.soak_water, 0
    if op == "grind":
        return 0, 0
    if op == "roast":
        return 0, cfg.roast_fuel
    if op == "boil":
        return cfg.boil_water, cfg.boil_fuel
    raise ValueError(f"unknown operation {op!r}")


@dataclass(frozen=True)
class MealPlan:
    """A rule-knowing plan: remaining env actions, ending with one consume.

    ``nutrition`` is the intrinsic nutrition of the finished (harmless) dish;
    ``water``/``fuel`` the total resources the remaining processing needs.
    """

    actions: tuple[EnvAction, ...]
    nutrition: int
    water: int
    fuel: int
    uses_ration: bool = False

    @property
    def steps(self) -> int:
        return len(self.actions)

    def net(self, cfg: WorldConfig) -> int:
        """Satiety gained after paying every remaining action's satiety cost."""
        return self.nutrition - self.steps * cfg.action_satiety_cost

    def efficiency(self, cfg: WorldConfig) -> float:
        return self.net(cfg) / self.steps

    def affordable(self, state: EnvState) -> bool:
        return self.water <= state.water and self.fuel <= state.fuel

    def fits_without_waste(self, state: EnvState, cfg: WorldConfig) -> bool:
        """True when eating at the end of the plan loses no nutrition to clipping."""
        return state.satiety - self.steps * cfg.action_satiety_cost + self.nutrition <= cfg.satiety_max


# Oracle tuning.  These are fixed design constants of a *demonstration* policy,
# chosen on validation seeds (9001-9005), never on pilot/main seeds.
ORACLE_MAX_PREP_OPS = 2  # longest single-item processing chain considered (T needs 2)
ORACLE_GOOD_EFFICIENCY = 6.0  # net satiety per step for a meal worth stopping for
ORACLE_EMERGENCY_SATIETY = 15  # below this, eat any harmless food (rations included)


def _sequence_plan(
    world: WorldSpec, item: Item, ops: tuple[str, ...], cfg: WorldConfig
) -> MealPlan | None:
    """Plan that applies ``ops`` to ``item`` and eats it, if the result is harmless."""
    roles = world.rules.roles
    units = []
    for comp in item.components:
        cls = world.variety(comp.variety_id).hidden_class
        status = comp.status
        for op in ops:
            status = apply_op(cls, status, op, roles)
        units.append((cls, status))
    food = dish_outcome(units)
    if food.harmful:
        return None
    water = sum(operation_cost(op, cfg)[0] for op in ops)
    fuel = sum(operation_cost(op, cfg)[1] for op in ops)
    actions: tuple[EnvAction, ...] = tuple(
        ProcessAction(item_id=item.item_id, operation=op) for op in ops  # type: ignore[arg-type]
    ) + (ConsumeAction(item_id=item.item_id),)
    return MealPlan(actions=actions, nutrition=food.nutrition, water=water, fuel=fuel)


def item_meal_plans(world: WorldSpec, item: Item, cfg: WorldConfig) -> list[MealPlan]:
    """Every harmless single-item plan with at most ``ORACLE_MAX_PREP_OPS`` ops.

    The true state machine (``rules.apply_op``) is simulated for each short
    operation sequence, so the oracle discovers N: one heating op, T: protect
    then trigger, X: detox, R: eat as is, without hand-coded nutrition values.
    """
    if item.kind == "ration":
        return [
            MealPlan(actions=(ConsumeAction(item_id=item.item_id),), nutrition=cfg.ration_nutrition,
                     water=0, fuel=0, uses_ration=True)
        ]
    plans = []
    for k in range(ORACLE_MAX_PREP_OPS + 1):
        for ops in product(OPERATIONS, repeat=k):
            plan = _sequence_plan(world, item, ops, cfg)
            if plan is not None:
                plans.append(plan)
    return plans


def _pair_plans(world: WorldSpec, state: EnvState, cfg: WorldConfig) -> list[MealPlan]:
    """Neutralizer pairings: a still-toxic X unit combined with an R unit.

    At most one operation is applied to the R unit before combining; only the
    combinations whose dish is harmless under the true rules are kept (i.e. the
    R was activated).
    """
    roles = world.rules.roles
    singles = [it for it in state.items if it.kind == "ingredient" and it.units == 1]
    xs = [it for it in singles if world.variety(it.components[0].variety_id).hidden_class == "X"
          and dish_outcome([("X", it.components[0].status)]).harmful]
    rs = [it for it in singles if world.variety(it.components[0].variety_id).hidden_class == "R"]
    dish_id = f"d{state.next_dish_index}"
    plans: list[MealPlan] = []
    for x in xs:
        for r in rs:
            for pre in ((),) + tuple((op,) for op in OPERATIONS):
                r_status = r.components[0].status
                for op in pre:
                    r_status = apply_op("R", r_status, op, roles)
                food = dish_outcome([("X", x.components[0].status), ("R", r_status)])
                if food.harmful:
                    continue
                actions: tuple[EnvAction, ...] = tuple(
                    ProcessAction(item_id=r.item_id, operation=op) for op in pre  # type: ignore[arg-type]
                ) + (CombineAction(item_id_a=x.item_id, item_id_b=r.item_id), ConsumeAction(item_id=dish_id))
                water = sum(operation_cost(op, cfg)[0] for op in pre)
                fuel = sum(operation_cost(op, cfg)[1] for op in pre)
                plans.append(MealPlan(actions=actions, nutrition=food.nutrition, water=water, fuel=fuel))
    return plans


def meal_plans(world: WorldSpec, state: EnvState, cfg: WorldConfig) -> list[MealPlan]:
    """All harmless plans over accessible items (affordability not filtered)."""
    plans: list[MealPlan] = []
    for it in state.items:
        plans.extend(item_meal_plans(world, it, cfg))
    plans.extend(_pair_plans(world, state, cfg))
    return plans


def _plan_key(plan: MealPlan, cfg: WorldConfig) -> tuple:
    """Deterministic preference: efficiency, then cheaper resources, then ids."""
    first = canonical_json(plan.actions[0].model_dump(mode="json"))
    return (-plan.efficiency(cfg), plan.fuel, plan.water, plan.uses_ration, plan.steps, first)


def _carry_value(world: WorldSpec, item: Item, cfg: WorldConfig) -> float | None:
    """Best achievable net satiety per carried unit, assuming ample resources.

    ``None`` means the item can never be made harmless (overheated N,
    unprotected-triggered T) and is not worth carrying.
    """
    plans = item_meal_plans(world, item, cfg)
    if not plans:
        return None
    best = max(p.net(cfg) for p in plans)
    return best / max(1, item.units)


def choose_carry(world: WorldSpec, state: EnvState, cfg: WorldConfig) -> tuple[str, ...]:
    """Rations (0 units) plus the most valuable items that fit the carry cap."""
    carried: list[str] = [it.item_id for it in state.items if it.kind == "ration"]
    ranked = []
    for it in state.items:
        if it.kind == "ration":
            continue
        value = _carry_value(world, it, cfg)
        if value is not None:
            ranked.append((-value, it.item_id, it))
    ranked.sort(key=lambda t: (t[0], t[1]))
    units = 0
    for _, _, it in ranked:
        if units + it.units <= cfg.carry_capacity_units:
            carried.append(it.item_id)
            units += it.units
    return tuple(sorted(carried))


def oracle_policy(world: WorldSpec, state: EnvState, cfg: WorldConfig) -> EnvAction:
    """A rule-knowing policy that demonstrates the dungeon is solvable (M1).

    Decision rule, evaluated afresh each step from the state only:

    1. Among affordable harmless meal plans that are efficient (net satiety per
       step >= ``ORACLE_GOOD_EFFICIENCY``, rations excluded) and whose final
       consumption wastes no nutrition to satiety clipping, take the next
       action of the most efficient one.  Progressing a plan only raises its
       efficiency, so partially prepared food is finished.
    2. Otherwise, if satiety is at or below ``ORACLE_EMERGENCY_SATIETY``, take
       the most efficient affordable harmless plan of any kind (rations, raw N,
       raw R included).
    3. Otherwise move forward, carrying rations and the most valuable items.

    It never eats harmful food under the true rules.  It is research-only and
    is never shown to, or used by, the experimental agent.
    """
    plans = [p for p in meal_plans(world, state, cfg) if p.affordable(state)]
    good = [
        p
        for p in plans
        if not p.uses_ration
        and p.efficiency(cfg) >= ORACLE_GOOD_EFFICIENCY
        and p.fits_without_waste(state, cfg)
    ]
    if good:
        return min(good, key=lambda p: _plan_key(p, cfg)).actions[0]
    if state.satiety <= ORACLE_EMERGENCY_SATIETY and plans:
        return min(plans, key=lambda p: _plan_key(p, cfg)).actions[0]
    return MoveAction(carry_item_ids=choose_carry(world, state, cfg))
