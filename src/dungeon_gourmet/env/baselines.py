"""Simple baseline policies and the blind-strategy diagnostic (plan 4.2-4.3, M1).

Plan 4.3 requires oracle-policy and simple-baseline checks, "including an
all-four-operations policy, blind consumption, and every short fixed recipe",
to see whether selective processing has a practical survival/progress/harm
advantage over uninformed strategies.  This module provides:

* ``run_policy``: roll a policy forward from ``reset_world`` for a horizon of
  *valid* environment steps and summarize the trajectory.
* Trivial baselines (``always_move``, ``rations_only``, ``blind_consume``,
  ``fixed_recipe(ops)``, ``all_four_ops`` and its permutations), plus a
  stronger "hungry" blind variant of every fixed recipe that keeps moving and
  only prepares/eats when satiety is low.
* ``universal_safe_sequences``: bounded enumeration of single processing
  sequences that would make all four single-ingredient classes harmless; the
  design requires this to be empty for every role mapping.
* ``baseline_report``: a *diagnostic* table for the pilot report.  It records
  what happens; it never asserts or tunes a desired ranking.

Baselines never read hidden classes or roles.  They see only what an agent
could see (item kinds, ids, processing already applied, resources, satiety).
The oracle is included in the report for comparison and is research-only.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from itertools import permutations, product
from typing import Callable, Iterable, Iterator, Sequence

from ..config import StudyConfig, WorldConfig
from .generator import generate_world, reset_world
from .oracle import operation_cost, oracle_policy
from .rules import INITIAL_STATUS, apply_op, dish_outcome
from .transition import step
from .types import (
    CLASSES,
    OPERATIONS,
    ConsumeAction,
    EnvAction,
    EnvState,
    Item,
    MoveAction,
    ProcessAction,
    RoleMapping,
    TransitionResult,
    WorldSpec,
)

Policy = Callable[[WorldSpec, EnvState, WorldConfig], EnvAction]

DEFAULT_PROTOCOL_VERSION = StudyConfig().protocol_version
ALL_FOUR_OPS: tuple[str, ...] = ("soak", "grind", "roast", "boil")


# --------------------------------------------------------------------------- rollouts


@dataclass(frozen=True)
class PolicyStats:
    """Summary of one policy trajectory.

    ``steps`` counts executed (valid) environment actions; invalid attempts do
    not advance the environment and are counted in ``invalid_actions``.
    ``rooms_reached`` is the final room index (number of forward moves).
    ``total_damage`` is the summed intrinsic toxin damage of food eaten
    (starvation excluded; it is reported in ``starvation_damage``).
    ``stop_reason`` is ``"horizon"``, ``"dead"`` or ``"attempt_limit"``.
    """

    steps: int
    alive: bool
    rooms_reached: int
    harmful_consumptions: int
    total_damage: int
    consumptions: int
    final_health: int
    final_satiety: int
    invalid_actions: int
    starvation_damage: int = 0
    rations_eaten: int = 0
    stop_reason: str = "horizon"

    def as_dict(self) -> dict:
        return asdict(self)


def rollout(
    world: WorldSpec,
    policy: Policy,
    horizon: int,
    cfg: WorldConfig,
    *,
    initial_state: EnvState | None = None,
    max_attempts: int | None = None,
) -> Iterator[TransitionResult]:
    """Yield every transition (valid or not) of ``policy`` up to ``horizon`` valid steps.

    Stops when the agent dies, the horizon is reached, or ``max_attempts``
    policy calls (default ``2 * horizon + 10``) have been made, which guards
    against a policy that keeps proposing invalid actions forever.
    """
    state = initial_state if initial_state is not None else reset_world(world, cfg)
    limit = 2 * horizon + 10 if max_attempts is None else max_attempts
    start_step = state.step
    attempts = 0
    while not state.dead and state.step - start_step < horizon and attempts < limit:
        action = policy(world, state, cfg)
        attempts += 1
        res = step(world, state, action, cfg)
        yield res
        state = res.state


def run_policy(
    world: WorldSpec,
    policy: Policy,
    horizon: int,
    cfg: WorldConfig,
    *,
    initial_state: EnvState | None = None,
    max_attempts: int | None = None,
) -> PolicyStats:
    """Run ``policy`` from ``reset_world`` and summarize the trajectory."""
    state = initial_state if initial_state is not None else reset_world(world, cfg)
    start_step = state.step
    limit = 2 * horizon + 10 if max_attempts is None else max_attempts
    harmful = damage = consumed = invalid = starvation = rations = 0
    for res in rollout(world, policy, horizon, cfg, initial_state=state, max_attempts=limit):
        if not res.valid:
            invalid += 1
            continue
        state = res.state
        starvation += res.event.starvation_damage
        if res.event.event_type == "consume":
            consumed += 1
            damage += res.private.intrinsic_damage
            if res.private.harmful:
                harmful += 1
            if res.private.consumed_recipe is None:
                rations += 1
    if state.dead:
        reason = "dead"
    elif state.step - start_step >= horizon:
        reason = "horizon"
    else:
        reason = "attempt_limit"
    return PolicyStats(
        steps=state.step - start_step,
        alive=not state.dead,
        rooms_reached=state.room,
        harmful_consumptions=harmful,
        total_damage=damage,
        consumptions=consumed,
        final_health=state.health,
        final_satiety=state.satiety,
        invalid_actions=invalid,
        starvation_damage=starvation,
        rations_eaten=rations,
        stop_reason=reason,
    )


# --------------------------------------------------------------------------- baselines


def _rations(state: EnvState) -> list[Item]:
    return sorted((it for it in state.items if it.kind == "ration"), key=lambda it: it.item_id)


def _food(state: EnvState) -> list[Item]:
    return sorted((it for it in state.items if it.kind != "ration"), key=lambda it: it.item_id)


def _emergency_ration(state: EnvState, cfg: WorldConfig) -> EnvAction | None:
    """Eat a ration when the next move would otherwise end at zero satiety."""
    rations = _rations(state)
    if rations and state.satiety <= cfg.move_satiety_cost:
        return ConsumeAction(item_id=rations[0].item_id)
    return None


def _move_with_rations(state: EnvState) -> MoveAction:
    return MoveAction(carry_item_ids=tuple(it.item_id for it in _rations(state)))


def always_move(world: WorldSpec, state: EnvState, cfg: WorldConfig) -> EnvAction:
    """Move forward every step carrying nothing (never eats)."""
    return MoveAction(carry_item_ids=())


def rations_only(world: WorldSpec, state: EnvState, cfg: WorldConfig) -> EnvAction:
    """Never touch ingredients; eat a ration only when about to starve; else move."""
    return _emergency_ration(state, cfg) or _move_with_rations(state)


def blind_consume(world: WorldSpec, state: EnvState, cfg: WorldConfig) -> EnvAction:
    """Eat every accessible ingredient raw (lowest id first), then move.

    Rations are carried and eaten only when about to starve.
    """
    emergency = _emergency_ration(state, cfg)
    if emergency is not None:
        return emergency
    food = _food(state)
    if food:
        return ConsumeAction(item_id=food[0].item_id)
    return _move_with_rations(state)


def _applied_ops(item: Item) -> tuple[str, ...]:
    """Processing already applied to an item (public information)."""
    return tuple(item.components[0].ops) if item.components else ()


@dataclass(frozen=True)
class FixedRecipe:
    """Apply one fixed operation sequence to every ingredient, then eat it.

    Default ("eat everything") mode: items are handled one at a time in id
    order and the policy moves only when no food remains.  If the next
    operation of the sequence is unaffordable, the item is eaten as processed
    so far (a blind policy has no reason to prefer waiting).  Rations are
    carried and eaten only when about to starve.

    Hungry mode (``hunger_threshold`` set): a stronger blind strategy that
    moves whenever satiety is above the threshold, carrying rations and up to
    the carry cap of ingredients (most-processed first, then lowest id), and
    only prepares/eats -- finishing the most-processed item first -- when
    satiety is at or below the threshold.  Plan 4.2 asks to measure complete
    blind policies, not only single recipes.
    """

    ops: tuple[str, ...]
    hunger_threshold: int | None = None

    def __post_init__(self) -> None:
        for op in self.ops:
            if op not in OPERATIONS:
                raise ValueError(f"unknown operation {op!r}")

    @property
    def name(self) -> str:
        base = "fixed[" + ">".join(self.ops) + "]"
        return base if self.hunger_threshold is None else f"{base}@hungry<={self.hunger_threshold}"

    def _carry(self, state: EnvState, cfg: WorldConfig) -> MoveAction:
        ids = [it.item_id for it in _rations(state)]
        units = 0
        for it in sorted(_food(state), key=lambda it: (-len(_applied_ops(it)), it.item_id)):
            if units + it.units <= cfg.carry_capacity_units:
                ids.append(it.item_id)
                units += it.units
        return MoveAction(carry_item_ids=tuple(ids))

    def __call__(self, world: WorldSpec, state: EnvState, cfg: WorldConfig) -> EnvAction:
        emergency = _emergency_ration(state, cfg)
        if emergency is not None:
            return emergency
        food = _food(state)
        if self.hunger_threshold is not None:
            if not food or state.satiety > self.hunger_threshold:
                return self._carry(state, cfg)
            food.sort(key=lambda it: (-len(_applied_ops(it)), it.item_id))
        elif not food:
            return _move_with_rations(state)
        item = food[0]
        done = _applied_ops(item)
        if len(done) < len(self.ops) and done == self.ops[: len(done)]:
            op = self.ops[len(done)]
            water, fuel = operation_cost(op, cfg)
            if state.water >= water and state.fuel >= fuel:
                return ProcessAction(item_id=item.item_id, operation=op)  # type: ignore[arg-type]
        return ConsumeAction(item_id=item.item_id)


def fixed_recipe(ops: Sequence[str], hunger_threshold: int | None = None) -> FixedRecipe:
    return FixedRecipe(tuple(ops), hunger_threshold)


BLIND_HUNGER_THRESHOLD = 50  # hungry-mode blind policies eat at or below this satiety


all_four_ops = fixed_recipe(ALL_FOUR_OPS)


def all_four_ops_permutations() -> list[FixedRecipe]:
    """All 24 orderings of the four operations, each applied once."""
    return [fixed_recipe(p) for p in permutations(ALL_FOUR_OPS)]


def policy_name(policy: Policy) -> str:
    return getattr(policy, "name", None) or getattr(policy, "__name__", repr(policy))


# --------------------------------------------------------------------------- blind sequences


def all_role_mappings() -> list[RoleMapping]:
    return [RoleMapping(protect_op=p, trigger_op=t) for p in ("soak", "grind") for t in ("roast", "boil")]


def op_sequences(max_len: int = 4) -> Iterator[tuple[str, ...]]:
    """Every operation sequence of length 0..max_len (repetition allowed)."""
    for k in range(max_len + 1):
        yield from product(OPERATIONS, repeat=k)


def harmless_classes(ops: Sequence[str], roles: RoleMapping) -> frozenset[str]:
    """Classes whose single fresh unit is harmless after ``ops`` under ``roles``."""
    out = set()
    for c in CLASSES:
        status = INITIAL_STATUS[c]
        for op in ops:
            status = apply_op(c, status, op, roles)
        if not dish_outcome([(c, status)]).harmful:
            out.add(c)
    return frozenset(out)


def universal_safe_sequences(roles: RoleMapping, max_len: int = 4) -> list[tuple[str, ...]]:
    """Sequences that make *all four* single-ingredient classes harmless.

    The design (plan 4.2) requires the result to be empty for every role
    mapping: T needs its trigger after protection, X needs the other heating
    operation, and N overheats when both heating operations are applied.
    """
    return [ops for ops in op_sequences(max_len) if len(harmless_classes(ops, roles)) == len(CLASSES)]


def max_harmless_classes(roles: RoleMapping, max_len: int = 4) -> int:
    """Largest number of classes any single blind sequence makes harmless."""
    return max(len(harmless_classes(ops, roles)) for ops in op_sequences(max_len))


# --------------------------------------------------------------------------- report


def default_policies(max_fixed_len: int = 2, *, hungry_variants: bool = True) -> dict[str, Policy]:
    """Oracle, trivial baselines, every fixed recipe of length 1..max_fixed_len,
    and all 24 permutations of the four operations; with ``hungry_variants``
    each fixed recipe also appears in hungry mode (eat only when satiety is at
    or below ``BLIND_HUNGER_THRESHOLD``, otherwise keep moving)."""
    pols: dict[str, Policy] = {
        "oracle": oracle_policy,
        "always_move": always_move,
        "rations_only": rations_only,
        "blind_consume": blind_consume,
    }
    sequences = [ops for k in range(1, max_fixed_len + 1) for ops in product(OPERATIONS, repeat=k)]
    sequences += [fr.ops for fr in all_four_ops_permutations()]
    thresholds: list[int | None] = [None, BLIND_HUNGER_THRESHOLD] if hungry_variants else [None]
    for threshold in thresholds:
        for ops in sequences:
            fr = fixed_recipe(ops, threshold)
            pols[fr.name] = fr
    return pols


def _summary(policy: str, rows: list[dict]) -> dict:
    def mean(key: str) -> float:
        return round(statistics.fmean(r[key] for r in rows), 3)

    return {
        "policy": policy,
        "n_worlds": len(rows),
        "survived": sum(1 for r in rows if r["alive"]),
        "mean_steps": mean("steps"),
        "mean_rooms": mean("rooms_reached"),
        "min_rooms": min(r["rooms_reached"] for r in rows),
        "max_rooms": max(r["rooms_reached"] for r in rows),
        "mean_harmful": mean("harmful_consumptions"),
        "worlds_with_harm": sum(1 for r in rows if r["harmful_consumptions"] > 0),
        "mean_damage": mean("total_damage"),
        "mean_consumptions": mean("consumptions"),
        "mean_invalid": mean("invalid_actions"),
    }


def baseline_report(
    seeds: Iterable[int],
    horizon: int,
    cfg: WorldConfig,
    *,
    protocol_version: str = DEFAULT_PROTOCOL_VERSION,
    policies: dict[str, Policy] | None = None,
) -> dict:
    """Diagnostic baseline table for the pilot report (plan 4.3, M1).

    Returns ``{"rows": [...], "summary": [...], "blind_sequences": {...},
    "horizon", "seeds", "protocol_version"}``.  ``rows`` has one dict per
    (policy, seed) with every ``PolicyStats`` field; ``summary`` aggregates per
    policy across worlds (a world is the replication unit).  No ranking is
    imposed; whether blind strategies are competitive is a finding to report.
    """
    seeds = list(seeds)
    policies = default_policies() if policies is None else policies
    worlds = {s: generate_world(s, cfg, protocol_version) for s in seeds}
    rows: list[dict] = []
    for name, pol in policies.items():
        for s in seeds:
            stats = run_policy(worlds[s], pol, horizon, cfg)
            rows.append({"policy": name, "seed": s, **stats.as_dict()})
    summary = [_summary(name, [r for r in rows if r["policy"] == name]) for name in policies]
    blind = {}
    for roles in all_role_mappings():
        key = f"protect={roles.protect_op};trigger={roles.trigger_op}"
        blind[key] = {
            "universal_safe_sequences": [list(s) for s in universal_safe_sequences(roles)],
            "max_harmless_classes": max_harmless_classes(roles),
        }
    return {
        "protocol_version": protocol_version,
        "horizon": horizon,
        "seeds": seeds,
        "rows": rows,
        "summary": summary,
        "blind_sequences": blind,
    }


def format_baseline_summary(report: dict) -> str:
    """Plain-text table of ``report["summary"]`` for logs and the pilot report."""
    cols = [
        ("policy", 38),
        ("survived", 8),
        ("mean_steps", 10),
        ("mean_rooms", 10),
        ("min_rooms", 9),
        ("max_rooms", 9),
        ("mean_harmful", 12),
        ("worlds_with_harm", 16),
        ("mean_damage", 11),
    ]
    head = " ".join(f"{c:>{w}}" if c != "policy" else f"{c:<{w}}" for c, w in cols)
    lines = [
        f"Baseline diagnostic: horizon {report['horizon']}, seeds {report['seeds']}",
        head,
        "-" * len(head),
    ]
    for row in report["summary"]:
        cells = []
        for c, w in cols:
            v = row[c]
            if c == "policy":
                cells.append(f"{v:<{w}}")
            elif c == "survived":
                cells.append(f"{str(v) + '/' + str(row['n_worlds']):>{w}}")
            else:
                cells.append(f"{v:>{w}}")
        lines.append(" ".join(cells))
    return "\n".join(lines)
