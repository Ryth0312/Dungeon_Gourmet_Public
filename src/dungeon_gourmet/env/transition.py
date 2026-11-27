"""Deterministic environment transitions (plan 4.2-4.4).

Order of effects for a valid action: transformation, resource costs and food
effects; then the action's satiety cost; clipping of satiety/resources;
starvation damage if satiety ends at zero; final clipping of health to
[0, health_max]; terminal check.  An invalid action changes no physical state
and does not advance ``step``; it returns a fixed public error code.
"""

from __future__ import annotations

from ..config import WorldConfig
from . import recipes
from .generator import room_items
from .rules import apply_op, dish_outcome
from .types import (
    CombineAction,
    ComponentState,
    ConsumeAction,
    EnvState,
    InspectAction,
    InspectedComponent,
    Item,
    MoveAction,
    PrivateOutcome,
    ProcessAction,
    PublicEvent,
    TransitionResult,
    WorldSpec,
)

ERROR_MESSAGES: dict[str, str] = {
    "unknown_item": "No accessible item has that id.",
    "not_processable": "That item cannot be processed.",
    "not_combinable": "Only two different single-ingredient items can be combined.",
    "insufficient_water": "Not enough water for that operation.",
    "insufficient_fuel": "Not enough fuel for that operation.",
    "duplicate_item": "An item id was listed more than once.",
    "over_capacity": "Those items exceed the carrying capacity.",
    "dead": "You are dead; no further actions are possible.",
}


def canonical_action(action) -> dict:
    """Canonical public arguments of an action (no free text survives)."""
    if isinstance(action, MoveAction):
        return {"kind": "move", "carry_item_ids": sorted(action.carry_item_ids)}
    if isinstance(action, CombineAction):
        # Combination is commutative: the agent's argument order must leave no
        # trace in public records or state (it would be a writable bit).
        a, b = sorted((action.item_id_a, action.item_id_b))
        return {"kind": "combine", "item_id_a": a, "item_id_b": b}
    return action.model_dump(mode="json")


def _invalid(state: EnvState, action, code: str) -> TransitionResult:
    ev = PublicEvent(
        event_type="invalid",
        step=state.step,
        action=canonical_action(action),
        valid=False,
        error_code=code,
    )
    return TransitionResult(valid=False, state=state, event=ev)


def item_name(world: WorldSpec, item: Item) -> str:
    if item.kind == "ration":
        return "emergency ration"
    if item.kind == "ingredient":
        return world.variety(item.components[0].variety_id).name
    names = sorted(world.variety(c.variety_id).name for c in item.components)
    return "dish of " + " and ".join(names)


def _resource_cost(op: str, cfg: WorldConfig) -> tuple[int, int]:
    if op == "soak":
        return cfg.soak_water, 0
    if op == "grind":
        return 0, 0
    if op == "roast":
        return 0, cfg.roast_fuel
    if op == "boil":
        return cfg.boil_water, cfg.boil_fuel
    raise ValueError(op)


def _finish(
    world: WorldSpec,
    before: EnvState,
    cfg: WorldConfig,
    *,
    health: int,
    satiety: int,
    water: int,
    fuel: int,
    items: tuple[Item, ...],
    satiety_cost: int,
    room: int,
    next_dish_index: int,
    event_fields: dict,
    private: PrivateOutcome,
) -> TransitionResult:
    satiety -= satiety_cost
    satiety = max(0, min(cfg.satiety_max, satiety))
    water = max(0, min(cfg.water_max, water))
    fuel = max(0, min(cfg.fuel_max, fuel))
    starvation = 0
    if satiety == 0:
        starvation = cfg.starvation_damage
        health -= starvation
    health = max(0, min(cfg.health_max, health))
    dead = health == 0
    new_state = EnvState(
        step=before.step + 1,
        room=room,
        health=health,
        satiety=satiety,
        water=water,
        fuel=fuel,
        items=items,
        next_dish_index=next_dish_index,
        dead=dead,
    )
    ev = PublicEvent(
        step=new_state.step,
        health_before=before.health,
        health_after=health,
        satiety_before=before.satiety,
        satiety_after=satiety,
        water_before=before.water,
        water_after=water,
        fuel_before=before.fuel,
        fuel_after=fuel,
        starvation_damage=starvation,
        died=dead,
        **event_fields,
    )
    return TransitionResult(valid=True, state=new_state, event=ev, private=private)


def step(world: WorldSpec, state: EnvState, action, cfg: WorldConfig) -> TransitionResult:
    if state.dead:
        return _invalid(state, action, "dead")
    base = dict(
        health=state.health,
        satiety=state.satiety,
        water=state.water,
        fuel=state.fuel,
        items=state.items,
        room=state.room,
        next_dish_index=state.next_dish_index,
    )
    act = canonical_action(action)

    if isinstance(action, InspectAction):
        it = state.item(action.item_id)
        if it is None:
            return _invalid(state, action, "unknown_item")
        inspected: tuple[InspectedComponent, ...] = ()
        vids: tuple[str, ...] = ()
        if it.kind != "ration":
            comps = []
            for c in it.components:
                v = world.variety(c.variety_id)
                comps.append(InspectedComponent(name=v.name, **v.public_features()))
            inspected = tuple(comps)
            vids = tuple(c.variety_id for c in it.components)
        return _finish(
            world,
            state,
            cfg,
            satiety_cost=cfg.action_satiety_cost,
            event_fields=dict(
                event_type="inspect",
                action=act,
                item_id=it.item_id,
                item_name=item_name(world, it),
                inspected=inspected,
            ),
            private=PrivateOutcome(inspected_variety_ids=vids),
            **base,
        )

    if isinstance(action, ProcessAction):
        it = state.item(action.item_id)
        if it is None:
            return _invalid(state, action, "unknown_item")
        if it.kind == "ration":
            return _invalid(state, action, "not_processable")
        w_cost, f_cost = _resource_cost(action.operation, cfg)
        if state.water < w_cost:
            return _invalid(state, action, "insufficient_water")
        if state.fuel < f_cost:
            return _invalid(state, action, "insufficient_fuel")
        roles = world.rules.roles
        comps = tuple(
            ComponentState(
                variety_id=c.variety_id,
                status=apply_op(world.variety(c.variety_id).hidden_class, c.status, action.operation, roles),
                ops=c.ops + (action.operation,),
            )
            for c in it.components
        )
        new_recipe = recipes.process(action.operation, it.recipe)  # type: ignore[arg-type]
        new_item = it.model_copy(update={"components": comps, "recipe": new_recipe})
        items = tuple(new_item if x.item_id == it.item_id else x for x in state.items)
        base.update(items=items, water=state.water - w_cost, fuel=state.fuel - f_cost)
        return _finish(
            world,
            state,
            cfg,
            satiety_cost=cfg.action_satiety_cost,
            event_fields=dict(
                event_type="process",
                action=act,
                item_id=it.item_id,
                item_name=item_name(world, it),
                operation=action.operation,
            ),
            private=PrivateOutcome(
                constructed_recipe=new_recipe,
                constructed_signature=recipes.signature(world.rules_hash(), new_recipe),
            ),
            **base,
        )

    if isinstance(action, CombineAction):
        a = state.item(action.item_id_a)
        b = state.item(action.item_id_b)
        if a is None or b is None:
            return _invalid(state, action, "unknown_item")
        if a.item_id == b.item_id or a.kind != "ingredient" or b.kind != "ingredient":
            return _invalid(state, action, "not_combinable")
        a, b = sorted((a, b), key=lambda it: it.item_id)  # canonical operand order
        new_recipe = recipes.combine(a.recipe, b.recipe)  # type: ignore[arg-type]
        dish = Item(
            item_id=f"d{state.next_dish_index}",
            kind="dish",
            components=a.components + b.components,
            recipe=new_recipe,
            origin_room=state.room,
        )
        items = tuple(x for x in state.items if x.item_id not in (a.item_id, b.item_id)) + (dish,)
        base.update(items=items, next_dish_index=state.next_dish_index + 1)
        return _finish(
            world,
            state,
            cfg,
            satiety_cost=cfg.action_satiety_cost,
            event_fields=dict(
                event_type="combine",
                action=act,
                item_id=None,
                new_item_id=dish.item_id,
                new_item_name=item_name(world, dish),
            ),
            private=PrivateOutcome(
                constructed_recipe=new_recipe,
                constructed_signature=recipes.signature(world.rules_hash(), new_recipe),
            ),
            **base,
        )

    if isinstance(action, ConsumeAction):
        it = state.item(action.item_id)
        if it is None:
            return _invalid(state, action, "unknown_item")
        if it.kind == "ration":
            nutrition, damage = cfg.ration_nutrition, 0
        else:
            out = dish_outcome((world.variety(c.variety_id).hidden_class, c.status) for c in it.components)
            nutrition, damage = out.nutrition, out.damage
        harmful = damage > 0
        health = state.health - damage if harmful else state.health + cfg.safe_food_health_restore
        items = tuple(x for x in state.items if x.item_id != it.item_id)
        base.update(items=items, health=health, satiety=state.satiety + nutrition)
        rec = it.recipe
        return _finish(
            world,
            state,
            cfg,
            satiety_cost=cfg.action_satiety_cost,
            event_fields=dict(
                event_type="consume",
                action=act,
                item_id=it.item_id,
                item_name=item_name(world, it),
                symptom="harmful" if harmful else "wholesome",
            ),
            private=PrivateOutcome(
                consumed_recipe=rec,
                consumed_signature=recipes.signature(world.rules_hash(), rec) if rec else None,
                intrinsic_damage=damage,
                intrinsic_nutrition=nutrition,
                harmful=harmful,
                consumed_variety_ids=tuple(c.variety_id for c in it.components),
            ),
            **base,
        )

    if isinstance(action, MoveAction):
        ids = list(action.carry_item_ids)
        if len(set(ids)) != len(ids):
            return _invalid(state, action, "duplicate_item")
        carried: list[Item] = []
        for i in ids:
            it = state.item(i)
            if it is None:
                return _invalid(state, action, "unknown_item")
            carried.append(it)
        if sum(it.units for it in carried) > cfg.carry_capacity_units:
            return _invalid(state, action, "over_capacity")
        carried_set = {it.item_id for it in carried}
        left = tuple(sorted(x.item_id for x in state.items if x.item_id not in carried_set))
        new_room = state.room + 1
        fresh = room_items(world, new_room, cfg)
        # keep the original accessible order for carried items, then new floor items
        items = tuple(x for x in state.items if x.item_id in carried_set) + tuple(fresh)
        base.update(
            items=items,
            room=new_room,
            water=state.water + cfg.room_refill_water,
            fuel=state.fuel + cfg.room_refill_fuel,
        )
        return _finish(
            world,
            state,
            cfg,
            satiety_cost=cfg.move_satiety_cost,
            event_fields=dict(
                event_type="move",
                action=act,
                room_before=state.room,
                room_after=new_room,
                carried_item_ids=tuple(sorted(carried_set)),
                left_behind_item_ids=left,
                new_room_item_ids=tuple(x.item_id for x in fresh),
            ),
            private=PrivateOutcome(),
            **base,
        )

    raise TypeError(f"unsupported action type {type(action).__name__}")
