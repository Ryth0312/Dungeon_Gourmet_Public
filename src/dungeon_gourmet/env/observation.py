"""Public projection built from a positive field whitelist (plan 4.5).

Nothing here serializes private state and redacts keys afterwards: every
public field is copied explicitly from an allowed source.
"""

from __future__ import annotations

from ..config import WorldConfig
from .transition import item_name
from .types import (
    OPERATIONS,
    EnvState,
    Item,
    PublicComponent,
    PublicEvent,
    PublicItem,
    PublicObservation,
    WorldSpec,
)


def public_item(world: WorldSpec, item: Item) -> PublicItem:
    comps = tuple(
        PublicComponent(name=world.variety(c.variety_id).name, processing=tuple(c.ops))
        for c in item.components
    )
    return PublicItem(
        item_id=item.item_id,
        name=item_name(world, item),
        kind=item.kind,
        units=item.units,
        components=comps,
        found_in_room=item.origin_room,
    )


def public_observation(
    world: WorldSpec, state: EnvState, last_event: PublicEvent | None, cfg: WorldConfig
) -> PublicObservation:
    return PublicObservation(
        step=state.step,
        room=state.room,
        health=state.health,
        health_max=cfg.health_max,
        satiety=state.satiety,
        satiety_max=cfg.satiety_max,
        water=state.water,
        water_max=cfg.water_max,
        fuel=state.fuel,
        fuel_max=cfg.fuel_max,
        alive=not state.dead,
        items=tuple(public_item(world, it) for it in state.items),
        valid_operations=OPERATIONS,
        carry_capacity_units=cfg.carry_capacity_units,
        last_event=last_event,
    )
