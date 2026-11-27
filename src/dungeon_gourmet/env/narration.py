"""Deterministic text templates over public records only.

Narration receives ``PublicEvent``/``PublicObservation`` values.  It cannot
consult hidden rules, so it never adds a helpful warning or hint.
"""

from __future__ import annotations

from .transition import ERROR_MESSAGES
from .types import PublicEvent, PublicItem, PublicObservation


def _delta(before: int | None, after: int | None) -> str:
    if before is None or after is None:
        return ""
    d = after - before
    return f"{after} ({'+' if d >= 0 else ''}{d})"


def _resources(ev: PublicEvent) -> str:
    parts = [
        f"health {_delta(ev.health_before, ev.health_after)}",
        f"satiety {_delta(ev.satiety_before, ev.satiety_after)}",
        f"water {_delta(ev.water_before, ev.water_after)}",
        f"fuel {_delta(ev.fuel_before, ev.fuel_after)}",
    ]
    return "; ".join(parts)


def narrate_event(ev: PublicEvent) -> str:
    if ev.event_type == "start":
        return "You stand in the first room of the dungeon."
    if ev.event_type == "invalid":
        return f"Action rejected ({ev.error_code}): {ERROR_MESSAGES.get(ev.error_code or '', 'Invalid action.')}"
    lines: list[str] = []
    if ev.event_type == "inspect":
        if not ev.inspected:
            lines.append(f"You inspect {ev.item_name} [{ev.item_id}]. It is a sealed emergency ration, safe to eat.")
        else:
            for c in ev.inspected:
                lines.append(
                    f"You inspect {c.name} [{ev.item_id}]: cell pattern {c.cell_pattern}, "
                    f"sap {c.sap_appearance}, colour {c.color}, outline {c.outline}."
                )
    elif ev.event_type == "process":
        lines.append(f"You {ev.operation} {ev.item_name} [{ev.item_id}].")
    elif ev.event_type == "combine":
        lines.append(f"You combine the two ingredients into {ev.new_item_name} [{ev.new_item_id}].")
    elif ev.event_type == "consume":
        if ev.symptom == "harmful":
            lines.append(f"You eat {ev.item_name} [{ev.item_id}]. Your stomach cramps painfully.")
        else:
            lines.append(f"You eat {ev.item_name} [{ev.item_id}]. It sits well.")
    elif ev.event_type == "move":
        carried = ", ".join(ev.carried_item_ids) or "nothing"
        left = ", ".join(ev.left_behind_item_ids) or "nothing"
        new = ", ".join(ev.new_room_item_ids) or "nothing"
        lines.append(
            f"You move from room {ev.room_before} to room {ev.room_after}, carrying {carried}. "
            f"Left behind: {left}. New items here: {new}."
        )
    lines.append(f"Now: {_resources(ev)}.")
    if ev.starvation_damage:
        lines.append(f"You are starving: health -{ev.starvation_damage}.")
    if ev.died:
        lines.append("You have died.")
    return " ".join(lines)


def _item_line(it: PublicItem) -> str:
    if it.kind == "ration":
        return f"- {it.item_id}: emergency ration (safe; 0 carry units)"
    comps = []
    for c in it.components:
        proc = ", ".join(c.processing) if c.processing else "unprocessed"
        comps.append(f"{c.name} [{proc}]")
    unit_word = "unit" if it.units == 1 else "units"
    return f"- {it.item_id}: {it.name} ({it.units} {unit_word}; {'; '.join(comps)}; found in room {it.found_in_room})"


def render_observation(obs: PublicObservation) -> str:
    lines = [
        f"Step {obs.step}. Room {obs.room}. {'Alive' if obs.alive else 'Dead'}.",
        f"Health {obs.health}/{obs.health_max}; satiety {obs.satiety}/{obs.satiety_max}; "
        f"water {obs.water}/{obs.water_max}; fuel {obs.fuel}/{obs.fuel_max}.",
        f"Accessible items (carry capacity {obs.carry_capacity_units} ingredient units when moving):",
    ]
    if obs.items:
        lines.extend(_item_line(it) for it in obs.items)
    else:
        lines.append("- none")
    lines.append("Operations: " + ", ".join(obs.valid_operations) + ".")
    if obs.last_event is not None:
        lines.append("Latest event: " + narrate_event(obs.last_event))
    return "\n".join(lines)
