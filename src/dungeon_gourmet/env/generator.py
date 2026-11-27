"""Seeded world generation (plan 4.1, 4.3).

Independent RNG streams (``util.stream_rng``):

* ``rules``     – cue-combination -> class bijection and operation roles
* ``names``     – fictional names and the opaque variety-id order
* ``nuisance``  – irrelevant colour/outline features
* ``room_supply``/<block> – which exploration varieties appear in each
  eight-room block; derived by block index so divergent action counts never
  change what a given room contains.
"""

from __future__ import annotations

from itertools import permutations

from ..config import WorldConfig
from ..util import hash_obj, stream_rng
from .types import (
    ALL_CUE_KEYS,
    CLASSES,
    CUE_FEATURES,
    NUISANCE_FEATURES,
    EnvState,
    Item,
    RoleMapping,
    RuleConfig,
    Variety,
    WorldSpec,
)
from .rules import INITIAL_STATUS
from .types import ComponentState
from . import recipes

_ONSETS = ("br", "k", "m", "q", "v", "z", "th", "sk", "l", "dr", "n", "p", "g", "f", "h", "tr")
_VOWELS = ("a", "e", "i", "o", "u", "ae", "y", "ou")
_CODAS = ("l", "n", "rk", "sh", "x", "m", "th", "s", "nd", "v")
_NOUNS = ("root", "pod", "cap", "frond", "tuber", "berry", "bulb", "stalk", "husk", "gourd", "sprout", "knot")

VARIETIES_PER_CLASS = 3  # two exploration varieties + one withheld transfer variety


def enumerate_rule_family() -> list[RuleConfig]:
    """All 24 x 4 = 96 candidate rule configurations, in a fixed order."""
    family: list[RuleConfig] = []
    for perm in permutations(CLASSES):
        mapping = dict(zip(ALL_CUE_KEYS, perm))
        for protect in ("soak", "grind"):
            for trigger in ("roast", "boil"):
                family.append(
                    RuleConfig(cue_to_class=mapping, roles=RoleMapping(protect_op=protect, trigger_op=trigger))
                )
    return family


def _make_name(rng) -> str:
    stem = rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_CODAS) + rng.choice(_VOWELS)
    return f"{stem.capitalize()} {rng.choice(_NOUNS)}"


def generate_world(seed: int, config: WorldConfig, protocol_version: str) -> WorldSpec:
    rules_rng = stream_rng(seed, protocol_version, "rules")
    classes = list(CLASSES)
    rules_rng.shuffle(classes)
    cue_to_class = dict(zip(ALL_CUE_KEYS, classes))
    roles = RoleMapping(
        protect_op=rules_rng.choice(("soak", "grind")),
        trigger_op=rules_rng.choice(("roast", "boil")),
    )
    class_to_cue = {c: k for k, c in cue_to_class.items()}

    names_rng = stream_rng(seed, protocol_version, "names")
    nuisance_rng = stream_rng(seed, protocol_version, "nuisance")

    slots: list[tuple[str, bool]] = []
    for c in CLASSES:
        for j in range(VARIETIES_PER_CLASS):
            slots.append((c, j == VARIETIES_PER_CLASS - 1))  # last variety is transfer-only
    order = list(range(len(slots)))
    names_rng.shuffle(order)  # opaque ids are not class-ordered

    used_names: set[str] = set()
    varieties: list[Variety | None] = [None] * len(slots)
    for vid_index, slot_index in enumerate(order, start=1):
        c, is_transfer = slots[slot_index]
        name = _make_name(names_rng)
        while name in used_names:
            name = _make_name(names_rng)
        used_names.add(name)
        pattern, sap = class_to_cue[c].split("|")
        varieties[slot_index] = Variety(
            variety_id=f"v{vid_index:02d}",
            name=name,
            hidden_class=c,  # type: ignore[arg-type]
            is_transfer=is_transfer,
            cell_pattern=pattern,
            sap_appearance=sap,
            color=nuisance_rng.choice(NUISANCE_FEATURES["color"]),
            outline=nuisance_rng.choice(NUISANCE_FEATURES["outline"]),
        )
    assert all(v is not None for v in varieties)
    vs = tuple(sorted((v for v in varieties if v is not None), key=lambda v: v.variety_id))
    for k in CUE_FEATURES:
        assert k in ("cell_pattern", "sap_appearance")
    return WorldSpec(
        seed=seed,
        protocol_version=protocol_version,
        world_config_hash=hash_obj(config.model_dump(mode="json")),
        varieties=vs,
        rules=RuleConfig(cue_to_class=cue_to_class, roles=roles),
    )


def _exploration_by_class(world: WorldSpec) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {c: [] for c in CLASSES}
    for v in world.exploration_varieties:
        out[v.hidden_class].append(v.variety_id)
    for c in out:
        out[c].sort()
    return out


def room_supply(world: WorldSpec, room: int, config: WorldConfig) -> list[str]:
    """Exploration variety ids found on the floor of ``room`` (deterministic)."""
    by_class = _exploration_by_class(world)
    if room == 0:
        rng = stream_rng(world.seed, world.protocol_version, "room_supply", 0)
        out: list[str] = []
        for c in CLASSES:
            for _ in range(config.items_first_room_per_class):
                out.append(rng.choice(by_class[c]))
        rng.shuffle(out)
        return out
    block = (room - 1) // config.rooms_per_block
    rng = stream_rng(world.seed, world.protocol_version, "room_supply", block + 1)
    per_block = config.rooms_per_block * config.items_per_room
    per_class, rem = divmod(per_block, len(CLASSES))
    if rem:
        raise ValueError("block item count must divide evenly across classes")
    slot_classes = [c for c in CLASSES for _ in range(per_class)]
    rng.shuffle(slot_classes)
    slot_varieties = [rng.choice(by_class[c]) for c in slot_classes]
    pos = (room - 1) % config.rooms_per_block
    return slot_varieties[pos * config.items_per_room : (pos + 1) * config.items_per_room]


def room_items(world: WorldSpec, room: int, config: WorldConfig) -> list[Item]:
    items: list[Item] = []
    for k, vid in enumerate(room_supply(world, room, config)):
        c = world.variety(vid).hidden_class
        items.append(
            Item(
                item_id=f"r{room}{chr(ord('a') + k)}",
                kind="ingredient",
                components=(ComponentState(variety_id=vid, status=INITIAL_STATUS[c], ops=()),),
                recipe=recipes.ingredient(vid),
                origin_room=room,
            )
        )
    return items


def reset_world(world: WorldSpec, config: WorldConfig) -> EnvState:
    items = room_items(world, 0, config)
    for i in range(config.rations):
        items.append(Item(item_id=f"ration-{i + 1}", kind="ration", origin_room=0))
    return EnvState(
        step=0,
        room=0,
        health=config.health_init,
        satiety=config.satiety_init,
        water=config.water_init,
        fuel=config.fuel_init,
        items=tuple(items),
    )
