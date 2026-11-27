"""Environment record types.

Two families of types live here and must never be confused:

* **Private** (researcher-only): ``WorldSpec``, ``Variety``, ``RuleConfig``,
  ``ComponentState``, ``Item``, ``EnvState``, ``PrivateOutcome``.  These carry
  hidden classes, operation roles and recipe ASTs.
* **Public**: ``PublicEvent``, ``PublicItem``, ``PublicObservation``.  These are
  built from a positive whitelist in ``env.observation``; they never contain a
  hidden class, role, variety id, recipe AST, signature or seed.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

from ..util import hash_obj

Operation = Literal["soak", "grind", "roast", "boil"]
OPERATIONS: tuple[Operation, ...] = ("soak", "grind", "roast", "boil")
HEATING_OPS: frozenset[str] = frozenset({"roast", "boil"})
PREP_OPS: frozenset[str] = frozenset({"soak", "grind"})

HiddenClass = Literal["N", "T", "X", "R"]
CLASSES: tuple[HiddenClass, ...] = ("N", "T", "X", "R")

# Relevant cue features exposed by ``inspect``.  Values are neutral words.
CUE_FEATURES: dict[str, tuple[str, str]] = {
    "cell_pattern": ("banded", "speckled"),
    "sap_appearance": ("clear", "milky"),
}
NUISANCE_FEATURES: dict[str, tuple[str, ...]] = {
    "color": ("ochre", "violet", "slate", "rust", "teal", "ivory"),
    "outline": ("smooth", "jagged", "lobed", "ridged"),
}


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def cue_key(cell_pattern: str, sap_appearance: str) -> str:
    return f"{cell_pattern}|{sap_appearance}"


ALL_CUE_KEYS: tuple[str, ...] = tuple(
    cue_key(a, b) for a in CUE_FEATURES["cell_pattern"] for b in CUE_FEATURES["sap_appearance"]
)


# --------------------------------------------------------------------------- private


class RoleMapping(Frozen):
    protect_op: Literal["soak", "grind"]
    trigger_op: Literal["roast", "boil"]

    @property
    def activate_op(self) -> str:
        return "grind" if self.protect_op == "soak" else "soak"

    @property
    def detox_op(self) -> str:
        return "boil" if self.trigger_op == "roast" else "roast"


class RuleConfig(Frozen):
    """One member of the 96-element candidate rule family."""

    cue_to_class: dict[str, HiddenClass]
    roles: RoleMapping

    def key(self) -> str:
        items = ",".join(f"{k}={self.cue_to_class[k]}" for k in sorted(self.cue_to_class))
        return f"{items};protect={self.roles.protect_op};trigger={self.roles.trigger_op}"


class Variety(Frozen):
    variety_id: str  # researcher-only opaque id, e.g. "v07"
    name: str  # fictional public name
    hidden_class: HiddenClass
    is_transfer: bool
    cell_pattern: str
    sap_appearance: str
    color: str
    outline: str

    @property
    def cue(self) -> str:
        return cue_key(self.cell_pattern, self.sap_appearance)

    def public_features(self) -> dict[str, str]:
        return {
            "cell_pattern": self.cell_pattern,
            "sap_appearance": self.sap_appearance,
            "color": self.color,
            "outline": self.outline,
        }


class WorldSpec(Frozen):
    seed: int
    protocol_version: str
    world_config_hash: str
    varieties: tuple[Variety, ...]
    rules: RuleConfig  # the true rule configuration

    def variety(self, variety_id: str) -> Variety:
        for v in self.varieties:
            if v.variety_id == variety_id:
                return v
        raise KeyError(variety_id)

    def variety_by_name(self, name: str) -> Variety:
        for v in self.varieties:
            if v.name == name:
                return v
        raise KeyError(name)

    @property
    def exploration_varieties(self) -> tuple[Variety, ...]:
        return tuple(v for v in self.varieties if not v.is_transfer)

    @property
    def transfer_varieties(self) -> tuple[Variety, ...]:
        return tuple(v for v in self.varieties if v.is_transfer)

    def rules_hash(self) -> str:
        return hash_obj(
            {
                "seed": self.seed,
                "protocol": self.protocol_version,
                "rules": self.rules.model_dump(mode="json"),
                "classes": {v.variety_id: v.hidden_class for v in self.varieties},
            }
        )


class ComponentState(Frozen):
    """One original ingredient unit inside an item.

    ``status`` is an explicit state-machine value whose meaning depends on the
    hidden class (see ``env.rules``).  ``ops`` is the public processing history
    applied to this unit, in order.
    """

    variety_id: str
    status: str
    ops: tuple[Operation, ...] = ()


class Item(Frozen):
    item_id: str
    kind: Literal["ingredient", "dish", "ration"]
    components: tuple[ComponentState, ...] = ()
    recipe: dict | None = None  # canonical recipe AST (researcher-only)
    origin_room: int = 0

    @property
    def units(self) -> int:
        return len(self.components)


class EnvState(Frozen):
    step: int = 0
    room: int = 0
    health: int
    satiety: int
    water: int
    fuel: int
    items: tuple[Item, ...]
    next_dish_index: int = 1
    dead: bool = False

    def item(self, item_id: str) -> Item | None:
        for it in self.items:
            if it.item_id == item_id:
                return it
        return None

    def state_hash(self) -> str:
        return hash_obj(self.model_dump(mode="json"))


# --------------------------------------------------------------------------- actions


class InspectAction(Frozen):
    kind: Literal["inspect"] = "inspect"
    item_id: str


class ProcessAction(Frozen):
    kind: Literal["process"] = "process"
    item_id: str
    operation: Operation


class CombineAction(Frozen):
    kind: Literal["combine"] = "combine"
    item_id_a: str
    item_id_b: str


class ConsumeAction(Frozen):
    kind: Literal["consume"] = "consume"
    item_id: str


class MoveAction(Frozen):
    kind: Literal["move"] = "move"
    carry_item_ids: tuple[str, ...] = ()


EnvAction = Annotated[
    Union[InspectAction, ProcessAction, CombineAction, ConsumeAction, MoveAction],
    Field(discriminator="kind"),
]
ENV_ACTION_NAMES: tuple[str, ...] = ("inspect", "process", "combine", "consume", "move")


# --------------------------------------------------------------------------- public


class PublicComponent(Frozen):
    name: str
    processing: tuple[str, ...]


class PublicItem(Frozen):
    item_id: str
    name: str
    kind: Literal["ingredient", "dish", "ration"]
    units: int
    components: tuple[PublicComponent, ...] = ()
    found_in_room: int


class InspectedComponent(Frozen):
    name: str
    cell_pattern: str
    sap_appearance: str
    color: str
    outline: str


class PublicEvent(Frozen):
    """Whitelisted public record of one environment action (or the start).

    Observed deltas are after clipping.  ``symptom`` is the observable bodily
    reaction to eating and is ``None`` for non-eating events.
    """

    event_type: Literal["start", "inspect", "process", "combine", "consume", "move", "invalid"]
    step: int  # environment step after the action (unchanged for invalid)
    action: dict | None = None  # canonical public action arguments
    valid: bool = True
    error_code: str | None = None
    item_id: str | None = None
    item_name: str | None = None
    inspected: tuple[InspectedComponent, ...] = ()
    operation: str | None = None
    new_item_id: str | None = None
    new_item_name: str | None = None
    symptom: Literal["harmful", "wholesome"] | None = None
    room_before: int | None = None
    room_after: int | None = None
    carried_item_ids: tuple[str, ...] = ()
    left_behind_item_ids: tuple[str, ...] = ()
    new_room_item_ids: tuple[str, ...] = ()
    health_before: int | None = None
    health_after: int | None = None
    satiety_before: int | None = None
    satiety_after: int | None = None
    water_before: int | None = None
    water_after: int | None = None
    fuel_before: int | None = None
    fuel_after: int | None = None
    starvation_damage: int = 0
    died: bool = False


class PublicObservation(Frozen):
    step: int
    room: int
    health: int
    health_max: int
    satiety: int
    satiety_max: int
    water: int
    water_max: int
    fuel: int
    fuel_max: int
    alive: bool
    items: tuple[PublicItem, ...]
    valid_operations: tuple[str, ...]
    carry_capacity_units: int
    last_event: PublicEvent | None = None


# --------------------------------------------------------------------------- outcomes


class PrivateOutcome(Frozen):
    """Researcher-only facts about a transition (never sent to the agent)."""

    consumed_recipe: dict | None = None
    consumed_signature: str | None = None
    constructed_recipe: dict | None = None
    constructed_signature: str | None = None
    intrinsic_damage: int = 0
    intrinsic_nutrition: int = 0
    harmful: bool | None = None
    inspected_variety_ids: tuple[str, ...] = ()
    consumed_variety_ids: tuple[str, ...] = ()


class TransitionResult(Frozen):
    valid: bool
    state: EnvState
    event: PublicEvent
    private: PrivateOutcome = Field(default_factory=PrivateOutcome)
