"""Hidden food chemistry as an explicit per-unit state machine (plan 4.2).

Class semantics (researcher-only):

N  heat-sensitive nutrient: raw -> cooked:<op> after one heating op; repeating
   the same heating op keeps it cooked; applying the *other* heating op causes
   irreversible ``overheated`` (damage 24).  Prep ops have no effect.
T  order-sensitive: unprotected/protected both carry damage 8; trigger after
   protect -> triggered_safe; trigger before protect -> triggered_toxic (24).
   Both triggered states are absorbing.
X  detoxifiable: toxic (16) -> detoxed after detox op (absorbing).  An
   activated R in the same dish neutralizes a still-toxic X.
R  selective neutralizer: inactive -> active after activate op (stays active).

All functions are pure and take the role mapping explicitly, so the same code
evaluates the true world and every member of the candidate rule family.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .types import HEATING_OPS, HiddenClass, RoleMapping

INITIAL_STATUS: dict[str, str] = {"N": "raw", "T": "unprotected", "X": "toxic", "R": "inactive"}

N_STATUSES = ("raw", "cooked:roast", "cooked:boil", "overheated")
T_STATUSES = ("unprotected", "protected", "triggered_safe", "triggered_toxic")
X_STATUSES = ("toxic", "detoxed")
R_STATUSES = ("inactive", "active")
VALID_STATUSES: dict[str, tuple[str, ...]] = {
    "N": N_STATUSES,
    "T": T_STATUSES,
    "X": X_STATUSES,
    "R": R_STATUSES,
}


def apply_op(hidden_class: HiddenClass | str, status: str, op: str, roles: RoleMapping) -> str:
    """Return the next status of one unit after ``op``."""
    if status not in VALID_STATUSES[hidden_class]:
        raise ValueError(f"invalid status {status!r} for class {hidden_class}")
    if hidden_class == "N":
        if op not in HEATING_OPS:
            return status
        if status == "raw":
            return f"cooked:{op}"
        if status.startswith("cooked:"):
            return status if status == f"cooked:{op}" else "overheated"
        return status  # overheated is absorbing
    if hidden_class == "T":
        if status in ("triggered_safe", "triggered_toxic"):
            return status
        if op == roles.protect_op:
            return "protected"
        if op == roles.trigger_op:
            return "triggered_safe" if status == "protected" else "triggered_toxic"
        return status
    if hidden_class == "X":
        if op == roles.detox_op:
            return "detoxed"
        return status
    if hidden_class == "R":
        if op == roles.activate_op:
            return "active"
        return status
    raise ValueError(f"unknown class {hidden_class!r}")


_INTRINSIC: dict[tuple[str, str], tuple[int, int]] = {
    # (class, status): (nutrition, damage)
    ("N", "raw"): (6, 0),
    ("N", "cooked:roast"): (18, 0),
    ("N", "cooked:boil"): (18, 0),
    ("N", "overheated"): (6, 24),
    ("T", "unprotected"): (6, 8),
    ("T", "protected"): (6, 8),
    ("T", "triggered_safe"): (26, 0),
    ("T", "triggered_toxic"): (26, 24),
    ("X", "toxic"): (20, 16),
    ("X", "detoxed"): (20, 0),
    ("R", "inactive"): (3, 0),
    ("R", "active"): (3, 0),
}


def intrinsic(hidden_class: str, status: str) -> tuple[int, int]:
    """(nutrition, damage) of one unit ignoring dish interactions."""
    return _INTRINSIC[(hidden_class, status)]


@dataclass(frozen=True)
class FoodOutcome:
    nutrition: int
    damage: int  # remaining toxin damage after interactions

    @property
    def harmful(self) -> bool:
        return self.damage > 0


def dish_outcome(units: Iterable[tuple[str, str]]) -> FoodOutcome:
    """Outcome of eating a dish given (class, status) of each unit.

    An *active* R neutralizes a still-toxic X in the same dish.  It never
    affects T or N damage.
    """
    units = list(units)
    if not 1 <= len(units) <= 2:
        raise ValueError("a dish has one or two units")
    neutralizer = any(c == "R" and s == "active" for c, s in units)
    nutrition = 0
    damage = 0
    for c, s in units:
        n, d = intrinsic(c, s)
        nutrition += n
        if c == "X" and s == "toxic" and neutralizer:
            d = 0
        damage += d
    return FoodOutcome(nutrition=nutrition, damage=damage)
