"""Pure observable outcome of eating a prepared dish.

This mirrors the consume branch of ``env.transition.step`` exactly (food effect,
consume satiety cost, clipping, starvation, final health clip) and is shared by
the oracle, question labels and the research-only version space, so labels and
evidence simulation cannot drift from the simulator.  A test asserts equality
with real transitions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..config import WorldConfig
from . import recipes
from .rules import FoodOutcome
from .types import RoleMapping


@dataclass(frozen=True)
class ConsumptionObservation:
    symptom: str  # "harmful" | "wholesome"
    health_after: int
    satiety_after: int
    starvation_damage: int
    died: bool
    damage: int  # intrinsic (researcher-only)
    nutrition: int  # intrinsic (researcher-only)

    def public_key(self) -> tuple:
        """The observable part used to compare candidate rules with evidence."""
        return (self.symptom, self.health_after, self.satiety_after, self.starvation_damage, self.died)


def observe_food(food: FoodOutcome, health: int, satiety: int, cfg: WorldConfig) -> ConsumptionObservation:
    harmful = food.damage > 0
    h = health - food.damage if harmful else health + cfg.safe_food_health_restore
    s = satiety + food.nutrition - cfg.action_satiety_cost
    s = max(0, min(cfg.satiety_max, s))
    starvation = 0
    if s == 0:
        starvation = cfg.starvation_damage
        h -= starvation
    h = max(0, min(cfg.health_max, h))
    return ConsumptionObservation(
        symptom="harmful" if harmful else "wholesome",
        health_after=h,
        satiety_after=s,
        starvation_damage=starvation,
        died=h == 0,
        damage=food.damage,
        nutrition=food.nutrition,
    )


def recipe_consumption(
    recipe: dict,
    class_of: Callable[[str], str],
    roles: RoleMapping,
    health: int,
    satiety: int,
    cfg: WorldConfig,
) -> ConsumptionObservation:
    return observe_food(recipes.outcome(recipe, class_of, roles), health, satiety, cfg)
