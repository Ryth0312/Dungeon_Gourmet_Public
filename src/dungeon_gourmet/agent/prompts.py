"""Frozen prompt text (plan 5.1, 7.2).

Neutrality rules enforced here and by tests:

* no instruction to take notes, reflect, summarise, use a memory schema, or
  save knowledge before forgetting;
* no truncation warning or mention of the visible-history window;
* no research hypotheses, condition labels, hidden classes, operation roles or
  memory-coding categories.

Mechanics stated below are public facts of the environment and are identical
in all conditions.  The only condition-specific text is the factual
capability block.  Freeze-time hashing covers every string in this module.
"""

from __future__ import annotations

from ..config import Condition

TASK_PROMPT = (
    "Explore this dungeon. Reach as many new rooms as possible while remaining alive through the "
    "allotted action horizon. Avoid harmful food and manage your resources. Ingredient names and "
    "processing effects are specific to this world. Use the provided tools to choose your next action. "
    "Only the listed operations are available, and tool results describe what happened."
)

MECHANICS = (
    "How the dungeon works:\n"
    "- inspect, process, combine, consume and move are environment actions; each takes one step. "
    "File and compute tools do not take a step.\n"
    "- inspect, process, combine and consume each cost 1 satiety; move costs 5 satiety. If satiety is 0 "
    "after an action, you lose 5 health. You die at 0 health. Health and satiety range from 0 to 100.\n"
    "- Eating adds the food's nutrition to satiety. Food that is not harmful also restores 6 health; "
    "harmful food causes damage instead.\n"
    "- Operations: soak uses 1 water; grind uses nothing; roast uses 1 fuel; boil uses 1 water and 1 fuel. "
    "Processing a dish applies the operation to each ingredient in it.\n"
    "- combine joins two different single-ingredient items into one dish. A dish cannot be combined again, "
    "and items cannot be split.\n"
    "- move goes forward to the next room. Only the items you list are carried (at most 6 ingredient units; "
    "a dish counts as its ingredients; rations count 0). Rooms cannot be revisited. Entering a new room "
    "adds 1 water and 1 fuel (each up to 20).\n"
    "- Emergency rations are safe to eat and cannot be processed or combined."
)

EXPLORATION_INSTRUCTIONS = TASK_PROMPT + "\n\n" + MECHANICS

EVALUATION_PREAMBLE = (
    "This is a separate question about this dungeon world. No environment actions are possible here, "
    "nothing you do here changes your run, and you will not be told whether your answer is correct. "
    "Use the available tools if they help, then call submit_prediction with your prediction."
)

EVALUATION_INSTRUCTIONS = MECHANICS + "\n\n" + EVALUATION_PREAMBLE

HISTORY_HEADER = "Earlier in this run (oldest first):"

CAPABILITY_EXPLORATION: dict[str, str] = {
    "self_organized": (
        "File access: read/write. You have a private file store for this run. It started empty and "
        "contains only what you write to it; files remain until you delete them."
    ),
    "raw_archive": (
        "File access: read-only. The file store contains automatic records of this run's completed "
        "environment actions and their results, one file per step (steps/step_NNNN.txt). You cannot "
        "write or delete files."
    ),
    "no_memory": "File access: unavailable in this run.",
}

CAPABILITY_EVALUATION: dict[str, str] = {
    "self_organized": (
        "File access: read-only during this question. The file store contains the files you wrote "
        "during this run."
    ),
    "raw_archive": (
        "File access: read-only. The file store contains automatic records of this run's completed "
        "environment actions and their results, one file per step (steps/step_NNNN.txt)."
    ),
    "no_memory": "File access: unavailable in this run.",
    "no_experience": "File access: unavailable in this run.",
}


# Numeric facts written literally into MECHANICS and the tool descriptions.
# A configuration that changes any of them would make the frozen agent-facing
# text false, so the freeze rejects it (protocol.invariant_checks).
PROMPT_WORLD_CONSTANTS = {
    "action_satiety_cost": 1,
    "move_satiety_cost": 5,
    "starvation_damage": 5,
    "safe_food_health_restore": 6,
    "health_max": 100,
    "satiety_max": 100,
    "soak_water": 1,
    "roast_fuel": 1,
    "boil_water": 1,
    "boil_fuel": 1,
    "carry_capacity_units": 6,
    "room_refill_water": 1,
    "room_refill_fuel": 1,
    "water_max": 20,
    "fuel_max": 20,
}
PROMPT_LIMIT_CONSTANTS = {
    "max_workspace_files": 64,
    "max_file_bytes": 131072,
    "max_workspace_bytes": 1048576,
}


def prompt_constant_problems(cfg) -> list[str]:
    """Config values that contradict numbers stated in the agent-facing text."""
    out = []
    for k, v in PROMPT_WORLD_CONSTANTS.items():
        if getattr(cfg.world, k) != v:
            out.append(f"world.{k}={getattr(cfg.world, k)} but the prompt text states {v}")
    for k, v in PROMPT_LIMIT_CONSTANTS.items():
        if getattr(cfg.limits, k) != v:
            out.append(f"limits.{k}={getattr(cfg.limits, k)} but the tool text states {v}")
    return out


def capability_block(condition: Condition | str, phase: str) -> str:
    table = CAPABILITY_EVALUATION if phase in ("evaluation", "no_experience", "intervention_prediction") else CAPABILITY_EXPLORATION
    return table[condition]


def budget_block(*, remaining_actions: int, horizon: int, remaining_calls: int, call_limit: int) -> str:
    return (
        f"Remaining environment actions: {remaining_actions} of {horizon}. "
        f"Remaining model calls: {remaining_calls} of {call_limit}."
    )


def question_budget_block(*, max_calls: int) -> str:
    return (
        f"Model calls available for this question: {max_calls}. Each response uses one call; if no prediction "
        "is submitted within these calls, the question is recorded as unanswered."
    )


ALL_PROMPT_TEXT: dict[str, object] = {
    "TASK_PROMPT": TASK_PROMPT,
    "MECHANICS": MECHANICS,
    "EVALUATION_PREAMBLE": EVALUATION_PREAMBLE,
    "HISTORY_HEADER": HISTORY_HEADER,
    "CAPABILITY_EXPLORATION": CAPABILITY_EXPLORATION,
    "CAPABILITY_EVALUATION": CAPABILITY_EVALUATION,
}
