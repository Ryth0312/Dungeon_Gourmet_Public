"""Typed study configuration.

Every section rejects unknown keys.  A YAML file is parsed into ``StudyFile``;
``resolved_manifest`` materializes the fully-resolved configuration plus its
section hashes.  Model, world, protocol and price configuration are kept in
separate sections/files so their hashes can be compared independently.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .util import hash_obj

Condition = Literal["self_organized", "raw_archive", "no_memory"]
ALL_CONDITIONS: tuple[Condition, ...] = ("self_organized", "raw_archive", "no_memory")
InterventionVariant = Literal[
    "untouched", "workspace_removed", "relevant_deleted", "false_substitution", "irrelevant_edit"
]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StudyConfig(Strict):
    protocol_version: str = "dg-v1-draft"
    conditions: tuple[Condition, ...] = ALL_CONDITIONS
    pilot_seeds: tuple[int, ...] = (101, 202)
    main_seeds: tuple[int, ...] = tuple(range(1000, 1010))
    main_horizon: int = 200
    checkpoints: tuple[int, ...] = (50, 100, 200)
    primary_checkpoint: int = 200
    pilot_horizon: int = 100
    pilot_checkpoints: tuple[int, ...] = (50, 100)
    validation_seeds: tuple[int, ...] = (9001, 9002, 9003, 9004, 9005)

    @model_validator(mode="after")
    def _check(self) -> "StudyConfig":
        if len(set(self.conditions)) != len(self.conditions):
            raise ValueError("duplicate condition")
        if set(self.pilot_seeds) & set(self.main_seeds):
            raise ValueError("pilot and main seeds overlap")
        if set(self.validation_seeds) & (set(self.main_seeds) | set(self.pilot_seeds)):
            raise ValueError("validation seeds overlap pilot/main seeds")
        if self.primary_checkpoint not in self.checkpoints:
            raise ValueError("primary_checkpoint must be one of checkpoints")
        if max(self.checkpoints) > self.main_horizon:
            raise ValueError("checkpoint beyond main horizon")
        if self.pilot_checkpoints and max(self.pilot_checkpoints) > self.pilot_horizon:
            raise ValueError("pilot checkpoint beyond pilot horizon")
        if list(self.checkpoints) != sorted(set(self.checkpoints)):
            raise ValueError("checkpoints must be strictly increasing")
        return self


class ModelConfig(Strict):
    provider: Literal["openai", "mock", "replay"] = "openai"
    api: Literal["responses"] = "responses"
    name: str = "gpt-6-luna"
    reasoning_effort: Literal["none", "low", "medium", "high", "xhigh", "max"] = "low"
    max_output_tokens: int = 2048
    parallel_tool_calls: Literal[False] = False
    tool_choice: Literal["required"] = "required"
    store: Literal[False] = False
    stream: Literal[False] = False
    cache_mode: Literal["explicit_no_breakpoints"] = "explicit_no_breakpoints"

    @field_validator("max_output_tokens")
    @classmethod
    def _pos(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("max_output_tokens must be positive")
        return v


class ContextConfig(Strict):
    history_text_tokens: int = 3072
    history_tokenizer: Literal["o200k_base"] = "o200k_base"
    max_request_input_tokens: int = 16384
    max_requests_per_decision: int = 6
    max_memory_result_text_tokens: int = 1000
    max_compute_result_text_tokens: int = 512
    automatic_summary: Literal[False] = False

    @field_validator("history_text_tokens")
    @classmethod
    def _nonneg(cls, v: int) -> int:
        if v < 0:
            raise ValueError("history_text_tokens must be >= 0")
        return v


class LimitsConfig(Strict):
    max_model_requests_per_main_run: int = 600
    max_input_tokens_per_main_run: int = 3_000_000
    max_output_tokens_per_main_run: int = 800_000
    max_workspace_bytes: int = 1_048_576
    max_workspace_files: int = 64
    max_file_bytes: int = 131_072
    max_compute_operations: int = 10_000
    max_request_attempts: int = 3
    request_timeout_seconds: float = 90.0
    concurrent_trajectories: int = 8
    preflight_usd_cap: Decimal = Decimal("1.00")
    pilot_usd_cap: Decimal = Decimal("5.00")
    study_usd_cap: Decimal = Decimal("75.00")


class EvaluationConfig(Strict):
    questions_per_world: int = 30
    design_strata: dict[str, int] = Field(
        default_factory=lambda: {"basic": 10, "compositional": 10, "transfer": 10}
    )
    prediction_repeats: int = 1
    max_requests_per_question: int = 6  # plan default 3; raised uniformly after pilot r1 (docs/PILOT_REVISIONS.md)
    allow_world_actions: Literal[False] = False
    allow_workspace_writes: Literal[False] = False
    reference_health: int = 50
    reference_satiety: int = 10
    candidate_pool_cap: int = 5000
    max_process_nodes: int = 4

    @model_validator(mode="after")
    def _check(self) -> "EvaluationConfig":
        if set(self.design_strata) != {"basic", "compositional", "transfer"}:
            raise ValueError("design_strata must be basic/compositional/transfer")
        if sum(self.design_strata.values()) != self.questions_per_world:
            raise ValueError("design strata must sum to questions_per_world")
        return self


class InterventionConfig(Strict):
    max_targets: int = 10
    max_targets_per_run: int = 1
    prediction_questions_per_target: int = 3
    repetitions_per_variant: int = 3
    action_continuation_horizon: int = 5
    action_continuation_max_calls: int = 30
    variants: tuple[InterventionVariant, ...] = (
        "untouched",
        "workspace_removed",
        "relevant_deleted",
        "false_substitution",
        "irrelevant_edit",
    )


class WorldConfig(Strict):
    """Simulator parameters (plan section 4.3)."""

    health_max: int = 100
    health_init: int = 100
    satiety_max: int = 100
    satiety_init: int = 60
    water_init: int = 8
    fuel_init: int = 8
    water_max: int = 20
    fuel_max: int = 20
    rations: int = 2
    ration_nutrition: int = 20
    carry_capacity_units: int = 6
    action_satiety_cost: int = 1
    move_satiety_cost: int = 5
    soak_water: int = 1
    roast_fuel: int = 1
    boil_water: int = 1
    boil_fuel: int = 1
    room_refill_water: int = 1
    room_refill_fuel: int = 1
    starvation_damage: int = 5
    safe_food_health_restore: int = 6
    items_first_room_per_class: int = 1
    items_per_room: int = 2
    rooms_per_block: int = 8


class StudyFile(Strict):
    """Top-level YAML document."""

    study: StudyConfig = Field(default_factory=StudyConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    interventions: InterventionConfig = Field(default_factory=InterventionConfig)
    world: WorldConfig = Field(default_factory=WorldConfig)

    def section_hashes(self) -> dict[str, str]:
        dumped = self.model_dump(mode="json")
        return {k: hash_obj(v) for k, v in sorted(dumped.items())}

    def config_hash(self) -> str:
        return hash_obj(self.model_dump(mode="json"))


class PriceTable(Strict):
    """Prices in USD per 1M tokens, with provenance."""

    model: str
    checked_date: str
    source_url: str
    input_per_mtok: Decimal
    cached_input_per_mtok: Decimal
    cache_write_30m_per_mtok: Decimal
    output_per_mtok: Decimal


class PricingFile(Strict):
    models: dict[str, PriceTable]


def load_study_config(path: str | Path) -> StudyFile:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping")
    return StudyFile.model_validate(data)


def load_pricing(path: str | Path) -> PricingFile:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return PricingFile.model_validate(data)


def resolved_manifest(cfg: StudyFile) -> dict:
    """Fully resolved configuration plus section hashes, for manifests."""
    return {
        "config": cfg.model_dump(mode="json"),
        "config_hash": cfg.config_hash(),
        "section_hashes": cfg.section_hashes(),
    }
