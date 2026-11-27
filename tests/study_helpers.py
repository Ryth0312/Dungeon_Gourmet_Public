"""Shared helpers that build small offline (mock-adapter) studies for tests.

These produce synthetic development artifacts only; nothing here is a Luna
result.
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path

from dungeon_gourmet.agent.study import Study, open_study, run_trajectories
from dungeon_gourmet.config import StudyFile, StudyConfig


def small_config(*, seeds=(7,), horizon: int = 12, checkpoints=(6, 12), **overrides) -> StudyFile:
    base = StudyFile()
    study = StudyConfig(
        pilot_seeds=tuple(seeds),
        main_seeds=(8, 9),
        validation_seeds=(9001,),
        main_horizon=max(horizon, max(checkpoints)),
        checkpoints=tuple(checkpoints),
        primary_checkpoint=max(checkpoints),
        pilot_horizon=horizon,
        pilot_checkpoints=tuple(checkpoints),
    )
    data = base.model_dump(mode="python")
    data["study"] = study.model_dump(mode="python")
    for section, values in overrides.items():
        data[section] = {**data[section], **values}
    return StudyFile.model_validate(data)


def open_mock_study(tmp: Path, cfg: StudyFile | None = None, *, kind: str = "smoke", adapter=None,
                    cap_usd: str = "1000") -> Study:
    cfg = cfg or small_config()
    return open_study(tmp, cfg, kind=kind, adapter_kind="mock", cap_usd=Decimal(cap_usd), adapter=adapter)


def make_smoke_study(tmp: Path, cfg: StudyFile | None = None, *, evaluate: bool = True,
                     conditions=None, adapter=None) -> Study:
    """Run mock trajectories (and optionally checkpoint evaluation) into ``tmp``."""
    from dungeon_gourmet.evaluation.runner import evaluate_study

    study = open_mock_study(tmp, cfg, adapter=adapter)
    c = study.cfg.study
    asyncio.run(run_trajectories(study, seeds=list(c.pilot_seeds), horizon=c.pilot_horizon,
                                 checkpoints=list(c.pilot_checkpoints), conditions=conditions))
    if evaluate:
        asyncio.run(evaluate_study(study, seeds=list(c.pilot_seeds), scheduled_steps=list(c.pilot_checkpoints),
                                   conditions=conditions))
    return study
