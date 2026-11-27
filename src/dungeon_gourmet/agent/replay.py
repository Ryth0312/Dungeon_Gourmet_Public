"""Offline replay of recorded runs (exact replay = recorded responses, not new tokens).

Each run is re-executed from its first committed snapshot in a temporary
study directory, with a ``ReplayAdapter`` that returns the recorded
``ModelResult`` for each logical request and verifies the payload hash.  The
replayed final snapshot, tool-event texts and state hashes must equal the
originals; any divergence means the runner, simulator, memory backends or
request construction are not deterministic given the model's outputs.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

from ..config import StudyFile
from ..storage.db import StudyDB
from .runner import AgentSession, RunnerState
from .study import open_study, replay_adapter_from_db


def _first_snapshot(db: StudyDB, run_id: str) -> dict | None:
    rows = db._q("SELECT snapshot_hash FROM snapshots WHERE run_id=? ORDER BY seq ASC LIMIT 1", (run_id,))
    return db.get_json(rows[0]["snapshot_hash"]) if rows else None


def _event_signature(db: StudyDB, run_id: str) -> list[tuple]:
    return [
        (e["event_id"], e["tool_name"], e["ok"], e["result_text"], e["state_hash_after"], e["memory_version_after"])
        for e in db.tool_events(run_id)
    ]


def replay_study(study_dir: Path, run_ids: list[str] | None = None) -> dict[str, Any]:
    src = StudyDB(Path(study_dir) / "study.sqlite")
    manifest = src.get_meta("manifest")
    if manifest is None:
        raise SystemExit(f"{study_dir} is not a study directory")
    cfg = StudyFile.model_validate(manifest["config"]["config"])
    runs = run_ids or [r["run_id"] for r in src.list_runs() if r["kind"] != "preflight"]
    adapter = replay_adapter_from_db(src, runs)
    results = []
    with tempfile.TemporaryDirectory(prefix="dg-replay-") as tmp:
        study = open_study(tmp, cfg, kind=manifest["study_kind"], adapter_kind="replay", cap_usd="1000000",
                           adapter=adapter)
        for rid in runs:
            first = _first_snapshot(src, rid)
            latest = src.latest_snapshot(rid)
            if first is None or latest is None:
                results.append({"run_id": rid, "match": False, "reason": "no snapshots"})
                continue
            state0 = RunnerState.model_validate(first)
            row = src.get_run(rid)
            study.db.create_run(rid, kind=row["kind"], seed=row["seed"], condition=row["condition"],
                                parent_run_id=row["parent_run_id"], parent_checkpoint_id=row["parent_checkpoint_id"],
                                config_hash=row["config_hash"], meta=row["meta"])
            study.db.commit_step(rid, snapshot=state0.model_dump(mode="json"), env_step=state0.env_state.step,
                                 status=state0.status)
            sess = AgentSession(study.ctx(state0.world_seed), state0)
            try:
                final = asyncio.run(sess.run())
            except Exception as exc:  # report, do not hide
                results.append({"run_id": rid, "match": False, "reason": f"{type(exc).__name__}: {exc}"})
                continue
            orig_final = RunnerState.model_validate(latest[1])
            same_snapshot = final.snapshot_hash() == orig_final.snapshot_hash()
            same_events = _event_signature(study.db, rid) == _event_signature(src, rid)
            results.append(
                {
                    "run_id": rid,
                    "match": same_snapshot and same_events,
                    "final_status": final.status,
                    "original_status": orig_final.status,
                    "snapshot_match": same_snapshot,
                    "events_match": same_events,
                    "env_steps": final.env_state.step,
                }
            )
        study.close()
    src.close()
    return {"study_dir": str(study_dir), "runs": results, "all_match": all(r["match"] for r in results)}
