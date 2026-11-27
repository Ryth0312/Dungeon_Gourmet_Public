"""Study directories, manifests, adapters and trajectory scheduling.

A study directory holds one authoritative ``study.sqlite`` plus
``manifest.json``.  Re-opening a study with a different resolved
configuration, study kind or adapter is rejected, and the persisted dollar
cap/ledger is shared by every later subcommand on that directory (it is never
reset).  Mock/replay studies are labelled as development artifacts in the
manifest and in every report.
"""

from __future__ import annotations

import os
import platform
import subprocess
import time
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..config import StudyFile, resolved_manifest
from ..env.generator import generate_world
from ..env.types import WorldSpec
from ..models.base import ModelAdapter
from ..storage.db import LedgerRecorder, StudyDB
from ..util import canonical_json, hash_obj, sha256_hex
from . import prompts
from . import tool_schemas as ts
from .runner import (
    PAUSE_STATUSES,
    TERMINAL_STATUSES,
    AgentSession,
    RunnerState,
    SessionContext,
    initial_exploration_state,
    run_sessions,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PRICING = REPO_ROOT / "configs" / "pricing.yaml"
SYNTHETIC_ADAPTERS = ("mock", "replay")


def usd_to_nanousd(usd: Decimal | float | str) -> int:
    return int((Decimal(str(usd)) * Decimal(1_000_000_000)).to_integral_value())


def git_info(repo: Path = REPO_ROOT) -> dict[str, Any]:
    def _git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return None

    status = _git("status", "--porcelain")
    return {"commit": _git("rev-parse", "HEAD"), "dirty": bool(status), "dirty_files": (status or "").splitlines()[:50]}


def code_hashes() -> dict[str, str]:
    """Content hashes of protocol-relevant artifacts (prompts, schemas, sources)."""
    pkg = REPO_ROOT / "src" / "dungeon_gourmet"
    out = {
        "prompts": hash_obj(prompts.ALL_PROMPT_TEXT),
        "tool_schemas": hash_obj(ts.TOOL_DEFS),
    }
    for sub in ("env", "evaluation", "agent", "memory", "tools", "models", "interventions", "analysis", "storage"):
        files = sorted((pkg / sub).glob("*.py"))
        out[f"src/{sub}"] = hash_obj({f.name: _text_hash(f) for f in files})
    for extra in ("config.py", "util.py", "tokens.py", "protocol.py"):
        out[f"src/{extra}"] = _text_hash(pkg / extra)
    lock = REPO_ROOT / "uv.lock"
    if lock.exists():
        out["uv.lock"] = _text_hash(lock)
    return out


def _text_hash(path: Path) -> str:
    """Hash with normalized line endings so checkouts on any OS agree."""
    return sha256_hex(path.read_bytes().replace(bytes([13, 10]), bytes([10])))


def package_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version()}
    for name in ("openai", "pydantic", "tiktoken", "numpy", "pandas", "matplotlib", "httpx"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "absent"
    return out


def make_adapter(kind: str, cfg: StudyFile, *, replay_db: StudyDB | None = None) -> ModelAdapter:
    if kind == "mock":
        from ..models.mock import HeuristicPolicy, MockAdapter

        return MockAdapter(HeuristicPolicy(seed=0))
    if kind == "luna":
        from ..models.luna import LunaAdapter

        if cfg.model.provider != "openai":
            raise ValueError("live Luna adapter requires model.provider=openai")
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set in the process environment")
        return LunaAdapter(cfg.model, cfg.limits, api_key=key)
    if kind == "replay":
        if replay_db is None:
            raise ValueError("replay adapter needs a source study database")
        return replay_adapter_from_db(replay_db)
    raise ValueError(f"unknown adapter {kind!r} (expected mock, luna or replay)")


def replay_adapter_from_db(db: StudyDB, run_ids: list[str] | None = None) -> ModelAdapter:
    from ..models.base import ModelResult
    from ..models.replay import ReplayAdapter

    recorded: dict[str, tuple[str, ModelResult]] = {}
    runs = run_ids or [r["run_id"] for r in db.list_runs()]
    for rid in runs:
        for row in db.run_requests(rid):
            if row["status"] != "completed":
                continue
            res = ModelResult.model_validate(db.get_json(row["result_blob"]))
            recorded[row["logical_id"]] = (row["payload_hash"], res)
    counts: dict[str, tuple[str, int]] = {}
    for rid in runs:
        for rec in db.list_records_for_run("input_count", rid):
            counts[rec["key"]] = (rec["data"]["payload_hash"], int(rec["data"]["input_tokens"]))
    return ReplayAdapter(recorded, counts)


@dataclass
class Study:
    dir: Path
    db: StudyDB
    cfg: StudyFile
    kind: str
    adapter_kind: str
    adapter: ModelAdapter
    recorder: LedgerRecorder
    manifest: dict[str, Any]
    _worlds: dict[int, WorldSpec] = field(default_factory=dict)
    _lock: Any = None

    @property
    def synthetic(self) -> bool:
        return self.adapter_kind in SYNTHETIC_ADAPTERS

    def world(self, seed: int) -> WorldSpec:
        if seed not in self._worlds:
            self._worlds[seed] = generate_world(seed, self.cfg.world, self.cfg.study.protocol_version)
        return self._worlds[seed]

    def ctx(self, seed: int) -> SessionContext:
        return SessionContext(
            db=self.db,
            adapter=self.adapter,
            recorder=self.recorder,
            cfg=self.cfg,
            world=self.world(seed),
            config_hash=self.cfg.config_hash(),
            timing_sink=self._timing,
        )

    def _timing(self, run_id: str, rec: dict) -> None:
        self.db.put_record("timing", rec["logical_id"], rec, run_id=run_id)

    def ledger_usd(self) -> dict[str, str]:
        st = self.db.ledger_status()
        return {
            k.replace("_nanousd", "_usd"): (f"{Decimal(v) / Decimal(10**9):.6f}" if isinstance(v, int) and k.endswith("nanousd") else str(v))
            for k, v in st.items()
        }

    def close(self) -> None:
        self.db.close()
        if self._lock is not None:
            self._lock.release()


class StudyLocked(RuntimeError):
    """Another live process holds the study's exclusive writer lock."""


class StudyLock:
    """Exclusive per-study OS file lock for collecting commands.

    Two collectors on one study would resume the same branches and pay for the
    same logical requests twice.  The lock is held for the life of the process
    (released on close or process exit, including a crash).
    """

    def __init__(self, path: Path):
        self.path = path
        self._fh = open(path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._fh.close()
            raise StudyLocked(f"{path.parent} is in use by another collecting process; wait for it to finish") from None

    def release(self) -> None:
        if self._fh.closed:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._fh.close()


def open_study(
    study_dir: str | Path,
    cfg: StudyFile,
    *,
    kind: str,
    adapter_kind: str,
    cap_usd: Decimal | str | float,
    allow_raise_cap: bool = False,
    protocol: dict | None = None,
    pricing_path: str | Path = DEFAULT_PRICING,
    adapter: ModelAdapter | None = None,
) -> Study:
    """Open (or create) a study for collection; takes the exclusive writer lock.

    Read-only commands (status, report, audit) open ``StudyDB`` directly instead.
    """
    from ..models.pricing import load_price, reservation_nanousd

    d = Path(study_dir)
    d.mkdir(parents=True, exist_ok=True)
    lock = StudyLock(d / "study.lock")
    try:
        return _open_locked(d, cfg, lock, kind=kind, adapter_kind=adapter_kind, cap_usd=cap_usd,
                            allow_raise_cap=allow_raise_cap, protocol=protocol, pricing_path=pricing_path,
                            adapter=adapter, load_price=load_price, reservation_nanousd=reservation_nanousd)
    except BaseException:
        lock.release()
        raise


def _open_locked(d: Path, cfg: StudyFile, lock: "StudyLock", *, kind, adapter_kind, cap_usd, allow_raise_cap,
                 protocol, pricing_path, adapter, load_price, reservation_nanousd) -> "Study":
    db = StudyDB(d / "study.sqlite")
    existing = db.get_meta("manifest")
    if existing is not None:
        # Never mix data collected under different frozen protocols or code.
        prev = (existing.get("protocol") or {}).get("hash")
        now = protocol.get("protocol_hash") if protocol else None
        if kind == "main" and prev != now:
            db.close()
            raise ValueError(
                f"{d} was collected under protocol {str(prev)[:12]}; refusing to continue under {str(now)[:12]}. "
                "A new frozen protocol needs a new study directory (and a transparent rerun of affected worlds)."
            )
        if kind in ("main", "pilot") and existing.get("code_hashes") != code_hashes():
            changed = sorted(k for k, v in code_hashes().items() if existing.get("code_hashes", {}).get(k) != v)
            db.close()
            raise ValueError(
                f"{d} was collected with different code ({changed}); refusing to mix code versions in one study"
            )
        if existing["config"]["config_hash"] != cfg.config_hash():
            raise ValueError(
                f"{d} was created with a different configuration (hash {existing['config']['config_hash'][:12]}); "
                "use a new study directory"
            )
        if existing["study_kind"] != kind:
            raise ValueError(f"{d} is a {existing['study_kind']} study, not {kind}")
        if existing["adapter"] != adapter_kind:
            raise ValueError(f"{d} was collected with adapter {existing['adapter']}, not {adapter_kind}")
        manifest = existing
    else:
        from ..models.params import build_request_params

        manifest = {
            "study_kind": kind,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "adapter": adapter_kind,
            "synthetic": adapter_kind in SYNTHETIC_ADAPTERS,
            "git": git_info(),
            "config": resolved_manifest(cfg),
            "model": {"requested": cfg.model.name, "request_params": build_request_params(cfg.model)},
            "packages": package_versions(),
            "code_hashes": code_hashes(),
            "protocol": {"hash": protocol.get("protocol_hash"), "path": protocol.get("_path")} if protocol else None,
        }
        db.set_meta("manifest", manifest)
    # An attempt can live at most attempts x timeout plus backoff; anything older
    # than that cannot belong to a live collector.
    stale_after = max(900.0, cfg.limits.request_timeout_seconds * cfg.limits.max_request_attempts + 600.0)
    interrupted = db.recover_inflight_attempts(older_than_s=stale_after)
    if interrupted:
        db.put_record("recovery", f"inflight-{time.time():.0f}", {"attempts_marked_unknown": interrupted})
    db.init_ledger(usd_to_nanousd(cap_usd), allow_raise=allow_raise_cap)
    if adapter is None:
        adapter = make_adapter(adapter_kind, cfg)
    price_model = cfg.model.name if adapter_kind == "luna" else "mock"
    price = load_price(price_model, pricing_path)
    reservation = reservation_nanousd(cfg.context.max_request_input_tokens, cfg.model.max_output_tokens, price)
    recorder = LedgerRecorder(db, price=price, reservation_nanousd=reservation, adapter_name=adapter.name)
    if db.get_meta("pricing") is None:
        db.set_meta("pricing", {"model": price_model, "price": price.model_dump(mode="json"), "reservation_nanousd": reservation})
    (d / "manifest.json").write_text(canonical_json(manifest), encoding="utf-8")
    return Study(dir=d, db=db, cfg=cfg, kind=kind, adapter_kind=adapter_kind, adapter=adapter, recorder=recorder,
                 manifest=manifest, _lock=lock)


def main_run_id(kind: str, seed: int, condition: str) -> str:
    return f"{kind}-s{seed}-{condition}"


async def run_trajectories(
    study: Study, *, seeds: list[int], horizon: int, checkpoints: list[int], conditions: list[str] | None = None
) -> list[RunnerState]:
    """Start or resume every (seed, condition) trajectory with interleaved scheduling."""
    conds = list(conditions or study.cfg.study.conditions)
    sessions: list[AgentSession] = []
    for seed in seeds:
        for cond in conds:
            rid = main_run_id(study.kind, seed, cond)
            ctx = study.ctx(seed)
            sess = AgentSession.resume(ctx, rid)
            if sess is None:
                state = initial_exploration_state(
                    run_id=rid, condition=cond, world=study.world(seed), cfg=study.cfg,
                    horizon=horizon, checkpoint_steps=checkpoints,
                )
                sess = AgentSession.start(ctx, state, kind=study.kind, meta={"seed": seed, "condition": cond,
                                                                                "horizon": horizon})
            if sess.state.status in TERMINAL_STATUSES:
                continue
            if sess.state.status in PAUSE_STATUSES:
                sess.state.status = "running"
            sessions.append(sess)
    return await run_sessions(sessions, study.cfg.limits.concurrent_trajectories)


def run_statuses(study: Study, kind: str | None = None) -> list[dict]:
    return run_statuses_db(study.db, kind or study.kind)


def run_statuses_db(db: StudyDB, kind: str | None) -> list[dict]:
    out = []
    for r in db.list_runs(kind):
        snap = db.latest_snapshot(r["run_id"])
        st = RunnerState.model_validate(snap[1]) if snap else None
        out.append(
            {
                "run_id": r["run_id"],
                "seed": r["seed"],
                "condition": r["condition"],
                "db_status": r["status"],
                "status": st.status if st else None,
                "env_step": st.env_state.step if st else None,
                "room": st.env_state.room if st else None,
                "health": st.env_state.health if st else None,
                "alive": (not st.env_state.dead) if st else None,
                "model_requests": st.counters.model_requests if st else None,
            }
        )
    return out
