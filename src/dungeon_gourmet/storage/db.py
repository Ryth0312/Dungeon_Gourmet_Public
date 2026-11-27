"""Authoritative SQLite store for one study directory (plan 6.3, 6.4, 7.1, 10).

Durability sequence for every model call and tool effect:

1. ``record_request``   — logical request id, payload hash and payload (pending).
2. ``LedgerRecorder.begin_attempt`` — per physical attempt, atomic spend
   reservation under ``BEGIN IMMEDIATE`` (safe across threads and processes).
3. ``complete_request`` — the normalized provider result, durably saved before
   any tool is executed.  A saved result is never re-requested.
4. ``commit_step``      — ONE transaction: tool event(s), public result, new
   memory version, archive version and the full runner snapshot (which holds
   the environment state, counters, visible history and current-decision
   continuation items).

On restart the runner loads the latest snapshot; a completed-but-unprocessed
request is processed from its saved result (tool executed exactly once
locally).  Remote generation can never be exactly-once: an attempt in flight
during a crash is marked ``unknown`` and keeps its reservation as a possible
charge.

Money is integer nano-USD.  Nothing in this database is ever sent to a model
except through the runner's explicit payload construction.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ..models.base import AttemptOutcome, ModelRequest, ModelResult, SpendCapExceeded
from ..util import canonical_json, sha256_hex

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS blobs (hash TEXT PRIMARY KEY, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS ledger (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    cap_nanousd INTEGER NOT NULL,
    created_at REAL NOT NULL,
    history TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    seed INTEGER,
    condition TEXT,
    parent_run_id TEXT,
    parent_checkpoint_id TEXT,
    status TEXT NOT NULL,
    status_detail TEXT,
    config_hash TEXT,
    meta TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS requests (
    logical_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    phase TEXT NOT NULL,
    decision_index INTEGER,
    request_index INTEGER,
    payload_hash TEXT NOT NULL,
    payload_blob TEXT NOT NULL,
    status TEXT NOT NULL,
    result_blob TEXT,
    adapter TEXT,
    created_at REAL NOT NULL,
    completed_at REAL
);
CREATE INDEX IF NOT EXISTS requests_run ON requests(run_id);
CREATE TABLE IF NOT EXISTS attempts (
    attempt_id TEXT PRIMARY KEY,
    logical_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    attempt_no INTEGER NOT NULL,
    payload_hash TEXT NOT NULL,
    adapter TEXT NOT NULL,
    started_at REAL NOT NULL,
    ended_at REAL,
    status TEXT,
    http_status INTEGER,
    provider_request_id TEXT,
    response_id TEXT,
    actual_model TEXT,
    usage TEXT,
    reserved_nanousd INTEGER NOT NULL,
    cost_nanousd INTEGER,
    cost_status TEXT NOT NULL,
    error TEXT,
    latency_s REAL
);
CREATE INDEX IF NOT EXISTS attempts_logical ON attempts(logical_id);
CREATE TABLE IF NOT EXISTS tool_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    event_id TEXT NOT NULL UNIQUE,
    decision_index INTEGER NOT NULL,
    logical_id TEXT,
    call_id TEXT,
    tool_name TEXT NOT NULL,
    args_json TEXT,
    ok INTEGER NOT NULL,
    error_code TEXT,
    result_text TEXT NOT NULL,
    result_meta TEXT NOT NULL,
    is_env_action INTEGER NOT NULL,
    env_step_before INTEGER,
    env_step_after INTEGER,
    state_hash_before TEXT,
    state_hash_after TEXT,
    memory_version_before TEXT,
    memory_version_after TEXT,
    public_event TEXT,
    private_outcome TEXT,
    created_at REAL NOT NULL,
    UNIQUE (run_id, logical_id, call_id)
);
CREATE INDEX IF NOT EXISTS tool_events_run ON tool_events(run_id, seq);
CREATE TABLE IF NOT EXISTS memory_versions (
    version TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    manifest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshots (
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    snapshot_hash TEXT NOT NULL,
    env_step INTEGER NOT NULL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    scheduled_step INTEGER,
    actual_step INTEGER NOT NULL,
    terminal INTEGER NOT NULL,
    alive INTEGER NOT NULL,
    snapshot_hash TEXT NOT NULL,
    env_state_hash TEXT NOT NULL,
    history_hash TEXT NOT NULL,
    memory_version TEXT NOT NULL,
    counters TEXT NOT NULL,
    config_hash TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS checkpoints_run ON checkpoints(run_id);
CREATE TABLE IF NOT EXISTS records (
    kind TEXT NOT NULL,
    key TEXT NOT NULL,
    run_id TEXT,
    data TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (kind, key)
);
"""

OPEN_COST_STATUSES = ("reserved",)

# Live StudyDB connections in this process (owner tokens).  Used to decide
# whether an attempt left 'reserved' can still be in flight.
_LIVE_OWNER_TOKENS: set[str] = set()


def _pid_alive(pid: int) -> bool:
    """Best-effort liveness check that never signals or terminates a process."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True  # cannot tell: assume alive (conservative)
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)  # signal 0 only checks existence on POSIX
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
CHARGED_COST_STATUSES = ("reconciled", "unknown")


class StudyDB:
    """Thread-safe wrapper over one SQLite database (one connection, one lock).

    Separate processes may open the same file; ledger reservations use
    ``BEGIN IMMEDIATE`` so they are atomic across processes as well.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), isolation_level=None, timeout=60, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.execute("PRAGMA busy_timeout=60000")
        with self._lock:
            self.conn.executescript(SCHEMA)
            cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(attempts)")}
            if "owner" not in cols:  # forward-compatible migration for older study files
                self.conn.execute("ALTER TABLE attempts ADD COLUMN owner TEXT")
        self.owner = f"{os.getpid()}:{uuid.uuid4().hex}"
        _LIVE_OWNER_TOKENS.add(self.owner)

    def close(self) -> None:
        _LIVE_OWNER_TOKENS.discard(self.owner)
        with self._lock:
            self.conn.close()

    # ------------------------------------------------------------------ tx
    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            else:
                self.conn.execute("COMMIT")

    def _q(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self.conn.execute(sql, params))

    # ------------------------------------------------------------------ meta / blobs
    def set_meta(self, key: str, value: Any) -> None:
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, canonical_json(value)))

    def get_meta(self, key: str, default: Any = None) -> Any:
        rows = self._q("SELECT value FROM meta WHERE key=?", (key,))
        return json.loads(rows[0]["value"]) if rows else default

    def put_blob(self, data: bytes) -> str:
        h = sha256_hex(data)
        with self._lock:
            self.conn.execute("INSERT OR IGNORE INTO blobs(hash, data) VALUES (?, ?)", (h, data))
        return h

    def get_blob(self, digest: str) -> bytes:
        rows = self._q("SELECT data FROM blobs WHERE hash=?", (digest,))
        if not rows:
            raise KeyError(digest)
        return bytes(rows[0]["data"])

    def put_json(self, obj: Any) -> str:
        return self.put_blob(canonical_json(obj).encode("utf-8"))

    def get_json(self, digest: str) -> Any:
        return json.loads(self.get_blob(digest).decode("utf-8"))

    # ------------------------------------------------------------------ ledger
    def init_ledger(self, cap_nanousd: int, *, allow_raise: bool = False) -> int:
        """Create or reuse the persisted study cap.

        A later command can lower the cap; raising it requires ``allow_raise``
        and is recorded in the ledger history.  The spent counter is never reset.
        """
        now = time.time()
        with self.tx() as c:
            row = c.execute("SELECT cap_nanousd, history FROM ledger WHERE id=1").fetchone()
            if row is None:
                hist = [{"t": now, "cap": cap_nanousd, "event": "init"}]
                c.execute(
                    "INSERT INTO ledger(id, cap_nanousd, created_at, history) VALUES (1, ?, ?, ?)",
                    (cap_nanousd, now, json.dumps(hist)),
                )
                return cap_nanousd
            current = int(row["cap_nanousd"])
            if cap_nanousd == current:
                return current
            hist = json.loads(row["history"])
            if cap_nanousd > current and not allow_raise:
                raise SpendCapExceeded(
                    f"study ledger cap is ${current / 1e9:.4f}; refusing to raise it to ${cap_nanousd / 1e9:.4f} "
                    "without an explicit --raise-cap"
                )
            hist.append({"t": now, "cap": cap_nanousd, "event": "raise" if cap_nanousd > current else "lower"})
            c.execute("UPDATE ledger SET cap_nanousd=?, history=? WHERE id=1", (cap_nanousd, json.dumps(hist)))
            return cap_nanousd

    def ledger_status(self) -> dict[str, int | None]:
        with self._lock:
            row = self.conn.execute("SELECT cap_nanousd FROM ledger WHERE id=1").fetchone()
            cap = int(row["cap_nanousd"]) if row else None
            return {"cap_nanousd": cap, **self._ledger_sums(self.conn)}

    @staticmethod
    def _ledger_sums(c: sqlite3.Connection) -> dict[str, int]:
        r = c.execute(
            """SELECT
                 COALESCE(SUM(CASE WHEN cost_status='reconciled' THEN cost_nanousd ELSE 0 END), 0) AS reconciled,
                 COALESCE(SUM(CASE WHEN cost_status='unknown' THEN cost_nanousd ELSE 0 END), 0) AS unknown,
                 COALESCE(SUM(CASE WHEN cost_status='reserved' THEN reserved_nanousd ELSE 0 END), 0) AS reserved,
                 COUNT(*) AS attempts
               FROM attempts"""
        ).fetchone()
        return {
            "reconciled_nanousd": int(r["reconciled"]),
            "unknown_nanousd": int(r["unknown"]),
            "reserved_nanousd": int(r["reserved"]),
            "attempts": int(r["attempts"]),
        }

    def recover_inflight_attempts(self, older_than_s: float = 0.0) -> int:
        """Mark attempts left 'reserved' by a crash as 'unknown' (possible charge).

        An attempt is recovered only when it cannot still be in flight: its
        owning connection is closed (same process), its owning process is gone,
        or it is older than ``older_than_s`` seconds.  Opening a study while
        another process is collecting therefore never relabels that process's
        live attempts; an undecidable reservation stays 'reserved', which still
        counts against the cap.
        """
        now = time.time()
        recovered = 0
        with self.tx() as c:
            rows = c.execute("SELECT attempt_id, owner, started_at FROM attempts WHERE cost_status='reserved'").fetchall()
            for r in rows:
                owner = r["owner"] or ""
                if owner:
                    pid_s = owner.split(":", 1)[0]
                    pid = int(pid_s) if pid_s.isdigit() else -1
                    owner_gone = (owner not in _LIVE_OWNER_TOKENS) if pid == os.getpid() else not _pid_alive(pid)
                else:
                    owner_gone = False  # legacy row without an owner: only the age rule applies
                if not (owner_gone or (now - float(r["started_at"])) >= older_than_s):
                    continue
                c.execute(
                    "UPDATE attempts SET cost_status='unknown', cost_nanousd=reserved_nanousd, "
                    "status=COALESCE(status, 'interrupted'), ended_at=COALESCE(ended_at, ?) WHERE attempt_id=?",
                    (now, r["attempt_id"]),
                )
                recovered += 1
        return recovered

    # ------------------------------------------------------------------ runs
    def create_run(
        self,
        run_id: str,
        *,
        kind: str,
        seed: int | None = None,
        condition: str | None = None,
        parent_run_id: str | None = None,
        parent_checkpoint_id: str | None = None,
        config_hash: str | None = None,
        meta: dict | None = None,
    ) -> bool:
        """Insert a run if absent. Returns True when newly created."""
        now = time.time()
        with self.tx() as c:
            if c.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone():
                return False
            c.execute(
                "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    kind,
                    seed,
                    condition,
                    parent_run_id,
                    parent_checkpoint_id,
                    "created",
                    None,
                    config_hash,
                    canonical_json(meta or {}),
                    now,
                    now,
                ),
            )
            return True

    def get_run(self, run_id: str) -> dict | None:
        rows = self._q("SELECT * FROM runs WHERE run_id=?", (run_id,))
        if not rows:
            return None
        d = dict(rows[0])
        d["meta"] = json.loads(d["meta"])
        return d

    def list_runs(self, kind: str | None = None) -> list[dict]:
        rows = self._q(
            "SELECT * FROM runs" + (" WHERE kind=?" if kind else "") + " ORDER BY created_at, run_id",
            (kind,) if kind else (),
        )
        out = []
        for r in rows:
            d = dict(r)
            d["meta"] = json.loads(d["meta"])
            out.append(d)
        return out

    def set_run_status(self, run_id: str, status: str, detail: str | None = None) -> None:
        with self.tx() as c:
            c.execute(
                "UPDATE runs SET status=?, status_detail=?, updated_at=? WHERE run_id=?",
                (status, detail, time.time(), run_id),
            )

    # ------------------------------------------------------------------ requests
    def record_request(
        self, request: ModelRequest, *, decision_index: int | None, request_index: int | None
    ) -> None:
        payload_hash = request.payload_hash()
        blob = self.put_json(request.model_dump(mode="json"))
        with self.tx() as c:
            row = c.execute("SELECT payload_hash FROM requests WHERE logical_id=?", (request.logical_id,)).fetchone()
            if row is not None:
                if row["payload_hash"] != payload_hash:
                    raise RuntimeError(
                        f"logical request {request.logical_id} re-issued with a different payload; "
                        "recovery would not be faithful"
                    )
                return
            c.execute(
                "INSERT INTO requests(logical_id, run_id, phase, decision_index, request_index, payload_hash, "
                "payload_blob, status, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    request.logical_id,
                    request.run_id,
                    request.phase,
                    decision_index,
                    request_index,
                    payload_hash,
                    blob,
                    "pending",
                    time.time(),
                ),
            )

    def complete_request(self, result: ModelResult) -> None:
        blob = self.put_json(result.model_dump(mode="json"))
        with self.tx() as c:
            c.execute(
                "UPDATE requests SET status='completed', result_blob=?, adapter=?, completed_at=? WHERE logical_id=?",
                (blob, result.adapter, time.time(), result.logical_id),
            )

    def get_request(self, logical_id: str) -> dict | None:
        rows = self._q("SELECT * FROM requests WHERE logical_id=?", (logical_id,))
        return dict(rows[0]) if rows else None

    def get_result(self, logical_id: str) -> ModelResult | None:
        row = self.get_request(logical_id)
        if row is None or row["status"] != "completed" or not row["result_blob"]:
            return None
        return ModelResult.model_validate(self.get_json(row["result_blob"]))

    def get_request_payload(self, logical_id: str) -> ModelRequest | None:
        row = self.get_request(logical_id)
        if row is None:
            return None
        return ModelRequest.model_validate(self.get_json(row["payload_blob"]))

    def run_requests(self, run_id: str) -> list[dict]:
        return [dict(r) for r in self._q("SELECT * FROM requests WHERE run_id=? ORDER BY created_at", (run_id,))]

    def attempts_for(self, logical_id: str) -> list[dict]:
        return [dict(r) for r in self._q("SELECT * FROM attempts WHERE logical_id=? ORDER BY started_at", (logical_id,))]

    def all_attempts(self) -> list[dict]:
        return [dict(r) for r in self._q("SELECT * FROM attempts ORDER BY started_at")]

    # ------------------------------------------------------------------ steps / snapshots
    def commit_step(
        self,
        run_id: str,
        *,
        snapshot: dict,
        env_step: int,
        status: str,
        events: list[dict] = (),  # type: ignore[assignment]
        memory_versions: list[tuple[str, str, dict]] = (),  # type: ignore[assignment]
        checkpoints: list[dict] = (),  # type: ignore[assignment]
    ) -> int:
        """Atomically commit tool events, memory versions, the runner snapshot and checkpoints."""
        snap_bytes = canonical_json(snapshot).encode("utf-8")
        snap_hash = sha256_hex(snap_bytes)
        now = time.time()
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO blobs(hash, data) VALUES (?, ?)", (snap_hash, snap_bytes))
            for version, kind, manifest in memory_versions:
                c.execute(
                    "INSERT OR IGNORE INTO memory_versions(version, kind, manifest) VALUES (?,?,?)",
                    (version, kind, canonical_json(manifest)),
                )
            for ev in events:
                c.execute(
                    "INSERT INTO tool_events(run_id, event_id, decision_index, logical_id, call_id, tool_name, "
                    "args_json, ok, error_code, result_text, result_meta, is_env_action, env_step_before, "
                    "env_step_after, state_hash_before, state_hash_after, memory_version_before, "
                    "memory_version_after, public_event, private_outcome, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        run_id,
                        ev["event_id"],
                        ev["decision_index"],
                        ev.get("logical_id"),
                        ev.get("call_id"),
                        ev["tool_name"],
                        ev.get("args_json"),
                        1 if ev["ok"] else 0,
                        ev.get("error_code"),
                        ev["result_text"],
                        canonical_json(ev.get("result_meta", {})),
                        1 if ev.get("is_env_action") else 0,
                        ev.get("env_step_before"),
                        ev.get("env_step_after"),
                        ev.get("state_hash_before"),
                        ev.get("state_hash_after"),
                        ev.get("memory_version_before"),
                        ev.get("memory_version_after"),
                        canonical_json(ev["public_event"]) if ev.get("public_event") is not None else None,
                        canonical_json(ev["private_outcome"]) if ev.get("private_outcome") is not None else None,
                        now,
                    ),
                )
            row = c.execute("SELECT COALESCE(MAX(seq), 0) AS m FROM snapshots WHERE run_id=?", (run_id,)).fetchone()
            seq = int(row["m"]) + 1
            c.execute(
                "INSERT INTO snapshots(run_id, seq, snapshot_hash, env_step, status, created_at) VALUES (?,?,?,?,?,?)",
                (run_id, seq, snap_hash, env_step, status, now),
            )
            for cp in checkpoints:
                c.execute(
                    "INSERT OR IGNORE INTO checkpoints VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        cp["checkpoint_id"],
                        run_id,
                        cp.get("scheduled_step"),
                        cp["actual_step"],
                        1 if cp["terminal"] else 0,
                        1 if cp["alive"] else 0,
                        snap_hash,
                        cp["env_state_hash"],
                        cp["history_hash"],
                        cp["memory_version"],
                        canonical_json(cp["counters"]),
                        cp.get("config_hash"),
                        now,
                    ),
                )
            c.execute("UPDATE runs SET status=?, updated_at=? WHERE run_id=?", (status, now, run_id))
        return seq

    def latest_snapshot(self, run_id: str) -> tuple[int, dict] | None:
        rows = self._q(
            "SELECT seq, snapshot_hash FROM snapshots WHERE run_id=? ORDER BY seq DESC LIMIT 1", (run_id,)
        )
        if not rows:
            return None
        return int(rows[0]["seq"]), self.get_json(rows[0]["snapshot_hash"])

    def snapshot_by_hash(self, snapshot_hash: str) -> dict:
        return self.get_json(snapshot_hash)

    def tool_events(self, run_id: str) -> list[dict]:
        out = []
        for r in self._q("SELECT * FROM tool_events WHERE run_id=? ORDER BY seq", (run_id,)):
            d = dict(r)
            d["result_meta"] = json.loads(d["result_meta"])
            d["public_event"] = json.loads(d["public_event"]) if d["public_event"] else None
            d["private_outcome"] = json.loads(d["private_outcome"]) if d["private_outcome"] else None
            out.append(d)
        return out

    def event_exists(self, run_id: str, logical_id: str, call_id: str) -> bool:
        return bool(
            self._q(
                "SELECT 1 FROM tool_events WHERE run_id=? AND logical_id=? AND call_id=?",
                (run_id, logical_id, call_id),
            )
        )

    def memory_manifest(self, version: str) -> tuple[str, dict]:
        rows = self._q("SELECT kind, manifest FROM memory_versions WHERE version=?", (version,))
        if not rows:
            raise KeyError(version)
        return rows[0]["kind"], json.loads(rows[0]["manifest"])

    # ------------------------------------------------------------------ checkpoints
    def get_checkpoint(self, checkpoint_id: str) -> dict | None:
        rows = self._q("SELECT * FROM checkpoints WHERE checkpoint_id=?", (checkpoint_id,))
        if not rows:
            return None
        d = dict(rows[0])
        d["counters"] = json.loads(d["counters"])
        return d

    def list_checkpoints(self, run_id: str | None = None) -> list[dict]:
        rows = self._q(
            "SELECT * FROM checkpoints" + (" WHERE run_id=?" if run_id else "") + " ORDER BY run_id, actual_step, checkpoint_id",
            (run_id,) if run_id else (),
        )
        out = []
        for r in rows:
            d = dict(r)
            d["counters"] = json.loads(d["counters"])
            out.append(d)
        return out

    # ------------------------------------------------------------------ generic records
    def put_record(self, kind: str, key: str, data: Any, run_id: str | None = None) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO records(kind, key, run_id, data, created_at) VALUES (?,?,?,?,?)",
                (kind, key, run_id, canonical_json(data), time.time()),
            )

    def get_record(self, kind: str, key: str) -> Any:
        rows = self._q("SELECT data FROM records WHERE kind=? AND key=?", (kind, key))
        return json.loads(rows[0]["data"]) if rows else None

    def list_records_for_run(self, kind: str, run_id: str) -> list[dict]:
        return [
            {"key": r["key"], "run_id": r["run_id"], "data": json.loads(r["data"])}
            for r in self._q("SELECT key, run_id, data FROM records WHERE kind=? AND run_id=? ORDER BY key",
                             (kind, run_id))
        ]

    def list_records(self, kind: str) -> list[dict]:
        return [
            {"key": r["key"], "run_id": r["run_id"], "data": json.loads(r["data"])}
            for r in self._q("SELECT key, run_id, data FROM records WHERE kind=? ORDER BY key", (kind,))
        ]


class LedgerRecorder:
    """``AttemptRecorder`` backed by the study ledger.

    ``begin_attempt`` atomically checks ``charged + reserved + R <= cap`` and
    inserts the attempt with reservation ``R`` (the worst-case cost of one
    attempt at the request input cap and output cap).  ``end_attempt``
    reconciles: usage -> actual cost; none -> released; unknown -> the full
    reservation is kept as a possible charge.
    """

    def __init__(self, db: StudyDB, *, price, reservation_nanousd: int, adapter_name: str):
        from ..models.pricing import cost_nanousd  # local import: models.pricing is a sibling module

        self.db = db
        self.price = price
        self.reservation = int(reservation_nanousd)
        self.adapter_name = adapter_name
        self._cost = cost_nanousd

    def begin_attempt(self, request: ModelRequest, attempt_no: int) -> str:
        attempt_id = f"{request.logical_id}#a{attempt_no}#{uuid.uuid4().hex[:8]}"
        with self.db.tx() as c:
            row = c.execute("SELECT cap_nanousd FROM ledger WHERE id=1").fetchone()
            if row is None:
                raise SpendCapExceeded("no study ledger cap configured")
            cap = int(row["cap_nanousd"])
            sums = StudyDB._ledger_sums(c)
            committed = sums["reconciled_nanousd"] + sums["unknown_nanousd"] + sums["reserved_nanousd"]
            if committed + self.reservation > cap:
                raise SpendCapExceeded(
                    f"reservation of ${self.reservation / 1e9:.6f} would exceed the study cap "
                    f"(${cap / 1e9:.4f}; charged/reserved ${committed / 1e9:.6f})"
                )
            c.execute(
                "INSERT INTO attempts(attempt_id, logical_id, run_id, attempt_no, payload_hash, adapter, started_at, "
                "reserved_nanousd, cost_status, owner) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    attempt_id,
                    request.logical_id,
                    request.run_id,
                    attempt_no,
                    request.payload_hash(),
                    self.adapter_name,
                    time.time(),
                    self.reservation,
                    "reserved",
                    self.db.owner,
                ),
            )
        return attempt_id

    def end_attempt(self, attempt_id: str, outcome: AttemptOutcome) -> None:
        if outcome.charge == "usage":
            if outcome.usage is None:
                cost, cost_status = self.reservation, "unknown"
            else:
                cost, cost_status = self._cost(outcome.usage, self.price), "reconciled"
        elif outcome.charge == "none":
            cost, cost_status = 0, "released"
        else:
            cost, cost_status = self.reservation, "unknown"
        with self.db.tx() as c:
            c.execute(
                "UPDATE attempts SET ended_at=?, status=?, http_status=?, provider_request_id=?, response_id=?, "
                "actual_model=?, usage=?, cost_nanousd=?, cost_status=?, error=?, latency_s=? WHERE attempt_id=?",
                (
                    time.time(),
                    outcome.status,
                    outcome.http_status,
                    outcome.provider_request_id,
                    outcome.response_id,
                    outcome.actual_model,
                    canonical_json(outcome.usage.model_dump(mode="json")) if outcome.usage else None,
                    cost,
                    cost_status,
                    outcome.error,
                    outcome.latency_s,
                    attempt_id,
                ),
            )
