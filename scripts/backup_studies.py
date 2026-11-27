"""Consistent, hashed backups of live study databases (post-main step A0).

Usage::

    uv run python scripts/backup_studies.py --artifacts artifacts \
        --out artifacts/backups/2026-11-26 --work artifacts/work

For every ``<artifacts>/<study>/study.sqlite``:

1. refuse to proceed if the study's exclusive writer lock is held;
2. hash the original database (and report any ``-wal``/``-shm`` sidecars);
3. copy it with the SQLite online-backup API from a read-only connection;
4. run ``PRAGMA integrity_check`` on the copy and hash it;
5. copy the small sidecar files (manifest, audit, reports, logs);
6. optionally create a second *working copy* under ``--work`` on which all
   later reports/exports run, so the original and the backup are never
   opened read-write again.

Writes ``<out>/provenance.json`` with hashes, row counts, the collection
commit, configuration hash and model request parameters of each study.  No
model API is contacted and nothing in the original study directories is
modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SIDECARS = (
    "manifest.json",
    "audit.json",
    "report.md",
    "preflight.json",
    "intervention_manifest.json",
    "intervention_summary.json",
    "interventions.csv",
)
COUNT_TABLES = ("runs", "requests", "attempts", "tool_events", "memory_versions", "snapshots", "checkpoints",
                "records", "ledger", "blobs")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HeldLock:
    """Hold the study's exclusive writer lock (same OS lock as ``agent.study.StudyLock``) for the whole backup.

    The lock file is opened only if it already exists, so no file is created in an original study directory.
    A study without a lock file has never been opened by a collector since locking was introduced; for it, the
    source hash re-check after the backup is the guard against a concurrent writer.
    """

    def __init__(self, lock_path: Path):
        self.fh = None
        if not lock_path.exists():
            return
        fh = lock_path.open("r+b")
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            raise SystemExit(f"{lock_path.parent}: study writer lock is held; stop the writer first") from None
        self.fh = fh

    def release(self) -> None:
        if self.fh is None or self.fh.closed:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        finally:
            self.fh.close()


def _wal_bytes(src: Path) -> int:
    p = Path(str(src) + "-wal")
    return p.stat().st_size if p.exists() else 0


def _refuse_overlap(paths: dict[str, Path], study_dirs: list[Path]) -> None:
    """Never write a backup or working copy into (or onto) an original study directory."""
    for label, p in paths.items():
        root = p.resolve()
        for d in study_dirs:
            orig = d.resolve()
            target = (p / d.name).resolve()  # where this study's copy would be written
            if target == orig or root == orig or orig in root.parents:
                raise SystemExit(f"--{label} {p} overlaps the original study directory {orig}; "
                                 "choose another location")


def ro_connect(path: Path) -> sqlite3.Connection:
    # immutable=1: no locks, no -shm/-wal creation; valid because no writer is active.
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    return sqlite3.connect(uri, uri=True)


def summarize(conn: sqlite3.Connection) -> dict:
    conn.row_factory = sqlite3.Row
    counts = {}
    for t in COUNT_TABLES:
        try:
            counts[t] = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        except sqlite3.OperationalError:
            counts[t] = None
    row = conn.execute("SELECT value FROM meta WHERE key='manifest'").fetchone()
    manifest = json.loads(row[0]) if row else {}
    ledger = {}
    try:
        for r in conn.execute("SELECT status, COUNT(*) n, COALESCE(SUM(cost_nanousd),0) c FROM attempts GROUP BY status"):
            ledger[r["status"]] = {"attempts": r["n"], "cost_nanousd": r["c"]}
    except sqlite3.OperationalError:
        pass
    model = manifest.get("model", {})
    return {
        "study_kind": manifest.get("study_kind"),
        "adapter": manifest.get("adapter"),
        "synthetic": manifest.get("synthetic"),
        "created_at": manifest.get("created_at"),
        "collection_commit": (manifest.get("git") or {}).get("commit"),
        "collection_tree_dirty": (manifest.get("git") or {}).get("dirty"),
        "config_hash": (manifest.get("config") or {}).get("config_hash"),
        "protocol_hash": (manifest.get("protocol") or {}).get("hash"),
        "requested_model": model.get("requested"),
        "model_request_params": model.get("request_params"),
        "row_counts": counts,
        "attempts_by_status": ledger,
    }


def backup_one(study_dir: Path, out_dir: Path, work_dir: Path | None) -> dict:
    src = study_dir / "study.sqlite"
    rec: dict = {"study": study_dir.name}
    lock = HeldLock(study_dir / "study.lock")
    try:
        sidecar_db = {}
        for suffix in ("-wal", "-shm"):
            p = Path(str(src) + suffix)
            if p.exists():
                sidecar_db[suffix] = p.stat().st_size
        if sidecar_db.get("-wal"):
            raise SystemExit(f"{src}: non-empty WAL ({sidecar_db['-wal']} bytes); checkpoint it in the original "
                             "environment before backing up")
        rec["source_sqlite_sha256"] = sha256_file(src)
        rec["source_sqlite_bytes"] = src.stat().st_size
        rec["source_sidecars"] = sidecar_db
        rec["writer_lock_held_during_backup"] = lock.fh is not None
        dest_dir = out_dir / study_dir.name
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "study.sqlite"
        tmp = dest_dir / "study.sqlite.tmp"
        if tmp.exists():
            tmp.unlink()
        with closing(ro_connect(src)) as s:
            rec.update(summarize(s))
            d = sqlite3.connect(str(tmp))
            try:
                s.backup(d)
            finally:
                d.close()
        with closing(sqlite3.connect(str(tmp))) as d:
            rec["backup_integrity_check"] = d.execute("PRAGMA integrity_check").fetchone()[0]
            rec["backup_row_counts_match"] = summarize(d)["row_counts"] == rec["row_counts"]
        rec["source_unchanged_after_backup"] = (sha256_file(src) == rec["source_sqlite_sha256"]
                                                and _wal_bytes(src) == 0)
        if not (rec["backup_integrity_check"] == "ok" and rec["backup_row_counts_match"]
                and rec["source_unchanged_after_backup"]):
            tmp.unlink()
            raise SystemExit(f"{study_dir.name}: backup failed verification; the previous backup (if any) is kept")
        os.replace(tmp, dest)  # an existing backup is replaced only by a verified one
        rec["backup_sqlite_sha256"] = sha256_file(dest)
        copied = {}
        for name in SIDECARS:
            p = study_dir / name
            if p.exists():
                shutil.copy2(p, dest_dir / name)
                copied[name] = sha256_file(p)
        rec["sidecar_files_sha256"] = copied
    finally:
        lock.release()
    if work_dir is not None:
        w = work_dir / study_dir.name
        w.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dest, w / "study.sqlite")
        for name in copied:
            shutil.copy2(dest_dir / name, w / name)
        rec["working_copy_sha256"] = sha256_file(w / "study.sqlite")
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None, help="also create working copies here")
    ap.add_argument("--studies", default="preflight,pilot_r1,pilot_r2,pilot,main")
    args = ap.parse_args(argv)
    art, out = Path(args.artifacts), Path(args.out)
    work = Path(args.work) if args.work else None
    names = [n for n in args.studies.split(",") if n]
    missing = [n for n in names if not (art / n / "study.sqlite").exists()]
    if missing or not names:
        # Fail before writing anything: a partial run must not overwrite provenance.json or look complete.
        print(json.dumps({"requested": names, "missing": [f"{n}/study.sqlite" for n in missing],
                          "done": []}), file=sys.stderr)
        print("error: requested study database(s) missing; restore them or pass --studies explicitly",
              file=sys.stderr)
        return 3
    study_dirs = [art / n for n in names]
    _refuse_overlap({"out": out, **({"work": work} if work else {})}, study_dirs)
    if work is not None and work.resolve() == out.resolve():
        raise SystemExit(f"--work {work} must differ from --out {out}; the working copy would overwrite the backup")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for name in names:
        sd = art / name
        rec = backup_one(sd, out, work)
        records.append(rec)
        print(f"{name}: {rec['backup_integrity_check']}, counts match={rec['backup_row_counts_match']}, "
              f"source unchanged={rec['source_unchanged_after_backup']}", file=sys.stderr)
    top = {}
    for name in ("frozen_protocol.json", "main_run.log", "main_eval.log", "pilot.log", "pilot_r1.log", "pilot_r2.log"):
        p = art / name
        if p.exists():
            shutil.copy2(p, out / name)
            top[name] = sha256_file(p)
    prov = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": "sqlite3 online backup API from a read-only immutable connection; PRAGMA integrity_check on copy",
        "studies": records,
        "top_level_files_sha256": top,
    }
    (out / "provenance.json").write_text(json.dumps(prov, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"out": str(out), "studies": [r["study"] for r in records]}))
    ok = bool(records) and all(r.get("backup_integrity_check") == "ok" and r.get("backup_row_counts_match")
                               and r.get("source_unchanged_after_backup") for r in records)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
