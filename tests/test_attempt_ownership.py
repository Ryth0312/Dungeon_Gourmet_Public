"""Opening a study must never relabel another live collector's in-flight attempts."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from dungeon_gourmet.models.base import ModelRequest
from dungeon_gourmet.models.pricing import load_price
from dungeon_gourmet.storage.db import LedgerRecorder, StudyDB


def _req(i: int) -> ModelRequest:
    return ModelRequest(logical_id=f"run/d{i:04d}/r0", run_id="run", phase="exploration",
                        input_items=[], tools=[], params={"model": "m"}, model_config_hash="h")


def _recorder(db: StudyDB) -> LedgerRecorder:
    return LedgerRecorder(db, price=load_price("mock"), reservation_nanousd=1000, adapter_name="mock")


def test_live_connection_in_same_process_is_not_relabelled(tmp_path):
    a = StudyDB(tmp_path / "s.sqlite")
    a.init_ledger(10**9)
    _recorder(a).begin_attempt(_req(0), 1)  # in flight on connection a
    b = StudyDB(tmp_path / "s.sqlite")  # e.g. `dg status`/`dg evaluate` opening concurrently
    assert b.recover_inflight_attempts(older_than_s=900) == 0
    assert [r["cost_status"] for r in b.all_attempts()] == ["reserved"]
    a.close()  # the owner is gone now -> recoverable immediately, no need to wait for the age rule
    assert b.recover_inflight_attempts(older_than_s=900) == 1
    (row,) = b.all_attempts()
    assert (row["cost_status"], row["cost_nanousd"]) == ("unknown", 1000)  # charge kept, never released
    b.close()


def test_attempt_of_a_dead_process_is_recovered_but_a_live_process_is_not(tmp_path):
    db_path = tmp_path / "s.sqlite"
    StudyDB(db_path).init_ledger(10**9)
    src = str(Path(__file__).resolve().parents[1] / "src")
    script = (
        "import sys, time; sys.path.insert(0, %r)\n"
        "from dungeon_gourmet.storage.db import StudyDB, LedgerRecorder\n"
        "from dungeon_gourmet.models.base import ModelRequest\n"
        "from dungeon_gourmet.models.pricing import load_price\n"
        "db = StudyDB(%r)\n"
        "r = ModelRequest(logical_id='x/d0000/r0', run_id='x', phase='exploration', input_items=[], tools=[],"
        " params={'model': 'm'}, model_config_hash='h')\n"
        "LedgerRecorder(db, price=load_price('mock'), reservation_nanousd=1000, adapter_name='mock').begin_attempt(r, 1)\n"
        "print('ready', flush=True)\n"
        "time.sleep(float(sys.argv[1]))\n"
    ) % (src, str(db_path))
    live = subprocess.Popen([sys.executable, "-c", script, "30"], stdout=subprocess.PIPE, text=True)
    try:
        assert live.stdout.readline().strip() == "ready"
        db = StudyDB(db_path)
        assert db.recover_inflight_attempts(older_than_s=900) == 0  # owner process still alive
        live.kill()
        live.wait(timeout=30)
        time.sleep(0.2)
        assert db.recover_inflight_attempts(older_than_s=900) == 1  # owner process gone
        db.close()
    finally:
        if live.poll() is None:
            live.kill()
