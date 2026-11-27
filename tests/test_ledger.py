"""Shared spend ledger: reservations, reconciliation and caps (plan 6.4; M3 acceptance).

Expected amounts are computed by hand from the checked Luna rates
($0.10 / $0.01 / $0.125 / $0.50 per 1M tokens = 100 / 10 / 125 / 500 nano-USD
per token), not with the pricing module under test.  Concurrency is exercised
both with threads (separate SQLite connections and one shared connection) and
with independent OS processes racing on the same database file.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from decimal import Decimal
from pathlib import Path

import pytest

from dungeon_gourmet.agent.study import open_study
from dungeon_gourmet.models.base import AttemptOutcome, ModelRequest, SpendCapExceeded, Usage
from dungeon_gourmet.models.pricing import cost_nanousd, load_price, reservation_nanousd
from dungeon_gourmet.storage.db import LedgerRecorder, StudyDB

from study_helpers import small_config

LUNA = load_price("gpt-6-luna")
R = 2_662_400  # 16384 * 100 + 2048 * 500 nano-USD
REPO = Path(__file__).resolve().parents[1]


def _req(i: int | str) -> ModelRequest:
    return ModelRequest(logical_id=f"run/d0000/r{i}", run_id="run", phase="exploration", input_items=[], tools=[],
                        params={"model": "gpt-6-luna"}, model_config_hash="h")


def _recorder(db: StudyDB) -> LedgerRecorder:
    return LedgerRecorder(db, price=LUNA, reservation_nanousd=reservation_nanousd(16384, 2048, LUNA),
                          adapter_name="luna")


def _committed(st: dict) -> int:
    return st["reconciled_nanousd"] + st["unknown_nanousd"] + st["reserved_nanousd"]


# --------------------------------------------------------------------------- arithmetic


def test_reservation_is_the_full_input_and_output_cap_at_luna_rates(tmp_path):
    assert reservation_nanousd(16384, 2048, LUNA) == R  # $0.0026624 per attempt
    db = StudyDB(tmp_path / "s.sqlite")
    db.init_ledger(10 * R)
    rec = _recorder(db)
    assert rec.reservation == R
    rec.begin_attempt(_req(0), 1)
    (row,) = db.all_attempts()
    assert (row["reserved_nanousd"], row["cost_status"], row["cost_nanousd"]) == (R, "reserved", None)
    assert db.ledger_status()["reserved_nanousd"] == R
    db.close()


def test_reconciled_cost_is_exact_and_reasoning_is_not_charged_twice(tmp_path):
    db = StudyDB(tmp_path / "s.sqlite")
    db.init_ledger(10 * R)
    rec = _recorder(db)
    usage = Usage(input_tokens=1000, cached_input_tokens=200, output_tokens=300, reasoning_tokens=120,
                  total_tokens=1300)
    expected = 800 * 100 + 200 * 10 + 300 * 500  # reasoning is inside the 300 output tokens
    assert expected == 232_000
    aid = rec.begin_attempt(_req(0), 1)
    rec.end_attempt(aid, AttemptOutcome(status="ok", charge="usage", usage=usage))
    (row,) = db.all_attempts()
    assert (row["cost_status"], row["cost_nanousd"]) == ("reconciled", expected)
    assert row["cost_nanousd"] == cost_nanousd(usage, LUNA)
    assert isinstance(row["cost_nanousd"], int)
    st = db.ledger_status()
    assert (st["reconciled_nanousd"], st["reserved_nanousd"], st["unknown_nanousd"]) == (expected, 0, 0)
    assert json.loads(row["usage"])["reasoning_tokens"] == 120
    db.close()


def test_sub_nano_amounts_round_up_and_many_small_costs_sum_exactly(tmp_path):
    db = StudyDB(tmp_path / "s.sqlite")
    db.init_ledger(10 * R)
    rec = _recorder(db)
    one = Usage(input_tokens=1, cached_input_tokens=1, output_tokens=0)  # 10 nano exactly
    for i in range(1000):
        aid = rec.begin_attempt(_req(i), 1)
        rec.end_attempt(aid, AttemptOutcome(status="ok", charge="usage", usage=one))
    assert db.ledger_status()["reconciled_nanousd"] == 10_000
    db.close()


def test_none_releases_unknown_keeps_and_missing_usage_is_unknown(tmp_path):
    db = StudyDB(tmp_path / "s.sqlite")
    db.init_ledger(2 * R)
    rec = _recorder(db)
    a = rec.begin_attempt(_req(0), 1)
    b = rec.begin_attempt(_req(0), 2)
    with pytest.raises(SpendCapExceeded):
        rec.begin_attempt(_req(0), 3)
    rec.end_attempt(a, AttemptOutcome(status="rate_limited", charge="none", http_status=429))
    st = db.ledger_status()
    assert (st["reserved_nanousd"], st["reconciled_nanousd"], st["unknown_nanousd"]) == (R, 0, 0)
    c = rec.begin_attempt(_req(0), 3)  # the released reservation is available again
    rec.end_attempt(b, AttemptOutcome(status="timeout", charge="unknown"))
    rec.end_attempt(c, AttemptOutcome(status="ok", charge="usage", usage=None))  # usage missing: keep charge
    rows = {r["attempt_id"]: r for r in db.all_attempts()}
    assert (rows[a]["cost_status"], rows[a]["cost_nanousd"]) == ("released", 0)
    assert (rows[b]["cost_status"], rows[b]["cost_nanousd"]) == ("unknown", R)
    assert (rows[c]["cost_status"], rows[c]["cost_nanousd"]) == ("unknown", R)
    assert _committed(db.ledger_status()) == 2 * R
    with pytest.raises(SpendCapExceeded):  # unknown charges still occupy the cap
        rec.begin_attempt(_req(1), 1)
    db.close()


def test_no_cap_configured_refuses_every_attempt(tmp_path):
    db = StudyDB(tmp_path / "s.sqlite")
    with pytest.raises(SpendCapExceeded):
        _recorder(db).begin_attempt(_req(0), 1)
    assert db.all_attempts() == []
    db.close()


# --------------------------------------------------------------------------- concurrency


class _Monitor(threading.Thread):
    """Samples committed spend on its own connection while workers race."""

    def __init__(self, path: Path):
        super().__init__(daemon=True)
        self.db = StudyDB(path)
        self.stop = threading.Event()
        self.max_seen = 0
        self.samples = 0

    def run(self) -> None:
        while not self.stop.is_set():
            self.max_seen = max(self.max_seen, _committed(self.db.ledger_status()))
            self.samples += 1

    def finish(self) -> None:
        self.stop.set()
        self.join()
        self.max_seen = max(self.max_seen, _committed(self.db.ledger_status()))
        self.db.close()


@pytest.mark.parametrize("shared_connection", [False, True])
def test_threads_never_overspend_and_grant_exactly_floor_cap_over_r(tmp_path, shared_connection):
    path = tmp_path / "s.sqlite"
    StudyDB(path).init_ledger(37 * R + R // 2)
    shared = StudyDB(path) if shared_connection else None
    granted: list[int] = []
    refused: list[int] = []
    barrier = threading.Barrier(16)
    mon = _Monitor(path)
    mon.start()

    def worker(k: int) -> None:
        db = shared or StudyDB(path)
        rec = _recorder(db)
        barrier.wait()
        for i in range(6):
            try:
                rec.begin_attempt(_req(f"{k}-{i}"), 1)
                granted.append(1)
            except SpendCapExceeded:
                refused.append(1)
        if shared is None:
            db.close()

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    mon.finish()
    assert len(granted) == 37 and len(refused) == 16 * 6 - 37
    assert mon.max_seen <= 37 * R + R // 2 and mon.samples > 0
    check = StudyDB(path)
    st = check.ledger_status()
    assert st["reserved_nanousd"] == 37 * R and st["attempts"] == 37
    check.close()
    if shared:
        shared.close()


def test_threads_that_reconcile_keep_charged_plus_reserved_within_the_cap(tmp_path):
    path = tmp_path / "s.sqlite"
    cap = 5 * R
    StudyDB(path).init_ledger(cap)
    usage = Usage(input_tokens=4000, output_tokens=500, reasoning_tokens=100)
    cost = 4000 * 100 + 500 * 500
    errors: list[BaseException] = []
    mon = _Monitor(path)
    mon.start()

    def worker(k: int) -> None:
        db = StudyDB(path)
        rec = _recorder(db)
        try:
            for i in range(40):
                try:
                    aid = rec.begin_attempt(_req(f"{k}-{i}"), 1)
                except SpendCapExceeded:
                    continue
                outcome = (AttemptOutcome(status="ok", charge="usage", usage=usage) if i % 3
                           else AttemptOutcome(status="rate_limited", charge="none"))
                rec.end_attempt(aid, outcome)
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)
        finally:
            db.close()

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    mon.finish()
    assert not errors
    db = StudyDB(path)
    st = db.ledger_status()
    rows = db.all_attempts()
    db.close()
    reconciled = [r for r in rows if r["cost_status"] == "reconciled"]
    assert st["reserved_nanousd"] == 0 and st["unknown_nanousd"] == 0
    assert st["reconciled_nanousd"] == len(reconciled) * cost == sum(r["cost_nanousd"] for r in reconciled)
    assert st["reconciled_nanousd"] <= cap and mon.max_seen <= cap
    # reconciliation frees headroom, so more than floor(cap/R) attempts were granted overall
    assert len(rows) > cap // R


_PROC_WORKER = r"""
import json, os, sys, time
from dungeon_gourmet.models.base import ModelRequest, SpendCapExceeded
from dungeon_gourmet.models.pricing import load_price, reservation_nanousd
from dungeon_gourmet.storage.db import LedgerRecorder, StudyDB
path, go, tag, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
db = StudyDB(path)
price = load_price("gpt-6-luna")
rec = LedgerRecorder(db, price=price, reservation_nanousd=reservation_nanousd(16384, 2048, price),
                     adapter_name="luna")
print("ready", flush=True)
deadline = time.time() + 60
while not os.path.exists(go) and time.time() < deadline:
    time.sleep(0.002)
granted = refused = 0
for i in range(n):
    req = ModelRequest(logical_id=f"{tag}/d0000/r{i}", run_id=tag, phase="exploration", input_items=[],
                       tools=[], params={"model": "gpt-6-luna"}, model_config_hash="h")
    try:
        rec.begin_attempt(req, 1)
        granted += 1
    except SpendCapExceeded:
        refused += 1
db.close()
print(json.dumps({"granted": granted, "refused": refused}), flush=True)
"""


def test_separate_processes_racing_on_one_database_never_overspend(tmp_path):
    path = tmp_path / "s.sqlite"
    cap = 23 * R + 7
    StudyDB(path).init_ledger(cap)
    go = tmp_path / "go"
    env = {**os.environ, "PYTHONPATH": str(REPO / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    procs = [
        subprocess.Popen([sys.executable, "-c", _PROC_WORKER, str(path), str(go), f"p{k}", "15"], cwd=REPO,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        for k in range(3)
    ]
    for p in procs:
        assert p.stdout.readline().strip() == "ready", p.stderr.read()
    mon = _Monitor(path)
    mon.start()
    go.write_text("go")
    results = []
    for p in procs:
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, err
        results.append(json.loads(out.strip().splitlines()[-1]))
    mon.finish()
    assert sum(r["granted"] for r in results) == 23  # floor(cap / R): nothing reconciles
    assert sum(r["refused"] for r in results) == 3 * 15 - 23
    assert mon.max_seen <= cap
    db = StudyDB(path)
    st = db.ledger_status()
    assert st["reserved_nanousd"] == 23 * R <= cap and st["attempts"] == 23
    assert {r["run_id"] for r in db.all_attempts()} <= {"p0", "p1", "p2"}
    db.close()


# --------------------------------------------------------------------------- persisted cap


def test_init_ledger_never_raises_silently_and_never_resets_spent(tmp_path):
    db = StudyDB(tmp_path / "s.sqlite")
    assert db.init_ledger(10 * R) == 10 * R
    rec = _recorder(db)
    aid = rec.begin_attempt(_req(0), 1)
    rec.end_attempt(aid, AttemptOutcome(status="ok", charge="usage", usage=Usage(input_tokens=10, output_tokens=2)))
    spent = db.ledger_status()["reconciled_nanousd"]
    assert spent == 10 * 100 + 2 * 500
    with pytest.raises(SpendCapExceeded):
        db.init_ledger(11 * R)
    assert db.ledger_status()["cap_nanousd"] == 10 * R
    assert db.init_ledger(4 * R) == 4 * R  # lowering is always allowed
    assert db.init_ledger(9 * R, allow_raise=True) == 9 * R
    hist = json.loads(db._q("SELECT history FROM ledger WHERE id=1")[0]["history"])
    assert [h["event"] for h in hist] == ["init", "lower", "raise"]
    assert db.ledger_status()["reconciled_nanousd"] == spent  # never reset by any of the above
    db.close()
    reopened = StudyDB(tmp_path / "s.sqlite")
    assert reopened.ledger_status()["cap_nanousd"] == 9 * R
    assert reopened.ledger_status()["reconciled_nanousd"] == spent
    reopened.close()


def test_reopening_a_study_with_different_config_kind_or_adapter_is_rejected(tmp_path):
    cfg = small_config()
    study = open_study(tmp_path, cfg, kind="pilot", adapter_kind="mock", cap_usd=Decimal("5"))
    study.close()
    other = small_config(context={"history_text_tokens": 1024})
    with pytest.raises(ValueError, match="different configuration"):
        open_study(tmp_path, other, kind="pilot", adapter_kind="mock", cap_usd=Decimal("5"))
    with pytest.raises(ValueError, match="pilot study"):
        open_study(tmp_path, cfg, kind="main", adapter_kind="mock", cap_usd=Decimal("5"))
    with pytest.raises(ValueError, match="adapter"):
        open_study(tmp_path, cfg, kind="pilot", adapter_kind="replay", cap_usd=Decimal("5"))
    with pytest.raises(SpendCapExceeded):
        open_study(tmp_path, cfg, kind="pilot", adapter_kind="mock", cap_usd=Decimal("6"))
    again = open_study(tmp_path, cfg, kind="pilot", adapter_kind="mock", cap_usd=Decimal("5"))
    assert again.db.ledger_status()["cap_nanousd"] == 5 * 10**9
    assert again.manifest["synthetic"] is True and again.manifest["adapter"] == "mock"
    again.close()
