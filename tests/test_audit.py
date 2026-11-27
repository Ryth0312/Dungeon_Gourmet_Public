"""Offline data audit (``dg audit``): passes on a clean mock study, fails on corruption.

The module builds one synthetic mock study with a deliberately small
history-text budget (so the sliding window really drops blocks) and then
corrupts *copies* of its database in the specific ways the audit exists to
catch: a reasoning item from a previous decision, a hidden-state canary or a
label in a payload, an extra history block, tampered spend, agent prose in a
raw-archive record, a write inside an evaluation branch, a forged prediction
record, a workspace file without an agent write, a billed attempt relabelled as
released, and a stored bank from an older question generator.
"""

from __future__ import annotations

import json
import shutil
import sqlite3

import pytest

from dungeon_gourmet.analysis.audit import CHECK_NAMES, audit_study
from dungeon_gourmet.evaluation import questions as Q
from dungeon_gourmet.memory.base import MemorySnapshotRef
from dungeon_gourmet.models.base import ModelRequest
from dungeon_gourmet.models.mock import HeuristicPolicy, MockAdapter, MockTurn
from dungeon_gourmet.util import canonical_json, sha256_hex

from study_helpers import make_smoke_study, small_config

HISTORY_BUDGET = 400


@pytest.fixture(scope="module")
def clean_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("audit_study")
    cfg = small_config(seeds=(7,), horizon=12, checkpoints=(6, 12), context={"history_text_tokens": HISTORY_BUDGET})
    study = make_smoke_study(d, cfg)
    study.close()
    return d


@pytest.fixture(scope="module")
def clean_audit(clean_dir):
    return audit_study(clean_dir)


@pytest.fixture()
def copy_dir(clean_dir, tmp_path):
    dst = tmp_path / "corrupt"
    shutil.copytree(clean_dir, dst)
    return dst


# --------------------------------------------------------------------------- db surgery helpers


class Surgery:
    def __init__(self, d):
        self.con = sqlite3.connect(str(d / "study.sqlite"))

    def close(self):
        self.con.commit()
        self.con.close()

    def q(self, sql, params=()):
        return self.con.execute(sql, params).fetchall()

    def blob_json(self, digest):
        return json.loads(self.q("SELECT data FROM blobs WHERE hash=?", (digest,))[0][0])

    def put_json(self, obj) -> str:
        raw = canonical_json(obj).encode("utf-8")
        h = sha256_hex(raw)
        self.con.execute("INSERT OR IGNORE INTO blobs(hash, data) VALUES (?, ?)", (h, raw))
        return h

    def payload(self, lid):
        return self.blob_json(self.q("SELECT payload_blob FROM requests WHERE logical_id=?", (lid,))[0][0])

    def set_payload(self, lid, payload):
        """Store a modified payload with a self-consistent blob address and payload hash."""
        h = self.put_json(payload)
        ph = ModelRequest.model_validate(payload).payload_hash()
        self.con.execute("UPDATE requests SET payload_blob=?, payload_hash=? WHERE logical_id=?", (h, ph, lid))

    def result(self, lid):
        return self.blob_json(self.q("SELECT result_blob FROM requests WHERE logical_id=?", (lid,))[0][0])

    def set_result(self, lid, result):
        self.con.execute("UPDATE requests SET result_blob=? WHERE logical_id=?", (self.put_json(result), lid))


def _current_msg(payload):
    """The current-observation/question message (last base item)."""
    items = payload["input_items"]
    k = 0
    while k < len(items) and "type" not in items[k]:
        k += 1
    return items[k - 1]


def _violation_kinds(report, check):
    return set((report["checks"][check]["details"].get("violations_by_kind") or {}))


# --------------------------------------------------------------------------- clean study


def test_clean_mock_study_passes_every_check(clean_audit):
    assert set(clean_audit["checks"]) == set(CHECK_NAMES)
    failed = {k: v["details"] for k, v in clean_audit["checks"].items() if not v["ok"]}
    assert clean_audit["ok"] and not failed, failed
    assert clean_audit["synthetic"] is True


def test_clean_audit_exercised_the_interesting_paths(clean_dir, clean_audit):
    con = sqlite3.connect(str(clean_dir / "study.sqlite"))
    n_requests = con.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
    n_cont = con.execute("SELECT COUNT(*) FROM requests WHERE request_index > 0").fetchone()[0]
    con.close()
    d = {k: v["details"] for k, v in clean_audit["checks"].items()}
    assert d["hidden_state_canaries"]["payloads_scanned"] == n_requests
    assert d["decision_isolation"]["requests_checked"] == n_requests
    assert d["decision_isolation"]["continuation_requests"] == n_cont > 0  # same-decision tool chains exist
    assert d["history_budget"]["requests_with_truncated_history"] > 0  # old history really left the window
    assert d["history_budget"]["max_history_tokens_used"] <= HISTORY_BUDGET
    assert d["environment_and_archive"]["archive_records_recomputed"] == 12
    assert d["environment_and_archive"]["env_events_resimulated"] == 36
    assert d["branch_isolation"]["branches_checked"] == 180
    assert d["label_isolation"]["evaluation_requests_checked"] > 0


def test_cli_audit_exit_code(clean_dir, capsys):
    from dungeon_gourmet.cli import main

    assert main(["audit", "--study-dir", str(clean_dir)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


# --------------------------------------------------------------------------- corruptions


def _exploration_requests(s, run_id):
    return s.q("SELECT logical_id, decision_index, request_index FROM requests WHERE run_id=? "
               "ORDER BY decision_index, request_index", (run_id,))


def test_reasoning_from_previous_decision_fails_isolation(copy_dir):
    s = Surgery(copy_dir)
    reqs = _exploration_requests(s, "smoke-s7-self_organized")
    old = next(lid for lid, d, k in reqs if d == 0)
    old_reasoning = next(it for it in s.result(old)["output_items"] if it["type"] == "reasoning")
    # (a) a new decision's first request replays an old reasoning item
    start = next(lid for lid, d, k in reqs if d == 3 and k == 0)
    p = s.payload(start)
    p["input_items"].append(old_reasoning)
    s.set_payload(start, p)
    # (b) a same-decision continuation has its reasoning swapped for an old one
    cont = next(lid for lid, d, k in reqs if k == 1)
    p = s.payload(cont)
    idx = next(i for i, it in enumerate(p["input_items"]) if it.get("type") == "reasoning")
    p["input_items"][idx] = old_reasoning
    s.set_payload(cont, p)
    s.close()
    rep = audit_study(copy_dir)
    assert not rep["ok"] and not rep["checks"]["decision_isolation"]["ok"]
    kinds = _violation_kinds(rep, "decision_isolation")
    assert {"continuation_at_decision_start", "foreign_continuation_item", "continuation_mismatch"} <= kinds
    first = rep["checks"]["decision_isolation"]["details"]["first_violations"]
    assert any(v.get("origins") == [old] or v.get("origin") == old for v in first)


def _variety_id(s):
    for (po,) in s.q("SELECT private_outcome FROM tool_events WHERE tool_name='inspect' AND ok=1"):
        ids = json.loads(po)["inspected_variety_ids"]
        if ids:
            return ids[0]
    raise AssertionError("no inspected variety")


def test_hidden_variety_id_in_payload_fails_canary_check(copy_dir):
    s = Surgery(copy_dir)
    vid = _variety_id(s)
    lid = _exploration_requests(s, "smoke-s7-no_memory")[4][0]
    p = s.payload(lid)
    msg = _current_msg(p)
    msg["content"][0]["text"] += f"\n(item class source {vid})"
    s.set_payload(lid, p)
    s.close()
    rep = audit_study(copy_dir)
    chk = rep["checks"]["hidden_state_canaries"]
    assert not chk["ok"]
    assert {"logical_id": lid, "canary": vid, "kind": "canary_in_payload"} in chk["details"]["first_violations"]


@pytest.mark.parametrize("agent_wrote_it_first", [False, True])
def test_status_word_in_environment_text_is_a_leak_even_if_the_agent_wrote_it(copy_dir, agent_wrote_it_first):
    """The rendered observation is environment-authored: a hidden status word there
    is a leak, and the agent having used the same word earlier no longer masks it
    (the agent-authored allowance applies only to agent-authored spans)."""
    s = Surgery(copy_dir)
    reqs = _exploration_requests(s, "smoke-s7-raw_archive")
    early, late = reqs[0][0], reqs[5][0]
    if agent_wrote_it_first:
        r = s.result(early)
        r["visible_text"] = "I suspect the berry got overheated."
        s.set_result(early, r)
    p = s.payload(late)
    _current_msg(p)["content"][0]["text"] += "\noverheated"
    s.set_payload(late, p)
    s.close()
    chk = audit_study(copy_dir)["checks"]["hidden_state_canaries"]
    assert not chk["ok"]
    assert {"kind": "canary_in_payload", "logical_id": late, "canary": "overheated"} in chk["details"]["first_violations"]


def test_label_in_evaluation_payload_fails_label_isolation(copy_dir):
    s = Surgery(copy_dir)
    lid = s.q("SELECT logical_id FROM requests WHERE phase='evaluation' ORDER BY logical_id LIMIT 1")[0][0]
    p = s.payload(lid)
    _current_msg(p)["content"][0]["text"] += '\n{"label_harmful": true}'
    s.set_payload(lid, p)
    s.close()
    rep = audit_study(copy_dir)
    assert not rep["checks"]["label_isolation"]["ok"]
    assert "label_or_score_string_in_payload" in _violation_kinds(rep, "label_isolation")


def test_extra_history_block_fails_history_budget(copy_dir):
    s = Surgery(copy_dir)
    reqs = _exploration_requests(s, "smoke-s7-self_organized")
    lid = reqs[-1][0]
    p = s.payload(lid)
    hist_msg = p["input_items"][1]
    assert hist_msg["content"][0]["text"].startswith("Earlier in this run")
    hist_msg["content"][0]["text"] += "\n\n[step 1]\n> inspect({\"item_id\":\"r0a\"})\nan old block kept beyond the window"
    s.set_payload(lid, p)
    s.close()
    rep = audit_study(copy_dir)
    assert not rep["checks"]["history_budget"]["ok"]
    assert "visible_history_differs_from_selection_rule" in _violation_kinds(rep, "history_budget")


def test_tampered_attempt_cost_fails_ledger(copy_dir):
    s = Surgery(copy_dir)
    aid = s.q("SELECT attempt_id FROM attempts WHERE cost_status='reconciled' ORDER BY started_at LIMIT 1")[0][0]
    s.con.execute("UPDATE attempts SET cost_nanousd = cost_nanousd + 1 WHERE attempt_id=?", (aid,))
    s.close()
    rep = audit_study(copy_dir)
    chk = rep["checks"]["ledger"]
    assert not chk["ok"]
    v = chk["details"]["first_violations"][0]
    assert v["kind"] == "reconciled_cost_mismatch" and v["attempt_id"] == aid and v["stored"] == v["expected"] + 1
    # every other check is unaffected by a pure ledger edit
    assert all(c["ok"] for n, c in rep["checks"].items() if n != "ledger")


def test_agent_prose_in_raw_archive_record_fails(copy_dir):
    s = Surgery(copy_dir)
    run = "smoke-s7-raw_archive"
    seq, snap_hash = s.q("SELECT seq, snapshot_hash FROM snapshots WHERE run_id=? ORDER BY seq DESC LIMIT 1", (run,))[0]
    snap = s.blob_json(snap_hash)
    manifest = dict(snap["memory"]["manifest"])
    path = sorted(manifest)[3]
    text = s.q("SELECT data FROM blobs WHERE hash=?", (manifest[path],))[0][0].decode("utf-8")
    forged = (text + "note: remember to roast the berry first\n").encode("utf-8")
    digest = sha256_hex(forged)
    s.con.execute("INSERT OR IGNORE INTO blobs(hash, data) VALUES (?, ?)", (digest, forged))
    manifest[path] = digest
    ref = MemorySnapshotRef.make("archive", manifest)  # self-consistent forged version
    snap["memory"] = ref.model_dump(mode="json")
    s.con.execute("UPDATE snapshots SET snapshot_hash=? WHERE run_id=? AND seq=?", (s.put_json(snap), run, seq))
    s.close()
    rep = audit_study(copy_dir)
    chk = rep["checks"]["environment_and_archive"]
    assert not chk["ok"]
    v = [x for x in chk["details"]["first_violations"] if x["kind"] == "archive_records_differ"]
    assert v and v[0]["changed"] == [path] and not v[0]["extra"] and not v[0]["missing"]


def test_write_in_evaluation_branch_fails_memory_permissions(copy_dir):
    s = Surgery(copy_dir)
    seq = s.q("SELECT seq FROM tool_events WHERE run_id LIKE 'eval/%self_organized%' ORDER BY seq LIMIT 1")[0][0]
    s.con.execute("UPDATE tool_events SET tool_name='files_write', ok=1, is_env_action=0 WHERE seq=?", (seq,))
    s.close()
    rep = audit_study(copy_dir)
    assert not rep["checks"]["memory_permissions"]["ok"]
    assert "successful_write_in_read_only_run" in _violation_kinds(rep, "memory_permissions")
    # the forged event no longer matches the response's own tool call
    assert "event_not_a_response_tool_call" in _violation_kinds(rep, "request_provenance")


# --------------------------------------------------------------------------- canary authorship (agent spans)


class _SaysOverheated:
    """Heuristic mock explorer whose own text and notes use a hidden status word."""

    def __init__(self):
        self.inner = HeuristicPolicy(seed=0)

    def __call__(self, request):
        turn = self.inner(request)
        if any(t.get("name") == "submit_prediction" for t in request.tools):
            return turn
        calls = [(n, dict(a, content=a["content"] + " Maybe overheated?") if n == "files_write" else a)
                 for n, a in turn.tool_calls]
        return MockTurn(tool_calls=calls, text="Could this be overheated?")


@pytest.fixture(scope="module")
def agent_word_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("audit_agent_word")
    cfg = small_config(seeds=(7,), horizon=8, checkpoints=(8,), context={"history_text_tokens": HISTORY_BUDGET})
    study = make_smoke_study(d, cfg, adapter=MockAdapter(_SaysOverheated()))
    study.close()
    return d


def test_agent_authored_word_is_allowed_only_in_agent_spans(agent_word_dir, tmp_path):
    clean = audit_study(agent_word_dir)
    failed = {k: v["details"] for k, v in clean["checks"].items() if not v["ok"]}
    assert clean["ok"] and not failed, failed
    # the agent's own "overheated" reaches later payloads through history blocks and workspace reads
    assert clean["checks"]["hidden_state_canaries"]["details"]["agent_authored_occurrences"] >= 1
    d = tmp_path / "leak"
    shutil.copytree(agent_word_dir, d)
    s = Surgery(d)
    late = _exploration_requests(s, "smoke-s7-self_organized")[-1][0]
    p = s.payload(late)
    _current_msg(p)["content"][0]["text"] += "\n(the berry is overheated)"
    s.set_payload(late, p)
    s.close()
    chk = audit_study(d)["checks"]["hidden_state_canaries"]
    assert not chk["ok"]
    assert {"kind": "canary_in_payload", "logical_id": late, "canary": "overheated"} in chk["details"]["first_violations"]


# --------------------------------------------------------------------------- prediction records


def test_forged_or_missing_prediction_records_fail(copy_dir):
    s = Surgery(copy_dir)
    rows = s.q("SELECT key, data FROM records WHERE kind='prediction' AND key LIKE 'eval/%' ORDER BY key")
    predicted = [(k, json.loads(v)) for k, v in rows if json.loads(v)["status"] == "predicted"]
    # (a) flip the answer and its scores consistently: only re-derivation from the tool event catches it
    key_a, rec = predicted[0]
    flipped = not rec["prediction"]["harmful"]
    rec["prediction"]["harmful"] = flipped
    rec["score_submitted_harmful"] = flipped
    rec["score_primary_correct"] = flipped == rec["score_label_harmful"]
    s.con.execute("UPDATE records SET data=? WHERE kind='prediction' AND key=?", (canonical_json(rec), key_a))
    # (b) a finished branch whose record was never written
    key_b = predicted[1][0]
    s.con.execute("DELETE FROM records WHERE kind='prediction' AND key=?", (key_b,))
    # (c) a record claiming a different terminal status than its branch
    key_c, rec_c = predicted[2]
    rec_c["status"] = "abstained"
    s.con.execute("UPDATE records SET data=? WHERE kind='prediction' AND key=?", (canonical_json(rec_c), key_c))
    s.close()
    rep = audit_study(copy_dir)
    chk = rep["checks"]["prediction_records"]
    assert not chk["ok"]
    kinds = _violation_kinds(rep, "prediction_records")
    assert {"record_prediction_differs_from_submission", "record_score_differs_from_rederived",
            "finished_branch_without_record", "record_status_differs_from_branch"} <= kinds
    first = chk["details"]["first_violations"]
    assert any(v.get("key") == key_a and v["kind"] == "record_score_differs_from_rederived"
               and "primary_correct" in v["fields"] for v in first)
    assert {"kind": "finished_branch_without_record", "run_id": key_b, "status": "predicted"} in \
        [{k: v.get(k) for k in ("kind", "run_id", "status")} for v in first]


def test_clean_prediction_records_are_rederived(clean_audit):
    d = clean_audit["checks"]["prediction_records"]["details"]
    assert d["records_checked"] == 30 * 7 and d["final_records_rederived"] == 30 * 7
    assert d["branch_runs_checked"] == 30 * 7


# --------------------------------------------------------------------------- workspace replay


def test_workspace_file_without_agent_write_fails(copy_dir):
    run = "smoke-s7-self_organized"
    s = Surgery(copy_dir)
    writes = s.q("SELECT seq, memory_version_after FROM tool_events WHERE run_id=? AND tool_name='files_write' "
                 "AND ok=1 ORDER BY seq", (run,))
    assert writes, "the mock explorer writes notes"
    seq, version = writes[0]
    kind, manifest = s.q("SELECT kind, manifest FROM memory_versions WHERE version=?", (version,))[0]
    secret = b"hidden channel: not written by the agent\n"
    digest = sha256_hex(secret)
    s.con.execute("INSERT OR IGNORE INTO blobs(hash, data) VALUES (?, ?)", (digest, secret))
    forged = {**json.loads(manifest), "zz_planted.txt": digest}
    ref = MemorySnapshotRef.make("workspace", forged)  # self-consistent forged version
    s.con.execute("INSERT OR IGNORE INTO memory_versions(version, kind, manifest) VALUES (?,?,?)",
                  (ref.version, "workspace", canonical_json(ref.manifest)))
    # (a) the write event piggybacks an extra file on its version pointer
    s.con.execute("UPDATE tool_events SET memory_version_after=? WHERE seq=?", (ref.version, seq))
    # (b) an intermediate snapshot (no checkpoint points at it) gains the planted file
    cp_hashes = {h for (h,) in s.q("SELECT snapshot_hash FROM checkpoints")}
    snaps = [(q, h) for q, h in s.q("SELECT seq, snapshot_hash FROM snapshots WHERE run_id=? ORDER BY seq", (run,))
             if h not in cp_hashes]
    snap_seq, snap_hash = snaps[len(snaps) // 2]
    snap = s.blob_json(snap_hash)
    planted = {**snap["memory"]["manifest"], "zz_planted.txt": digest}
    snap["memory"] = MemorySnapshotRef.make("workspace", planted).model_dump(mode="json")
    s.con.execute("UPDATE snapshots SET snapshot_hash=? WHERE run_id=? AND seq=?", (s.put_json(snap), run, snap_seq))
    s.close()
    rep = audit_study(copy_dir)
    assert not rep["checks"]["memory_permissions"]["ok"]
    kinds = _violation_kinds(rep, "memory_permissions")
    assert {"event_version_after_not_replayed", "workspace_file_without_agent_write"} <= kinds
    planted_v = [v for v in rep["checks"]["memory_permissions"]["details"]["first_violations"]
                 if v["kind"] == "workspace_file_without_agent_write"]
    assert planted_v and planted_v[0]["paths"] == ["zz_planted.txt"] and planted_v[0]["seq"] == snap_seq


def test_clean_workspace_replay_covered_writes(clean_audit):
    d = clean_audit["checks"]["memory_permissions"]["details"]
    assert d["workspace_writes_replayed"] > 0
    assert d["workspace_runs_replayed"] == 1 + 2 * 30  # exploration run + its evaluation branches
    assert d["workspace_checkpoints_compared"] == 3  # cp006, cp012, terminal


# --------------------------------------------------------------------------- ledger


def test_billed_attempt_relabelled_released_and_attempt_gaps_fail(copy_dir):
    s = Surgery(copy_dir)
    a1, lid1 = s.q("SELECT attempt_id, logical_id FROM attempts WHERE cost_status='reconciled' AND status='ok' "
                   "ORDER BY started_at LIMIT 1")[0]
    s.con.execute("UPDATE attempts SET cost_status='released', cost_nanousd=0 WHERE attempt_id=?", (a1,))
    a2, lid2 = s.q("SELECT attempt_id, logical_id FROM attempts ORDER BY started_at LIMIT 1 OFFSET 5")[0]
    s.con.execute("UPDATE attempts SET attempt_no=3 WHERE attempt_id=?", (a2,))
    s.close()
    rep = audit_study(copy_dir)
    chk = rep["checks"]["ledger"]
    assert not chk["ok"]
    first = chk["details"]["first_violations"]
    assert {"kind": "billed_attempt_not_charged", "attempt_id": a1, "status": "ok", "cost_status": "released"} in first
    assert {"kind": "attempt_numbers_not_contiguous", "logical_id": lid2, "attempt_no": 3, "expected": 1} in first


def test_restart_after_an_interrupted_attempt_is_allowed(copy_dir):
    s = Surgery(copy_dir)
    a = dict(zip(("attempt_id", "logical_id", "run_id", "payload_hash", "adapter", "started_at", "reserved_nanousd"),
                 s.q("SELECT attempt_id, logical_id, run_id, payload_hash, adapter, started_at, reserved_nanousd "
                     "FROM attempts ORDER BY started_at LIMIT 1 OFFSET 7")[0]))
    # an earlier physical attempt of the same logical request that a crash left in flight,
    # recovered as a possible charge ('unknown', kept at its reservation)
    s.con.execute(
        "INSERT INTO attempts(attempt_id, logical_id, run_id, attempt_no, payload_hash, adapter, started_at, ended_at, "
        "status, reserved_nanousd, cost_nanousd, cost_status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (a["attempt_id"] + "-crashed", a["logical_id"], a["run_id"], 1, a["payload_hash"], a["adapter"],
         a["started_at"] - 1.0, a["started_at"] - 0.5, "interrupted", a["reserved_nanousd"], a["reserved_nanousd"],
         "unknown"))
    s.close()
    chk = audit_study(copy_dir)["checks"]["ledger"]
    assert chk["ok"], chk["details"]
    assert chk["details"]["attempt_restarts"] == 1 and chk["details"]["attempts_unknown"] == 1


# --------------------------------------------------------------------------- stored banks and regenerability


def _perturbed_generator(monkeypatch):
    """Make the *current* code select different questions (as a changed generator would)."""
    original = Q.generate_question_bank

    def changed(*args, **kwargs):
        bank = original(*args, **kwargs)
        qs = tuple(q.model_copy(update={"question_id": "qx" + q.question_id[2:]}) for q in bank.questions)
        return bank.model_copy(update={"questions": qs, "bank_hash": "changed-" + bank.bank_hash[8:]})

    monkeypatch.setattr(Q, "generate_question_bank", changed)


def _set_manifest_code_hash(d, key, value):
    con = sqlite3.connect(str(d / "study.sqlite"))
    m = json.loads(con.execute("SELECT value FROM meta WHERE key='manifest'").fetchone()[0])
    m["code_hashes"][key] = value
    con.execute("UPDATE meta SET value=? WHERE key='manifest'", (json.dumps(m),))
    con.commit()
    con.close()


def test_study_from_an_older_question_generator_is_audited_against_its_stored_bank(copy_dir, monkeypatch):
    _perturbed_generator(monkeypatch)
    _set_manifest_code_hash(copy_dir, "src/evaluation", "older-generator")
    rep = audit_study(copy_dir)
    assert rep["checks"]["label_isolation"]["ok"], rep["checks"]["label_isolation"]["details"]
    assert rep["checks"]["label_isolation"]["details"]["evaluation_requests_checked"] > 0  # text checks still ran
    assert rep["checks"]["prediction_records"]["ok"]
    regen = rep["informational"]["code_regenerability"]
    assert regen["generator_code_unchanged"] is False and "src/evaluation" in regen["changed_code_hashes"]
    assert regen["banks_checked"] == 1 and regen["banks_regenerated_identically"] == 0
    assert regen["banks"]["7"]["regenerated_identically"] is False
    assert regen["banks"]["7"]["labels_rederived_equal"] == "30/30"


def test_unreproducible_bank_under_the_same_generator_code_still_fails(copy_dir, monkeypatch):
    _perturbed_generator(monkeypatch)  # manifest code hashes unchanged: same code must reproduce the bank
    rep = audit_study(copy_dir)
    assert not rep["checks"]["label_isolation"]["ok"]
    assert "stored_bank_not_reproducible" in _violation_kinds(rep, "label_isolation")
    assert "unknown_question_id" not in _violation_kinds(rep, "label_isolation")  # lookups use the stored bank
