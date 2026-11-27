"""Offline metrics, paired analysis, exports and report (plan 7.3, 7.4, 9, 10).

One module-scoped mock study (synthetic development artifact) is built once;
aggregation rules are additionally checked on hand-built records whose
expected values are derived by hand, not by calling the code under test.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from collections import Counter

import pytest

from dungeon_gourmet.analysis import metrics as M
from dungeon_gourmet.analysis.export import export_all, intervention_rows, snapshot_manifest_rows
from dungeon_gourmet.analysis.paired import contrasts, paired_differences, primary_checkpoint_for, seed_block_bootstrap
from dungeon_gourmet.analysis.report import BANNER, generate_report, plot_paired
from dungeon_gourmet.evaluation.eligibility import Annotations
from dungeon_gourmet.evaluation.questions import STRATA
from dungeon_gourmet.protocol import ANALYSIS_SPEC

from study_helpers import make_smoke_study, open_mock_study, small_config

CONDITIONS = ("self_organized", "raw_archive", "no_memory")


@pytest.fixture(scope="module")
def study_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("analysis_study")
    study = make_smoke_study(d, small_config(seeds=(7,), horizon=12, checkpoints=(6, 12)))
    study.close()
    return d


@pytest.fixture()
def db(study_dir):
    handle = M.open_study_db(study_dir)
    yield handle
    handle.close()


def _sql(study_dir, query, params=()):
    con = sqlite3.connect(str(study_dir / "study.sqlite"))
    try:
        return con.execute(query, params).fetchall()
    finally:
        con.close()


# --------------------------------------------------------------------------- run table


def test_run_table_counts_match_raw_events(study_dir, db):
    rows = {r["condition"]: r for r in M.run_table(db)}
    assert set(rows) == set(CONDITIONS)
    for cond, r in rows.items():
        rid = r["run_id"]
        assert r["status"] == "horizon" and r["env_steps"] == 12 and r["alive"] is True
        moves = _sql(study_dir, "SELECT COUNT(*) FROM tool_events WHERE run_id=? AND ok=1 AND tool_name='move'", (rid,))
        assert r["new_rooms_entered"] == moves[0][0] == r["final_room"]
        # toxin damage / harmful meals derived directly from private outcomes
        po = [json.loads(x[0]) for x in _sql(study_dir, "SELECT private_outcome FROM tool_events WHERE run_id=? "
                                                          "AND ok=1 AND tool_name='consume'", (rid,))]
        meals = [p for p in po if p["consumed_recipe"] is not None]
        assert r["total_toxin_damage"] == sum(p["intrinsic_damage"] for p in meals)
        assert r["harmful_consumptions"] == sum(1 for p in meals if p["intrinsic_damage"] > 0)
        sigs = [p["consumed_signature"] for p in meals]
        assert r["repeated_consumed_recipes"] == len(sigs) - len(set(sigs))
        assert r["rations_eaten"] == len(po) - len(meals)
        writes = _sql(study_dir, "SELECT COUNT(*) FROM tool_events WHERE run_id=? AND ok=1 AND tool_name='files_write'",
                      (rid,))[0][0]
        assert r["files_write_ok"] == writes
        assert sum(r["tool_calls"].values()) == _sql(study_dir, "SELECT COUNT(*) FROM tool_events WHERE run_id=?",
                                                     (rid,))[0][0]
    so, ra, nm = rows["self_organized"], rows["raw_archive"], rows["no_memory"]
    assert so["workspace_files"] > 0 and so["first_write_step"] is not None
    assert ra["archive_records"] == 12 and ra["workspace_files"] == 0 and ra["files_write_ok"] == 0
    assert nm["workspace_files"] == nm["archive_records"] == 0
    assert all(nm[f"{t}_ok"] == 0 for t in M.FILE_TOOL_NAMES)


def test_run_table_lists_scheduled_runs_that_never_started(tmp_path):
    study = open_mock_study(tmp_path)  # no trajectories run
    try:
        rows = M.run_table(study.db)
    finally:
        study.close()
    assert sorted(r["condition"] for r in rows) == sorted(CONDITIONS)
    assert all(r["status"] == "missing" and r["seed"] == 7 for r in rows)


# --------------------------------------------------------------------------- predictions


def test_prediction_table_matches_records_and_bank_labels(study_dir, db):
    rows = M.prediction_table(db)
    # 30 questions x (3 conditions x 2 checkpoints + no-experience)
    assert len(rows) == 30 * 7
    assert Counter(r["kind"] for r in rows) == {"checkpoint": 180, "no_experience": 30}
    bank = json.loads(_sql(study_dir, "SELECT data FROM records WHERE kind='question_bank' AND key='7'")[0][0])
    labels = {q["question_id"]: q["label"]["harmful"] for q in bank["questions"]}
    strata = {q["question_id"]: q["stratum"] for q in bank["questions"]}
    raw = {k: json.loads(d) for k, d in _sql(study_dir, "SELECT key, data FROM records WHERE kind='prediction'")}
    for r in rows:
        d = raw[r["branch_run_id"]]
        assert r["final"] and not r["missing"]
        assert r["stratum"] == strata[r["question_id"]] and r["stratum"] in STRATA
        submitted = d["prediction"]["harmful"] if d["status"] == "predicted" else None
        assert r["primary_correct"] == (submitted is not None and submitted == labels[r["question_id"]])
        assert r["abstained"] == (d["status"] == "abstained")
        assert r["cov_unsupported"] is not None


def test_accuracy_by_run_equals_manual_count(db):
    rows = M.prediction_table(db)
    for cp in (6, 12):
        got = {r["condition"]: r for r in M.accuracy_by_run(rows, cp)}
        assert set(got) == set(CONDITIONS)
        for cond in CONDITIONS:
            mine = [r for r in rows if r["kind"] == "checkpoint" and r["scheduled_step"] == cp and r["condition"] == cond]
            k = sum(1 for r in mine if r["primary_correct"])
            assert got[cond]["n_scored"] == 30 and got[cond]["n_correct"] == k
            assert got[cond]["accuracy"] == pytest.approx(k / 30)
            assert got[cond]["display"] == f"{k}/30 ({k / 30:.3f})"


def test_paused_record_is_missing_not_an_error(tmp_path):
    """A paused branch (record shape written by evaluation.runner on a pause) is excluded, not scored."""
    study = open_mock_study(tmp_path)
    try:
        meta = {"kind": "checkpoint", "parent_run_id": "smoke-s7-raw_archive", "seed": 7, "condition": "raw_archive",
                "checkpoint_id": "smoke-s7-raw_archive:cp012", "scheduled_step": 12, "actual_step": 12,
                "terminal_substitute": False, "parent_alive": True, "repeat": 0, "adapter": "mock", "bank_hash": "x"}
        study.db.put_record("prediction", "eval/smoke-s7-raw_archive/cp012/q0123456789/r0",
                            {**meta, "branch_run_id": "eval/smoke-s7-raw_archive/cp012/q0123456789/r0",
                             "status": "paused_infrastructure", "final": False, "status_detail": "timeout"})
        rows = M.prediction_table(study.db)
    finally:
        study.close()
    assert len(rows) == 1 and rows[0]["missing"] and rows[0]["primary_correct"] is None
    assert rows[0]["question_id"] == "q0123456789"
    acc = M.accuracy_by_run(rows, 12)
    assert acc[0]["n_scored"] == 0 and acc[0]["n_missing"] == 1
    assert acc[0]["accuracy"] is None and acc[0]["display"] == "NA (n=0)"


def test_prediction_records_missing_from_the_expected_grid_count_as_missing(study_dir, tmp_path):
    """A scheduled branch without a stored record (interrupted before the record
    was written, or never started) is a missing row, not a smaller denominator."""
    d = tmp_path / "copy"
    shutil.copytree(study_dir, d)
    con = sqlite3.connect(str(d / "study.sqlite"))
    keys = [k for (k,) in con.execute("SELECT key FROM records WHERE kind='prediction' "
                                     "AND key LIKE 'eval/smoke-s7-raw_archive/cp012/%' ORDER BY key LIMIT 3")]
    noexp = con.execute("SELECT key FROM records WHERE kind='prediction' AND key LIKE 'noexp/%' "
                        "ORDER BY key LIMIT 1").fetchone()[0]
    for k in keys + [noexp]:
        con.execute("DELETE FROM records WHERE kind='prediction' AND key=?", (k,))
    con.execute("DELETE FROM runs WHERE run_id=?", (keys[0],))  # this branch never started at all
    con.execute("DELETE FROM snapshots WHERE run_id=?", (keys[0],))
    # no_memory ended before step 12 (terminal snapshot at step 11) and was never evaluated there
    con.execute("DELETE FROM records WHERE kind='prediction' AND key LIKE 'eval/smoke-s7-no_memory/cp012/%'")
    con.execute("DELETE FROM checkpoints WHERE checkpoint_id='smoke-s7-no_memory:cp012'")
    con.execute("UPDATE checkpoints SET actual_step=11 WHERE checkpoint_id='smoke-s7-no_memory:terminal'")
    con.commit()
    con.close()
    db = M.open_study_db(d)
    try:
        rows = M.prediction_table(db)
    finally:
        db.close()
    assert len(rows) == 30 * 7  # the full scheduled grid, not just the stored records
    missing = {r["branch_run_id"]: r for r in rows if r["status"] == "no_record"}
    nm = [r for r in missing.values() if r["condition"] == "no_memory"]
    assert set(missing) - {r["branch_run_id"] for r in nm} == set(keys) | {noexp}
    assert all(r["missing"] and not r["final"] and not r["has_record"] and r["primary_correct"] is None
               and r["stratum"] in STRATA for r in missing.values())
    assert missing[keys[0]]["branch_status"] is None and "never started" in missing[keys[0]]["status_detail"]
    assert missing[keys[1]]["branch_status"] is not None and "branch run status" in missing[keys[1]]["status_detail"]
    # the terminal snapshot substitutes for the unreached checkpoint (and is marked as such)
    assert len(nm) == 30 and all(r["terminal_substitute"] and r["actual_step"] == 11 for r in nm)
    acc = {r["condition"]: r for r in M.accuracy_by_run(rows, 12)}
    assert (acc["raw_archive"]["n_scored"], acc["raw_archive"]["n_missing"]) == (27, 3)
    assert acc["no_memory"]["accuracy"] is None and acc["no_memory"]["n_missing"] == 30
    assert acc["self_organized"]["n_missing"] == 0
    out = contrasts(rows, primary_checkpoint=12, draws=200)
    (primary,) = [c for c in out if c["primary"]]
    assert primary["partial"] == [7]  # kept, but marked partial because of the missing branches
    vs_nm = [c for c in out if c["checkpoint"] == 12 and c["label"] == "self_organized - no_memory"][0]
    assert vs_nm["n_worlds"] == 0 and "30 infrastructure-missing" in vs_nm["excluded"][0]["reason"]
    (base,) = M.no_experience_baseline(rows)
    assert (base["n_scored"], base["n_missing"]) == (29, 1)


# --------------------------------------------------------------------------- hand-built aggregation


def _ann(qid, *, seen=False, new=False, prior=False, posterior=False):
    return Annotations(
        question_id=qid, upto_step=12, exact_outcome_seen=seen, recipe_constructed=seen, new_species=new,
        prior_identifiable=prior, posterior_identifiable=posterior or prior,
        experience_identified=(posterior or prior) and not prior, support_in_current_context=None,
        context_identifiable=None, first_evidence_step=None, last_evidence_step=None, supporting_event_ids=(),
        remaining_candidates=96, prior_candidates=96, remaining_predict_harmful=0, usable_evidence=0,
        ignored_evidence=0,
    ).model_dump(mode="json")


def _row(seed, cond, qid, *, correct=None, abstained=False, final=True, cp=12, stratum="basic", ann=None, repeat=0,
         actual_step=None, terminal=False):
    ann = ann if ann is not None else _ann(qid)  # ann=False: a record without annotations (older paused shape)
    flags = M.coverage_flags(ann) if ann else None
    r = {"kind": "checkpoint", "seed": seed, "condition": cond, "scheduled_step": cp,
         "actual_step": cp if actual_step is None else actual_step,
         "question_id": qid, "repeat": repeat, "stratum": stratum, "final": final, "abstained": abstained if final else None,
         "primary_correct": (bool(correct) and not abstained) if final else None, "annotations": ann or None,
         "terminal_substitute": terminal, "parent_alive": True}
    for k in ("observed", "supported_unseen", "supported_transfer", "unsupported", "prior_identifiable"):
        r[f"cov_{k}"] = flags[k] if flags else None
    return r


def test_abstention_counts_incorrect_and_missing_is_excluded():
    rows = [
        _row(1, "raw_archive", "q1", correct=True),
        _row(1, "raw_archive", "q2", abstained=True),
        _row(1, "raw_archive", "q3", final=False),  # infrastructure-missing
        _row(1, "raw_archive", "q4", correct=False),
    ]
    (acc,) = M.accuracy_by_run(rows, 12)
    assert (acc["n_scored"], acc["n_correct"], acc["n_missing"], acc["n_abstained"]) == (3, 1, 1, 1)
    assert acc["accuracy"] == pytest.approx(1 / 3)
    assert acc["display"] == "1/3 (0.333)"


def test_repeats_are_averaged_within_question_first():
    rows = [
        _row(1, "self_organized", "q1", correct=True, repeat=0),
        _row(1, "self_organized", "q1", correct=False, repeat=1),
        _row(1, "self_organized", "q2", correct=True),
    ]
    (acc,) = M.accuracy_by_run(rows, 12)
    assert acc["accuracy"] == pytest.approx(0.75)  # (0.5 + 1.0) / 2, not pooled 2/3
    assert acc["n_questions"] == 2 and acc["n_scored"] == 3


def test_empty_coverage_and_stratum_subsets_are_na_not_zero():
    rows = [
        _row(1, "no_memory", "q1", correct=True, ann=_ann("q1", seen=True), stratum="basic"),
        _row(1, "no_memory", "q2", correct=False, ann=_ann("q2"), stratum="basic"),
    ]
    cov = {c["subset"]: c for c in M.accuracy_by_coverage(rows, 12)}
    assert cov["observed"]["display"] == "1/1 (1.000)" and cov["observed"]["coverage"] == "1/2"
    assert cov["unsupported"]["display"] == "0/1 (0.000)" and cov["unsupported"]["accuracy"] == 0.0
    for name in ("supported_unseen", "supported_transfer", "prior_identifiable"):
        assert cov[name]["n_members"] == 0 and cov[name]["denominator"] == 2
        assert cov[name]["accuracy"] is None and cov[name]["display"] == "NA (n=0)"
    strata = {s["stratum"]: s for s in M.accuracy_by_stratum(rows, 12)}
    assert strata["basic"]["display"] == "1/2 (0.500)"
    assert strata["transfer"]["pooled_accuracy"] is None and strata["transfer"]["display"] == "NA (n=0)"


def test_coverage_keeps_paused_rows_without_annotations_as_missing():
    rows = [
        _row(1, "self_organized", "q1", correct=True, ann=_ann("q1", seen=True)),
        _row(1, "self_organized", "q2", final=False, ann=_ann("q2", seen=True)),  # paused, annotated record
        _row(1, "self_organized", "q3", final=False, ann=False),  # paused, older record without annotations
    ]
    cov = {c["subset"]: c for c in M.accuracy_by_coverage(rows, 12)}
    obs = cov["observed"]
    assert (obs["denominator"], obs["n_annotated"], obs["n_unannotated"]) == (3, 2, 1)
    assert (obs["n_members"], obs["n_scored"], obs["n_missing"]) == (2, 1, 1)
    assert obs["display"] == "1/1 (1.000)" and obs["coverage"] == "2/3 (+1 unannotated missing)"
    assert cov["unsupported"]["n_members"] == 0 and cov["unsupported"]["denominator"] == 3
    # a cell whose rows are all unannotated still reports its denominator (NA accuracy, not absent)
    only_paused = M.accuracy_by_coverage([_row(2, "no_memory", "q9", final=False, ann=False)], 12)
    assert {c["subset"] for c in only_paused} == {"observed", "supported_unseen", "supported_transfer",
                                                   "unsupported", "prior_identifiable"}
    assert all(c["denominator"] == 1 and c["n_unannotated"] == 1 and c["display"] == "NA (n=0)" for c in only_paused)


def test_no_experience_baseline_is_per_world():
    rows = [dict(_row(s, "no_experience", f"q{i}", correct=(i < k)), kind="no_experience", scheduled_step=0)
            for s, k in ((1, 1), (2, 2)) for i in range(4)]
    base = {b["seed"]: b for b in M.no_experience_baseline(rows)}
    assert base[1]["accuracy"] == 0.25 and base[2]["accuracy"] == 0.5
    assert M.accuracy_by_run(rows, 0) == []  # not part of the checkpoint comparison


# --------------------------------------------------------------------------- paired analysis


def test_paired_differences_excludes_unpaired_seeds_with_reasons():
    run_acc = [
        {"seed": 1, "condition": "self_organized", "accuracy": 0.6, "n_missing": 0},
        {"seed": 1, "condition": "raw_archive", "accuracy": 0.5, "n_missing": 0},
        {"seed": 2, "condition": "self_organized", "accuracy": 0.7, "n_missing": 0},  # raw_archive absent
        {"seed": 3, "condition": "self_organized", "accuracy": 0.4, "n_missing": 2},
        {"seed": 3, "condition": "raw_archive", "accuracy": None, "n_missing": 30},  # all infrastructure-missing
        {"seed": 4, "condition": "self_organized", "accuracy": 0.2, "n_missing": 1},
        {"seed": 4, "condition": "raw_archive", "accuracy": 0.3, "n_missing": 0},
    ]
    pd = paired_differences(run_acc, "self_organized", "raw_archive")
    assert [p[0] for p in pd] == [1, 4]
    assert pd[0][3] == pytest.approx(0.1) and pd[1][3] == pytest.approx(-0.1)
    excluded = {e["seed"]: e["reason"] for e in pd.excluded}
    assert set(excluded) == {2, 3}
    assert "raw_archive: no run-level row" in excluded[2]
    assert "no scored predictions" in excluded[3] and "30 infrastructure-missing" in excluded[3]
    assert pd.partial == [4]
    with pytest.raises(ValueError):
        paired_differences(run_acc + [run_acc[0]], "self_organized", "raw_archive")


def test_bootstrap_is_deterministic_and_resamples_worlds():
    diffs = [0.1, -0.2, 0.05, 0.3, 0.0, 0.15, -0.05, 0.2, 0.1, -0.1]
    a = seed_block_bootstrap(diffs)
    b = seed_block_bootstrap([(i, 0, 0, d) for i, d in enumerate(diffs)])  # tuples == floats
    assert a == b
    assert a["n_worlds"] == 10 and a["draws"] == ANALYSIS_SPEC["bootstrap_draws"]
    assert a["mean"] == pytest.approx(sum(diffs) / 10) and a["median"] == pytest.approx(0.075)
    assert a["ci_low"] < a["mean"] < a["ci_high"]
    assert seed_block_bootstrap(diffs, seed=1) != a  # the RNG seed matters; nothing hidden
    # all worlds equal -> zero-width interval at that value
    same = seed_block_bootstrap([0.25] * 6, draws=500)
    assert same["ci_low"] == same["ci_high"] == pytest.approx(0.25)
    # two worlds {0, 1}: resampled means take 0, 0.5, 1 with prob 1/4, 1/2, 1/4
    two = seed_block_bootstrap([0.0, 1.0], draws=4000)
    assert two["ci_low"] == 0.0 and two["ci_high"] == 1.0 and two["mean"] == 0.5
    one = seed_block_bootstrap([0.3])
    assert one["mean"] == 0.3 and one["ci_low"] is None and one["ci_high"] is None
    none = seed_block_bootstrap([])
    assert none["mean"] is None and none["n_worlds"] == 0


def test_contrasts_weight_worlds_not_questions():
    rows = []
    # world 1: 30 questions; self_organized 30/30, raw_archive 0/30  -> diff +1
    for i in range(30):
        rows.append(_row(1, "self_organized", f"a{i}", correct=True))
        rows.append(_row(1, "raw_archive", f"a{i}", correct=False))
    # world 2: 2 questions; self_organized 0/2, raw_archive 2/2 -> diff -1
    for i in range(2):
        rows.append(_row(2, "self_organized", f"b{i}", correct=False))
        rows.append(_row(2, "raw_archive", f"b{i}", correct=True))
    rows.append(_row(1, "self_organized", "a0", correct=True, cp=6))
    out = contrasts(rows, primary_checkpoint=12, draws=2000)
    primary = [c for c in out if c["primary"]]
    assert len(primary) == 1 and primary[0]["label"] == "self_organized - raw_archive"
    assert primary[0]["checkpoint"] == 12 and primary[0]["n_worlds"] == 2
    # world-level mean of (+1, -1) is 0; pooling questions would give 30/32 - 2/32
    assert primary[0]["bootstrap"]["mean"] == pytest.approx(0.0)
    labels = {(c["label"], c["checkpoint"]) for c in out}
    assert ("self_organized - no_memory", 12) in labels and ("raw_archive - no_memory", 12) in labels
    cp6 = [c for c in out if c["checkpoint"] == 6 and c["label"] == "self_organized - raw_archive"][0]
    assert not cp6["primary"] and cp6["n_worlds"] == 0 and cp6["excluded"]


def test_contrasts_list_every_scheduled_world_with_its_run_status():
    rows = []
    for i in range(4):
        rows.append(_row(1, "self_organized", f"a{i}", correct=True))
        rows.append(_row(1, "raw_archive", f"a{i}", correct=i < 2))
        rows.append(_row(2, "self_organized", f"b{i}", correct=True))  # raw_archive paused before step 12
    run_rows = [
        {"run_id": "main-s1-self_organized", "seed": 1, "condition": "self_organized", "status": "horizon", "env_steps": 12},
        {"run_id": "main-s1-raw_archive", "seed": 1, "condition": "raw_archive", "status": "horizon", "env_steps": 12},
        {"run_id": "main-s2-self_organized", "seed": 2, "condition": "self_organized", "status": "horizon", "env_steps": 12},
        {"run_id": "main-s2-raw_archive", "seed": 2, "condition": "raw_archive", "status": "paused_infrastructure",
         "env_steps": 7, "status_detail": "timeout"},
        {"run_id": "main-s3-self_organized", "seed": 3, "condition": "self_organized", "status": "missing"},
        {"run_id": "main-s3-raw_archive", "seed": 3, "condition": "raw_archive", "status": "missing"},
    ]
    out = contrasts(rows, primary_checkpoint=12, draws=200, expected_seeds=[1, 2, 3], run_rows=run_rows)
    (c,) = [c for c in out if c["primary"]]
    assert [p["seed"] for p in c["pairs"]] == [1] and c["n_worlds"] == 1 and c["n_expected_worlds"] == 3
    excluded = {e["seed"]: e["reason"] for e in c["excluded"]}
    assert set(excluded) == {2, 3}  # world 3 has no rows at all and must not vanish
    assert "raw_archive: no run-level row (run main-s2-raw_archive status paused_infrastructure at env step 7; " \
           "checkpoint 12 not reached: timeout)" in excluded[2]
    assert "self_organized: no run-level row (scheduled run main-s3-self_organized never started)" in excluded[3]
    pd = paired_differences(M.accuracy_by_run(rows, 12), "self_organized", "raw_archive", expected_seeds=[1, 2, 3])
    assert [e["seed"] for e in pd.excluded] == [2, 3]


def test_paired_results_mark_terminal_substitute_evaluations(tmp_path):
    rows = []
    for i in range(3):
        rows.append(_row(1, "self_organized", f"a{i}", correct=True))
        rows.append(_row(1, "raw_archive", f"a{i}", correct=False))
        rows.append(_row(2, "self_organized", f"b{i}", correct=True))
        rows.append(_row(2, "raw_archive", f"b{i}", correct=True, actual_step=9, terminal=True))  # died at step 9
    (c,) = [c for c in contrasts(rows, primary_checkpoint=12, draws=200) if c["primary"]]
    by_seed = {p["seed"]: p for p in c["pairs"]}
    assert by_seed[1]["terminal_substitute"] is False and by_seed[1]["b_actual_step"] == 12
    assert by_seed[2]["terminal_substitute"] is True
    assert (by_seed[2]["a_terminal_substitute"], by_seed[2]["b_terminal_substitute"]) == (False, True)
    assert (by_seed[2]["a_actual_step"], by_seed[2]["b_actual_step"]) == (12, 9)
    assert c["terminal_substitute_seeds"] == [2]
    assert plot_paired(c, tmp_path / "paired.png", synthetic=True).stat().st_size > 1000


def test_primary_checkpoint_for_pilot_and_main():
    cfg = small_config(checkpoints=(6, 12))
    man = {"study_kind": "smoke", "config": {"config": cfg.model_dump(mode="json")}}
    both = [{"kind": "checkpoint", "scheduled_step": 6}, {"kind": "checkpoint", "scheduled_step": 12}]
    assert primary_checkpoint_for(man, both) == 12  # configured primary is evaluated
    man["config"]["config"]["study"]["primary_checkpoint"] = 200
    assert primary_checkpoint_for(man, both) == 12  # pilot: last evaluated checkpoint stands in
    man["study_kind"] = "main"
    assert primary_checkpoint_for(man, both) == 200  # main: always the frozen primary checkpoint


# --------------------------------------------------------------------------- spend


def test_spend_summary_matches_ledger(db):
    s = M.spend_summary(db)
    st = db.ledger_status()
    assert s["synthetic"] is True and s["price_model"] == "mock"
    assert s["reconciled_nanousd"] == st["reconciled_nanousd"] and s["attempts"] == st["attempts"]
    n_requests = len(db._q("SELECT 1 FROM requests"))
    assert s["logical_requests_attempted"] == n_requests and s["retries"] == s["attempts"] - n_requests == 0
    assert sum(v["attempts"] for v in s["by_phase"].values()) == s["attempts"]


def test_prediction_timing_fields_kept_and_resumed_branches_excluded_from_latency(study_dir, db):
    rows = M.prediction_table(db)
    raw = {k: json.loads(v) for k, v in _sql(study_dir, "SELECT key, data FROM records WHERE kind='prediction'")}
    for r in rows:
        d = raw[r["branch_run_id"]]
        assert (r["resumed_after_pause"], r["wall_s"], r["provider_latency_s"]) == (
            d["resumed_after_pause"], d["wall_s"], d["provider_latency_s"])
        assert r["resumed_after_pause"] is False and r["wall_s"] is not None
    base = dict(kind="checkpoint", condition="raw_archive", scheduled_step=12, final=True, model_requests=1,
                input_tokens=10, output_tokens=2, tool_calls_total=1)
    hand = [dict(base, latency_s=2.0, wall_s=2.5, provider_latency_s=1.0, resumed_after_pause=False),
            dict(base, latency_s=100.0, wall_s=900.0, provider_latency_s=50.0, resumed_after_pause=True)]
    (dist,) = M.prediction_distributions(hand)
    assert (dist["n_final"], dist["n_resumed_excluded"]) == (2, 1)
    assert dist["latency_s"]["n"] == 1 and dist["latency_s"]["max"] == 2.0
    assert dist["wall_s"]["max"] == 2.5 and dist["provider_latency_s"]["max"] == 1.0
    assert dist["model_requests"]["n"] == 2  # counts still use every final branch


def test_snapshot_and_intervention_exports_carry_the_synthetic_label(db, tmp_path):
    snaps = snapshot_manifest_rows(db)
    assert snaps and all(r["synthetic"] is True for r in snaps)
    study = open_mock_study(tmp_path)
    try:
        study.db.put_record("intervention", "iv/a", {"kind": "intervention_prediction", "variant": "untouched"})
        study.db.put_record("intervention", "iv/b", {"kind": "intervention_action", "synthetic": True})
        rows = {r["key"]: r for r in intervention_rows(study.db)}
    finally:
        study.close()
    assert rows["iv/a"]["synthetic"] is True and rows["iv/b"]["synthetic"] is True


# --------------------------------------------------------------------------- exports and report


def test_exports_have_no_payload_text_or_encrypted_reasoning(study_dir):
    out = export_all(study_dir)
    exp = study_dir / "exports"
    for name in ("requests.jsonl", "events.jsonl", "runs.csv", "predictions.csv", "memory_operations.csv",
                 "interventions.csv", "snapshot_manifests.jsonl"):
        assert (exp / name).exists(), name
    req_text = (exp / "requests.jsonl").read_text(encoding="utf-8")
    assert "encrypted_content" not in req_text and "mock-enc-" not in req_text
    assert "Explore this dungeon" not in req_text  # no payload text
    lines = [json.loads(x) for x in req_text.splitlines()]
    assert len(lines) == out["counts"]["requests.jsonl"] == _sql(study_dir, "SELECT COUNT(*) FROM requests")[0][0]
    assert all(len(x["attempts"]) >= 1 and x["synthetic"] is True for x in lines)
    # hidden variety ids appear only under the researcher-only 'private' key
    for line in (exp / "events.jsonl").read_text(encoding="utf-8").splitlines():
        ev = json.loads(line)
        public = json.dumps(ev["public"])
        assert '"v0' not in public and '"v1' not in public
        if ev["private"] and ev["private"]["inspected_variety_ids"]:
            assert ev["private"]["inspected_variety_ids"][0].startswith("v")
    assert (exp / "interventions.csv").read_text(encoding="utf-8").strip().startswith("key,run_id,kind,target_id")
    assert len((exp / "interventions.csv").read_text(encoding="utf-8").strip().splitlines()) == 1  # header only
    snaps = [json.loads(x) for x in (exp / "snapshot_manifests.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(snaps) == 9 and {s["memory_kind"] for s in snaps} == {"workspace", "archive", "none"}
    assert all(s["synthetic"] is True for s in snaps)
    header = (exp / "predictions.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"resumed_after_pause", "wall_s", "provider_latency_s", "has_record", "synthetic"} <= set(header)


def test_report_on_mock_study(study_dir):
    path = generate_report(study_dir)
    text = path.read_text(encoding="utf-8")
    assert BANNER in text.splitlines()[2]  # prominent: directly under the title
    for section in ("## Methods summary", "## Run status", "## Gameplay", "## Fixed-bank prediction accuracy",
                    "## Exposure and evidence coverage", "## No-experience baseline", "## Paired analysis",
                    "## Memory usage", "## Intervention audit status", "## Costs and timing",
                    "## Failures, pauses and missing data", "## Data audit", "## Limitations"):
        assert section in text, section
    assert "self_organized - raw_archive **(primary)**" in text
    assert "terminal-substitute seeds" in text and "raw_archive terminal substitute" in text
    assert "NA (fewer than 2 worlds)" in text  # one world: no interval, never a fake one
    assert "none: no intervention manifest" in text
    assert "Overall: **PASS**" in text
    assert "synthetic accounting" in text
    figs = study_dir / "figures"
    for name in ("gameplay.png", "accuracy_by_checkpoint.png", "paired_self_organized_vs_raw_archive_cp012.png"):
        assert (figs / name).stat().st_size > 1000
    assert generate_report(study_dir).read_text(encoding="utf-8") == text  # regenerates identically


def test_report_on_study_without_runs_or_predictions(tmp_path):
    study = open_mock_study(tmp_path)
    study.close()
    text = generate_report(tmp_path).read_text(encoding="utf-8")
    assert BANNER in text
    assert "No checkpoint predictions are recorded in this study: accuracy is NA (n=0)." in text
    assert "none: no intervention manifest" in text
    status = text.split("## Run status")[1].split("## Gameplay")[0]
    assert status.count("| smoke-s7-") == 3 and status.count("| missing |") == 3
    paired = text.split("## Paired analysis")[1].split("## Numerical predictions")[0]
    assert "7: self_organized: no run-level row (scheduled run smoke-s7-self_organized never started)" in paired
    assert (tmp_path / "exports" / "interventions.csv").exists()


def test_intervention_manifest_audit_counts(tmp_path):
    study = open_mock_study(tmp_path)
    try:
        (tmp_path / "intervention_manifest.json").write_text(json.dumps({"targets": [
            {"target_id": "t1", "audit_status": "audited"},
            {"target_id": "t2", "audit_status": "unaudited"},
            {"target_id": "t3", "audit": {"status": "rejected"}},
            {"target_id": "t4"},
        ]}), encoding="utf-8")
        s = M.interventions_summary(study.db, tmp_path)
    finally:
        study.close()
    assert s["audit_status_counts"] == {"audited": 1, "rejected": 1, "unaudited": 2}
    text = generate_report(tmp_path, run_audit=False).read_text(encoding="utf-8")
    assert "Unaudited semantic edits remain explicitly outside" in text
