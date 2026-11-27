"""The shareable result bundle reproduces the database analysis and leaks no private material."""

from __future__ import annotations

import gzip
import json

import pytest

from dungeon_gourmet.agent import prompts
from dungeon_gourmet.analysis import metrics as M
from dungeon_gourmet.analysis.bundle import (
    Scrubber,
    SensitiveContentError,
    build_bundle,
    hash_id,
    verify_checksums,
)
from dungeon_gourmet.analysis.paired import contrasts
from dungeon_gourmet.analysis.paper import Bundle, accuracy_rows, cold_contrasts, predeclared_contrasts

from study_helpers import make_smoke_study, small_config


@pytest.fixture(scope="module")
def bundled(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bundle")
    study_dir = tmp / "study"
    cfg = small_config(seeds=(7, 11), horizon=12, checkpoints=(6, 12))
    study = make_smoke_study(study_dir, cfg)
    secrets = []  # private strings that must never reach the bundle
    for r in study.db._q("SELECT result_blob FROM requests WHERE result_blob IS NOT NULL"):
        res = study.db.get_json(r["result_blob"])
        for it in res.get("output_items") or []:
            if it.get("encrypted_content"):
                secrets.append(it["encrypted_content"])
    db_preds = M.prediction_table(study.db)
    db_runs = M.run_table(study.db)
    manifest = M.load_manifest(study.db)
    study.close()
    info = build_bundle(study_dir, tmp / "out", label="t")
    return {"dir": tmp / "out", "info": info, "db_preds": db_preds, "db_runs": db_runs, "manifest": manifest,
            "secrets": secrets}


def test_contrasts_from_bundle_equal_database_contrasts(bundled):
    b = Bundle(bundled["dir"])
    from_bundle = predeclared_contrasts(b)
    cps = M.checkpoint_steps(bundled["db_preds"])
    from_db = contrasts(bundled["db_preds"], primary_checkpoint=max(cps), checkpoints=cps,
                        expected_seeds=M.scheduled_seeds(bundled["manifest"]),
                        run_rows=[r for r in bundled["db_runs"] if r["kind"] == "smoke"])
    assert len(from_bundle) == len(from_db) > 0
    for x, y in zip(from_bundle, from_db):
        assert (x["a"], x["b"], x["checkpoint"]) == (y["a"], y["b"], y["checkpoint"])
        assert x["bootstrap"] == y["bootstrap"]
        assert [p["diff"] for p in x["pairs"]] == [p["diff"] for p in y["pairs"]]
        assert x["excluded"] == y["excluded"]


def test_accuracy_counts_match_database_rows(bundled):
    b = Bundle(bundled["dir"])
    acc = accuracy_rows(b.preds)
    for r in acc:
        rows = [p for p in bundled["db_preds"] if p["kind"] == r["kind"] and p["condition"] == r["condition"]
                and p["scheduled_step"] == r["checkpoint"]]
        assert r["n"] == len(rows)
        assert r["correct"] == sum(1 for p in rows if p["final"] and p["primary_correct"])
        assert r["abstained"] == sum(1 for p in rows if p["final"] and p["abstained"])
    assert any(c["n_worlds"] == 2 for c in cold_contrasts(b))


def test_bundle_contains_no_payload_text_reasoning_or_raw_ids(bundled):
    d = bundled["dir"]
    blob = ""
    for p in d.iterdir():
        data = p.read_bytes()
        blob += (gzip.decompress(data) if p.suffix == ".gz" else data).decode("utf-8")
    assert prompts.TASK_PROMPT[:60] not in blob
    assert '"encrypted_content":' not in blob and '"turn_items":' not in blob and '"output_items":' not in blob
    assert bundled["secrets"], "the mock adapter should produce encrypted reasoning items"
    assert not any(sec in blob for sec in bundled["secrets"])
    reqs = [json.loads(line) for line in gzip.open(d / "requests.jsonl.gz", "rt", encoding="utf-8")]
    ids = [r["response_id"] for r in reqs if r["response_id"]] + [
        a["response_id"] for r in reqs for a in r["attempts"] if a["response_id"]]
    assert ids and all(i.startswith("h:") for i in ids)


def test_checksums_detect_tampering(bundled, tmp_path):
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(bundled["dir"], copy)
    assert verify_checksums(copy) == []
    p = copy / "predictions.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("True", "False", 1), encoding="utf-8")
    assert verify_checksums(copy) == ["predictions.csv"]
    with pytest.raises(ValueError):
        Bundle(copy)


def test_processing_history_reconstruction_is_exact(bundled):
    assert bundled["info"]["processing_history_reconstruction_mismatches"] == 0
    b = Bundle(bundled["dir"])
    assert b.processing and any(r["ops_shown"] > 0 for r in b.processing)


def test_scrubber_refuses_keys_and_keeps_urls():
    s = Scrubber()
    assert s.text("see https://example.org/a/b") == "see https://example.org/a/b"
    assert s.text(r"at D:\data\x.sqlite") == "at <local-path>"
    with pytest.raises(SensitiveContentError):
        s.text("key sk-" + "A" * 24)
    assert hash_id("resp_1") == hash_id("resp_1") != hash_id("resp_2")


def test_function_call_ids_are_hashed(bundled):
    events = [json.loads(line) for line in gzip.open(bundled["dir"] / "events.jsonl.gz", "rt", encoding="utf-8")]
    ids = [e["call_id"] for e in events if e.get("call_id")]
    assert ids and all(i.startswith("h:") for i in ids)


def test_build_bundle_refuses_to_clear_a_study_directory(bundled, tmp_path):
    import shutil

    study = tmp_path / "s"
    study.mkdir()
    (study / "study.sqlite").write_bytes(b"")
    with pytest.raises(ValueError):
        build_bundle(study, study)
    with pytest.raises(ValueError):
        build_bundle(bundled["dir"].parent / "study", study)
    assert (study / "study.sqlite").exists()


def test_scrubber_covers_other_path_forms():
    s = Scrubber()
    unc = chr(92) * 2 + "server" + chr(92) + "share" + chr(92) + "x"
    for t in ("/c/Users/alice/x", "file:///home/alice/x", "/root/x", "/opt/app/x", "/srv/x", unc):
        assert s.text("at " + t) == "at <local-path>", t
    for t in ("steps/step_0001.txt", "and/or", "notes/a/b.txt", "https://example.org/x/y"):
        assert s.text(t) == t


def test_json_sidecars_keep_escaped_regex_text(tmp_path):
    from dungeon_gourmet.analysis.bundle import _scrubbed_copy

    src = tmp_path / "m.json"
    src.write_bytes(json.dumps({"hint": r"(==|\bif\b.+\belse\b|\b(?:abs)\s*\()", "path": "ok"}, indent=2).encode())
    assert _scrubbed_copy(src, Scrubber()) == src.read_bytes()
    src.write_text(json.dumps({"err": "failed at C:/Users/a/x.txt"}), encoding="utf-8")
    assert json.loads(_scrubbed_copy(src, Scrubber()))["err"] == "failed at <local-path>"


def test_scrubber_round_two_cases():
    s = Scrubber()
    bs = chr(92)
    regex_flag = "(?i:" + bs + "bif" + bs + "b)"
    assert s.text(regex_flag) == regex_flag
    assert s.text("`/opt/x`") == "`<local-path>`"
    unc_exc = "[WinError 3] '" + bs * 2 + "nas" + bs + "alice" + bs + "f.txt' missing"
    assert "nas" not in s.text(unc_exc)
    repr_unc = bs * 4 + "nas" + bs * 2 + "share"
    assert s.text(repr_unc) == "<local-path>"
    assert s.deep({"C:/Users/a/x.txt": 1}) == {"<local-path>": 1}
    with pytest.raises(SensitiveContentError):
        s.deep({"sk-" + "B" * 24: 1})


def test_scrubber_round_three_unc_cases():
    s = Scrubber()
    bs = chr(92)
    assert s.text("--study-dir //nas/alice/studies/main") == "--study-dir <local-path>"
    assert s.text("see https://example.com/a/b") == "see https://example.com/a/b"
    assert s.text("open " + bs * 2 + "nas" + bs + "alice/main/x failed") == "open <local-path> failed"
    assert s.text("`" + bs * 2 + "nas" + bs + "alice`") == "`<local-path>`"
    assert s.text("[" + bs * 2 + "nas" + bs + "alice]") == "[<local-path>]"
    assert s.text("file:///home/a/x") == "<local-path>"
