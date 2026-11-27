"""Offline checks of the data-pipeline scripts: missing inputs must fail (non-zero) without writing output."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_study(d: Path) -> None:
    d.mkdir(parents=True)
    with sqlite3.connect(d / "study.sqlite") as c:
        c.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")
        c.execute("INSERT INTO meta VALUES ('manifest', ?)", (json.dumps({"study_kind": "smoke"}),))


def test_backup_fails_when_one_requested_study_is_missing(tmp_path):
    mod = _load("backup_studies")
    art = tmp_path / "art"
    _fake_study(art / "a")
    out = tmp_path / "bk"
    assert mod.main(["--artifacts", str(art), "--out", str(out), "--studies", "a,b"]) == 3
    assert not out.exists()  # nothing written, so no partial provenance.json
    assert mod.main(["--artifacts", str(art), "--out", str(out), "--studies", "a"]) == 0
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert [s["study"] for s in prov["studies"]] == ["a"]


def test_backup_fails_when_all_requested_studies_are_missing(tmp_path):
    mod = _load("backup_studies")
    (tmp_path / "art").mkdir()
    assert mod.main(["--artifacts", str(tmp_path / "art"), "--out", str(tmp_path / "bk")]) == 3
    assert not (tmp_path / "bk").exists()


def test_build_bundles_fails_before_building_when_inputs_are_missing(tmp_path):
    mod = _load("build_bundles")
    prov = tmp_path / "provenance.json"
    prov.write_text(json.dumps({"studies": []}), encoding="utf-8")
    out = tmp_path / "results"
    # every working copy missing
    assert mod.main(["--work", str(tmp_path / "work"), "--provenance", str(prov), "--out", str(out)]) == 3
    assert not out.exists()
    # one working copy present but its required sidecar files missing
    shutil.copytree(tmp_path / "work", tmp_path / "work2") if (tmp_path / "work").exists() else None
    _fake_study(tmp_path / "work2" / "pilot_r1")
    assert mod.main(["--work", str(tmp_path / "work2"), "--provenance", str(prov), "--out", str(out),
                     "--only", "pilot_r1"]) == 3
    assert not out.exists()
    assert mod.main(["--work", str(tmp_path / "work2"), "--provenance", str(prov), "--out", str(out),
                     "--only", "nope"]) == 2


def test_build_bundles_refuses_missing_or_unverified_provenance(tmp_path):
    mod = _load("build_bundles")
    work = tmp_path / "work" / "pilot_r1"
    _fake_study(work)
    (work / "audit_at_collection_code.json").write_text("{}", encoding="utf-8")
    (work / "report.md").write_text("r", encoding="utf-8")
    (work / "coding").mkdir()
    (work / "coding" / "export.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "results"
    prov = tmp_path / "provenance.json"
    prov.write_text(json.dumps({"studies": []}), encoding="utf-8")
    args = ["--work", str(tmp_path / "work"), "--provenance", str(prov), "--out", str(out), "--only", "pilot_r1"]
    assert mod.main(args) == 3 and not out.exists()
    prov.write_text(json.dumps({"studies": [{"study": "pilot_r1", "backup_integrity_check": "ok",
                                             "backup_row_counts_match": False,
                                             "source_unchanged_after_backup": True}]}), encoding="utf-8")
    assert mod.main(args) == 3 and not out.exists()


def test_reproduce_paper_requires_every_bundle_unless_selected(tmp_path):
    mod = _load("reproduce_paper")
    results = tmp_path / "results"
    for k in ("main_v1", "pilot_r1", "pilot_r2", "pilot_r3"):  # preflight missing
        (results / k).mkdir(parents=True)
        (results / k / "SHA256SUMS").write_text("", encoding="utf-8")
    out = tmp_path / "gen"
    assert mod.main(["--results", str(results), "--out", str(out)]) == 3 and not out.exists()
    assert mod.main(["--results", str(results), "--out", str(out), "--bundles", "pilot_r1"]) == 3
    assert mod.main(["--results", str(results), "--out", str(out), "--bundles", "main_v1", "nope"]) == 3
    assert not out.exists()
