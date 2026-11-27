"""Blinded memory-coding export and agreement (plan 8.4).

Checks that coding items carry only workspace content, that the key and forms
are separate, that nothing pretends coding or agreement happened, and that
Cohen's kappa is computed only from two complete forms (hand-computed values).
The mock study is a synthetic development artifact.
"""

from __future__ import annotations

import csv
import json
import re

import pytest

from dungeon_gourmet.agent import prompts
from dungeon_gourmet.agent import tool_schemas as ts
from dungeon_gourmet.agent.runner import RunnerState
from dungeon_gourmet.interventions.coding import CATEGORIES, FORM_COLUMNS, agreement, cohen_kappa, export_coding

from study_helpers import make_smoke_study, small_config


@pytest.fixture(scope="module")
def coded(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("coding")
    study = make_smoke_study(tmp, small_config(seeds=(7, 11)), evaluate=False,
                             conditions=["self_organized", "raw_archive"])
    db = study.db
    expected = {}
    for r in db.list_runs():
        if r["condition"] != "self_organized":
            continue
        for cp in db.list_checkpoints(r["run_id"]):
            st = RunnerState.model_validate(db.snapshot_by_hash(cp["snapshot_hash"]))
            if st.memory.manifest:
                files = {p: db.get_blob(h).decode() for p, h in st.memory.manifest.items()}
                expected.setdefault((r["run_id"], st.memory.version), (cp["checkpoint_id"], files))
    runs = [r["run_id"] for r in db.list_runs()]
    study.close()
    out = export_coding(tmp, sample_size=3)
    return {"dir": tmp / "coding", "out": out, "expected": expected, "runs": runs, "study_dir": tmp}


def _read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _fill(path, values: dict[str, dict[str, str]]):
    rows = _read(path)
    for row in rows:
        row.update(values.get(row["blind_id"], {}))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(FORM_COLUMNS))
        w.writeheader()
        w.writerows(rows)


def test_sample_population_is_self_organized_nonempty_and_deduplicated(coded):
    out = coded["out"]
    assert out["ok"] and out["population_nonempty"] == len(coded["expected"]) >= 3
    assert out["items"] == 3 and out["coding_status"] == "pending" and out["synthetic"] is True
    key = _read(coded["dir"] / "key.csv")
    assert all(r["condition"] == "self_organized" for r in key)
    assert len({(r["run_id"], r["memory_version"]) for r in key}) == 3


def test_items_are_blinded_and_contain_exactly_the_workspace(coded):
    key = {r["blind_id"]: r for r in _read(coded["dir"] / "key.csv")}
    forbidden = coded["runs"] + ["self_organized", "raw_archive", "no_memory", "smoke", "seed", "condition"]
    for blind, row in key.items():
        text = (coded["dir"] / "items" / f"{blind}.md").read_text(encoding="utf-8")
        for word in forbidden + [row["checkpoint_id"], row["memory_version"]]:
            assert word not in text, (blind, word)
        assert not re.search(r"cp\d{3}|terminal", text)
        _, files = coded["expected"][(row["run_id"], row["memory_version"])]
        for path, content in files.items():
            assert f"## File: `{path}`" in text and content.rstrip("\n") in text
        assert text.count("## File:") == len(files)


def test_two_blank_independent_forms_and_readme(coded):
    a, b = _read(coded["dir"] / "coder_A.csv"), _read(coded["dir"] / "coder_B.csv")
    ids = sorted(r["blind_id"] for r in _read(coded["dir"] / "key.csv"))
    for form in (a, b):
        assert list(form[0].keys()) == list(FORM_COLUMNS)
        assert [r["blind_id"] for r in form] == ids
        assert all(r[c] == "" for r in form for c in CATEGORIES + ("notes",))
    readme = " ".join((coded["dir"] / "README.md").read_text(encoding="utf-8").split())
    assert "never shown to the agent" in readme
    assert "without consulting each other" in readme
    assert "No inter-rater agreement" in readme and "SYNTHETIC" in readme
    export = json.loads((coded["dir"] / "export.json").read_text(encoding="utf-8"))
    assert export["automated_suggestions"] is None and export["coding_status"].startswith("pending")


def test_categories_are_never_agent_visible():
    agent_text = json.dumps(prompts.ALL_PROMPT_TEXT) + json.dumps(ts.TOOL_DEFS)
    for cat in CATEGORIES:
        assert cat not in agent_text and cat.replace("_", " ") not in agent_text.lower()


def test_agreement_pending_until_both_forms_complete(coded, tmp_path):
    a, b = tmp_path / "A.csv", tmp_path / "B.csv"
    a.write_bytes((coded["dir"] / "coder_A.csv").read_bytes())
    b.write_bytes((coded["dir"] / "coder_B.csv").read_bytes())
    res = agreement(a, b)
    assert res["status"] == "pending" and res["kappa"] is None
    ids = [r["blind_id"] for r in _read(a)]
    full_a = {i: {c: "1" if (k + j) % 2 else "0" for j, c in enumerate(CATEGORIES)} for k, i in enumerate(ids)}
    _fill(a, full_a)
    res = agreement(a, b)
    assert res["status"] == "pending" and res["missing_values"] == {"coder_A": 0, "coder_B": 3 * len(CATEGORIES)}
    # coder B agrees with A except on the first item's first category
    full_b = {i: dict(v) for i, v in full_a.items()}
    full_b[ids[0]][CATEGORIES[0]] = "1" if full_a[ids[0]][CATEGORIES[0]] == "0" else "0"
    _fill(b, full_b)
    res = agreement(a, b, resolution_csv=tmp_path / "resolution.csv")
    assert res["status"] == "complete" and res["independence_verified"] is False
    assert res["n_disagreements"] == 1 and res["disagreements"][0]["blind_id"] == ids[0]
    pairs = [(int(full_a[i][CATEGORIES[0]]), int(full_b[i][CATEGORIES[0]])) for i in ids]
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    pa, pb = sum(x for x, _ in pairs) / n, sum(y for _, y in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    assert res["categories"][CATEGORIES[0]]["kappa"] == pytest.approx((po - pe) / (1 - pe))
    assert res["categories"][CATEGORIES[1]]["kappa"] == pytest.approx(1.0)
    assert len(_read(tmp_path / "resolution.csv")) == 1
    _fill(b, {ids[1]: {CATEGORIES[2]: "yes"}})
    assert agreement(a, b)["status"] == "invalid"


def test_cohen_kappa_hand_computed_and_undefined_case():
    assert cohen_kappa([(1, 1), (1, 0), (0, 0), (0, 0)])["kappa"] == pytest.approx(0.5)
    const = cohen_kappa([(0, 0), (0, 0), (0, 0)])
    assert const["kappa"] is None and not const["kappa_defined"] and const["observed_agreement"] == 1.0


def test_export_is_deterministic_and_never_overwrites_filled_forms(coded):
    key_before = (coded["dir"] / "key.csv").read_text(encoding="utf-8")
    again = export_coding(coded["study_dir"], sample_size=3)
    assert again["ok"] and (coded["dir"] / "key.csv").read_text(encoding="utf-8") == key_before
    ids = [r["blind_id"] for r in _read(coded["dir"] / "coder_A.csv")]
    _fill(coded["dir"] / "coder_A.csv", {ids[0]: {"notes": "started"}})
    refused = export_coding(coded["study_dir"], sample_size=3)
    assert not refused["ok"] and "refusing to overwrite" in refused["error"]
    assert _read(coded["dir"] / "coder_A.csv")[0]["notes"] == "started"


class _NoWrites:
    """The development policy with every file write replaced by a listing (empty workspace)."""

    def __init__(self):
        from dungeon_gourmet.models.mock import HeuristicPolicy

        self.inner = HeuristicPolicy(seed=0)

    def __call__(self, request):
        from dungeon_gourmet.models.mock import MockTurn

        turn = self.inner(request)
        calls = [("files_list", {"prefix": None}) if n == "files_write" else (n, a) for n, a in turn.tool_calls]
        return MockTurn(tool_calls=calls, text=turn.text)


def test_empty_workspaces_are_not_applicable_and_need_no_coders(tmp_path, capsys):
    from dungeon_gourmet.cli import main
    from dungeon_gourmet.models.mock import MockAdapter

    cfg = small_config(horizon=6, checkpoints=(6,))
    study = make_smoke_study(tmp_path, cfg, evaluate=False, conditions=["self_organized"],
                             adapter=MockAdapter(_NoWrites()))
    study.close()
    # a stale blank form from an earlier export must not keep the study "pending"
    (tmp_path / "coding").mkdir()
    (tmp_path / "coding" / "coder_A.csv").write_text(",".join(FORM_COLUMNS) + chr(10), encoding="utf-8")
    out = export_coding(tmp_path, sample_size=5)
    assert out["ok"] and out["items"] == 0 and out["population_nonempty"] == 0
    assert out["empty_snapshots_excluded"] >= 1
    assert out["coding_status"] == "not_applicable: no_nonempty_artifacts"
    assert out["agreement"] == "NA" and out["next"] is None
    d = tmp_path / "coding"
    assert not (d / "coder_A.csv").exists() and not (d / "coder_B.csv").exists() and not (d / "key.csv").exists()
    export = json.loads((d / "export.json").read_text(encoding="utf-8"))
    assert export["coding_status"] == out["coding_status"] and export["agreement"] == "NA"
    assert "no human coding action is required" in (d / "README.md").read_text(encoding="utf-8")
    res = agreement(d / "coder_A.csv", d / "coder_B.csv")
    assert res["status"] == "not_applicable: no_nonempty_artifacts" and res["kappa"] is None
    assert res["agreement"] == "NA"
    assert main(["report", "--study-dir", str(tmp_path)]) == 0
    capsys.readouterr()
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "not_applicable: no_nonempty_artifacts" in report


def test_nonempty_workspaces_still_require_two_real_coders(coded):
    out = coded["out"]
    assert out["coding_status"] == "pending" and "two people" in out["next"]
    res = agreement(coded["dir"] / "coder_A.csv", coded["dir"] / "coder_B.csv")
    assert res["status"] == "pending" and res["kappa"] is None


def test_report_coding_status_is_live_not_the_stale_export(coded, tmp_path):
    import shutil

    from dungeon_gourmet.analysis.report import generate_report

    study = tmp_path / "study"
    shutil.copytree(coded["study_dir"], study)
    d = study / "coding"
    filled = {r["blind_id"]: {c: "0" for c in CATEGORIES} for r in _read(d / "key.csv")}
    _fill(d / "coder_A.csv", filled)
    _fill(d / "coder_B.csv", filled)
    generate_report(study, run_audit=False, export=False)
    text = (study / "report.md").read_text(encoding="utf-8")
    assert "Memory coding status `complete`" in text and "no form has been filled" not in text
    # an export whose counts no longer match the study is reported as stale, never as not applicable
    exp = json.loads((d / "export.json").read_text(encoding="utf-8"))
    exp["population_nonempty"] = 0
    exp["coding_status"] = "not_applicable: no_nonempty_artifacts"
    (d / "export.json").write_text(json.dumps(exp), encoding="utf-8")
    generate_report(study, run_audit=False, export=False)
    text = (study / "report.md").read_text(encoding="utf-8")
    assert "stale" in text and "no human coding is required" not in text


def test_forms_saved_with_a_bom_are_read(coded, tmp_path):
    import shutil

    d = tmp_path / "coding"
    shutil.copytree(coded["dir"], d)
    filled = {r["blind_id"]: {c: "1" for c in CATEGORIES} for r in _read(d / "key.csv")}
    _fill(d / "coder_A.csv", filled)
    _fill(d / "coder_B.csv", filled)
    for name in ("coder_A.csv", "coder_B.csv"):
        p = d / name
        p.write_bytes(b"\xef\xbb\xbf" + p.read_bytes())
    assert agreement(d / "coder_A.csv", d / "coder_B.csv")["status"] == "complete"
