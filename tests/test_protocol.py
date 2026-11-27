"""Protocol freeze, tamper detection, prompt neutrality and protocol-doc drift."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from dungeon_gourmet import protocol
from dungeon_gourmet.agent import prompts
from dungeon_gourmet.agent import tool_schemas as ts
from dungeon_gourmet.agent.protocol_doc import render_protocol_doc
from dungeon_gourmet.config import load_study_config

REPO = Path(__file__).resolve().parents[1]

# Words/phrases that would instruct or nudge the agent toward note-taking,
# reflection, memory schemas or anticipation of context loss (plan 5.1).
FORBIDDEN = [
    r"\bnote(s|-taking)?\b",
    r"\bremember\b",
    r"\bmemor(y|ise|ize)\b",
    r"\breflect(ion)?\b",
    r"\bsummar(y|ise|ize)\b",
    r"\bforget\b",
    r"\bschema\b",
    r"\bjournal\b",
    r"\bknowledge\b",
    r"\blearn",
    r"\bcontext window\b",
    r"\btruncat",
    r"\bhypothes",
    r"\bcondition\b",
    r"\bself[_ ]organi",
    r"\braw[_ ]archive\b",
    r"\bno[_ ]memory\b",
    r"\bclass(es)?\b",
    r"\bprotect\b|\btrigger\b|\bdetox|\bactivat|\bneutrali",
]


def _all_agent_text() -> list[str]:
    texts = [prompts.EXPLORATION_INSTRUCTIONS, prompts.EVALUATION_INSTRUCTIONS, prompts.HISTORY_HEADER]
    texts += list(prompts.CAPABILITY_EXPLORATION.values()) + list(prompts.CAPABILITY_EVALUATION.values())
    texts.append(prompts.budget_block(remaining_actions=1, horizon=2, remaining_calls=3, call_limit=4))
    texts.append(prompts.question_budget_block(max_calls=6))
    texts += [json.dumps(d) for d in ts.TOOL_DEFS.values()]
    return texts


@pytest.mark.parametrize("pattern", FORBIDDEN)
def test_agent_facing_text_is_neutral(pattern):
    rx = re.compile(pattern, re.IGNORECASE)
    hits = [t[:80] for t in _all_agent_text() if rx.search(t)]
    assert not hits, f"agent-facing text matches {pattern!r}: {hits}"


def test_exploration_schemas_identical_across_conditions_and_capability_is_the_only_difference():
    # One tool list for all exploration conditions; capability lines are factual and distinct.
    assert len(set(prompts.CAPABILITY_EXPLORATION.values())) == 3
    assert ts.EXPLORATION_TOOLS == ts.ENV_TOOLS + ts.FILE_TOOLS + (ts.COMPUTE_TOOL,)
    assert ts.PREDICTION_TOOL not in ts.EXPLORATION_TOOLS
    assert not set(ts.ENV_TOOLS) & set(ts.EVALUATION_TOOLS)
    for d in ts.TOOL_DEFS.values():
        params = d["parameters"]
        assert d["strict"] is True and params["additionalProperties"] is False
        assert sorted(params["required"]) == sorted(params["properties"])


def test_protocol_doc_matches_live_prompt_strings():
    cfg = load_study_config(REPO / "configs" / "main.yaml")
    expected = render_protocol_doc(cfg, example_seed=cfg.study.validation_seeds[0])
    committed = (REPO / "docs" / "PROTOCOL.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert committed == expected, "docs/PROTOCOL.md is stale: run `dg describe-protocol`"


def test_pilot_and_main_configs_share_one_protocol():
    a = load_study_config(REPO / "configs" / "pilot.yaml")
    b = load_study_config(REPO / "configs" / "main.yaml")
    assert a.config_hash() == b.config_hash()
    assert not set(a.study.pilot_seeds) & set(a.study.main_seeds)


def _write_artifact(tmp: Path, body: dict) -> Path:
    body = dict(body)
    body.pop("protocol_hash", None)
    from dungeon_gourmet.util import hash_obj

    body["protocol_hash"] = hash_obj(body)
    p = tmp / "proto.json"
    p.write_text(json.dumps(body), encoding="utf-8")
    return p


def test_load_protocol_detects_tampering(tmp_path):
    p = _write_artifact(tmp_path, {"frozen": True, "config": {"config_hash": "x"}})
    assert protocol.load_protocol(str(p))["frozen"] is True
    data = json.loads(p.read_text())
    data["frozen"] = False  # edit without re-hashing
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="hash mismatch"):
        protocol.load_protocol(str(p))


def test_verify_protocol_reports_config_and_code_drift(monkeypatch):
    cfg = load_study_config(REPO / "configs" / "main.yaml")
    from dungeon_gourmet.agent.study import code_hashes
    from dungeon_gourmet.models.params import build_request_params

    head = protocol._git("rev-parse", "HEAD")
    proto = {
        "frozen": True,
        "config": {"config_hash": cfg.config_hash()},
        "code_hashes": code_hashes(),
        "model_request_params": build_request_params(cfg.model),
        "git": {"commit": head},
    }
    monkeypatch.setattr(protocol, "_git", lambda *a: head if a[:1] == ("rev-parse",) else "")
    assert protocol.verify_protocol_against_code(proto, cfg) == []
    bad = dict(proto, config={"config_hash": "0" * 64})
    assert any("configuration hash" in p for p in protocol.verify_protocol_against_code(bad, cfg))
    bad = dict(proto, code_hashes={**proto["code_hashes"], "prompts": "0" * 64})
    assert any("prompts" in p for p in protocol.verify_protocol_against_code(bad, cfg))
    bad = dict(proto, frozen=False)
    assert any("not frozen" in p for p in protocol.verify_protocol_against_code(bad, cfg))


def test_freeze_rejects_missing_pilot_and_dirty_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "_git", lambda *a: " M src/x.py" if a[:1] == ("status",) else "abc123")
    out = protocol.freeze_protocol(
        config_path=str(REPO / "configs" / "main.yaml"),
        pilot_dir=str(tmp_path / "nope"),
        output=str(tmp_path / "frozen.json"),
        run_tests=False,
    )
    assert out["ok"] is False
    assert any("dirty" in p for p in out["problems"])
    assert any("pilot study not found" in p for p in out["problems"])
    assert not (tmp_path / "frozen.json").exists()


def test_freeze_rejects_synthetic_pilot(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(REPO / "tests"))
    from study_helpers import open_mock_study

    cfg = load_study_config(REPO / "configs" / "main.yaml")
    st = open_mock_study(tmp_path / "pilot", cfg, kind="pilot")
    st.close()
    monkeypatch.setattr(protocol, "_git", lambda *a: "" if a[:1] == ("status",) else "abc123")
    out = protocol.freeze_protocol(
        config_path=str(REPO / "configs" / "main.yaml"),
        pilot_dir=str(tmp_path / "pilot"),
        output=str(tmp_path / "frozen.json"),
        run_tests=False,
    )
    assert out["ok"] is False
    assert any("synthetic adapter" in p for p in out["problems"])


def test_invariant_checks_hold_for_main_seeds():
    cfg = load_study_config(REPO / "configs" / "main.yaml")
    inv = protocol.invariant_checks(cfg)
    assert inv["ok"], inv
    assert len(inv["question_banks"]) == len(cfg.study.main_seeds)
