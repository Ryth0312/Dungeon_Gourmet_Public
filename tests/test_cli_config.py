"""Typed configuration, model pinning and the ``dg`` CLI (plan 2, 10, 12; M0 acceptance).

CLI commands are invoked in-process through ``cli.main`` with the network
blocked and no API key in the environment.  Mock studies are synthetic
development artifacts and are checked to be labelled as such.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from decimal import Decimal
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from dungeon_gourmet import cli
from dungeon_gourmet.agent.preflight import run_preflight
from dungeon_gourmet.agent.runner import AgentSession, initial_exploration_state
from dungeon_gourmet.agent.study import open_study
from dungeon_gourmet.config import (
    LimitsConfig,
    ModelConfig,
    StudyConfig,
    StudyFile,
    load_study_config,
)
from dungeon_gourmet.models.base import ModelConfigurationError, ModelRequest, NullRecorder
from dungeon_gourmet.models.luna import LunaAdapter
from dungeon_gourmet.models.mock import MockAdapter, MockTurn
from dungeon_gourmet.models.params import build_request_params
from dungeon_gourmet.protocol import freeze_protocol
from dungeon_gourmet.storage.db import StudyDB
from dungeon_gourmet.util import hash_obj

from study_helpers import small_config

REPO = Path(__file__).resolve().parents[1]
SMOKE_CFG = REPO / "configs" / "smoke.yaml"
FAKE_KEY = "sk-test-placeholder-never-sent-0000"


def _out(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


# --------------------------------------------------------------------------- configuration


@pytest.mark.parametrize("section", list(StudyFile.model_fields))
def test_unknown_keys_are_rejected_in_every_section(section):
    with pytest.raises(ValidationError, match="not_a_real_option"):
        StudyFile.model_validate({section: {"not_a_real_option": 1}})


def test_unknown_top_level_and_nested_keys_are_rejected(tmp_path):
    with pytest.raises(ValidationError):
        StudyFile.model_validate({"studdy": {}})
    with pytest.raises(ValidationError, match="design_strata"):
        StudyFile.model_validate({"evaluation": {"design_strata": {"basic": 10, "compositional": 10,
                                                                    "transfer": 10, "bonus": 0}}})
    data = yaml.safe_load(SMOKE_CFG.read_text(encoding="utf-8"))
    data.setdefault("model", {})["temperature"] = 0  # an unverified sampling control
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValidationError, match="temperature"):
        load_study_config(path)


def test_overlapping_seed_sets_are_rejected():
    with pytest.raises(ValidationError, match="overlap"):
        StudyConfig(pilot_seeds=(101, 1000), main_seeds=(1000, 1001))
    with pytest.raises(ValidationError, match="overlap"):
        StudyConfig(pilot_seeds=(101,), main_seeds=(1000,), validation_seeds=(1000,))


@pytest.mark.parametrize("field,value", [("store", True), ("parallel_tool_calls", True), ("stream", True),
                                         ("tool_choice", "auto"), ("cache_mode", "implicit"),
                                         ("max_output_tokens", 0), ("api", "chat_completions")])
def test_model_config_rejects_unsafe_settings(field, value):
    with pytest.raises(ValidationError):
        ModelConfig(**{field: value})


def test_shipped_protocol_configs_share_one_luna_configuration():
    pilot = load_study_config(REPO / "configs" / "pilot.yaml")
    main = load_study_config(REPO / "configs" / "main.yaml")
    assert pilot.model == main.model and pilot.model.name == "gpt-6-luna" and pilot.model.provider == "openai"
    assert pilot.model.reasoning_effort == "low" and pilot.model.store is False
    assert not set(main.study.pilot_seeds) & set(main.study.main_seeds)
    assert len(main.study.main_seeds) == 10 and set(main.study.conditions) == {"self_organized", "raw_archive",
                                                                               "no_memory"}
    params = build_request_params(main.model)
    assert not {"temperature", "top_p", "seed", "previous_response_id", "conversation"} & set(params)


# --------------------------------------------------------------------------- model pinning


def _request(params: dict) -> ModelRequest:
    return ModelRequest(logical_id="run/d0000/r0", run_id="run", phase="exploration",
                        input_items=[{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
                        tools=[], params=params, model_config_hash="h")


def test_luna_adapter_rejects_a_silent_model_override_without_any_attempt():
    cfg = ModelConfig()
    adapter = LunaAdapter(cfg, LimitsConfig(), api_key=FAKE_KEY)
    rec = NullRecorder()
    for other in ("gpt-6-luna-mini", "gpt-5", "gpt-6-luna-2026-01-01"):
        params = {**build_request_params(cfg), "model": other}
        with pytest.raises(ModelConfigurationError, match="silent model override"):
            asyncio.run(adapter.generate(_request(params), rec))
        with pytest.raises(ModelConfigurationError, match="silent model override"):
            asyncio.run(adapter.count_input_tokens(_request(params)))
    assert rec.attempts == []  # nothing was reserved, so nothing could have been sent
    assert FAKE_KEY not in repr(adapter)


def test_runner_pauses_with_config_error_when_the_request_model_differs_from_the_adapter(tmp_path):
    adapter = LunaAdapter(ModelConfig(), LimitsConfig(), api_key=FAKE_KEY)
    cfg = small_config(model={"name": "gpt-6-luna-experimental"})
    study = open_study(tmp_path, cfg, kind="smoke", adapter_kind="mock", cap_usd=Decimal("1"), adapter=adapter)
    st = initial_exploration_state(run_id="run", condition="no_memory", world=study.world(7), cfg=study.cfg,
                                   horizon=2, checkpoint_steps=[])
    final = asyncio.run(AgentSession.start(study.ctx(7), st, kind="smoke").run())
    assert final.status == "config_error" and "silent model override" in final.status_detail
    assert study.db.ledger_status()["attempts"] == 0 and study.db.run_requests("run") == []
    assert final.counters.model_requests == 0
    study.close()


# --------------------------------------------------------------------------- preflight (offline stand-in adapter)


def _preflight_policy(request: ModelRequest) -> MockTurn:
    if request.phase == "preflight":
        if any(it.get("type") == "function_call_output" for it in request.input_items):
            return MockTurn(tool_calls=[("submit_prediction", {"harmful": False, "health_delta": 0,
                                                               "satiety_delta": 0, "p_harmful": None})])
        return MockTurn(tool_calls=[("compute", {"expression": "6*7", "bindings_json": None})])
    if request.phase == "exploration":
        return MockTurn(tool_calls=[("inspect", {"item_id": "r0a"})])
    return MockTurn(tool_calls=[("submit_prediction", {"harmful": True, "health_delta": -8, "satiety_delta": 5,
                                                       "p_harmful": 0.6})])


class _ServedAs:
    """Offline adapter whose responses report ``served`` as the actual model."""

    name = "mock"

    def __init__(self, served, fail: Exception | None = None):
        self.inner, self.served, self.fail = MockAdapter(_preflight_policy), served, fail

    async def count_input_tokens(self, request):
        return await self.inner.count_input_tokens(request)

    async def generate(self, request, recorder):
        if self.fail is not None:
            raise self.fail
        res = await self.inner.generate(request, recorder)
        return res.model_copy(update={"actual_model": self.served})


@pytest.mark.parametrize("served,ok", [("gpt-6-luna", True), ("gpt-6-luna-2026-11-01", True),
                                       ("gpt-6-luna-mini", False), ("gpt-5", False), (None, False)])
def test_preflight_model_identity_requires_the_alias_or_its_dated_snapshot(tmp_path, served, ok):
    study = open_study(tmp_path, small_config(), kind="preflight", adapter_kind="mock", cap_usd=Decimal("1"),
                       adapter=_ServedAs(served))
    rep = asyncio.run(run_preflight(study, seed=9001, exploration_steps=2))
    checks = rep["checks"]
    assert checks["model_identity"]["ok"] is ok and checks["model_identity"]["actual"] == served
    assert checks["forced_tool_call"]["ok"] and checks["continuation"]["ok"] and checks["exploration"]["ok"]
    assert rep["ok"] is ok
    assert json.loads((tmp_path / "preflight.json").read_text(encoding="utf-8"))["ok"] is ok
    study.close()


def test_preflight_reports_an_access_blocker_instead_of_crashing(tmp_path):
    blocker = ModelConfigurationError("gpt-6-luna: 404 model_not_found (not retried; model unchanged)")
    study = open_study(tmp_path, small_config(), kind="preflight", adapter_kind="mock", cap_usd=Decimal("1"),
                       adapter=_ServedAs("gpt-6-luna", fail=blocker))
    rep = asyncio.run(run_preflight(study, seed=9001))
    assert rep["ok"] is False
    assert "model_not_found" in rep["checks"]["forced_tool_call"]["error"]
    assert json.loads((tmp_path / "preflight.json").read_text(encoding="utf-8"))["ok"] is False
    assert "exploration" not in rep["checks"]  # nothing further was attempted
    study.close()


# --------------------------------------------------------------------------- CLI


def test_doctor_offline_runs_without_a_key(capsys):
    rc = cli.main(["doctor", "--offline", "--config", str(SMOKE_CFG)])
    out = _out(capsys)
    assert out["api_key"] == {"present": False}
    assert out["model"] == {"skipped": "offline"}
    assert out["config"]["ok"] is True and out["tokenizer"]["ok"] is True
    assert rc == (0 if out["ok"] else 1)


def test_live_generation_requires_an_explicit_dollar_cap(tmp_path):
    with pytest.raises(SystemExit, match="max-cost-usd"):
        cli.main(["pilot", "--adapter", "luna", "--config", str(SMOKE_CFG), "--study-dir", str(tmp_path / "p")])
    assert not (tmp_path / "p").exists()


@pytest.fixture(scope="module")
def smoke_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("cli_smoke") / "smoke"
    rc = cli.main(["smoke", "--adapter", "mock", "--config", str(SMOKE_CFG), "--study-dir", str(d), "--no-report"])
    assert rc == 0
    return d


def _smoke_counts() -> tuple[int, int, int]:
    """(exploration runs, checkpoint branches, no-experience branches) implied by configs/smoke.yaml."""
    c = load_study_config(SMOKE_CFG)
    s, q = c.study, c.evaluation.questions_per_world
    runs = len(s.pilot_seeds) * len(s.conditions)
    return runs, runs * len(s.pilot_checkpoints) * q * c.evaluation.prediction_repeats, len(s.pilot_seeds) * q


def test_smoke_command_produces_a_labelled_synthetic_study(smoke_dir):
    manifest = json.loads((smoke_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] is True and manifest["adapter"] == "mock" and manifest["study_kind"] == "smoke"
    db = StudyDB(smoke_dir / "study.sqlite")
    runs = db.list_runs("smoke")
    n_runs, n_cp, n_noexp = _smoke_counts()
    assert len(runs) == n_runs
    assert {r["condition"] for r in runs} == {"no_memory", "raw_archive", "self_organized"}
    preds = [r["data"] for r in db.list_records("prediction")]
    assert len(preds) == n_cp + n_noexp and all(p["adapter"] == "mock" for p in preds)
    assert {a["adapter"] for a in db.all_attempts()} == {"mock"}
    db.close()


def test_replay_reproduces_every_recorded_run(smoke_dir, capsys):
    capsys.readouterr()
    rc = cli.main(["replay", "--study-dir", str(smoke_dir)])
    out = _out(capsys)
    assert rc == 0 and out["all_match"] is True
    assert len(out["runs"]) == sum(_smoke_counts())
    assert all(r["snapshot_match"] and r["events_match"] for r in out["runs"])


def test_replay_detects_a_tampered_recording(smoke_dir, tmp_path, capsys):
    copy = tmp_path / "tampered"
    shutil.copytree(smoke_dir, copy)
    db = StudyDB(copy / "study.sqlite")
    rid = next(r["run_id"] for r in db.list_runs("smoke") if r["condition"] == "self_organized")
    first = db.tool_events(rid)[0]
    with db.tx() as c:
        c.execute("UPDATE tool_events SET result_text=? WHERE event_id=?", ("forged result", first["event_id"]))
    db.close()
    capsys.readouterr()
    rc = cli.main(["replay", "--study-dir", str(copy), "--run-id", rid])
    out = _out(capsys)
    assert rc == 5 and out["all_match"] is False and out["runs"][0]["events_match"] is False


def _write_protocol(path: Path, body: dict, *, rehash: bool = True) -> None:
    body = {k: v for k, v in body.items() if k not in ("protocol_hash", "_path")}
    claimed = hash_obj(body) if rehash else "0" * 64
    path.write_text(json.dumps({**body, "protocol_hash": claimed}, indent=2, sort_keys=True), encoding="utf-8")


def test_run_refuses_unfrozen_or_tampered_protocols(smoke_dir, tmp_path, capsys):
    art = tmp_path / "proto.json"
    res = freeze_protocol(config_path=str(SMOKE_CFG), pilot_dir=str(smoke_dir), output=str(art), allow_dirty=True,
                          run_tests=False)
    assert res["frozen"] is False  # a synthetic pilot can never yield a frozen protocol
    body = json.loads(art.read_text(encoding="utf-8"))
    main_dir = tmp_path / "main"

    capsys.readouterr()
    assert cli.main(["run", "--protocol", str(art), "--study-dir", str(main_dir)]) == 4
    assert any("not frozen" in p for p in _out(capsys)["problems"])

    tampered = json.loads(json.dumps(body))
    tampered["frozen"] = True
    tampered["config"]["config"]["context"]["history_text_tokens"] = 99999  # stale config_hash left in place
    t_path = tmp_path / "tampered.json"
    _write_protocol(t_path, tampered)
    assert cli.main(["run", "--protocol", str(t_path), "--study-dir", str(main_dir)]) == 4
    problems = _out(capsys)["problems"]
    assert "configuration hash differs from the frozen protocol" in problems
    assert not any("not frozen" in p for p in problems)

    forged = json.loads(json.dumps(body))
    forged["frozen"] = True
    f_path = tmp_path / "forged.json"
    _write_protocol(f_path, forged, rehash=False)
    with pytest.raises(ValueError, match="protocol hash mismatch"):
        cli.main(["run", "--protocol", str(f_path), "--study-dir", str(main_dir)])
    assert not main_dir.exists()  # no study was opened for any refused protocol
