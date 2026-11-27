"""``dg`` command-line interface.

Development commands default to the offline mock adapter.  Network generation
requires an explicit ``--adapter luna`` *and* a dollar cap; the API key is read
only from ``OPENAI_API_KEY`` in the process environment and never printed.
Report/audit/replay are offline.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from decimal import Decimal
from pathlib import Path

from .config import load_study_config
from .util import canonical_json


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def _cap(args, default: Decimal) -> Decimal:
    if getattr(args, "max_cost_usd", None) is None:
        return default
    return Decimal(str(args.max_cost_usd))


def _require_live_cap(args) -> None:
    if args.adapter == "luna" and getattr(args, "max_cost_usd", None) is None:
        sys.exit("error: live generation requires an explicit --max-cost-usd")


# ---------------------------------------------------------------------- doctor


def cmd_doctor(args) -> int:
    from .tokens import ENCODING_NAME, tokenizer_cache_dir

    report: dict = {"python": sys.version.split()[0]}
    ok = True
    if args.warm_tokenizer:
        from .tokens import count_tokens

        count_tokens("warm")
    try:
        from .tokens import count_tokens

        count_tokens("probe")
        report["tokenizer"] = {"ok": True, "encoding": ENCODING_NAME, "cache_dir": str(tokenizer_cache_dir())}
    except Exception as exc:
        ok = False
        report["tokenizer"] = {"ok": False, "error": str(exc)}
    try:
        cfg = load_study_config(args.config)
        report["config"] = {"ok": True, "path": args.config, "hash": cfg.config_hash()}
    except Exception as exc:
        ok = False
        cfg = None
        report["config"] = {"ok": False, "error": str(exc)}
    try:
        import inspect

        from openai.resources.responses import AsyncResponses

        params = set(inspect.signature(AsyncResponses.create).parameters)
        need = {"prompt_cache_options", "reasoning", "parallel_tool_calls", "tool_choice", "store", "include",
                "max_output_tokens"}
        missing = sorted(need - params)
        from importlib.metadata import version

        report["openai_sdk"] = {"ok": not missing, "version": version("openai"), "missing_params": missing}
        ok = ok and not missing
    except Exception as exc:
        ok = False
        report["openai_sdk"] = {"ok": False, "error": str(exc)}
    key_present = bool(os.environ.get("OPENAI_API_KEY"))
    report["api_key"] = {"present": key_present}
    if not args.offline and key_present and cfg is not None:
        try:
            from openai import OpenAI

            client = OpenAI(max_retries=0, timeout=30)
            m = client.models.retrieve(cfg.model.name)
            report["model"] = {"ok": True, "id": m.id}
        except Exception as exc:  # never print secrets: exception text from SDK does not contain the key
            report["model"] = {"ok": False, "error": type(exc).__name__ + ": " + str(exc)[:300]}
            ok = False
    elif args.offline:
        report["model"] = {"skipped": "offline"}
    else:
        report["model"] = {"skipped": "no OPENAI_API_KEY in environment"}
    proto = Path("artifacts/frozen_protocol.json")
    report["frozen_protocol"] = {"present": proto.exists(), "path": str(proto)}
    report["ok"] = ok
    _print(report)
    return 0 if ok else 1


# ---------------------------------------------------------------------- collection


def _open(args, *, kind: str, cfg, cap: Decimal, protocol: dict | None = None):
    from .agent.study import open_study

    return open_study(args.study_dir, cfg, kind=kind, adapter_kind=args.adapter, cap_usd=cap,
                      allow_raise_cap=getattr(args, "raise_cap", False), protocol=protocol)


def cmd_smoke(args) -> int:
    from .agent.study import run_statuses, run_trajectories
    from .evaluation.runner import evaluate_study

    if args.adapter != "mock":
        sys.exit("error: smoke runs offline with --adapter mock only")
    cfg = load_study_config(args.config)
    study = _open(args, kind="smoke", cfg=cfg, cap=Decimal("1000"))
    seeds = list(cfg.study.pilot_seeds)

    async def _both():  # one event loop for the whole command
        await run_trajectories(study, seeds=seeds, horizon=cfg.study.pilot_horizon,
                               checkpoints=list(cfg.study.pilot_checkpoints))
        return await evaluate_study(study, seeds=seeds, scheduled_steps=list(cfg.study.pilot_checkpoints))

    ev = asyncio.run(_both())
    out = {"study_dir": str(study.dir), "synthetic": True, "runs": run_statuses(study), "evaluation": ev,
           "ledger_synthetic": study.ledger_usd()}
    if not args.no_report:
        from .analysis.report import generate_report

        out["report"] = str(generate_report(study.dir))
    _print(out)
    study.close()
    return 0


def cmd_preflight(args) -> int:
    from .agent.preflight import run_preflight

    _require_live_cap(args)
    cfg = load_study_config(args.config)
    study = _open(args, kind="preflight", cfg=cfg, cap=_cap(args, cfg.limits.preflight_usd_cap))
    seed = cfg.study.validation_seeds[0]
    rep = asyncio.run(run_preflight(study, seed=seed, exploration_steps=args.steps))
    _print(rep)
    study.close()
    return 0 if rep.get("ok") else 2


def cmd_pilot(args) -> int:
    from .agent.study import run_statuses, run_trajectories
    from .evaluation.runner import evaluate_study

    _require_live_cap(args)
    cfg = load_study_config(args.config)
    study = _open(args, kind="pilot", cfg=cfg, cap=_cap(args, cfg.limits.pilot_usd_cap))
    seeds = list(cfg.study.pilot_seeds)

    async def _pilot():  # one event loop for the whole command
        states = await run_trajectories(study, seeds=seeds, horizon=cfg.study.pilot_horizon,
                                        checkpoints=list(cfg.study.pilot_checkpoints))
        paused = [s.run_id for s in states if s.status.startswith("paused") or s.status == "config_error"]
        ev = None
        if not args.no_eval and not paused:
            ev = await evaluate_study(study, seeds=seeds, scheduled_steps=list(cfg.study.pilot_checkpoints))
        return paused, ev

    paused, ev = asyncio.run(_pilot())
    out = {"study_dir": str(study.dir), "runs": run_statuses(study)}
    if ev is not None:
        out["evaluation"] = ev
    out["paused_runs"] = paused
    out["ledger"] = study.ledger_usd()
    _print(out)
    study.close()
    return 0 if not paused else 3


def _load_protocol(path: str) -> dict:
    from .protocol import load_protocol

    return load_protocol(path)


def cmd_run(args) -> int:
    from .agent.study import run_statuses, run_trajectories
    from .protocol import config_from_protocol, verify_protocol_against_code

    _require_live_cap(args)
    proto = _load_protocol(args.protocol)
    cfg = config_from_protocol(proto)
    problems = verify_protocol_against_code(proto, cfg)
    if problems:
        _print({"error": "frozen protocol does not match the current code/config", "problems": problems})
        return 4
    study = _open(args, kind="main", cfg=cfg, cap=_cap(args, cfg.limits.study_usd_cap), protocol=proto)
    states = asyncio.run(run_trajectories(study, seeds=list(cfg.study.main_seeds), horizon=cfg.study.main_horizon,
                                          checkpoints=list(cfg.study.checkpoints)))
    paused = [s.run_id for s in states if s.status.startswith("paused") or s.status == "config_error"]
    _print({"study_dir": str(study.dir), "runs": run_statuses(study), "paused_runs": paused,
            "ledger": study.ledger_usd()})
    study.close()
    return 0 if not paused else 3


def _reopen(args):
    """Reopen an existing study using its persisted manifest (adapter, config, cap)."""
    from .agent.study import open_study
    from .config import StudyFile
    from .storage.db import StudyDB

    d = Path(args.study_dir)
    db = StudyDB(d / "study.sqlite")
    manifest = db.get_meta("manifest")
    if manifest is None:
        sys.exit(f"error: {d} is not a study directory")
    cap = db.ledger_status()["cap_nanousd"]
    db.close()
    cfg = StudyFile.model_validate(manifest["config"]["config"])
    adapter = getattr(args, "adapter", None) or manifest["adapter"]
    if adapter != manifest["adapter"]:
        sys.exit(f"error: study was collected with adapter {manifest['adapter']}")
    max_cost = getattr(args, "max_cost_usd", None)
    cap_usd = Decimal(str(max_cost)) if max_cost is not None else Decimal(cap) / Decimal(10**9)
    proto = None
    if manifest["study_kind"] == "main":
        proto = _main_protocol(args, manifest, cfg)
    return open_study(d, cfg, kind=manifest["study_kind"], adapter_kind=adapter, cap_usd=cap_usd,
                      allow_raise_cap=getattr(args, "raise_cap", False), protocol=proto)


def _main_protocol(args, manifest: dict, cfg) -> dict:
    """Load and verify the frozen protocol a main study was collected under.

    Every later collecting command on a main study (evaluate, interventions)
    must run under that same artifact, verified against the current code.
    """
    from .protocol import verify_protocol_against_code

    recorded = (manifest.get("protocol") or {})
    path = getattr(args, "protocol", None) or recorded.get("path")
    if not path:
        sys.exit("error: main study has no recorded protocol; pass --protocol")
    proto = _load_protocol(path)
    if proto["protocol_hash"] != recorded.get("hash"):
        sys.exit(f"error: {path} is not the protocol this main study was collected under")
    problems = verify_protocol_against_code(proto, cfg)
    if problems:
        _print({"error": "frozen protocol does not match the current code/config", "problems": problems})
        sys.exit(4)
    return proto


def cmd_evaluate(args) -> int:
    from .evaluation.runner import evaluate_study

    study = _reopen(args)
    cfg = study.cfg
    if study.kind == "main":
        seeds, steps = list(cfg.study.main_seeds), list(cfg.study.checkpoints)
    else:
        seeds, steps = list(cfg.study.pilot_seeds), list(cfg.study.pilot_checkpoints)
    frozen_banks = None
    if study.kind == "main":
        # _reopen already verified the artifact; the banks must equal the frozen ones.
        proto = _main_protocol(args, study.manifest, cfg)
        frozen_banks = proto["invariants"]["question_banks"]
    elif args.protocol:
        from .protocol import verify_protocol_against_code

        problems = verify_protocol_against_code(_load_protocol(args.protocol), cfg)
        if problems:
            _print({"error": "protocol mismatch", "problems": problems})
            return 4
    out = asyncio.run(evaluate_study(study, seeds=seeds, scheduled_steps=steps,
                                     include_no_experience=not args.skip_no_experience,
                                     frozen_bank_hashes=frozen_banks))
    out["ledger"] = study.ledger_usd()
    _print(out)
    study.close()
    return 0


def cmd_status(args) -> int:
    """Offline status from the database only (no adapter, no API key)."""
    from .agent.study import run_statuses_db
    from .storage.db import StudyDB

    db = StudyDB(Path(args.study_dir) / "study.sqlite")
    manifest = db.get_meta("manifest") or {}
    led = db.ledger_status()
    _print({"manifest": {k: manifest.get(k) for k in ("study_kind", "adapter", "synthetic", "created_at")},
            "runs": run_statuses_db(db, manifest.get("study_kind")),
            "ledger_usd": {(k.replace("_nanousd", "_usd") if k.endswith("nanousd") else k):
                           (v / 1e9 if isinstance(v, int) and k.endswith("nanousd") else v) for k, v in led.items()}})
    db.close()
    return 0


def cmd_replay(args) -> int:
    from .agent.replay import replay_study

    out = replay_study(Path(args.study_dir or args.run_dir), run_ids=args.run_id or None)
    _print(out)
    return 0 if out["all_match"] else 5


def cmd_report(args) -> int:
    from .analysis.report import generate_report

    path = generate_report(Path(args.study_dir))
    print(str(path))
    return 0


def cmd_audit(args) -> int:
    from .analysis.audit import audit_study

    out = audit_study(Path(args.study_dir))
    _print(out)
    return 0 if out.get("ok") else 6


def cmd_baselines(args) -> int:
    from .env.baselines import baseline_report

    cfg = load_study_config(args.config)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(cfg.study.validation_seeds)
    rows = baseline_report(seeds, args.horizon or cfg.study.main_horizon, cfg.world)
    _print(rows)
    return 0


def cmd_freeze(args) -> int:
    from .protocol import freeze_protocol

    out = freeze_protocol(config_path=args.config, pilot_dir=args.pilot_dir, output=args.output,
                          allow_dirty=args.allow_dirty, revisions_path=args.revisions)
    _print(out)
    return 0 if out.get("ok") else 7


def cmd_describe_protocol(args) -> int:
    from .agent.protocol_doc import render_protocol_doc

    cfg = load_study_config(args.config)
    text = render_protocol_doc(cfg, example_seed=cfg.study.validation_seeds[0])
    Path(args.output).write_text(text, encoding="utf-8", newline="\n")
    print(args.output)
    return 0


def cmd_interventions(args) -> int:
    from .interventions import cli as icli

    return icli.dispatch(args)


def cmd_coding(args) -> int:
    from .interventions.coding import agreement, export_coding

    if args.ccmd == "agreement":
        out = agreement(args.coder_a, args.coder_b, resolution_csv=args.resolution)
        _print(out)
        return 0
    out = export_coding(Path(args.study_dir), sample_size=args.sample_size)
    _print(out)
    return 0 if out.get("ok", True) else 8


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dg", description="Dungeon Gourmet benchmark")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="environment, tokenizer, SDK, key and model checks")
    d.add_argument("--offline", action="store_true")
    d.add_argument("--warm-tokenizer", action="store_true", help="download/cache the o200k_base encoding")
    d.add_argument("--config", default="configs/pilot.yaml")
    d.set_defaults(fn=cmd_doctor)

    s = sub.add_parser("smoke", help="offline end-to-end mock run")
    s.add_argument("--adapter", default="mock", choices=["mock"])
    s.add_argument("--config", default="configs/smoke.yaml")
    s.add_argument("--study-dir", default="artifacts/smoke")
    s.add_argument("--no-report", action="store_true")
    s.set_defaults(fn=cmd_smoke)

    for name, fn, cfgdef, dirdef in (
        ("preflight", cmd_preflight, "configs/pilot.yaml", "artifacts/preflight"),
        ("pilot", cmd_pilot, "configs/pilot.yaml", "artifacts/pilot"),
    ):
        x = sub.add_parser(name)
        x.add_argument("--adapter", default="mock", choices=["mock", "luna"])
        x.add_argument("--config", default=cfgdef)
        x.add_argument("--study-dir", default=dirdef)
        x.add_argument("--max-cost-usd", type=str, default=None)
        x.add_argument("--raise-cap", action="store_true", help="explicitly allow raising a persisted cap")
        if name == "preflight":
            x.add_argument("--steps", type=int, default=4)
        else:
            x.add_argument("--no-eval", action="store_true")
        x.set_defaults(fn=fn)

    r = sub.add_parser("run", help="main collection under a frozen protocol")
    r.add_argument("--adapter", default="mock", choices=["mock", "luna"])
    r.add_argument("--protocol", required=True)
    r.add_argument("--study-dir", default="artifacts/main")
    r.add_argument("--max-cost-usd", type=str, default=None)
    r.add_argument("--raise-cap", action="store_true")
    r.set_defaults(fn=cmd_run)

    e = sub.add_parser("evaluate", help="isolated checkpoint predictions for an existing study")
    e.add_argument("--study-dir", required=True)
    e.add_argument("--protocol", default=None)
    e.add_argument("--adapter", default=None, choices=["mock", "luna"])
    e.add_argument("--max-cost-usd", type=str, default=None)
    e.add_argument("--raise-cap", action="store_true")
    e.add_argument("--skip-no-experience", action="store_true")
    e.set_defaults(fn=cmd_evaluate)

    st = sub.add_parser("status")
    st.add_argument("--study-dir", required=True)
    st.set_defaults(fn=cmd_status)

    rp = sub.add_parser("replay", help="re-execute recorded runs offline and compare")
    rp.add_argument("--study-dir", default=None)
    rp.add_argument("--run-dir", default=None, help="alias of --study-dir")
    rp.add_argument("--run-id", action="append")
    rp.set_defaults(fn=cmd_replay)

    rep = sub.add_parser("report")
    rep.add_argument("--study-dir", required=True)
    rep.set_defaults(fn=cmd_report)

    au = sub.add_parser("audit")
    au.add_argument("--study-dir", required=True)
    au.set_defaults(fn=cmd_audit)

    b = sub.add_parser("baselines", help="oracle and trivial-policy diagnostics (no model calls)")
    b.add_argument("--config", default="configs/pilot.yaml")
    b.add_argument("--seeds", default=None)
    b.add_argument("--horizon", type=int, default=None)
    b.set_defaults(fn=cmd_baselines)

    f = sub.add_parser("freeze")
    f.add_argument("--config", required=True)
    f.add_argument("--pilot-dir", required=True)
    f.add_argument("--output", required=True)
    f.add_argument("--revisions", default="docs/PILOT_REVISIONS.md")
    f.add_argument("--allow-dirty", action="store_true", help="development only; marks the artifact unfrozen")
    f.set_defaults(fn=cmd_freeze)

    dp = sub.add_parser("describe-protocol", help="write the exact agent-facing prompts and tool schemas")
    dp.add_argument("--config", default="configs/main.yaml")
    dp.add_argument("--output", default="docs/PROTOCOL.md")
    dp.set_defaults(fn=cmd_describe_protocol)

    iv = sub.add_parser("interventions")
    isub = iv.add_subparsers(dest="icmd", required=True)
    ie = isub.add_parser("export")
    ie.add_argument("--study-dir", required=True)
    iva = isub.add_parser("validate")
    iva.add_argument("--manifest", required=True)
    iva.add_argument("--study-dir", default=None)
    ir = isub.add_parser("run")
    ir.add_argument("--study-dir", required=True)
    ir.add_argument("--manifest", required=True)
    ir.add_argument("--include-unaudited", action="store_true")
    ir.add_argument("--max-cost-usd", type=str, default=None)
    ir.add_argument("--raise-cap", action="store_true")
    irv = isub.add_parser("review")
    irv.add_argument("--manifest", required=True)
    irv.add_argument("--target-id", required=True)
    irv.add_argument("--reviewer", required=True)
    irv.add_argument("--status", required=True, choices=["audited", "rejected", "unaudited"])
    irv.add_argument("--notes", default="")
    iv.set_defaults(fn=cmd_interventions)

    co = sub.add_parser("coding")
    csub = co.add_subparsers(dest="ccmd", required=True)
    ce = csub.add_parser("export")
    ce.add_argument("--study-dir", required=True)
    ce.add_argument("--sample-size", type=int, default=12)
    ca = csub.add_parser("agreement", help="per-category agreement; only when both independent forms are complete")
    ca.add_argument("--coder-a", required=True)
    ca.add_argument("--coder-b", required=True)
    ca.add_argument("--resolution", default=None)
    co.set_defaults(fn=cmd_coding)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
