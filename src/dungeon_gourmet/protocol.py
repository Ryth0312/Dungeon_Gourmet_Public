"""Protocol freeze: a technical reproducibility gate (plan 10, 11 M6).

``freeze_protocol`` refuses to write an artifact when there are unresolved
generator defects, failing offline invariants, unavailable question banks,
overlapping pilot/main seeds, or an unidentified (dirty/unknown) code version.
The artifact is content-addressed: ``protocol_hash`` covers every other field.
Main collection (``dg run``) requires the artifact and rejects any mismatch
between it and the current configuration, prompts, tool schemas, sources,
lockfile and commit.

``--allow-dirty`` exists for development only; it writes an artifact marked
``frozen: false`` that ``dg run`` refuses for a live adapter.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .config import StudyFile, load_study_config, resolved_manifest
from .util import canonical_json, hash_obj

ANALYSIS_SPEC = {
    "primary_endpoint": "per-run fixed-bank primary-label accuracy at the primary scheduled checkpoint",
    "primary_contrast": ["self_organized", "raw_archive"],
    "secondary_contrasts": [["self_organized", "no_memory"], ["raw_archive", "no_memory"]],
    "aggregation": "questions within run first; paired by world seed",
    "interval": "seed-block bootstrap of the mean paired difference",
    "bootstrap_draws": 10000,
    "bootstrap_rng_seed": 20261126,
    "abstention": "incorrect for operational accuracy; reported separately",
    "infrastructure_missing": "missing until recovered; never scored as agent error",
}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, timeout=30).stdout.strip()


def invariant_checks(cfg: StudyFile) -> dict[str, Any]:
    """Fast offline invariants that must hold for the frozen generator."""
    from .env.baselines import universal_safe_sequences
    from .env.generator import enumerate_rule_family, generate_world, room_supply
    from .env.types import RoleMapping
    from .evaluation.questions import GeneratorDefect, generate_question_bank

    from .agent.prompts import prompt_constant_problems
    from .config import ALL_CONDITIONS

    out: dict[str, Any] = {}
    # Core design: all three conditions, ten paired worlds,
    # primary endpoint at the final checkpoint = horizon.
    design = []
    if tuple(cfg.study.conditions) != ALL_CONDITIONS:
        design.append(f"conditions must be exactly {list(ALL_CONDITIONS)}")
    for a, b in [ANALYSIS_SPEC["primary_contrast"], *ANALYSIS_SPEC["secondary_contrasts"]]:
        if a not in cfg.study.conditions or b not in cfg.study.conditions:
            design.append(f"contrast {a} - {b} impossible with these conditions")
    if len(cfg.study.main_seeds) != 10 or len(set(cfg.study.main_seeds)) != 10:
        design.append("main_seeds must be ten distinct paired worlds")
    if not (cfg.study.primary_checkpoint == max(cfg.study.checkpoints) == cfg.study.main_horizon):
        design.append("primary_checkpoint must equal the last checkpoint and the main horizon")
    out["design"] = design
    out["prompt_constants"] = prompt_constant_problems(cfg)
    roles = [RoleMapping(protect_op=p, trigger_op=t) for p in ("soak", "grind") for t in ("roast", "boil")]
    out["no_universal_safe_sequence"] = all(not universal_safe_sequences(r) for r in roles)
    family = enumerate_rule_family()
    out["rule_family_size_96"] = len(family) == 96 and len({f.key() for f in family}) == 96
    banks: dict[str, str] = {}
    defects: dict[str, str] = {}
    transfer_ok = True
    for seed in cfg.study.main_seeds:
        w = generate_world(seed, cfg.world, cfg.study.protocol_version)
        transfer = {v.variety_id for v in w.transfer_varieties}
        for room in range(0, 200):
            if transfer & set(room_supply(w, room, cfg.world)):
                transfer_ok = False
        try:
            bank = generate_question_bank(w, cfg.evaluation, cfg.world)
            banks[str(seed)] = bank.bank_hash
        except GeneratorDefect as exc:
            defects[str(seed)] = str(exc)
    out["transfer_varieties_never_spawn"] = transfer_ok
    out["question_banks"] = banks
    out["generator_defects"] = defects
    out["ok"] = (
        not design
        and not out["prompt_constants"]
        and out["no_universal_safe_sequence"]
        and out["rule_family_size_96"]
        and transfer_ok
        and not defects
        and len(banks) == len(cfg.study.main_seeds)
    )
    return out


def _run_test_suite() -> dict[str, Any]:
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"],
                          capture_output=True, text=True, timeout=1800)
    tail = proc.stdout.strip().splitlines()[-3:]
    return {"ok": proc.returncode == 0, "returncode": proc.returncode, "summary": tail}


def freeze_protocol(
    *,
    config_path: str,
    pilot_dir: str,
    output: str,
    allow_dirty: bool = False,
    revisions_path: str = "docs/PILOT_REVISIONS.md",
    run_tests: bool = True,
) -> dict[str, Any]:
    from .agent.study import code_hashes, package_versions
    from .models.params import build_request_params
    from .models.pricing import load_price
    from .storage.db import StudyDB

    problems: list[str] = []
    cfg = load_study_config(config_path)
    status = _git("status", "--porcelain")
    commit = _git("rev-parse", "HEAD")
    if not commit:
        problems.append("code version unidentified (no git commit)")
    # Problems are always recorded.  --allow-dirty only permits writing a
    # development artifact, which is then never marked frozen.
    if status:
        problems.append("working tree is dirty; commit first (freeze is tied to a clean commit)")
    pilot_db = Path(pilot_dir) / "study.sqlite"
    pilot: dict[str, Any] = {"dir": pilot_dir}
    if not pilot_db.exists():
        problems.append(f"pilot study not found at {pilot_dir}")
    else:
        pdb = StudyDB(pilot_db)
        pm = pdb.get_meta("manifest")
        pdb.close()
        pilot.update(
            {
                "adapter": pm["adapter"],
                "synthetic": pm["synthetic"],
                "config_hash": pm["config"]["config_hash"],
                "git": pm["git"],
            }
        )
        if pm["synthetic"]:
            problems.append("pilot was collected with a synthetic adapter; a live pilot is required")
        if pm["study_kind"] != "pilot":
            problems.append(f"{pilot_dir} is a {pm['study_kind']} study, not a pilot")
        pdb = StudyDB(pilot_db)
        pilot_runs = [r for r in pdb.list_runs("pilot")]
        pdb.close()
        used_seeds = {r["seed"] for r in pilot_runs} | set(pm["config"]["config"]["study"]["pilot_seeds"])
        pilot["seeds_used"] = sorted(s for s in used_seeds if s is not None)
        pilot["completed_runs"] = sum(1 for r in pilot_runs if r["status"] in ("horizon", "dead"))
        if not pilot["completed_runs"]:
            problems.append("pilot has no completed trajectories")
        overlap = sorted(used_seeds & set(cfg.study.main_seeds))
        if overlap:
            problems.append(f"main seeds {overlap} were already explored in the pilot")
        if pm["config"]["config_hash"] != cfg.config_hash():
            diff = sorted(
                k for k, v in cfg.section_hashes().items() if pm["config"]["section_hashes"].get(k) != v
            )
            pilot["changed_sections"] = diff
            if not Path(revisions_path).exists():
                problems.append(f"config differs from pilot in {diff} but {revisions_path} documents no revisions")
    if set(cfg.study.pilot_seeds) & set(cfg.study.main_seeds):
        problems.append("pilot and main seeds overlap")
    inv = invariant_checks(cfg)
    if not inv["ok"]:
        problems.append("offline invariants failed: " + canonical_json({k: v for k, v in inv.items() if k != "question_banks"}))
    tests = _run_test_suite() if run_tests else {"ok": None, "skipped": True}
    if run_tests and not tests["ok"]:
        problems.append("offline test suite failed")
    if problems and not allow_dirty:
        return {"ok": False, "problems": problems}
    body = {
        "artifact": "dungeon-gourmet-frozen-protocol",
        "frozen": not problems,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": {"commit": commit, "dirty": bool(status)},
        "config_path": config_path,
        "config": resolved_manifest(cfg),
        "model_request_params": build_request_params(cfg.model),
        "pricing": load_price(cfg.model.name).model_dump(mode="json"),
        "code_hashes": code_hashes(),
        "packages": package_versions(),
        "analysis": ANALYSIS_SPEC,
        "invariants": inv,
        "tests": tests,
        "pilot": pilot,
        "revisions_file": revisions_path if Path(revisions_path).exists() else None,
        "problems": problems,
    }
    body["protocol_hash"] = hash_obj(body)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    return {"ok": not problems, "frozen": body["frozen"], "output": output, "protocol_hash": body["protocol_hash"],
            "problems": problems}


def load_protocol(path: str) -> dict[str, Any]:
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    claimed = body.pop("protocol_hash", None)
    if claimed != hash_obj(body):
        raise ValueError(f"{path}: protocol hash mismatch (artifact modified)")
    body["protocol_hash"] = claimed
    body["_path"] = path
    return body


def config_from_protocol(proto: dict[str, Any]) -> StudyFile:
    return StudyFile.model_validate(proto["config"]["config"])


def verify_protocol_against_code(proto: dict[str, Any], cfg: StudyFile) -> list[str]:
    from .agent.study import code_hashes
    from .models.params import build_request_params

    problems = []
    if not proto.get("frozen"):
        problems.append("protocol artifact is not frozen (created with --allow-dirty or with problems)")
    if proto["config"]["config_hash"] != cfg.config_hash():
        problems.append("configuration hash differs from the frozen protocol")
    now = code_hashes()
    for k, v in proto["code_hashes"].items():
        if now.get(k) != v:
            problems.append(f"code/artifact hash changed since freeze: {k}")
    # The artifact carries its own config; also require that the config file at
    # the frozen commit resolves to the same configuration (anti-forgery).
    frozen_commit = str(proto.get("git", {}).get("commit") or "")
    cfg_path = proto.get("config_path")
    if frozen_commit and cfg_path:
        import yaml

        text = _git("show", f"{frozen_commit}:{Path(cfg_path).as_posix()}")
        try:
            committed = StudyFile.model_validate(yaml.safe_load(text) or {}) if text else None
        except Exception:  # noqa: BLE001 - reported as a problem below
            committed = None
        if committed is None or committed.config_hash() != proto["config"]["config_hash"]:
            problems.append(f"{cfg_path} at the frozen commit does not resolve to the artifact's configuration")
    if build_request_params(cfg.model) != proto["model_request_params"]:
        problems.append("model request parameters differ from the frozen protocol")
    head = _git("rev-parse", "HEAD")
    frozen = str(proto["git"]["commit"])
    if frozen != head:
        # Later commits are acceptable only if they touch documentation alone.
        is_ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", frozen, head],
                                     capture_output=True, timeout=30).returncode == 0
        if not is_ancestor:
            problems.append(f"frozen commit {frozen[:10]} is not an ancestor of HEAD")
        changed = [p for p in _git("diff", "--name-only", f"{frozen}..{head}").splitlines() if p]
        code_changes = [p for p in changed if not (p.endswith(".md") or p.startswith("docs/"))]
        if code_changes:
            problems.append(f"non-documentation files changed since the frozen commit: {code_changes[:10]}")
    dirty = [ln for ln in _git("status", "--porcelain").splitlines() if ln and not ln[3:].endswith(".md")]
    if dirty:
        problems.append("working tree has uncommitted non-documentation changes")
    return problems
