"""Paper tables, figures and numbers recomputed from result bundles only.

``reproduce(main_bundle, pilot_bundles, out_dir)`` needs no database, no API
key and no provider material: it reads the shareable bundles written by
``analysis.bundle.build_bundle`` and writes

* ``numbers.json``  - every number the paper uses, with its definition;
* ``macros.tex``    - LaTeX macros for those numbers (the paper cites macros);
* ``tab_*.tex``     - LaTeX tables;
* ``fig_*.pdf``     - figures;
* ``analysis.md``   - a readable summary of the same numbers.

Analysis status labels.  ``predeclared`` marks the frozen primary/secondary
contrasts at the primary checkpoint (``protocol.ANALYSIS_SPEC``), computed with
the same code (``analysis.paired``) and bootstrap settings as the original
report.  ``frozen report`` / plan-listed secondary analyses (earlier checkpoints,
strata, coverage subsets, costs, gameplay and memory metrics) are descriptive.
``exploratory (post-collection)`` marks analyses added after the main data
existed (cold comparisons, blind-policy selection, writing-rate tests, the
processing-history diagnostic, the window split); none replaces the primary
endpoint.  The unit of replication is
the world (seed): ten main worlds, not thirty runs and not 3,000 questions.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Mapping, Sequence

from ..protocol import ANALYSIS_SPEC
from . import metrics as M
from .bundle import verify_checksums
from .paired import contrasts, paired_differences, seed_block_bootstrap

CONDITIONS = ("self_organized", "raw_archive", "no_memory")
COND_LABEL = {"self_organized": "self-organized", "raw_archive": "raw archive",
              "no_memory": "no persistent files", "no_experience": "no experience (cold)"}
# Reference categorical palette, first three slots (all-pairs validated in light mode), plus muted ink.
COND_COLOR = {"self_organized": "#2a78d6", "raw_archive": "#eb6834", "no_memory": "#1baf7a",
              "no_experience": "#898781"}
COND_MARKER = {"self_organized": "o", "raw_archive": "s", "no_memory": "^", "no_experience": "D"}
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CHECKPOINTS = (50, 100, 200)
PRIMARY_CP = 200
NANO = 1e9


# --------------------------------------------------------------------------- loading


def _parse(v: str) -> Any:
    if v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    if v[:1] in "{[":
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    try:
        return int(v)
    except ValueError:
        pass
    try:
        f = float(v)
        return f if math.isfinite(f) else v
    except ValueError:
        return v


_KEEP_STR = {"question_id", "branch_run_id", "run_id", "parent_run_id", "checkpoint_id", "status_detail"}


def load_csv(path: Path) -> list[dict[str, Any]]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = []
        for r in csv.DictReader(fh):
            rows.append({k: (v if k in _KEEP_STR else _parse(v)) for k, v in r.items()})
        return rows


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class Bundle:
    def __init__(self, path: str | Path, *, verify: bool = True):
        self.path = Path(path)
        if verify:
            bad = verify_checksums(self.path)
            if bad:
                raise ValueError(f"{self.path}: checksum mismatch for {bad}")
        self.info = json.loads((self.path / "bundle_info.json").read_text(encoding="utf-8"))
        self.manifest = json.loads((self.path / "study_manifest.json").read_text(encoding="utf-8"))
        self.ledger = json.loads((self.path / "ledger_summary.json").read_text(encoding="utf-8"))
        self.runs = load_csv(self.path / "runs.csv")
        self.preds = load_csv(self.path / "predictions.csv")
        self.snapshots = load_jsonl(self.path / "snapshot_manifests.jsonl")
        self.banks = load_jsonl(self.path / "question_banks.jsonl")
        self.processing = load_csv(self.path / "processing_history.csv")
        self._requests: list[dict] | None = None
        self._events: list[dict] | None = None

    @property
    def requests(self) -> list[dict]:
        if self._requests is None:
            self._requests = load_jsonl(self.path / "requests.jsonl.gz")
        return self._requests

    @property
    def events(self) -> list[dict]:
        if self._events is None:
            self._events = load_jsonl(self.path / "events.jsonl.gz")
        return self._events

    @property
    def scheduled_seeds(self) -> list[int]:
        return M.scheduled_seeds(self.manifest)

    @property
    def exploration_runs(self) -> list[dict]:
        return [r for r in self.runs if r.get("kind") in ("main", "pilot", "smoke")]


# --------------------------------------------------------------------------- helpers


def _frac(k: int, n: int) -> float | None:
    return (k / n) if n else None


def _boot(diffs: Sequence[float]) -> dict[str, Any]:
    return seed_block_bootstrap(diffs)


def transfer_kind(banks: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """question_id -> 'transfer_single' / 'transfer_pair' for transfer questions."""
    out = {}
    for b in banks:
        for q in b["questions"]:
            if q.get("stratum") == "transfer":
                out[q["question_id"]] = "transfer_single" if int(q["units"]) == 1 else "transfer_pair"
    return out


def _groups(preds: Sequence[Mapping[str, Any]]) -> list[tuple[str, str, int]]:
    out = [("no_experience", "no_experience", 0)] if any(p["kind"] == "no_experience" for p in preds) else []
    cps = sorted({p["scheduled_step"] for p in preds if p["kind"] == "checkpoint"})
    out += [("checkpoint", c, cp) for cp in cps for c in CONDITIONS]
    return out


def _sel(preds, kind, cond, cp):
    return [p for p in preds if p["kind"] == kind and p["condition"] == cond and p["scheduled_step"] == cp]


def accuracy_rows(preds: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per condition x checkpoint: unconditional accuracy, answer coverage and answered-only accuracy."""
    out = []
    for kind, cond, cp in _groups(preds):
        rows = _sel(preds, kind, cond, cp)
        if not rows:
            continue
        final = [r for r in rows if r["final"]]
        correct = sum(1 for r in final if r["primary_correct"])
        abst = sum(1 for r in final if r["abstained"])
        answered = len(final) - abst
        per_run = M.accuracy_by_run(rows, cp, kind=kind)
        accs = [r["accuracy"] for r in per_run if r["accuracy"] is not None]
        out.append({
            "kind": kind, "condition": cond, "checkpoint": cp, "n": len(rows), "final": len(final),
            "missing": len(rows) - len(final), "correct": correct, "abstained": abst, "answered": answered,
            "accuracy": _frac(correct, len(final)), "mean_run_accuracy": mean(accs) if accs else None,
            "coverage": _frac(answered, len(final)), "answered_accuracy": _frac(correct, answered),
            "statuses": dict(sorted(Counter(r["status"] for r in rows).items())),
            "n_worlds": len(per_run),
        })
    return out


def contrast_status(c: Mapping[str, Any]) -> str:
    """``predeclared`` only at the primary checkpoint (ANALYSIS_SPEC names no other checkpoint);
    the frozen report also computes the same contrasts at earlier checkpoints."""
    return "predeclared" if c["checkpoint"] == PRIMARY_CP else "frozen report"


def predeclared_contrasts(b: Bundle) -> list[dict[str, Any]]:
    cps = sorted({p["scheduled_step"] for p in b.preds if p["kind"] == "checkpoint"})
    primary = max(cps)
    return contrasts(b.preds, primary_checkpoint=primary, checkpoints=cps,
                     expected_seeds=b.scheduled_seeds, run_rows=b.exploration_runs)


def cold_contrasts(b: Bundle) -> list[dict[str, Any]]:
    """Exploratory: each condition minus the same world's no-experience accuracy."""
    cold = M.accuracy_by_run(b.preds, 0, kind="no_experience")
    out = []
    for cp in sorted({p["scheduled_step"] for p in b.preds if p["kind"] == "checkpoint"}):
        run_acc = M.accuracy_by_run(b.preds, cp)
        for cond in CONDITIONS:
            rows = [r for r in run_acc if r["condition"] == cond] + cold
            pd = paired_differences(rows, cond, "no_experience", expected_seeds=b.scheduled_seeds)
            boot = _boot(pd.diffs)
            out.append({"a": cond, "b": "no_experience", "checkpoint": cp, "n_worlds": len(pd),
                        "excluded": pd.excluded, "pairs": [{"seed": s, "a": va, "b": vb, "diff": d}
                                                           for s, va, vb, d in pd],
                        "mean": boot["mean"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
                        "worlds_positive": sum(1 for d in pd.diffs if d > 0),
                        "worlds_negative": sum(1 for d in pd.diffs if d < 0),
                        "status": "exploratory (post-collection)"})
    return out


def stratum_rows(b: Bundle) -> list[dict[str, Any]]:
    tk = transfer_kind(b.banks)
    out = []
    for kind, cond, cp in _groups(b.preds):
        rows = [r for r in _sel(b.preds, kind, cond, cp) if r["final"]]
        for stratum in ("basic", "compositional", "transfer", "transfer_single", "transfer_pair"):
            if stratum.startswith("transfer_"):
                rs = [r for r in rows if tk.get(r["question_id"]) == stratum]
            else:
                rs = [r for r in rows if r["stratum"] == stratum]
            k = sum(1 for r in rs if r["primary_correct"])
            ab = sum(1 for r in rs if r["abstained"])
            out.append({"condition": cond, "checkpoint": cp, "stratum": stratum, "n": len(rs), "correct": k,
                        "accuracy": _frac(k, len(rs)), "abstained": ab,
                        "answered_accuracy": _frac(k, len(rs) - ab)})
    return out


COVERAGE_FLAGS = ("exact_outcome_seen", "posterior_identifiable", "experience_identified",
                  "support_in_current_context", "context_identifiable")


def coverage_rows(b: Bundle) -> list[dict[str, Any]]:
    """Accuracy by evidence annotation (condition-specific diagnostic subsets)."""
    out = []
    for kind, cond, cp in _groups(b.preds):
        rows = [r for r in _sel(b.preds, kind, cond, cp) if r["final"]]
        if not rows:
            continue

        def add(name: str, members: list[dict]) -> None:
            k = sum(1 for r in members if r["primary_correct"])
            ab = sum(1 for r in members if r["abstained"])
            out.append({"condition": cond, "checkpoint": cp, "subset": name, "n": len(members), "of": len(rows),
                        "correct": k, "accuracy": _frac(k, len(members)), "abstained": ab})

        for f in COVERAGE_FLAGS:
            add(f + "=true", [r for r in rows if r.get(f"ann_{f}") is True])
            add(f + "=false", [r for r in rows if r.get(f"ann_{f}") is False])
        add("posterior_identifiable & !context_identifiable",
            [r for r in rows if r.get("ann_posterior_identifiable") is True
             and r.get("ann_context_identifiable") is False])
        add("posterior_identifiable & context_identifiable",
            [r for r in rows if r.get("ann_posterior_identifiable") is True
             and r.get("ann_context_identifiable") is True])
        add("not posterior_identifiable",
            [r for r in rows if r.get("ann_posterior_identifiable") is False])
        for s in ("observed", "supported_unseen", "supported_transfer", "unsupported", "prior_identifiable"):
            add("cov_" + s, [r for r in rows if r.get(f"cov_{s}") is True])
    return out


def _branch_costs(b: Bundle) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(lambda: {"cost_nanousd": 0, "attempts": 0})
    for r in b.requests:
        for a in r.get("attempts") or []:
            out[r["run_id"]]["cost_nanousd"] += int(a.get("cost_nanousd") or 0)
            out[r["run_id"]]["attempts"] += 1
    return out


def _q(values: Sequence[float], q: float) -> float | None:
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    pos = (len(v) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def cost_rows(b: Bundle) -> list[dict[str, Any]]:
    """Calls, tokens, cost and time per evaluation branch, by outcome (exploratory)."""
    costs = _branch_costs(b)
    out = []
    for kind, cond, cp in _groups(b.preds):
        rows = [r for r in _sel(b.preds, kind, cond, cp) if r["final"]]
        for outcome, members in (("all", rows), ("answered", [r for r in rows if not r["abstained"]]),
                                 ("abstained", [r for r in rows if r["abstained"]])):
            if not members:
                continue
            c = [costs.get(r["branch_run_id"], {}).get("cost_nanousd", 0) for r in members]
            out.append({
                "condition": cond, "checkpoint": cp, "outcome": outcome, "n": len(members),
                "mean_calls": mean(r["model_requests"] for r in members),
                "mean_input_tokens": mean(r["input_tokens"] for r in members),
                "mean_output_tokens": mean(r["output_tokens"] for r in members),
                "mean_cost_usd": mean(c) / NANO, "total_cost_usd": sum(c) / NANO,
                "median_wall_s": median(r["wall_s"] for r in members),
                "p25_wall_s": _q([r["wall_s"] for r in members], 0.25),
                "p75_wall_s": _q([r["wall_s"] for r in members], 0.75),
                "median_latency_s": median(r["latency_s"] for r in members),
            })
    return out


def spend_breakdown(b: Bundle) -> dict[str, Any]:
    run_cond = {r["run_id"]: (r.get("kind"), r.get("condition")) for r in b.runs}
    # evaluation and no-experience branches are separate runs; map them through their prediction records
    run_cond.update({p["branch_run_id"]: (p.get("kind"), p.get("condition")) for p in b.preds})
    phase_cost: dict[str, int] = defaultdict(int)
    cond_cost: dict[tuple, int] = defaultdict(int)
    attempts = 0
    total = 0
    statuses: Counter = Counter()
    models: Counter = Counter()
    for r in b.requests:
        for a in r.get("attempts") or []:
            c = int(a.get("cost_nanousd") or 0)
            attempts += 1
            total += c
            statuses[a.get("cost_status")] += 1
            models[a.get("actual_model")] += 1
            phase_cost[r["phase"]] += c
            cond_cost[(r["phase"], run_cond.get(r["run_id"], (None, None))[1])] += c
    return {"attempts": attempts, "total_usd": total / NANO, "cost_status": dict(statuses),
            "actual_models": dict(models), "by_phase_usd": {k: v / NANO for k, v in sorted(phase_cost.items())},
            "by_phase_condition_usd": {f"{p}:{c}": v / NANO for (p, c), v in sorted(cond_cost.items(), key=str)}}


def run_rows_summary(b: Bundle) -> dict[str, Any]:
    runs = b.exploration_runs
    rows = []
    for r in sorted(runs, key=lambda r: (r["seed"], CONDITIONS.index(r["condition"]))):
        rows.append({k: r.get(k) for k in ("run_id", "seed", "condition", "status", "env_steps",
                                           "invalid_env_actions", "alive", "final_room", "harmful_consumptions",
                                           "model_requests", "final_health")})
    term: dict[tuple, set] = defaultdict(set)
    for p in b.preds:
        if p["kind"] == "checkpoint" and p.get("terminal_substitute"):
            term[(p["condition"], p["scheduled_step"])].add((p["parent_run_id"], p["actual_step"]))
    return {
        "runs": rows,
        "n_runs": len(rows),
        "total_env_steps": sum(r["env_steps"] for r in rows),
        "total_invalid_env_actions": sum(r["invalid_env_actions"] or 0 for r in rows),
        "planned_env_steps": len(rows) * int(b.manifest["config"]["config"]["study"]["main_horizon"]
                                             if b.info["study_kind"] == "main"
                                             else b.manifest["config"]["config"]["study"]["pilot_horizon"]),
        "by_condition": {c: {"runs": sum(1 for r in rows if r["condition"] == c),
                             "reached_horizon": sum(1 for r in rows if r["condition"] == c and r["status"] == "horizon"),
                             "died": sum(1 for r in rows if r["condition"] == c and r["status"] == "dead"),
                             "env_steps": sum(r["env_steps"] for r in rows if r["condition"] == c),
                             "mean_rooms": mean(r["final_room"] for r in rows if r["condition"] == c),
                             "mean_harmful": mean(r["harmful_consumptions"] for r in rows if r["condition"] == c),
                             "min_steps": min(r["env_steps"] for r in rows if r["condition"] == c)}
                         for c in CONDITIONS if any(r["condition"] == c for r in rows)},
        "terminal_substitutes": {f"{c}@{cp}": sorted(v) for (c, cp), v in sorted(term.items(), key=str)},
    }


def write_rows(b: Bundle) -> list[dict[str, Any]]:
    """Per self-organized exploration run: every way a workspace could have changed."""
    parent_of = {p["branch_run_id"]: p.get("parent_run_id") for p in b.preds}
    emitted: dict[tuple, Counter] = defaultdict(Counter)
    responses: Counter = Counter()  # completed exploration responses per run (each one offered every tool)
    for r in b.requests:
        rid = r["run_id"]
        parent = parent_of.get(rid, rid)
        if r["phase"] == "exploration" and r.get("status") == "completed":
            responses[rid] += 1
        for n in r.get("tool_call_names") or []:
            if n and n.startswith("files_"):
                emitted[(parent, r["phase"])][n] += 1
    ver_changes: Counter = Counter()
    for e in b.events:
        if e.get("condition") == "self_organized" and e["refs"]["memory_version_before"] != e["refs"]["memory_version_after"]:
            ver_changes[e["run_id"]] += 1
    snaps = defaultdict(dict)
    for s in b.snapshots:
        if s["scheduled_step"] is not None:  # terminal snapshots carry no scheduled step
            snaps[s["run_id"]][s["scheduled_step"]] = (s["files"], s["bytes"])
    out = []
    for r in sorted((r for r in b.exploration_runs if r["condition"] == "self_organized"), key=lambda r: r["seed"]):
        rid = r["run_id"]
        ex = emitted[(rid, "exploration")]
        ev = emitted[(rid, "evaluation")]
        out.append({
            "run_id": rid, "seed": r["seed"], "status": r["status"], "env_steps": r["env_steps"],
            "emitted_write": ex["files_write"], "emitted_delete": ex["files_delete"],
            "write_ok": r["files_write_ok"], "write_calls": r["files_write_calls"],
            "delete_calls": r["files_delete_calls"], "overwrites": r["overwrites"],
            "first_write_step": r["first_write_step"],
            "list_calls": r["files_list_calls"], "read_calls": r["files_read_calls"],
            "search_calls": r["files_search_calls"], "memory_version_changes": ver_changes[rid],
            "eval_emitted_write": ev["files_write"], "eval_emitted_delete": ev["files_delete"],
            "eval_file_calls": sum(ev.values()),
            "exploration_responses": responses[rid],
            "checkpoint_files": {cp: snaps[rid].get(cp, (None, None))[0] for cp in sorted(snaps[rid])},
            "checkpoint_bytes": {cp: snaps[rid].get(cp, (None, None))[1] for cp in sorted(snaps[rid])},
        })
    return out


def processing_summary(b: Bundle) -> list[dict[str, Any]]:
    out = []
    for cond in CONDITIONS:
        rows = [r for r in b.processing if r["condition"] == cond]
        if not rows:
            continue
        ages = [r["oldest_shown_op_age_steps"] for r in rows if r["oldest_shown_op_age_steps"] is not None]
        out.append({
            "condition": cond, "decisions": len(rows), "runs": len({r["run_id"] for r in rows}),
            "mean_ops_shown": mean(r["ops_shown"] for r in rows),
            "max_ops_on_component": max(r["max_ops_on_component"] for r in rows),
            "share_decisions_with_ops": _frac(sum(1 for r in rows if r["ops_shown"] > 0), len(rows)),
            "share_decisions_op_outside_history": _frac(sum(1 for r in rows if r["ops_outside_history"] > 0), len(rows)),
            "mean_ops_outside_history": mean(r["ops_outside_history"] for r in rows),
            "max_ops_outside_history": max(r["ops_outside_history"] for r in rows),
            "share_decisions_repeated_op": _frac(sum(1 for r in rows if r["components_with_repeated_op"] > 0),
                                                 len(rows)),
            "median_oldest_op_age": median(ages) if ages else None,
            "max_oldest_op_age": max(ages) if ages else None,
            "mean_history_blocks_visible": mean(r["history_blocks_visible"] for r in rows),
            "median_history_span_steps": median(r["env_step"] - r["oldest_visible_history_step"] for r in rows
                                                if r["oldest_visible_history_step"] is not None),
            "reconstruction_mismatches": sum(r["reconstruction_mismatches"] for r in rows),
        })
    return out


def baselines(b: Bundle) -> dict[str, Any]:
    from ..config import StudyFile
    from ..env.baselines import baseline_report

    cfg = StudyFile.model_validate(b.manifest["config"]["config"])
    seeds = b.scheduled_seeds
    horizon = cfg.study.main_horizon if b.info["study_kind"] == "main" else cfg.study.pilot_horizon
    rep = baseline_report(seeds, horizon, cfg.world, protocol_version=cfg.study.protocol_version)
    summ = {s["policy"]: s for s in rep["summary"]}
    fixed = [s for s in rep["summary"] if s["policy"] not in ("oracle", "always_move", "rations_only", "blind_consume")]
    survive_all = [s for s in fixed if s["survived"] == len(seeds)]
    best = sorted(survive_all, key=lambda s: (s["mean_harmful"], -s["mean_rooms"]))[:1]
    most_rooms = sorted(survive_all, key=lambda s: (-s["mean_rooms"], s["mean_harmful"]))[:1]
    blind = [s for s in rep["summary"] if s["policy"] != "oracle"]
    ranked = sorted(blind, key=lambda s: (-s["survived"], -s["mean_rooms"], s["mean_harmful"]))
    near = [s for s in blind if s["survived"] >= len(seeds) - 1]
    best_rooms_near = sorted(near, key=lambda s: (-s["mean_rooms"], s["mean_harmful"]))[:1]
    return {
        "seeds": seeds, "horizon": horizon,
        "named": {k: summ[k] for k in ("oracle", "always_move", "rations_only", "blind_consume")},
        "blind_policies": len(blind),
        "blind_survival_distribution": dict(sorted(Counter(s["survived"] for s in blind).items())),
        "blind_top_by_survival_then_rooms": ranked[:5],
        "blind_most_rooms_surviving_at_least_n_minus_1": best_rooms_near[0] if best_rooms_near else None,
        "fixed_recipe_policies": len(fixed),
        "fixed_recipe_policies_surviving_all_worlds": len(survive_all),
        "fixed_least_harm_surviving_all": best[0] if best else None,
        "fixed_most_rooms_surviving_all": most_rooms[0] if most_rooms else None,
        "fixed_min_mean_harmful": min(s["mean_harmful"] for s in fixed),
        "max_harmless_classes_by_roles": {k: v["max_harmless_classes"] for k, v in rep["blind_sequences"].items()},
        "universal_safe_sequences": sum(len(v["universal_safe_sequences"]) for v in rep["blind_sequences"].values()),
    }


def blind_vs_agents(base: Mapping[str, Any], runs: Mapping[str, Any], seeds: Sequence[int], horizon: int,
                    cfg_world: Any, protocol_version: str) -> dict[str, Any]:
    """How the selected blind policy relates to the whole blind family (exploratory; selected on these worlds)."""
    from ..env.baselines import baseline_report

    rep = baseline_report(seeds, horizon, cfg_world, protocol_version=protocol_version)
    blind = [s for s in rep["summary"] if s["policy"] != "oracle"]
    hungry = [s for s in blind if "@hungry" in s["policy"]]
    by = runs["by_condition"]
    best_rooms = max(v["mean_rooms"] for v in by.values())
    least_harm = min(v["mean_harmful"] for v in by.values())

    def beats(s):  # more rooms AND fewer harmful meals than every agent condition (means)
        return s["mean_rooms"] > best_rooms and s["mean_harmful"] < least_harm

    beating = sorted((s for s in blind if beats(s)), key=lambda s: (-s["mean_rooms"], s["mean_harmful"]))
    surv = [s["survived"] for s in beating]
    return {
        "selection": "most rooms among blind policies surviving at least n-1 of the same worlds (chosen post hoc)",
        "comparison": "means across worlds; a policy 'beats' every condition if its mean rooms exceed and its mean "
                      "harmful meals fall below every condition's mean",
        "blind_beating_policies": [{k: s[k] for k in ("policy", "survived", "n_worlds", "mean_rooms", "mean_harmful")}
                                   for s in beating],
        "blind_beating_survival_min": min(surv) if surv else None,
        "blind_beating_survival_max": max(surv) if surv else None,
        "blind_surviving_all_worlds": [{k: s[k] for k in ("policy", "survived", "mean_rooms", "mean_harmful")}
                                       for s in blind if s["survived"] == len(seeds)],
        "blind_policies": len(blind),
        "hungry_policies": len(hungry),
        "blind_beating_all_conditions_on_rooms_and_harm": sum(1 for s in blind if beats(s)),
        "hungry_beating_all_conditions_on_rooms_and_harm": sum(1 for s in hungry if beats(s)),
        "hungry_median_rooms": median(s["mean_rooms"] for s in hungry),
        "hungry_median_harmful": median(s["mean_harmful"] for s in hungry),
        "agent_best_mean_rooms": best_rooms,
        "agent_least_mean_harmful": least_harm,
    }


def writing_comparison(writes_main: Sequence[Mapping[str, Any]], pilots: Mapping[str, Mapping[str, Any]]) -> dict:
    """Runs with at least one successful workspace write, per round (descriptive counts only).

    No significance test is computed: the pilot rounds reuse the same two worlds under different protocol states,
    so pooling them, or treating a post-hoc pilot/main split as a sample comparison, has no exchangeability basis.
    """
    main_w = sum(1 for w in writes_main if (w["write_ok"] or 0) > 0)
    out = {"main": [main_w, len(writes_main)]}
    for k, p in pilots.items():
        out[k] = [p["self_runs_writing"], p["self_runs"]]
    out["first_write_steps_r3"] = [w["first_write_step"] for w in (pilots.get("pilot_r3") or {}).get("writes", [])]
    return out


def pilot_summary(b: Bundle) -> dict[str, Any]:
    acc = accuracy_rows(b.preds)
    writes = write_rows(b)
    return {
        "label": b.info["label"], "collection_commit": b.info["collection_commit"],
        "config_hash": b.info["config_hash"],
        "max_requests_per_question": b.manifest["config"]["config"]["evaluation"]["max_requests_per_question"],
        "accuracy": acc,
        "self_runs_writing": sum(1 for w in writes if (w["write_ok"] or 0) > 0),
        "self_runs": len(writes),
        "successful_writes": sum(w["write_ok"] or 0 for w in writes),
        "writes": writes,
        "raw_abstained_by_seed_and_cp": dict(sorted(Counter(
            f"s{p['seed']}@{p['scheduled_step']}" for p in b.preds
            if p["condition"] == "raw_archive" and p["status"] == "abstained").items())),
        "spend_usd": spend_breakdown(b)["total_usd"],
    }


# --------------------------------------------------------------------------- formatting


def pct(x: float | None, digits: int = 1) -> str:
    return "NA" if x is None else f"{100 * x:.{digits}f}"


def f3(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "NA"
    x = round(x, 3) + 0.0  # drop float residue and negative zero (-1e-17 -> +0.000)
    return f"{x:+.3f}" if signed else f"{x:.3f}"


def latex_escape(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
            .replace("#", r"\#").replace("−", "$-$"))


def tex_table(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]], *, align: str, caption: str,
              label: str, note: str | None = None, size: str = r"\small",
              placement: str = "tbp") -> None:
    lines = [rf"\begin{{table}}[{placement}]", r"\centering", size, rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        if r == "midrule":
            lines.append(r"\midrule")
        else:
            lines.append(" & ".join(str(c) for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\vspace{2pt}{\footnotesize " + note + "}"]
    lines += [r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


_DIGITS = ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")


def _macro_name(key: str) -> str:
    """LaTeX-safe macro name: letters only (digits are spelled out), CamelCase, ``dg`` prefix."""
    out, up = [], True
    for ch in key:
        if ch.isalpha():
            out.append(ch.upper() if up else ch)
            up = False
        elif ch.isdigit():
            out.append(_DIGITS[int(ch)])
            up = True
        else:
            up = True
    return "dg" + "".join(out)


# --------------------------------------------------------------------------- figures


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 8.5, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    return plt


DODGE = {"self_organized": -4.0, "raw_archive": 0.0, "no_memory": 4.0}


def _line(ax, xs, ys, cond):
    ax.plot([x + DODGE[cond] for x in xs], ys, color=COND_COLOR[cond], marker=COND_MARKER[cond], lw=2, ms=5.5,
            mec=COND_COLOR[cond], mew=0, label=COND_LABEL[cond])


def _cold_line(ax, y, label=True):
    ax.axhline(y, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    if label:
        ax.annotate("no experience", (1.0, y), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                    textcoords="offset points", ha="right", va="bottom", color=INK2, fontsize=7)


def fig_accuracy(acc: Sequence[Mapping[str, Any]], path: Path) -> None:
    plt = _mpl()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), constrained_layout=True)
    cold = next((r for r in acc if r["kind"] == "no_experience"), None)
    panels = (("accuracy", "Accuracy (unanswered = wrong)", (0.45, 0.80)),
              ("coverage", "Answer coverage", (0.70, 1.02)),
              ("answered_accuracy", "Accuracy among answered\n(selection-biased; descriptive)", (0.45, 0.85)))
    for ax, (key, title, ylim) in zip(axes, panels):
        for cond in CONDITIONS:
            pts = sorted((r["checkpoint"], r[key]) for r in acc if r["condition"] == cond and r[key] is not None)
            if pts:
                xs, ys = zip(*pts)
                _line(ax, xs, ys, cond)
        if cold is not None and cold[key] is not None and key != "coverage":
            _cold_line(ax, cold[key])
        ax.set_xticks(CHECKPOINTS)
        ax.set_xlabel("checkpoint (environment step)")
        ax.set_title(title, loc="left")
        ax.set_ylim(*ylim)
        ax.set_xlim(35, 215)
    axes[1].annotate("self-organized and no persistent files:\nevery question answered", (125, 0.985),
                     ha="center", va="top", fontsize=6.5, color=INK2)
    axes[0].legend(loc="lower left", fontsize=6.5, handlelength=1.6)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def fig_forest(items: Sequence[Mapping[str, Any]], path: Path) -> None:
    """Paired world-level differences at the primary checkpoint with 95% seed-block intervals."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    fig.subplots_adjust(left=0.37, right=0.80, top=0.97, bottom=0.17)
    ys = list(range(len(items)))[::-1]
    for y, it in zip(ys, items):
        diffs = [p["diff"] for p in it["pairs"]]
        ax.scatter(diffs, [y] * len(diffs), s=12, color=MUTED, alpha=0.6, lw=0, zorder=2)
        ax.plot([it["ci_low"], it["ci_high"]], [y, y], color=INK2, lw=1.8, zorder=3, solid_capstyle="butt")
        ax.scatter([it["mean"]], [y], s=46, color=COND_COLOR.get(it["a"], INK), marker=COND_MARKER.get(it["a"], "o"),
                   lw=0, zorder=4)
        ax.annotate(
            f"{it['mean']:+.3f}  [{it['ci_low']:+.3f}, {it['ci_high']:+.3f}]".replace("-", "\u2212"),
            (1.0, y),
            xycoords=("axes fraction", "data"),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=7,
            color=INK,
        )
    if any(not i.get("predeclared") for i in items):
        k = sum(1 for i in items if i.get("predeclared"))
        ax.axhline(ys[k - 1] - 0.5, color=AXIS, lw=0.8)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{COND_LABEL[i['a']]} − {COND_LABEL[i['b']]}" + ("  (primary)" if i.get("primary") else "")
                        + ("" if i.get("predeclared") else "  †") for i in items], fontsize=7.5, color=INK)
    ax.tick_params(axis="y", length=0)
    lim = max([0.3] + [abs(v) for it in items for v in [p["diff"] for p in it["pairs"]]
                       + [it["ci_low"], it["ci_high"]]]) + 0.03
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("paired accuracy difference at step 200 (grey dot = one world; bar = 95% interval)")
    ax.grid(axis="y", visible=False)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def fig_strata(strata: Sequence[Mapping[str, Any]], path: Path) -> None:
    import numpy as np

    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7.0, 2.3), constrained_layout=True)
    names = ("basic", "compositional", "transfer_single", "transfer_pair")
    labels = ("basic", "compositional", "transfer (single unit)", "transfer (two units)")
    groups = [("no_experience", 0)] + [(c, PRIMARY_CP) for c in CONDITIONS]
    x = np.arange(len(names))
    w = 0.2
    for i, (cond, cp) in enumerate(groups):
        vals = []
        for s in names:
            r = next((r for r in strata if r["condition"] == cond and r["checkpoint"] == cp and r["stratum"] == s), None)
            vals.append(r["accuracy"] if r and r["accuracy"] is not None else float("nan"))
        ax.bar(x + (i - 1.5) * w, vals, width=w * 0.88, color=COND_COLOR[cond], lw=0,
               label=COND_LABEL[cond] + (" (step 200)" if cond != "no_experience" else ""))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, color=INK2)
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy (unanswered = wrong)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def fig_cost(cost: Sequence[Mapping[str, Any]], path: Path) -> None:
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), constrained_layout=True)
    for ax, key, title, top in ((axes[0], "mean_calls", "Model calls per question (mean)", 6.6),
                                (axes[1], "median_wall_s", "Wall time per question (median, s)", None)):
        for cond in CONDITIONS:
            pts = sorted((r["checkpoint"], r[key]) for r in cost if r["condition"] == cond and r["outcome"] == "all")
            if pts:
                xs, ys = zip(*pts)
                _line(ax, xs, ys, cond)
        cold = next((r for r in cost if r["condition"] == "no_experience" and r["outcome"] == "all"), None)
        if cold:
            _cold_line(ax, cold[key])
        ax.set_xticks(CHECKPOINTS)
        ax.set_xlim(35, 215)
        ax.set_ylim(0, top)
        ax.set_title(title, loc="left")
        ax.set_xlabel("checkpoint (environment step)")
    axes[0].axhline(6, color=INK2, lw=0.8)
    axes[0].annotate("limit: 6 calls", (40, 6), xytext=(0, -9), textcoords="offset points", fontsize=7, color=INK2)
    axes[0].legend(loc="center right", fontsize=6.5)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def fig_gameplay(runs: Mapping[str, Any], base: Mapping[str, Any], path: Path) -> None:
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    fig.subplots_adjust(left=0.27, right=0.98, top=0.9, bottom=0.2, wspace=0.08)
    rows = runs["runs"]
    entries = [(COND_LABEL[c] + " (Luna)", [r for r in rows if r["condition"] == c], COND_COLOR[c], COND_MARKER[c])
               for c in CONDITIONS]
    extra = [("oracle (knows the rules)", base["named"]["oracle"]), ("blind: always move", base["named"]["always_move"])]
    if base.get("blind_most_rooms_surviving_at_least_n_minus_1"):
        extra.append(("blind: fixed recipe, eat when hungry", base["blind_most_rooms_surviving_at_least_n_minus_1"]))
    if base.get("fixed_most_rooms_surviving_all"):
        extra.append(("blind: fixed recipe, always eat", base["fixed_most_rooms_surviving_all"]))
    for ax, key, bkey, title in ((axes[0], "final_room", "mean_rooms", "Rooms reached"),
                                 (axes[1], "harmful_consumptions", "mean_harmful", "Harmful meals")):
        labels = []
        for i, (lab, rs, col, mk) in enumerate(entries):
            vals = [r[key] for r in rs]
            ax.scatter(vals, [i] * len(vals), color=col, marker=mk, s=15, alpha=0.75, lw=0)
            ax.plot([mean(vals)] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.8)
            labels.append(lab)
        for j, (lab, s) in enumerate(extra, start=len(entries)):
            ax.scatter([s[bkey]], [j], color=MUTED, marker="D", s=24, lw=0)
            labels.append(lab)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7, color=INK2)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    fig.text(0.27, 0.01, "dots: one world (agent); bar: mean over 10 worlds; diamonds: baseline mean over the same "
             "10 worlds", fontsize=6.5, color=INK2, va="bottom")
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


# --------------------------------------------------------------------------- entry point


def reproduce(main_bundle: str | Path, pilot_bundles: Mapping[str, str | Path], out_dir: str | Path,
              *, figures: bool = True, run_baselines: bool = True,
              preflight_bundle: str | Path | None = None) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    b = Bundle(main_bundle)
    pilots = {k: Bundle(v) for k, v in pilot_bundles.items()}
    acc = accuracy_rows(b.preds)
    pre = predeclared_contrasts(b)
    cold = cold_contrasts(b)
    strata = stratum_rows(b)
    cov = coverage_rows(b)
    cost = cost_rows(b)
    spend = spend_breakdown(b)
    runs = run_rows_summary(b)
    writes = write_rows(b)
    proc = processing_summary(b)
    base = baselines(b) if run_baselines else None
    if base is not None:
        from ..config import StudyFile

        cfg = StudyFile.model_validate(b.manifest["config"]["config"])
        base["vs_agents"] = blind_vs_agents(base, runs, b.scheduled_seeds, base["horizon"], cfg.world,
                                            cfg.study.protocol_version)
    pil = {k: pilot_summary(p) for k, p in pilots.items()}
    pil_runs = {k: run_rows_summary(p) for k, p in pilots.items()}
    for c in pre:
        c["status"] = contrast_status(c)
    pre_spend = spend_breakdown(Bundle(preflight_bundle)) if preflight_bundle else None
    live_total = spend["total_usd"] + sum(p["spend_usd"] for p in pil.values()) + (pre_spend or {}).get("total_usd", 0)
    numbers = {
        "writing_comparison": writing_comparison(writes, pil),
        "preflight_spend": pre_spend,
        "live_total_usd": live_total,
        "status_note": ("predeclared = ANALYSIS_SPEC contrasts at step 200; frozen report / plan-listed secondary "
                        "analyses are descriptive; exploratory (post-collection) = analyses added after collection"),
        "bundle": b.info, "analysis_spec": ANALYSIS_SPEC, "accuracy": acc, "predeclared_contrasts": pre,
        "cold_contrasts": cold, "strata": strata, "coverage": cov, "cost": cost, "spend": spend, "runs": runs,
        "writes": writes, "processing_history": proc, "baselines": base, "pilots": pil, "pilot_runs": pil_runs,
        "pilot_spend_usd": {k: p["spend_usd"] for k, p in pil.items()},
        "audits": {k: _audit_summary(bb) for k, bb in {"main_v1": b, **pilots}.items()},
    }
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1, sort_keys=True, default=str), encoding="utf-8",
                                      newline="\n")
    macros = _macros(numbers)
    (out / "macros.tex").write_text("% generated by dungeon_gourmet.analysis.paper; do not edit\n"
                                    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())),
                                    encoding="utf-8", newline="\n")
    _tables(numbers, out)
    if figures:
        fig_accuracy(acc, out / "fig_accuracy.pdf")
        items = []
        for c in pre:
            if c["checkpoint"] == PRIMARY_CP:
                bs = c["bootstrap"]
                items.append({**c, "mean": bs["mean"], "ci_low": bs["ci_low"], "ci_high": bs["ci_high"],
                              "predeclared": True, "primary": c.get("primary", False)})
        for c in cold:
            if c["checkpoint"] == PRIMARY_CP:
                items.append({**c, "predeclared": False, "primary": False})
        fig_forest(items, out / "fig_forest.pdf")
        fig_strata(strata, out / "fig_strata.pdf")
        fig_cost(cost, out / "fig_cost.pdf")
        if base:
            fig_gameplay(runs, base, out / "fig_gameplay.pdf")
    (out / "analysis.md").write_text(_markdown(numbers, macros), encoding="utf-8", newline="\n")
    return {"out": str(out), "macros": len(macros)}


def _audit_summary(b: Bundle) -> dict[str, Any] | None:
    """The private-tier audit copied into the bundle (produced in the original-data environment)."""
    p = b.path / "audit.json"
    if not p.exists():
        return None
    a = json.loads(p.read_text(encoding="utf-8"))
    return {"ok": a.get("ok"), "checks": {k: {"ok": v.get("ok"), "details": v.get("details")}
                                          for k, v in (a.get("checks") or {}).items()}}


def _find(rows, **kw):
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def _macros(n: Mapping[str, Any]) -> dict[str, str]:
    m: dict[str, str] = {}

    def put(key: str, val: Any) -> None:
        m[_macro_name(key)] = str(val)

    def num(x: int) -> str:
        return f"{x:,}".replace(",", "{,}")

    for r in n["accuracy"]:
        tag = f"{r['condition']} {r['checkpoint']}"
        put(f"acc {tag}", pct(r["accuracy"]))
        put(f"correct {tag}", r["correct"])
        put(f"final {tag}", r["final"])
        put(f"abst {tag}", r["abstained"])
        put(f"answered {tag}", r["answered"])
        put(f"cov {tag}", pct(r["coverage"]))
        put(f"ansacc {tag}", pct(r["answered_accuracy"]))
    for c in n["predeclared_contrasts"]:
        tag = f"{c['a']} {c['b']} {c['checkpoint']}"
        put(f"diff {tag}", f3(c["bootstrap"]["mean"], True))
        put(f"lo {tag}", f3(c["bootstrap"]["ci_low"], True))
        put(f"hi {tag}", f3(c["bootstrap"]["ci_high"], True))
        put(f"nw {tag}", c["n_worlds"])
    for c in n["cold_contrasts"]:
        tag = f"cold {c['a']} {c['checkpoint']}"
        put(f"diff {tag}", f3(c["mean"], True))
        put(f"lo {tag}", f3(c["ci_low"], True))
        put(f"hi {tag}", f3(c["ci_high"], True))
        put(f"pos {tag}", c["worlds_positive"])
        put(f"neg {tag}", c["worlds_negative"])
    s = n["spend"]
    put("main attempts", num(s["attempts"]))
    put("main cost", f"{s['total_usd']:.2f}")
    put("main cost exploration", f"{s['by_phase_usd'].get('exploration', 0):.2f}")
    put("main cost evaluation", f"{s['by_phase_usd'].get('evaluation', 0):.2f}")
    put("main cost noexp", f"{s['by_phase_usd'].get('no_experience', 0):.2f}")
    r = n["runs"]
    put("total env steps", num(r["total_env_steps"]))
    put("planned env steps", num(r["planned_env_steps"]))
    put("invalid env actions", r["total_invalid_env_actions"])
    put("runs horizon", sum(v["reached_horizon"] for v in r["by_condition"].values()))
    put("runs died", sum(v["died"] for v in r["by_condition"].values()))
    for cond, v in r["by_condition"].items():
        put(f"died {cond}", v["died"])
        put(f"rooms {cond}", f"{v['mean_rooms']:.1f}")
        put(f"harm {cond}", f"{v['mean_harmful']:.1f}")
        put(f"steps {cond}", num(v["env_steps"]))
    w = n["writes"]
    put("self writes emitted", sum(x["emitted_write"] for x in w))
    put("self deletes emitted", sum(x["emitted_delete"] for x in w))
    put("self eval writes emitted", sum(x["eval_emitted_write"] for x in w))
    put("self file calls", sum(x["list_calls"] + x["read_calls"] + x["search_calls"] for x in w))
    put("self exploration responses", num(sum(x["exploration_responses"] for x in w)))
    put("self eval file calls", sum(x["eval_file_calls"] for x in w))
    for k, p in n["pilots"].items():
        put(f"{k} writes", p["successful_writes"])
        put(f"{k} runs writing", p["self_runs_writing"])
        put(f"{k} cost", f"{p['spend_usd']:.2f}")
        for a in p["accuracy"]:
            if a["condition"] == "raw_archive":
                put(f"{k} raw abst {a['checkpoint']}", a["abstained"])
                put(f"{k} raw n {a['checkpoint']}", a["final"])
    put("pilot cost total", f"{sum(p['spend_usd'] for p in n['pilots'].values()):.2f}")
    if n.get("preflight_spend"):
        put("preflight cost", f"{n['preflight_spend']['total_usd']:.4f}")
        put("preflight attempts", n["preflight_spend"]["attempts"])
    put("live total cost", f"{n['live_total_usd']:.2f}")
    wc = n.get("writing_comparison") or {}
    if wc.get("first_write_steps_r3") is not None:
        steps = [s for s in wc["first_write_steps_r3"] if s is not None]
        put("rthree first write steps", " and ".join(str(s) for s in sorted(steps)))
    va = (n.get("baselines") or {}).get("vs_agents")
    if va:
        put("hungry policies", va["hungry_policies"])
        put("hungry beat all", va["hungry_beating_all_conditions_on_rooms_and_harm"])
        put("blind beat all", va["blind_beating_all_conditions_on_rooms_and_harm"])
        put("hungry median rooms", f"{va['hungry_median_rooms']:.1f}")
        put("hungry median harm", f"{va['hungry_median_harmful']:.1f}")
        if va.get("blind_beating_survival_min") is not None:
            put("blind beat surv min", va["blind_beating_survival_min"])
            put("blind beat surv max", va["blind_beating_survival_max"])
        alls = va.get("blind_surviving_all_worlds") or []
        put("blind survive all", len(alls))
        if alls:
            put("blind survive all rooms min", f"{min(s['mean_rooms'] for s in alls):.1f}")
            put("blind survive all rooms max", f"{max(s['mean_rooms'] for s in alls):.1f}")
    for row in n["processing_history"]:
        c = row["condition"]
        put(f"proc share outside {c}", pct(row["share_decisions_op_outside_history"], 0))
        put(f"proc max age {c}", row["max_oldest_op_age"])
        put(f"proc max ops {c}", row["max_ops_on_component"])
    if n["baselines"]:
        bb = n["baselines"]
        o = bb["named"]["oracle"]
        put("oracle survived", o["survived"])
        put("oracle rooms", f"{o['mean_rooms']:.1f}")
        put("oracle harm", f"{o['mean_harmful']:.1f}")
        put("fixed policies", bb["fixed_recipe_policies"])
        put("fixed survive all", bb["fixed_recipe_policies_surviving_all_worlds"])
        if bb["fixed_least_harm_surviving_all"]:
            fl = bb["fixed_least_harm_surviving_all"]
            put("fixed best harm", f"{fl['mean_harmful']:.1f}")
            put("fixed best rooms", f"{fl['mean_rooms']:.1f}")
        put("max harmless classes", max(bb["max_harmless_classes_by_roles"].values()))
        hb = bb.get("blind_most_rooms_surviving_at_least_n_minus_1")
        if hb:
            put("hungry blind survived", hb["survived"])
            put("hungry blind rooms", f"{hb['mean_rooms']:.1f}")
            put("hungry blind harm", f"{hb['mean_harmful']:.1f}")
            put("hungry blind policy", r"\texttt{" + latex_escape(hb["policy"]) + "}")
        fm = bb.get("fixed_most_rooms_surviving_all")
        if fm:
            put("fixed all rooms", f"{fm['mean_rooms']:.1f}")
            put("fixed all harm", f"{fm['mean_harmful']:.1f}")
        put("always move rooms", f"{bb['named']['always_move']['mean_rooms']:.1f}")
        put("blind policies", bb["blind_policies"])
    raw_ab = [c for c in n["cost"] if c["condition"] == "raw_archive" and c["outcome"] == "abstained"]
    put("raw abst all six", "yes" if all(abs(c["mean_calls"] - 6) < 1e-9 for c in raw_ab) else "no")
    return m


def _tables(n: Mapping[str, Any], out: Path) -> None:
    acc = n["accuracy"]
    rows = []
    for r in acc:
        rows.append([latex_escape(COND_LABEL[r["condition"]]), r["checkpoint"] if r["kind"] == "checkpoint" else "--",
                     f"{r['correct']}/{r['final']}", pct(r["accuracy"]), r["abstained"], pct(r["coverage"]),
                     pct(r["answered_accuracy"])])
    tex_table(out / "tab_accuracy.tex",
              ["condition", "step", "correct / scored", "acc. \\%", "unanswered", "coverage \\%",
               "acc. answered \\%"], rows, align="lrrrrrr",
              caption="Prediction accuracy on the fixed bank (10 worlds $\\times$ 30 questions per cell). "
                      "Unanswered questions (no \\texttt{submit\\_prediction} within six calls) count as wrong in "
                      "the accuracy column. Accuracy among answered questions is selection-biased and descriptive.",
              label="tab:accuracy", placement="!htbp")
    rows = []
    for c in n["predeclared_contrasts"]:
        bs = c["bootstrap"]
        rows.append([latex_escape(f"{COND_LABEL[c['a']]} − {COND_LABEL[c['b']]}") + (" (primary)" if c.get("primary")
                                                                                      else ""),
                     c["checkpoint"], c["n_worlds"], f"${f3(bs['mean'], True)}$",
                     f"$[{f3(bs['ci_low'], True)},\\,{f3(bs['ci_high'], True)}]$", contrast_status(c)])
    rows.append("midrule")
    for c in n["cold_contrasts"]:
        rows.append([latex_escape(f"{COND_LABEL[c['a']]} − no experience"), c["checkpoint"], c["n_worlds"],
                     f"${f3(c['mean'], True)}$", f"$[{f3(c['ci_low'], True)},\\,{f3(c['ci_high'], True)}]$",
                     f"exploratory ({c['worlds_positive']}+/{c['worlds_negative']}$-$)"])
    tex_table(out / "tab_contrasts.tex", ["contrast", "step", "worlds", "mean diff.", "95\\% interval", "status"],
              rows, align="lrrrcl",
              caption="World-paired accuracy differences with 95\\% percentile seed-block bootstrap intervals "
                      "(10{,}000 draws, PCG64 seed 20261126; worlds resampled). \\emph{Predeclared}: primary and "
                      "secondary contrasts at the primary checkpoint (step 200). \\emph{Frozen report}: the same "
                      "contrasts computed by the frozen report pipeline at secondary checkpoints (steps 50 and 100). "
                      "\\emph{Exploratory}: post-collection comparisons against the same world's cold diagnostic "
                      "(worlds above/below zero in parentheses). Non-primary intervals are descriptive without "
                      "multiplicity adjustment.",
              label="tab:contrasts", placement="!htbp")
    rows = []
    for st, lab in (("basic", "basic"), ("compositional", "compositional"), ("transfer_single", "transfer, single"),
                    ("transfer_pair", "transfer, pair")):
        cells = [lab]
        for cond, cp in [("no_experience", 0)] + [(c, PRIMARY_CP) for c in CONDITIONS]:
            r = _find(n["strata"], condition=cond, checkpoint=cp, stratum=st)
            cells.append(f"{r['correct']}/{r['n']}" + (f" ({r['abstained']} u.)" if r["abstained"] else ""))
        rows.append(cells)
    tex_table(out / "tab_strata.tex", ["stratum", "no experience", "self-org.@200", "raw archive@200",
                                       "no files@200"], rows, align="lrrrr",
              caption="Correct answers by fixed question stratum (secondary analysis listed in the plan; "
                      "descriptive; u.\\ = unanswered, counted wrong). Transfer questions use the varieties withheld from exploration in each world.", label="tab:strata", placement="!htbp")
    rows = []
    for name, lab in (("exact_outcome_seen=true", "exact outcome observed"),
                      ("posterior_identifiable=true", "certified by the run's linkable evidence"),
                      ("posterior_identifiable & context_identifiable", "\\quad and by the window evidence alone"),
                      ("posterior_identifiable & !context_identifiable", "\\quad but not by the window evidence alone"),
                      ("not posterior_identifiable", "no certificate from the run's evidence")):
        cells = [lab]
        for cond in CONDITIONS:
            r = _find(n["coverage"], condition=cond, checkpoint=PRIMARY_CP, subset=name)
            cells.append("NA (n=0)" if not r or not r["n"] else
                         f"{r['correct']}/{r['n']}" + (f" ({r['abstained']} u.)" if r["abstained"] else ""))
        rows.append(cells)
    tex_table(out / "tab_coverage.tex", ["evidence subset (step 200)", "self-org.", "raw archive", "no files"],
              rows, align="lrrr",
              caption="Correct answers by version-space evidence annotation at step 200 (u.\\ = unanswered, counted "
                      "wrong). A \\emph{certificate} holds when all candidates in the 96-member rule family consistent "
                      "with the run's cue-linked public evidence predict the same label; unlinked consumption events "
                      "are ignored, making the certificate sufficient but conservative. ``Window evidence'' restricts "
                      "this check to the 3{,}072-token history inherited by the evaluation branch (post-hoc split). "
                      "Subsets depend on each trajectory's exploration history and are descriptive.",
              label="tab:coverage")
    rows = []
    with_abst = {(c["condition"], c["checkpoint"]) for c in n["cost"] if c["outcome"] == "abstained"}
    for c in n["cost"]:
        if c["checkpoint"] not in (0, PRIMARY_CP):
            continue
        if c["outcome"] == "answered" and (c["condition"], c["checkpoint"]) not in with_abst:
            continue  # identical to "all" when every question was answered
        rows.append([latex_escape(COND_LABEL[c["condition"]]), c["outcome"], c["n"], f"{c['mean_calls']:.2f}",
                     f"{c['mean_input_tokens']:,.0f}", f"{c['mean_output_tokens']:,.0f}",
                     f"{1000 * c['mean_cost_usd']:.3f}",
                     f"{c['median_wall_s']:.1f} [{c['p25_wall_s']:.1f}, {c['p75_wall_s']:.1f}]"])
    tex_table(out / "tab_cost.tex", ["condition", "branches", "n", "calls", "input tok.", "output tok.",
                                     "cost (m\\$)", "wall s, median [IQR]"], rows, align="llrrrrrr",
              caption="Per-question resources at step 200 and for the no-experience diagnostic (secondary, descriptive). Cost is "
                      "computed from recorded generation usage and the configured price table, in milli-dollars per "
                      "question. Wall time includes input-token counting calls; for unanswered branches it is the "
                      "time to the call limit, not an answer time.", label="tab:cost", size=r"\footnotesize")
    rows = []
    for w in n["writes"]:
        cf = w["checkpoint_files"]
        rows.append([w["seed"], latex_escape(w["status"]), w["env_steps"], w["emitted_write"], w["emitted_delete"],
                     w["list_calls"], w["read_calls"], w["search_calls"], w["memory_version_changes"],
                     "/".join(str(cf.get(cp, "--")) for cp in CHECKPOINTS), w["eval_emitted_write"]])
    tex_table(out / "tab_writes.tex", ["world", "status", "steps", "write", "delete", "list", "read", "search",
                                       "ver.\\ changes", "files @50/100/200", "eval writes"], rows,
              align="rlrrrrrrrcr",
              caption="Self-organized workspace activity in every main run, from the model's emitted tool calls "
                      "and the recorded tool events. ``ver.\\ changes'' counts workspace version changes; the last "
                      "column counts write calls emitted in that run's 90 prediction branches.", label="tab:writes",
              size=r"\footnotesize", placement="!htbp")
    rows = []
    for r in n["runs"]["runs"]:
        rows.append([r["seed"], latex_escape(COND_LABEL[r["condition"]]), latex_escape(r["status"]), r["env_steps"],
                     r["invalid_env_actions"], r["final_room"], r["harmful_consumptions"]])
    tex_table(out / "tab_runs.tex", ["world", "condition", "end", "steps", "invalid", "rooms", "harmful meals"],
              rows, align="rllrrrr", caption="Every main exploration run (planned horizon 200 valid actions).",
              label="tab:runs", size=r"\scriptsize", placement="!htbp")
    if n["baselines"]:
        bb = n["baselines"]
        rows = []
        for cond in CONDITIONS:
            v = n["runs"]["by_condition"][cond]
            rows.append([latex_escape(COND_LABEL[cond]) + " (Luna)", f"{v['runs'] - v['died']}/{v['runs']}",
                         f"{v['mean_rooms']:.1f}", f"{v['mean_harmful']:.1f}"])
        rows.append("midrule")
        for k, lab in (("oracle", "oracle (true rules)"), ("always_move", "always move"),
                       ("rations_only", "rations only"), ("blind_consume", "eat everything raw")):
            s = bb["named"][k]
            rows.append([lab, f"{s['survived']}/{s['n_worlds']}", f"{s['mean_rooms']:.1f}", f"{s['mean_harmful']:.1f}"])
        va = bb.get("vs_agents") or {}
        rows.append("midrule")
        for s_ in va.get("blind_surviving_all_worlds") or []:
            rows.append([f"survives all worlds: \\texttt{{{latex_escape(s_['policy'])}}}",
                         f"{s_['survived']}/{len(bb['seeds'])}", f"{s_['mean_rooms']:.1f}", f"{s_['mean_harmful']:.1f}"])
        shown = (bb.get("blind_most_rooms_surviving_at_least_n_minus_1") or {}).get("policy")
        for s_ in va.get("blind_beating_policies") or []:
            mark = "$^{\\ast}$" if s_["policy"] == shown else ""
            rows.append([f"more rooms, less harm: \\texttt{{{latex_escape(s_['policy'])}}}{mark}",
                         f"{s_['survived']}/{s_['n_worlds']}", f"{s_['mean_rooms']:.1f}", f"{s_['mean_harmful']:.1f}"])
        tex_table(out / "tab_baselines.tex", ["policy", "survived", "rooms", "harmful meals"], rows, align="lrrr",
                  caption=f"Exploration gameplay across the ten main worlds over a planned 200-action horizon, "
                          f"compared against scripted CPU baselines on the same worlds (means over worlds; "
                          f"exploratory). Among {va.get('blind_policies')} rule-blind policies, "
                          f"{len(va.get('blind_surviving_all_worlds') or [])} survive all ten worlds with modest "
                          f"progress, and {va.get('blind_beating_all_conditions_on_rooms_and_harm')} hungry-threshold "
                          r"policies (\texttt{@hungry<=50}) exceed every agent condition on mean rooms with fewer "
                          f"mean harmful meals while surviving {va.get('blind_beating_survival_min')}--"
                          f"{va.get('blind_beating_survival_max')} of 10 worlds. "
                          r"$^{\ast}$Representative hungry policy shown in Figure~\ref{fig:gameplay} (post-hoc "
                          "selection).",
                  label="tab:baselines", size=r"\footnotesize", placement="!htbp")
    rows = []
    for p in n["processing_history"]:
        rows.append([latex_escape(COND_LABEL[p["condition"]]), p["decisions"], pct(p["share_decisions_with_ops"], 0),
                     f"{p['mean_ops_shown']:.1f}", p["max_ops_on_component"],
                     pct(p["share_decisions_op_outside_history"], 0), f"{p['mean_ops_outside_history']:.1f}",
                     p["max_oldest_op_age"], f"{p['median_history_span_steps']:.0f}"])
    tex_table(out / "tab_processing.tex", ["condition", "decisions", "w/ ops \\%", "ops", "max ops",
                                           "outside \\%", "ops out", "max age", "window"], rows,
              align="lrrrrrrrr",
              caption="The public processing-history channel during exploration (exploratory diagnostic). Every "
                      "observation lists each held item with the complete sequence of operations already applied to "
                      "it. Columns: share of decisions showing any operation; mean operations shown; most operations "
                      "on one component; share of decisions showing at least one operation whose own history block "
                      "is no longer in the 3{,}072-token window, and the mean number of such operations; age of the "
                      "oldest operation shown; median window span. Ages and spans are in environment steps.",
              label="tab:processing", size=r"\scriptsize", placement="!htbp")
    rows = []
    for k, p in n["pilots"].items():
        for a in p["accuracy"]:
            rows.append([latex_escape(k), p["max_requests_per_question"], latex_escape(COND_LABEL[a["condition"]]),
                         a["checkpoint"] if a["kind"] == "checkpoint" else "--", f"{a['correct']}/{a['final']}",
                         a["abstained"], a["missing"]])
        rows.append("midrule")
    if rows and rows[-1] == "midrule":
        rows.pop()
    tex_table(out / "tab_pilots.tex", ["pilot", "call limit", "condition", "step", "correct / scored",
                                       "unanswered", "missing"], rows, align="lrlrrrr",
              caption="Pilot prediction results (2 worlds $\\times$ 30 questions per cell, 100-step horizon), "
                      "recomputed from the pilot bundles. Unanswered questions (call limit reached without a "
                      "prediction) count as wrong; a missing branch (an infrastructure pause) is not scored. Pilot "
                      "protocols differ (question bank v1 and a three-call limit in round 1) and pilots are never "
                      "pooled with main data.", label="tab:pilots",
              size=r"\scriptsize", placement="!htbp")
    main_audit = (n.get("audits") or {}).get("main_v1")
    if main_audit:
        def detail(d: Mapping[str, Any]) -> str:
            keep = [(k, v) for k, v in (d or {}).items() if k != "violations" and isinstance(v, int)]
            return latex_escape(", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in keep[:3]))

        rows = [[latex_escape(k.replace("_", " ")), "pass" if c["ok"] else "FAIL",
                 (c["details"] or {}).get("violations", "--"), detail(c["details"])]
                for k, c in main_audit["checks"].items()]
        tex_table(out / "tab_audit.tex", ["check", "result", "violations", "scope"], rows, align="llrp{7.2cm}",
                  caption="Private-tier data audit of the main study (\\texttt{dg audit}), run on a hashed working "
                          "copy of the original database with code identical to the collection commit; its output "
                          "is copied byte-for-byte into the result bundle. It re-derives the invariants from recorded "
                          "payloads, events and snapshots; the shareable bundle alone cannot repeat it.",
                  label="tab:audit",
                  size=r"\scriptsize", placement="!htbp")


def _markdown(n: Mapping[str, Any], macros: Mapping[str, str]) -> str:
    L = ["# Paper analysis (generated)", "",
         "Generated by `scripts/reproduce_paper.py` from the result bundles only (no database, no API key).",
         "`predeclared` = primary/secondary contrasts at step 200; `frozen report` and plan-listed secondary analyses "
         "are descriptive; `exploratory` = added after collection.", "",
         "## Accuracy", "", "| condition | step | correct/scored | acc | unanswered | coverage | acc answered |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in n["accuracy"]:
        L.append(f"| {r['condition']} | {r['checkpoint']} | {r['correct']}/{r['final']} | {pct(r['accuracy'])} | "
                 f"{r['abstained']} | {pct(r['coverage'])} | {pct(r['answered_accuracy'])} |")
    L += ["", "## Contrasts (world-paired, seed-block bootstrap)", "",
          "| contrast | step | worlds | mean | 95% interval | status |", "| --- | --- | --- | --- | --- | --- |"]
    for c in n["predeclared_contrasts"]:
        bs = c["bootstrap"]
        L.append(f"| {c['a']} - {c['b']}{' (primary)' if c.get('primary') else ''} | {c['checkpoint']} | "
                 f"{c['n_worlds']} | {f3(bs['mean'], True)} | [{f3(bs['ci_low'], True)}, {f3(bs['ci_high'], True)}] "
                 f"| {contrast_status(c)} |")
    for c in n["cold_contrasts"]:
        L.append(f"| {c['a']} - no_experience | {c['checkpoint']} | {c['n_worlds']} | {f3(c['mean'], True)} | "
                 f"[{f3(c['ci_low'], True)}, {f3(c['ci_high'], True)}] | exploratory |")
    L += ["", "## Spend (recorded generation usage x price table)", "",
          f"main attempts {n['spend']['attempts']}, total ${n['spend']['total_usd']:.6f}, by phase "
          f"{json.dumps(n['spend']['by_phase_usd'])}; cost status {n['spend']['cost_status']}; actual models "
          f"{n['spend']['actual_models']}", ""]
    for k, p in n["pilots"].items():
        L.append(f"- {k}: ${p['spend_usd']:.6f}; self runs writing {p['self_runs_writing']}/{p['self_runs']}; "
                 f"successful writes {p['successful_writes']}; raw abstentions {p['raw_abstained_by_seed_and_cp']}")
    L += ["", "## Runs", "", f"total valid environment steps {n['runs']['total_env_steps']} of "
          f"{n['runs']['planned_env_steps']} planned; invalid env actions {n['runs']['total_invalid_env_actions']}; "
          f"by condition {json.dumps(n['runs']['by_condition'])}; terminal substitutes "
          f"{n['runs']['terminal_substitutes']}", "", "## Self-organized workspace activity", ""]
    for w in n["writes"]:
        L.append(f"- {w['run_id']}: emitted write {w['emitted_write']}, delete {w['emitted_delete']}, list/read/search "
                 f"{w['list_calls']}/{w['read_calls']}/{w['search_calls']}, version changes "
                 f"{w['memory_version_changes']}, files per checkpoint {w['checkpoint_files']}, eval-branch writes "
                 f"{w['eval_emitted_write']}")
    L += ["", "## Processing-history channel", ""]
    for p in n["processing_history"]:
        L.append(f"- {json.dumps(p)}")
    if n["baselines"]:
        L += ["", "## Baselines", "", "```json", json.dumps(n["baselines"], indent=1, default=str), "```"]
    L += ["", "## Macros", "", "```", *[f"\\{k} = {v}" for k, v in sorted(macros.items())], "```", ""]
    return "\n".join(L)
