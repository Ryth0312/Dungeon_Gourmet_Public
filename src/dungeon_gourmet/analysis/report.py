"""Offline study report: ``<study_dir>/report.md`` plus figures (plan 9, 10, 14).

``generate_report(study_dir)`` regenerates everything from the saved database
(no model calls): exports, the data audit, tables and matplotlib figures (Agg
backend).  It works for a study with zero predictions, zero interventions or
only exploration runs, reporting ``NA``/``none`` instead of inventing values.

Reporting rules:

* A synthetic (mock/replay) study gets a prominent banner and is never
  described as Luna results; its costs are offline accounting.
* The fixed-bank comparison is primary; exposure/coverage subsets are
  descriptive with explicit denominators; empty subsets are ``NA (n=0)``.
* All worlds are plotted for paired contrasts; bootstrap intervals resample
  worlds and carry the small-sample caveat.
* The main contrast is the total effect of the memory setup, separate from
  local intervention effects; unaudited semantic edits are outside the
  confirmed causal analysis.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..protocol import ANALYSIS_SPEC
from . import metrics as M
from .paired import contrasts, primary_checkpoint_for

BANNER = "SYNTHETIC DEVELOPMENT ARTIFACT — not Luna results"

# Categorical slots 1-3 of the validated reference palette (light mode); the
# three conditions always keep these colours in this fixed order.
CONDITION_COLORS = {"self_organized": "#2a78d6", "raw_archive": "#eb6834", "no_memory": "#1baf7a"}
CONDITION_ORDER = ("self_organized", "raw_archive", "no_memory")
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"


# --------------------------------------------------------------------------- markdown helpers


def _cell(v: Any) -> str:
    if isinstance(v, float):
        s = M.fmt_num(v)
    elif isinstance(v, (dict, list, tuple)):
        s = json.dumps(v, sort_keys=True, default=str)
    elif v is None:
        s = "NA"
    elif isinstance(v, bool):
        s = "yes" if v else "no"
    else:
        s = str(v)
    return s.replace("|", "\\|").replace("\n", " ")


def md_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], headers: Sequence[str] | None = None) -> str:
    if not rows:
        return "_none_\n"
    hdr = [str(h).replace("|", "\\|") for h in (headers or columns)]
    out = ["| " + " | ".join(hdr) + " |", "|" + "|".join(" --- " for _ in hdr) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_cell(r.get(c)) for c in columns) + " |")
    return "\n".join(out) + "\n"


def _desc(d: Mapping[str, Any] | None, digits: int = 1) -> str:
    if not d or not d.get("n"):
        return "NA (n=0)"
    return (f"{M.fmt_num(d['mean'], digits)} / {M.fmt_num(d['median'], digits)} "
            f"[{M.fmt_num(d['min'], digits)}, {M.fmt_num(d['max'], digits)}] (n={d['n']})")


def _cond_key(c: str) -> tuple:
    return (CONDITION_ORDER.index(c) if c in CONDITION_ORDER else len(CONDITION_ORDER), c)


# --------------------------------------------------------------------------- figures


def _mpl():
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "svg.hashsalt": "dungeon-gourmet",
        }
    )
    return plt


def plot_paired(contrast: Mapping[str, Any], path: Path, *, synthetic: bool) -> Path:
    """Every world's paired difference plus the mean and its bootstrap interval."""
    plt = _mpl()
    pairs = contrast["pairs"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.axhline(0.0, color=INK_2, linewidth=1)
    if pairs:
        xs = list(range(len(pairs)))
        color = CONDITION_COLORS.get(contrast["a"], "#2a78d6")
        live = [(x, p["diff"]) for x, p in zip(xs, pairs) if not p.get("terminal_substitute")]
        term = [(x, p["diff"]) for x, p in zip(xs, pairs) if p.get("terminal_substitute")]
        if live:
            ax.scatter([x for x, _ in live], [y for _, y in live], s=64, color=color, edgecolor=SURFACE,
                       linewidth=2, zorder=3, label="world (seed)")
        if term:
            # Hollow diamond: at least one side evaluated the frozen terminal
            # snapshot of a run that ended before this checkpoint (not new learning).
            ax.scatter([x for x, _ in term], [y for _, y in term], s=72, marker="D", facecolor=SURFACE,
                       edgecolor=color, linewidth=2, zorder=3, label="terminal-substitute snapshot")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(p["seed"]) for p in pairs])
        b = contrast["bootstrap"]
        if b.get("mean") is not None:
            ax.axhline(b["mean"], color=INK, linewidth=2, linestyle="--", label=f"mean {b['mean']:+.3f}")
        if b.get("ci_low") is not None:
            ax.axhspan(b["ci_low"], b["ci_high"], color=GRID, alpha=0.8, zorder=1,
                       label=f"{int(b['level'] * 100)}% world bootstrap [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]")
        ax.legend(loc="best", fontsize=8, frameon=False)
    else:
        ax.text(0.5, 0.5, "no paired worlds (NA)", ha="center", va="center", transform=ax.transAxes, color=INK_2)
        ax.set_xticks([])
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("world seed")
    ax.set_ylabel(f"accuracy difference\n{contrast['a']} - {contrast['b']}")
    title = f"Paired per-world difference at checkpoint {contrast['checkpoint']}"
    if synthetic:
        title += "\n(synthetic development artifact)"
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_accuracy(run_acc_by_cp: Mapping[int, list[dict]], path: Path, *, synthetic: bool) -> Path:
    """Per-run fixed-bank accuracy by checkpoint (every run shown) and per-condition means."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    cps = sorted(run_acc_by_cp)
    conds = sorted({str(r["condition"]) for rs in run_acc_by_cp.values() for r in rs}, key=_cond_key)
    width = 0.8 / max(1, len(conds))
    plotted = False
    for j, cond in enumerate(conds):
        color = CONDITION_COLORS.get(cond, INK_2)
        means_x, means_y = [], []
        for i, cp in enumerate(cps):
            vals = [r["accuracy"] for r in run_acc_by_cp[cp] if r["condition"] == cond and r["accuracy"] is not None]
            x = i + (j - (len(conds) - 1) / 2) * width
            if vals:
                plotted = True
                ax.scatter([x] * len(vals), vals, s=36, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3)
                means_x.append(x)
                means_y.append(sum(vals) / len(vals))
        if means_x:
            ax.plot(means_x, means_y, color=color, linewidth=2, marker="D", markersize=8, label=cond, zorder=4)
    if not plotted:
        ax.text(0.5, 0.5, "no scored predictions (NA)", ha="center", va="center", transform=ax.transAxes, color=INK_2)
    ax.set_xticks(range(len(cps)))
    ax.set_xticklabels([str(c) for c in cps])
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("scheduled checkpoint (environment step)")
    ax.set_ylabel("fixed-bank primary accuracy")
    title = "Per-run accuracy (dots) and condition mean (line)"
    if synthetic:
        title += "\n(synthetic development artifact)"
    ax.set_title(title, fontsize=10)
    if plotted:
        ax.legend(loc="best", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_gameplay(run_rows: Sequence[Mapping[str, Any]], path: Path, *, synthetic: bool) -> Path:
    """Steps survived and harmful consumptions per run, by condition (two panels, one scale each)."""
    plt = _mpl()
    from matplotlib.ticker import MaxNLocator

    rows = [r for r in run_rows if r.get("status") != "missing"]
    conds = sorted({str(r["condition"]) for r in rows}, key=_cond_key)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, field, label in ((axes[0], "env_steps", "environment steps completed"),
                             (axes[1], "harmful_consumptions", "harmful consumptions")):
        for i, cond in enumerate(conds):
            vals = [r.get(field) for r in rows if r["condition"] == cond and r.get(field) is not None]
            ax.scatter([i] * len(vals), vals, s=36, color=CONDITION_COLORS.get(cond, INK_2), edgecolor=SURFACE,
                       linewidth=1.5, zorder=3)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds, fontsize=8)
        ax.set_ylabel(label)
        top = max([int(r.get(field) or 0) for r in rows] + [1])
        ax.set_ylim(-0.04 * top, top * 1.08)  # counts start at zero; integer ticks
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        if not conds:
            ax.text(0.5, 0.5, "no runs", ha="center", va="center", transform=ax.transAxes, color=INK_2)
    title = "Exploration outcomes per run"
    if synthetic:
        title += " (synthetic development artifact)"
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- report


LIMITATIONS = [
    "**Model revision uncertainty.** Requests name the alias `{model}`; the provider may serve different "
    "revisions under one alias over time. The recorded actual model strings are listed above; no dated "
    "snapshot is claimed.",
    "**Physical-state memory.** Even `no_memory` keeps information in the physical state (carried items, "
    "processing marks, health/satiety) and in the visible-history window; it is not an information-free control.",
    "**Limited rule complexity.** The world uses four hidden classes, two binary cues and a 96-member rule "
    "family; results need not transfer to richer chemistry or open-ended domains.",
    "**Few independent replications.** The primary analysis has at most ten worlds (seeds). Questions, "
    "checkpoints, repeats and branches are not independent replications; intervals resample worlds only and "
    "are exploratory.",
    "**Total memory-setup effect vs local intervention effect.** The condition contrast is the total effect of "
    "the memory setup, including its influence on what the agent explored; it is not a controlled effect of "
    "storage format. Targeted intervention effects are local to eligible representations and probes, and a null "
    "intervention can reflect redundancy, ignored knowledge, reconstruction or an unnecessary claim.",
    "**Artifacts are not evidence by themselves.** A workspace artifact alone is not evidence of useful "
    "generalization, and a correct prediction alone is not evidence that an external file caused it.",
    "**Evidence sufficiency is relative to the researcher's rule family**, computed from public evidence only; "
    "it is not a claim that the agent knows the family or could derive the answer.",
]


def _methods(manifest: Mapping[str, Any], spend: Mapping[str, Any], models: Mapping[str, Any],
             primary_cp: int, synthetic: bool) -> list[str]:
    cfg = manifest["config"]
    st = cfg["config"]["study"]
    git = manifest.get("git") or {}
    lines = ["## Methods summary", ""]
    lines.append(md_table(
        [
            {"k": "study kind", "v": manifest.get("study_kind")},
            {"k": "created", "v": manifest.get("created_at")},
            {"k": "protocol version", "v": st.get("protocol_version")},
            {"k": "frozen protocol artifact", "v": (manifest.get("protocol") or {}).get("hash") or "none (unfrozen)"},
            {"k": "adapter", "v": manifest.get("adapter") + (" (synthetic)" if synthetic else "")},
            {"k": "model requested", "v": (manifest.get("model") or {}).get("requested")},
            {"k": "models in request payloads", "v": models.get("requested")},
            {"k": "actual models reported per attempt", "v": models.get("actual") or "none recorded"},
            {"k": "request parameters", "v": (manifest.get("model") or {}).get("request_params")},
            {"k": "config hash", "v": cfg.get("config_hash")},
            {"k": "code commit", "v": f"{git.get('commit')} (dirty: {git.get('dirty')})"},
            {"k": "conditions", "v": st.get("conditions")},
            {"k": "main seeds", "v": st.get("main_seeds")},
            {"k": "pilot seeds", "v": st.get("pilot_seeds")},
            {"k": "checkpoints (main / pilot)", "v": f"{st.get('checkpoints')} / {st.get('pilot_checkpoints')}"},
            {"k": "primary checkpoint used here", "v": primary_cp},
            {"k": "context settings", "v": cfg["config"].get("context")},
            {"k": "evaluation settings", "v": {k: v for k, v in (cfg["config"].get("evaluation") or {}).items()
                                               if k in ("questions_per_world", "design_strata", "prediction_repeats",
                                                        "max_requests_per_question", "reference_health",
                                                        "reference_satiety")}},
            {"k": "config section hashes", "v": cfg.get("section_hashes")},
            {"k": "price snapshot", "v": f"{spend.get('price_model')} "
                                         f"(checked {(spend.get('price') or {}).get('checked_date')}; "
                                         f"{(spend.get('price') or {}).get('source_url')})"},
        ],
        ["k", "v"], ["item", "value"]))
    if synthetic:
        lines.append(f"> The mock/replay adapter echoes the requested model name; the 'actual model' values above "
                     f"are synthetic and do not indicate any provider request.\n")
    lines.append("Predeclared analysis (protocol.ANALYSIS_SPEC): primary endpoint = "
                 f"{ANALYSIS_SPEC['primary_endpoint']}; primary contrast = "
                 f"`{ANALYSIS_SPEC['primary_contrast'][0]} - {ANALYSIS_SPEC['primary_contrast'][1]}`; "
                 f"aggregation = {ANALYSIS_SPEC['aggregation']}; interval = {ANALYSIS_SPEC['interval']} "
                 f"({ANALYSIS_SPEC['bootstrap_draws']} draws, RNG seed {ANALYSIS_SPEC['bootstrap_rng_seed']}); "
                 f"abstention = {ANALYSIS_SPEC['abstention']}; infrastructure-missing = "
                 f"{ANALYSIS_SPEC['infrastructure_missing']}.\n")
    if manifest.get("study_kind") != "main" and primary_cp != st.get("primary_checkpoint"):
        lines.append(f"> This {manifest.get('study_kind')} study is evaluated at pilot checkpoints; the last evaluated "
                     f"checkpoint ({primary_cp}) stands in for the configured primary checkpoint "
                     f"({st.get('primary_checkpoint')}). Pilot data are never pooled with main data.\n")
    return lines


def _workspace_index(db, runs: Sequence[Mapping[str, Any]], max_files: int = 20) -> list[dict[str, Any]]:
    """(run, path, bytes) of the final self-organized workspace files."""
    out = []
    for r in runs:
        if r.get("memory_kind") != "workspace":
            continue
        snap = M.latest_snapshot(db, r["run_id"]) or {}
        manifest = (snap.get("memory") or {}).get("manifest") or {}
        if not manifest:
            out.append({"run_id": r["run_id"], "path": "(empty workspace)", "bytes": 0})
            continue
        for i, (path, digest) in enumerate(sorted(manifest.items())):
            if i == max_files:
                out.append({"run_id": r["run_id"], "path": f"... {len(manifest) - max_files} more", "bytes": None})
                break
            try:
                size = len(db.get_blob(digest))
            except KeyError:
                size = None
            out.append({"run_id": r["run_id"], "path": path, "bytes": size})
    return out


def generate_report(study_dir: Path | str, *, run_audit: bool = True, export: bool = True,
                    audit_from: Path | str | None = None) -> Path:
    """Write ``report.md``, ``figures/*.png`` (and exports, audit.json) for one study directory.

    ``audit_from`` (with ``run_audit=False``) renders a previously produced audit
    result (e.g. the audit run with the collection-time code) instead of re-running
    it; the report names the file it was loaded from.
    """
    study_dir = Path(study_dir)
    db = M.open_study_db(study_dir)
    try:
        manifest = M.load_manifest(db)
        synthetic = bool(manifest.get("synthetic", True))
        fig_dir = study_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        runs = M.run_table(db)
        preds = M.prediction_table(db)
        spend = M.spend_summary(db)
        timing = M.timing_summary(db)
        models = M.models_seen(db)
        failures = M.failures_summary(db, runs, preds)
        interventions = M.interventions_summary(db, study_dir)
        coding = M.coding_summary(study_dir, db)
        primary_cp = primary_checkpoint_for(manifest, preds)
        cps = M.checkpoint_steps(preds)
        con = contrasts(preds, primary_checkpoint=primary_cp, checkpoints=cps,
                        expected_seeds=M.scheduled_seeds(manifest), run_rows=runs)
        workspaces = _workspace_index(db, runs)
        exports = None
        if export:
            from .export import export_all

            exports = export_all(study_dir, db=db)
    finally:
        db.close()
    audit = None
    audit_source = None
    if not run_audit and audit_from is not None:
        audit = json.loads(Path(audit_from).read_text(encoding="utf-8"))
        audit_source = Path(audit_from).name
    if run_audit:
        from .audit import audit_study

        audit = audit_study(study_dir)
        (study_dir / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True, default=str),
                                              encoding="utf-8")

    L: list[str] = []
    title = f"# Dungeon Gourmet study report — {manifest.get('study_kind')} ({study_dir.name})"
    L += [title, ""]
    if synthetic:
        L += [f"> **{BANNER}.** Generated with the `{manifest.get('adapter')}` adapter. Every number below is a "
              "development artifact of an offline policy, not a measurement of GPT-6 Luna, and must never be "
              "reported as a Luna finding. Costs are offline accounting.", ""]
    L += ["Every table and figure in this file was regenerated offline from `study.sqlite` "
          "(no model calls): `uv run dg report --study-dir " + str(study_dir).replace("\\", "/") + "`.", ""]
    L += _methods(manifest, spend, models, primary_cp, synthetic)

    # ---- run status
    L += ["## Run status (every scheduled exploration run)", ""]
    L.append(md_table(runs, ["run_id", "seed", "condition", "status", "status_detail", "env_steps", "horizon",
                             "alive", "model_requests"],
                      ["run", "seed", "condition", "status", "detail", "env steps", "horizon", "alive",
                       "model requests"]))
    L += ["", "## Gameplay", ""]
    L.append(md_table(runs, ["run_id", "env_steps", "new_rooms_entered", "final_health", "harmful_consumptions",
                             "total_toxin_damage", "distinct_consumed_recipes", "repeated_consumed_recipes",
                             "invalid_env_actions", "water_used", "fuel_used", "rations_eaten"],
                      ["run", "steps", "new rooms", "final health", "harmful meals", "toxin damage",
                       "distinct recipes eaten", "repeated recipes", "invalid actions", "water used", "fuel used",
                       "rations"]))
    expl = M.exploration_summary(runs)
    if expl:
        L += ["", "Per condition (mean / median [min, max] over runs):", ""]
        L.append(md_table(
            [{"condition": e["condition"], "n": e["n_runs"], "alive": e["alive"],
              "steps": _desc(e["env_steps"]), "rooms": _desc(e["new_rooms_entered"]),
              "harmful": _desc(e["harmful_consumptions"]), "repeated": _desc(e["repeated_consumed_recipes"]),
              "requests": _desc(e["model_requests"]), "input_tokens": _desc(e["input_tokens"], 0),
              "output_tokens": _desc(e["output_tokens"], 0)} for e in sorted(expl, key=lambda e: _cond_key(e["condition"]))],
            ["condition", "n", "alive", "steps", "rooms", "harmful", "repeated", "requests", "input_tokens",
             "output_tokens"]))
    plot_gameplay(runs, fig_dir / "gameplay.png", synthetic=synthetic)
    L += ["", "![Exploration outcomes](figures/gameplay.png)", ""]

    # ---- predictions
    L += ["## Fixed-bank prediction accuracy", ""]
    ck_rows = [r for r in preds if r["kind"] == "checkpoint"]
    if not ck_rows:
        L += ["No checkpoint predictions are recorded in this study: accuracy is NA (n=0).", ""]
    else:
        L += ["Primary label accuracy per run (questions aggregated within run; abstentions incorrect; "
              "infrastructure-missing branches excluded and counted). Terminal-substitute rows evaluate the frozen "
              "terminal snapshot of a run that ended before the scheduled checkpoint; they are not new learning.", ""]
        by_cp = {cp: M.accuracy_by_run(preds, cp) for cp in cps}
        per_run = [r for cp in cps for r in by_cp[cp]]
        L.append(md_table(per_run, ["seed", "condition", "scheduled_step", "actual_steps", "terminal_substitute",
                                    "display", "n_missing", "n_abstained"],
                          ["seed", "condition", "checkpoint", "actual step", "terminal substitute",
                           "correct/scored (acc)", "missing", "abstained"]))
        L += ["", "By condition x checkpoint:", ""]
        L.append(md_table(sorted(M.accuracy_by_condition(preds), key=lambda r: (r["scheduled_step"], _cond_key(r["condition"]))),
                          ["condition", "scheduled_step", "n_runs_scored", "mean_run_accuracy", "median_run_accuracy",
                           "pooled", "n_missing", "n_abstained", "terminal_substitute_runs"],
                          ["condition", "checkpoint", "runs scored", "mean run acc", "median run acc",
                           "pooled correct/scored", "missing", "abstained", "terminal-substitute runs"]))
        plot_accuracy(by_cp, fig_dir / "accuracy_by_checkpoint.png", synthetic=synthetic)
        L += ["", "![Accuracy by checkpoint](figures/accuracy_by_checkpoint.png)", ""]
        L += ["By design stratum (design strata are bank construction labels, not exposure claims):", ""]
        L.append(md_table(M.accuracy_by_stratum(preds), ["condition", "scheduled_step", "stratum", "n_runs", "display",
                                                         "mean_run_accuracy", "n_missing"],
                          ["condition", "checkpoint", "stratum", "runs", "correct/scored (acc)", "mean run acc",
                           "missing"]))
    # ---- coverage
    L += ["", "## Exposure and evidence coverage (descriptive)", ""]
    cov = M.accuracy_by_coverage(preds)
    if not cov:
        L += ["No annotated checkpoint predictions: every coverage subset is NA (n=0).", ""]
    else:
        L += ["Subsets depend on what each condition explored, so comparisons across conditions are descriptive; "
              "the fixed bank above stays primary. `coverage` = members / annotated questions; empty subsets are "
              "`NA (n=0)`, never 0.", ""]
        L.append(md_table(cov, ["condition", "scheduled_step", "subset", "coverage", "display", "n_missing"],
                          ["condition", "checkpoint", "subset", "coverage", "correct/scored (acc)", "missing"]))
    # ---- no experience
    L += ["", "## No-experience baseline (pre-learning diagnostic, not a fourth condition)", ""]
    ne = M.no_experience_baseline(preds)
    L.append(md_table(ne, ["seed", "display", "n_missing", "n_abstained"],
                      ["seed", "correct/scored (acc)", "missing", "abstained"]) if ne else "_none recorded_ (NA)\n")
    ne_cov = M.accuracy_by_coverage(preds, kind="no_experience")
    if ne_cov:
        L.append(md_table([r for r in ne_cov if r["subset"] == "prior_identifiable"],
                          ["subset", "coverage", "display"], ["subset", "coverage", "correct/scored (acc)"]))

    # ---- paired analysis
    L += ["", "## Paired analysis (world = unit of replication)", ""]
    L += [f"Per-world differences of run-level accuracy; mean and median over worlds; interval = "
          f"{int(con[0]['bootstrap']['level'] * 100) if con else 95}% percentile seed-block bootstrap "
          f"({ANALYSIS_SPEC['bootstrap_draws']} draws, worlds resampled, RNG seed {ANALYSIS_SPEC['bootstrap_rng_seed']}). "
          "**With at most ten worlds these intervals are exploratory and imprecise**; questions are never "
          "bootstrapped as if they were independent worlds. The contrast is the total effect of the memory "
          "setup (including its influence on exploration), not a controlled storage-format effect.", ""]
    rows = []
    for c in con:
        b = c["bootstrap"]
        rows.append({
            "contrast": c["label"] + (" **(primary)**" if c["primary"] else ""),
            "checkpoint": c["checkpoint"],
            "worlds": c["n_worlds"],
            "mean": b["mean"],
            "median": b["median"],
            "ci": ((f"[{round(b['ci_low'], 3) + 0.0:+.3f}, {round(b['ci_high'], 3) + 0.0:+.3f}]"
                    + (f" (only {c['n_worlds']} worlds: not a reliable interval)" if c["n_worlds"] < 5 else ""))
                   if b.get("ci_low") is not None else "NA (fewer than 2 worlds)"),
            "excluded": "; ".join(f"{e['seed']}: {e['reason']}" for e in c["excluded"]) or "none",
            "partial": c["partial"] or "none",
            "terminal": c["terminal_substitute_seeds"] or "none",
        })
    L.append(md_table(rows, ["contrast", "checkpoint", "worlds", "mean", "median", "ci", "excluded", "partial",
                             "terminal"],
                      ["contrast", "checkpoint", "worlds", "mean diff", "median diff", "bootstrap interval",
                       "excluded seeds (reason)", "partial seeds", "terminal-substitute seeds"]))
    L += ["", "Terminal-substitute pairs (hollow diamonds in the plots) evaluate the frozen terminal snapshot of a "
          "run that ended before the checkpoint; they repeat an earlier state and are not new learning.", ""]
    for c in con:
        if c["checkpoint"] != primary_cp:
            continue
        name = f"paired_{c['a']}_vs_{c['b']}_cp{c['checkpoint']:03d}.png"
        plot_paired(c, fig_dir / name, synthetic=synthetic)
        L += ["", f"![{c['label']} at checkpoint {c['checkpoint']}](figures/{name})"]
        if c["pairs"]:
            L += ["", md_table(c["pairs"], ["seed", "a", "b", "diff", "a_actual_step", "b_actual_step",
                                            "a_terminal_substitute", "b_terminal_substitute"],
                               ["seed", c["a"], c["b"], "difference", f"{c['a']} actual step",
                                f"{c['b']} actual step", f"{c['a']} terminal substitute",
                                f"{c['b']} terminal substitute"])]
    L.append("")

    # ---- numerical predictions
    L += ["## Numerical predictions and calibration (supplementary)", ""]
    num = M.numeric_accuracy(preds)
    L.append(md_table(sorted(num, key=lambda r: (r["scheduled_step"], _cond_key(r["condition"]))),
                      ["condition", "scheduled_step", "n_answered", "health_exact", "satiety_exact", "both_exact",
                       "mean_health_abs_error", "mean_satiety_abs_error", "n_probability", "brier",
                       "inconsistent_label_probability"],
                      ["condition", "checkpoint", "answered", "health exact", "satiety exact", "both exact",
                       "mean |health err|", "mean |satiety err|", "with p", "Brier", "label/p conflicts"])
             if num else "_none_ (NA)\n")

    # ---- memory usage
    L += ["", "## Memory usage", ""]
    mem = M.memory_summary(runs)
    L.append(md_table(
        [{"condition": m["condition"], "runs": m["n_runs"], "runs_writing": m["runs_with_successful_write"],
          "first_write": _desc(m["first_write_step"]),
          "list": f"{m['files_list_ok']}/{m['files_list_calls']}", "read": f"{m['files_read_ok']}/{m['files_read_calls']}",
          "search": f"{m['files_search_ok']}/{m['files_search_calls']}",
          "write": f"{m['files_write_ok']}/{m['files_write_calls']}",
          "delete": f"{m['files_delete_ok']}/{m['files_delete_calls']}", "overwrites": m["overwrites"],
          "files": _desc(m["workspace_files"]), "bytes": _desc(m["workspace_bytes"], 0),
          "archive_records": _desc(m["archive_records"]), "archive_bytes": _desc(m["archive_bytes"], 0)}
         for m in sorted(mem, key=lambda m: _cond_key(m["condition"]))],
        ["condition", "runs", "runs_writing", "first_write", "list", "read", "search", "write", "delete",
         "overwrites", "files", "bytes", "archive_records", "archive_bytes"],
        ["condition", "runs", "runs with a write", "first write step", "list ok/calls", "read ok/calls",
         "search ok/calls", "write ok/calls", "delete ok/calls", "overwrites", "final files", "final bytes",
         "archive records", "archive bytes"]))
    L += ["", "First voluntary write = environment step of the first successful `files_write` (no agent was told "
          "to write). Never writing is a valid outcome. Archive appends are part of the raw_archive treatment, "
          "not agent writes. Human memory coding: see `dg coding export`; no inter-rater statistics are "
          "reported unless two real coders completed the forms.", ""]
    if coding:
        if str(coding.get("coding_status", "")).startswith("not_applicable"):
            L += [f"Memory coding status `{coding['coding_status']}`: no self-organized checkpoint snapshot "
                  f"contains a file ({coding.get('empty_snapshots_excluded')} empty snapshots); agreement `NA`; "
                  "no human coding is required.", ""]
        else:
            L += [f"Memory coding status `{coding.get('coding_status')}` ({coding.get('sample_size')} sampled items "
                  f"of {coding.get('population_nonempty')} non-empty snapshots).", ""]
    if workspaces:
        L += ["Workspace artifacts at the end of each self-organized run (case-study index; contents are in "
              "`exports/snapshot_manifests.jsonl` and the coding export). An artifact alone is not evidence of "
              "useful generalization.", ""]
        L.append(md_table(workspaces, ["run_id", "path", "bytes"], ["run", "path", "bytes"]))

    # ---- interventions
    L += ["## Intervention audit status", ""]
    rstate = interventions.get("review_state") or {}
    if not interventions["manifest_present"] and not interventions["records"]:
        L += ["none: no intervention manifest or intervention branches are recorded for this study.", ""]
    elif rstate.get("status") == "not_applicable: no_eligible_targets" and not interventions["records"]:
        L += ["Status `not_applicable: no_eligible_targets`: the manifest has no eligible target, so no "
              "intervention was run and the intervention effect is `not_estimable` (it is not zero). No human "
              "review is required.", ""]
    else:
        if rstate:
            L += [f"Status `{rstate.get('status')}`; effect `{rstate.get('effect')}`"
                  + (f"; pending targets: {', '.join(rstate['pending_targets'])}" if rstate.get("pending_targets")
                     else "") + ".", ""]
        counts = interventions["audit_status_counts"]
        L.append(md_table([{"status": k, "targets": v} for k, v in sorted(counts.items())] or
                          [{"status": "none", "targets": 0}], ["status", "targets"]))
        L += [f"Intervention branch records: {interventions['records']} "
              f"(by kind: {interventions['records_by_kind'] or 'none'}; by variant: "
              f"{interventions['records_by_variant'] or 'none'}; by inclusion: "
              f"{interventions['records_by_inclusion'] or 'none'}).", "",
              "Only `audited` targets enter the confirmed causal analysis. Unaudited semantic edits remain explicitly "
              "outside it and are reported descriptively; rejected targets are excluded. Automated edit suggestions "
              "are labelled automated and are not a second human review.", ""]

    # ---- costs
    L += ["## Costs and timing", ""]
    label = "synthetic accounting (no provider charge)" if synthetic else "provider spend ledger"
    L.append(md_table(
        [
            {"k": "ledger type", "v": label},
            {"k": "cap (USD)", "v": spend["cap_usd"]},
            {"k": "reconciled (USD)", "v": spend["reconciled_usd"]},
            {"k": "unknown / possible charges kept at reservation (USD)", "v": spend["unknown_usd"]},
            {"k": "open reservations (USD)", "v": spend["reserved_open_usd"]},
            {"k": "upper bound charged = reconciled + unknown (USD)", "v": spend["charged_upper_bound_usd"]},
            {"k": "physical attempts", "v": spend["attempts"]},
            {"k": "logical requests attempted", "v": spend["logical_requests_attempted"]},
            {"k": "transport retries (attempts beyond the first)", "v": spend["retries"]},
            {"k": "released attempts (not billed)", "v": spend["released_attempts"]},
            {"k": "attempt errors by status", "v": spend["attempt_errors"] or "none"},
            {"k": "collection span (s)", "v": timing["collection_span_s"]},
        ],
        ["k", "v"], ["item", "value"]))
    L += ["", "By phase:", ""]
    L.append(md_table([{"phase": k, **v} for k, v in spend["by_phase"].items()], ["phase", "attempts", "charged_usd"],
                      ["phase", "attempts", "charged (USD)"]))
    L += ["", "Provider latency per attempt (s, mean / median [min, max]):", ""]
    L.append(md_table([{"phase": k, "lat": _desc(v, 2)} for k, v in timing["provider_latency_s"].items()],
                      ["phase", "lat"], ["phase", "latency"]))
    pdist = M.prediction_distributions(preds)
    if pdist:
        L += ["", "Prediction branches (latency from first request to final status; includes tool time). Branches "
              "resumed after an infrastructure pause are excluded from latency and counted separately:", ""]
        L.append(md_table([{"kind": d["kind"], "condition": d["condition"], "checkpoint": d["scheduled_step"],
                            "latency": _desc(d["latency_s"], 2), "provider": _desc(d["provider_latency_s"], 2),
                            "resumed": d["n_resumed_excluded"], "requests": _desc(d["model_requests"]),
                            "tool_calls": _desc(d["tool_calls"]), "input": _desc(d["input_tokens"], 0),
                            "output": _desc(d["output_tokens"], 0)} for d in pdist],
                          ["kind", "condition", "checkpoint", "latency", "provider", "resumed", "requests",
                           "tool_calls", "input", "output"],
                          ["kind", "condition", "checkpoint", "latency", "provider latency", "resumed (excluded)",
                           "requests", "tool_calls", "input", "output"]))

    # ---- failures
    L += ["", "## Failures, pauses and missing data", ""]
    L.append(md_table(
        [
            {"k": "paused runs", "v": failures["paused_runs"] or "none"},
            {"k": "scheduled runs never started", "v": failures["missing_runs"] or "none"},
            {"k": "early terminations (dead / limits)", "v": failures["early_terminations"] or "none"},
            {"k": "infrastructure-missing predictions", "v": len(failures["missing_predictions"])},
            {"k": "missing predictions by status", "v": failures["missing_predictions_by_status"] or "none"},
            {"k": "abstentions (scored incorrect)", "v": failures["abstentions"]},
            {"k": "terminal-substitute prediction rows", "v": failures["terminal_substitute_predictions"]},
            {"k": "requests without a saved result", "v": len(failures["pending_requests"])},
            {"k": "recovery records", "v": failures["recovery_records"] or "none"},
        ],
        ["k", "v"], ["item", "value"]))
    if failures["missing_predictions"]:
        L.append(md_table(failures["missing_predictions"][:50], ["branch_run_id", "status", "detail"]))

    # ---- audit
    L += ["", "## Data audit", ""]
    if audit is None:
        L += ["not run (`dg audit --study-dir ...`).", ""]
    else:
        L += [f"Overall: **{'PASS' if audit['ok'] else 'FAIL'}** (details in `{audit_source or 'audit.json'}`"
              + ("; loaded from a stored audit result, not re-run for this report" if audit_source else "")
              + ").", ""]
        L.append(md_table([{"check": n, "ok": c["ok"], "violations": c["details"].get("violations"),
                            "kinds": c["details"].get("violations_by_kind") or ""}
                           for n, c in audit["checks"].items()], ["check", "ok", "violations", "kinds"]))
        regen = (audit.get("informational") or {}).get("code_regenerability")
        if regen:
            L += ["", "Regenerability against the current code (informational, not a pass/fail check): code hashes "
                  f"match the collection manifest: {_cell(regen.get('code_hashes_match'))}"
                  + (f" (changed: {', '.join(regen.get('changed_code_hashes') or [])})"
                     if regen.get("changed_code_hashes") else "")
                  + f"; stored question banks regenerated identically: {regen.get('banks_regenerated_identically')}"
                  f"/{regen.get('banks_checked')}.", ""]

    # ---- limitations
    L += ["", "## Limitations", ""]
    model = (manifest.get("model") or {}).get("requested")
    for item in LIMITATIONS:
        L.append("- " + item.format(model=model))
    if synthetic:
        L.append("- **Synthetic data.** This study was produced by an offline policy; it demonstrates the "
                 "machinery only and carries no information about Luna.")
    L += ["", "## Reproducibility", ""]
    if exports:
        L += [f"Exports ({'synthetic' if synthetic else 'live'}) in `exports/`: "
              + ", ".join(f"`{k}` ({v})" for k, v in exports["counts"].items()) + ".", ""]
    L += ["Trace a plotted value: world seed -> `runs.csv` run -> `predictions.csv` branch (checkpoint, question, "
          "status) -> `requests.jsonl` payload hash and response ids -> `events.jsonl` tool events -> simulator "
          "label in the stored question bank.", ""]
    text = "\n".join(L).rstrip() + "\n"
    path = study_dir / "report.md"
    path.write_text(text, encoding="utf-8")
    return path
