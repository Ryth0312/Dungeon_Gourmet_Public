"""World-paired contrasts and the seed-block bootstrap (plan 9).

* The unit of replication is the **world** (seed).  Questions, checkpoints,
  repeats and branches are aggregated within a run first and are never
  resampled as if they were independent worlds.
* ``paired_differences`` keeps only seeds where both conditions have a scored
  run accuracy and reports every excluded seed with its reason.  Every
  scheduled seed (``expected_seeds``) appears either as a pair or as an
  excluded seed, so a world that paused before the checkpoint or never started
  cannot silently vanish.  A run whose accuracy rests on fewer scored questions
  because some branches are infrastructure-missing is kept and flagged
  ``partial``.  Pairs evaluated on a terminal-substitute snapshot (a run that
  ended before the scheduled checkpoint) are marked, with the actual step.
* ``seed_block_bootstrap`` resamples worlds with replacement using
  ``numpy.random.Generator(PCG64(seed))``; the percentile interval of the mean
  paired difference is deterministic for a fixed seed.  With fewer than two
  worlds no interval is reported.
* The primary contrast (``self_organized - raw_archive`` at the primary
  checkpoint) and the secondary contrasts come from
  ``protocol.ANALYSIS_SPEC``.  The contrast is the *total* effect of the
  memory setup (including its influence on exploration), not a controlled
  effect of storage format alone.
"""

from __future__ import annotations

from statistics import mean, median
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..protocol import ANALYSIS_SPEC
from .metrics import accuracy_by_run, checkpoint_steps

CI_LEVEL = 0.95


class PairedDifferences(list):
    """A list of ``(seed, a_value, b_value, diff)`` with exclusion bookkeeping.

    ``excluded``: ``[{"seed", "reason"}]`` for seeds lacking either side
    (including scheduled seeds with no run-level row at all);
    ``partial``: seeds included although some of their branches are missing;
    ``info``: per included pair (same order), whether each side evaluated a
    terminal-substitute snapshot and the actual environment step(s) evaluated.
    """

    def __init__(self, pairs: Iterable[tuple], *, a: str, b: str, excluded: list[dict], partial: list[int],
                 info: list[dict] | None = None):
        super().__init__(pairs)
        self.a = a
        self.b = b
        self.excluded = excluded
        self.partial = partial
        self.info = info if info is not None else [{} for _ in self]

    @property
    def diffs(self) -> list[float]:
        return [d for _, _, _, d in self]


def _steps(row: Mapping[str, Any]) -> Any:
    steps = row.get("actual_steps")
    if isinstance(steps, (list, tuple)):
        return steps[0] if len(steps) == 1 else list(steps)
    return steps if steps is not None else row.get("actual_step")


def paired_differences(
    run_acc: Iterable[Mapping[str, Any]],
    a: str,
    b: str,
    *,
    value: str = "accuracy",
    expected_seeds: Iterable[Any] | None = None,
    run_status: Mapping[tuple[Any, str], str] | None = None,
) -> PairedDifferences:
    """Per-world ``a - b`` from run-level rows (``seed``, ``condition``, ``value``).

    ``expected_seeds`` are the scheduled worlds: a scheduled seed with no
    run-level row for either condition (the run never started, paused before
    the checkpoint, or was never evaluated) is listed in ``excluded`` instead
    of vanishing; ``run_status[(seed, condition)]`` supplies the reason from
    the run table.  Raises ``ValueError`` when a (seed, condition) appears
    twice: the input must already be aggregated to one row per run.
    """
    table: dict[tuple[Any, str], Mapping[str, Any]] = {}
    for r in run_acc:
        key = (r.get("seed"), str(r.get("condition")))
        if key in table:
            raise ValueError(f"duplicate run-level row for seed {key[0]} condition {key[1]}: aggregate within run first")
        table[key] = r
    seeds = sorted({k[0] for k in table if k[0] is not None} | {s for s in (expected_seeds or ()) if s is not None})
    status = run_status or {}
    pairs: list[tuple] = []
    info: list[dict] = []
    excluded: list[dict] = []
    partial: list[int] = []
    for seed in seeds:
        reasons = []
        vals = {}
        for cond in (a, b):
            row = table.get((seed, cond))
            if row is None:
                why = status.get((seed, cond)) or "run or checkpoint evaluation absent"
                reasons.append(f"{cond}: no run-level row ({why})")
            elif row.get(value) is None:
                miss = row.get("n_missing")
                reasons.append(f"{cond}: no scored predictions" + (f" ({miss} infrastructure-missing)" if miss else ""))
            else:
                vals[cond] = float(row[value])
        if reasons:
            excluded.append({"seed": seed, "reason": "; ".join(reasons)})
            continue
        ra, rb = table[(seed, a)], table[(seed, b)]
        if any((r.get("n_missing") or 0) > 0 for r in (ra, rb)):
            partial.append(seed)
        pairs.append((seed, vals[a], vals[b], vals[a] - vals[b]))
        info.append({
            "seed": seed,
            "a_terminal_substitute": bool(ra.get("terminal_substitute")),
            "b_terminal_substitute": bool(rb.get("terminal_substitute")),
            "a_actual_step": _steps(ra),
            "b_actual_step": _steps(rb),
        })
    return PairedDifferences(pairs, a=a, b=b, excluded=excluded, partial=partial, info=info)


def run_status_reasons(run_rows: Iterable[Mapping[str, Any]], checkpoint: int | None = None) -> dict[tuple[Any, str], str]:
    """``(seed, condition) -> reason`` text from the run table for excluded worlds."""
    out: dict[tuple[Any, str], str] = {}
    for r in run_rows:
        if r.get("seed") is None:
            continue
        st = r.get("status")
        if st == "missing":
            text = f"scheduled run {r.get('run_id')} never started"
        else:
            text = f"run {r.get('run_id')} status {st}"
            steps = r.get("env_steps")
            if steps is not None:
                text += f" at env step {steps}"
                if checkpoint is not None and int(steps) < int(checkpoint) and st not in ("dead", "horizon"):
                    text += f"; checkpoint {checkpoint} not reached"
            detail = r.get("status_detail")
            if detail:
                text += f": {str(detail)[:160]}"
        out[(r.get("seed"), str(r.get("condition")))] = text
    return out


def _diff_array(diffs: Sequence[Any]) -> np.ndarray:
    out = []
    for d in diffs:
        if isinstance(d, (tuple, list)):
            d = d[-1]
        out.append(float(d))
    return np.asarray(out, dtype=float)


def seed_block_bootstrap(
    diffs: Sequence[Any],
    draws: int = int(ANALYSIS_SPEC["bootstrap_draws"]),
    seed: int = int(ANALYSIS_SPEC["bootstrap_rng_seed"]),
    level: float = CI_LEVEL,
) -> dict[str, Any]:
    """Percentile bootstrap of the mean world-level paired difference.

    ``diffs`` are per-world differences (floats, or ``(seed, a, b, diff)``
    tuples).  Each draw resamples ``n`` worlds with replacement.  ``mean`` and
    ``median`` are of the observed differences; the interval is ``None`` with
    fewer than two worlds.
    """
    x = _diff_array(diffs)
    n = int(x.size)
    out: dict[str, Any] = {
        "n_worlds": n,
        "draws": int(draws),
        "rng": f"numpy.random.Generator(PCG64({int(seed)}))",
        "level": level,
        "method": "percentile seed-block bootstrap of the mean paired difference (worlds resampled)",
        "mean": float(x.mean()) if n else None,
        "median": float(np.median(x)) if n else None,
        "ci_low": None,
        "ci_high": None,
    }
    if n < 2:
        out["note"] = "fewer than two worlds: no interval"
        return out
    if draws < 1:
        raise ValueError("draws must be positive")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    idx = rng.integers(0, n, size=(int(draws), n))
    means = x[idx].mean(axis=1)
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    out["ci_low"] = float(lo)
    out["ci_high"] = float(hi)
    return out


def contrast_list(spec: Mapping[str, Any] = ANALYSIS_SPEC) -> list[tuple[str, str, bool]]:
    """``(a, b, is_primary_pair)`` for the predeclared contrasts."""
    pa, pb = spec["primary_contrast"]
    out = [(pa, pb, True)]
    for a, b in spec.get("secondary_contrasts", []):
        out.append((a, b, False))
    return out


def contrasts(
    pred_rows: Sequence[Mapping[str, Any]],
    *,
    primary_checkpoint: int,
    checkpoints: Sequence[int] | None = None,
    spec: Mapping[str, Any] = ANALYSIS_SPEC,
    draws: int | None = None,
    seed: int | None = None,
    expected_seeds: Iterable[Any] | None = None,
    run_rows: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Every predeclared contrast at every evaluated checkpoint.

    Exactly one entry is ``primary``: the primary pair at ``primary_checkpoint``
    (it is still reported, with zero worlds, if that checkpoint has no data).
    ``expected_seeds`` (the study's scheduled worlds, ``metrics.scheduled_seeds``)
    makes every scheduled world appear either as a pair or as an excluded seed;
    ``run_rows`` (``metrics.run_table``) supplies the exclusion reason.  Each
    pair carries whether either side evaluated a terminal-substitute snapshot
    and the actual environment steps evaluated.
    """
    draws = int(spec["bootstrap_draws"]) if draws is None else int(draws)
    seed = int(spec["bootstrap_rng_seed"]) if seed is None else int(seed)
    cps = sorted(set(checkpoints if checkpoints is not None else checkpoint_steps(pred_rows)) | {int(primary_checkpoint)})
    expected = sorted({int(s) for s in expected_seeds}) if expected_seeds is not None else None
    out = []
    for cp in cps:
        run_acc = accuracy_by_run(pred_rows, cp)
        reasons = run_status_reasons(run_rows or (), cp)
        for a, b, is_primary_pair in contrast_list(spec):
            pd = paired_differences(run_acc, a, b, expected_seeds=expected, run_status=reasons)
            boot = seed_block_bootstrap(pd.diffs, draws=draws, seed=seed)
            pairs = []
            for (s, va, vb, d), inf in zip(pd, pd.info):
                pairs.append({
                    "seed": s, "a": va, "b": vb, "diff": d,
                    "a_terminal_substitute": inf.get("a_terminal_substitute", False),
                    "b_terminal_substitute": inf.get("b_terminal_substitute", False),
                    "terminal_substitute": bool(inf.get("a_terminal_substitute") or inf.get("b_terminal_substitute")),
                    "a_actual_step": inf.get("a_actual_step"),
                    "b_actual_step": inf.get("b_actual_step"),
                })
            out.append(
                {
                    "a": a,
                    "b": b,
                    "label": f"{a} - {b}",
                    "checkpoint": cp,
                    "primary": bool(is_primary_pair and cp == int(primary_checkpoint)),
                    "pairs": pairs,
                    "excluded": pd.excluded,
                    "partial": pd.partial,
                    "terminal_substitute_seeds": [p["seed"] for p in pairs if p["terminal_substitute"]],
                    "n_worlds": len(pd),
                    "n_expected_worlds": len(expected) if expected is not None else None,
                    "mean_a": mean([p[1] for p in pd]) if len(pd) else None,
                    "mean_b": mean([p[2] for p in pd]) if len(pd) else None,
                    "median_diff": median(pd.diffs) if len(pd) else None,
                    "bootstrap": boot,
                }
            )
    out.sort(key=lambda c: (not c["primary"], c["checkpoint"] != int(primary_checkpoint), c["checkpoint"], c["label"]))
    return out


def primary_checkpoint_for(manifest: Mapping[str, Any], pred_rows: Sequence[Mapping[str, Any]]) -> int:
    """The study's primary scheduled checkpoint.

    Main studies use ``study.primary_checkpoint``.  Pilot/smoke studies are
    evaluated at ``pilot_checkpoints``; when the configured primary checkpoint
    is not among them, the last evaluated pilot checkpoint is used (and the
    report says so).
    """
    st = manifest["config"]["config"]["study"]
    primary = int(st["primary_checkpoint"])
    if manifest.get("study_kind") == "main":
        return primary
    evaluated = checkpoint_steps(pred_rows) or [int(x) for x in st.get("pilot_checkpoints", [])]
    if primary in evaluated or not evaluated:
        return primary
    return max(evaluated)
