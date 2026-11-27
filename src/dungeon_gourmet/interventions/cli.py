"""``dg interventions {export,validate,run,review}``.

* ``export`` and ``validate`` are offline: they open the study database
  without an adapter, never touch the spend ledger and never mark in-flight
  attempts.  ``export`` writes ``<study_dir>/intervention_manifest.json`` and
  refuses to overwrite a manifest that already holds human reviews.
* ``run`` reopens the study with its persisted adapter and dollar cap (the
  same ledger as collection/evaluation; ``--max-cost-usd`` can lower it and
  raising requires ``--raise-cap``).  Only audited targets run unless
  ``--include-unaudited`` is given, which labels the run exploratory.
* ``review`` records one named human review; it never fills a reviewer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def cmd_export(args) -> int:
    from .manifests import ManifestError, export_manifest, offline_study

    try:
        study = offline_study(args.study_dir)
    except ManifestError as exc:
        _print({"ok": False, "error": str(exc)})
        return 8
    try:
        out = export_manifest(study, getattr(args, "output", None))
    finally:
        study.db.close()
    _print(out)
    return 0 if out.get("ok") else 8


def cmd_validate(args) -> int:
    from .manifests import validate_manifest

    path = Path(args.manifest)
    if not path.exists():
        _print({"ok": False, "problems": [f"manifest not found: {path}"]})
        return 8
    try:
        out = validate_manifest(path, args.study_dir)
    except (ValueError, KeyError) as exc:
        out = {"ok": False, "problems": [f"unreadable manifest: {type(exc).__name__}: {exc}"]}
    _print(out)
    return 0 if out.get("ok") else 8


def cmd_run(args) -> int:
    from ..cli import _reopen
    from .runner import InterventionRunError, ParentMutated, run_interventions

    study = _reopen(args)
    try:
        out = run_interventions(study, Path(args.manifest), include_unaudited=bool(args.include_unaudited))
        out["ledger"] = study.ledger_usd()
    except InterventionRunError as exc:
        _print({"ok": False, "error": str(exc)})
        return 9
    except ParentMutated as exc:  # pragma: no cover - invariant violation
        _print({"ok": False, "error": f"parent mutated: {exc}"})
        return 10
    finally:
        study.close()
    _print(out)
    return 0 if out["missing_this_run"] == 0 else 3


def cmd_review(args) -> int:
    from .manifests import ReviewError, review_target

    try:
        out = review_target(Path(args.manifest), args.target_id, args.reviewer, args.status, args.notes or "")
    except ReviewError as exc:
        _print({"ok": False, "error": str(exc)})
        return 8
    _print(out)
    return 0


COMMANDS = {"export": cmd_export, "validate": cmd_validate, "run": cmd_run, "review": cmd_review}


def dispatch(args) -> int:
    fn = COMMANDS.get(getattr(args, "icmd", None))
    if fn is None:
        sys.exit(f"error: unknown interventions subcommand {getattr(args, 'icmd', None)!r}")
    return int(fn(args) or 0)
