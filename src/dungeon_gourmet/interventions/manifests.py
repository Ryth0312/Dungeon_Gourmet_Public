"""Intervention targets: automated proposal, exact manifests, validation, review (plan 8.1, 8.2).

Target proposal (``propose_manifest``)
    * Only ``self_organized`` exploration runs of a smoke/pilot/main study.
    * Fixed order, never informed by an intervention effect: runs by
      ``(seed, run_id)``; checkpoints by scheduled step (earliest first; a
      scheduled step that an early-terminated run never reached resolves to its
      frozen terminal snapshot, as in evaluation); candidate claims by
      ``(path, line, position of the name, variety id)``.  The first eligible
      candidate becomes the target; at most ``max_targets_per_run`` per
      run/world and ``max_targets`` overall.
    * A candidate claim is a line (extended to its JSON/expression block) of
      the checkpoint workspace that mentions an exploration variety's public
      name and contains a predeclared outcome/operation term or looks
      executable (``edits.vocabulary()``).
    * Eligibility (all recorded per candidate): the claim is locatable; a
      preselected probe (bank questions containing the variety, bank order)
      structurally depends on the variety; no inspect/consume event of that
      variety is in the checkpoint's visible context; the claim text, its
      JSON-escaped form, or a visible line combining the name with one of the
      claim's content tokens is absent from the visible context (*lexical
      only*: this cannot establish semantic absence); copies are identified
      and no file path names the variety; relevant deletion and false
      substitution can be built with valid syntax.  A missing matched
      irrelevant control does not make a target ineligible; it makes it
      ``comparison_scope='partial'``.
    * Every automated proposal is ``audit_status='unaudited'``,
      ``automated=True``, ``reviewer=None``, ``second_reviewer=None``.  Only
      ``review_target`` (a named human, via ``dg interventions review``)
      fills reviewer fields; nothing here invents agreement.

Edited workspaces are new content-addressed blob versions in the study
database; the parent checkpoint and its snapshot are never modified.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from ..agent.context import HistoryBlock, history_text, select_history
from ..agent.runner import RunnerState
from ..env.narration import render_observation
from ..env.observation import public_observation
from ..env.types import CLASSES, WorldSpec
from ..memory.base import MemorySnapshotRef
from ..memory.search import tokenize
from ..storage.db import StudyDB
from ..util import canonical_json, hash_obj, sha256_hex
from . import edits as E

MANIFEST_ARTIFACT = "dungeon-gourmet-intervention-manifest"
MANIFEST_FORMAT = 1
PROPOSER = "automated-heuristic"
PARENT_KINDS = ("smoke", "pilot", "main")
AUDIT_STATUSES = ("unaudited", "audited", "rejected")
DERIVED_STATUSES = AUDIT_STATUSES + ("disputed",)
REVIEW_FIELDS = ("audit_status", "reviewer", "second_reviewer", "reviews", "review_log", "proposal_hash")
EVIDENCE_EVENT_TYPES = ("inspect", "consume")
MAX_LOGGED_CANDIDATES = 50

LEXICAL_NOTE = (
    "Lexical checks cannot establish semantic absence or meaning: a paraphrase, an inference from physical "
    "state, or a differently worded copy can escape them. A human semantic review is required before audit."
)
AUTOMATED_NOTE = (
    "Automated proposal (automated-heuristic). The claim's meaning, the falsity of the substitution and the "
    "completeness of the copy list are unverified; the target stays unaudited and outside the confirmed "
    "causal analysis until a named human reviewer audits it."
)
NO_TARGET_NOTE = (
    "No eligible memory target was found. This is a valid result; no note-taking or memory prompt is added to "
    "obtain targets."
)


#: Status of a manifest without targets: nothing to review, run or estimate.
NOT_APPLICABLE_NO_TARGETS = "not_applicable: no_eligible_targets"


def review_state(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """What a manifest still needs, derived from its targets (never stored in it).

    * no targets: ``not_applicable: no_eligible_targets``; the intervention
      effect is ``not_estimable`` and **no human action is required**;
    * targets awaiting review (``unaudited`` or ``disputed``): ``pending_review``
      with the concrete target ids; a real, named reviewer is required;
    * every target reviewed: ``reviewed``; only ``audited`` targets can be run
      in the confirmed analysis.

    Fails closed: a malformed ``targets`` value is ``invalid_manifest`` (never
    ``not_applicable``), and a target whose status is missing, unknown or in a
    legacy shape counts as pending review, so human review is never skipped.
    """
    raw = manifest.get("targets")
    if raw is not None and not isinstance(raw, list):
        return _invalid_state("targets is not a list")
    targets = [t for t in (raw or []) if isinstance(t, Mapping)]
    if len(targets) != len(raw or []):
        return _invalid_state("a target is not an object")
    if not targets:
        return {"status": NOT_APPLICABLE_NO_TARGETS, "effect": "not_estimable", "pending_targets": [],
                "audited_targets": [], "human_action": None}
    pending = [t.get("target_id") for t in targets if t.get("audit_status") not in ("audited", "rejected")]
    audited = [t.get("target_id") for t in targets if t.get("audit_status") == "audited"]
    if pending:
        return {"status": "pending_review", "effect": "not_estimable_until_audited", "pending_targets": pending,
                "audited_targets": audited,
                "human_action": "a named human reviews each pending target with `dg interventions review`"}
    return {"status": "reviewed", "effect": "estimable" if audited else "not_estimable: no_audited_targets",
            "pending_targets": [], "audited_targets": audited,
            "human_action": "run audited targets with `dg interventions run`" if audited else None}


def _invalid_state(why: str) -> dict[str, Any]:
    return {"status": f"invalid_manifest: {why}", "effect": "not_estimable", "pending_targets": [],
            "audited_targets": [],
            "human_action": "repair or re-export the manifest (`dg interventions validate`)"}


class ManifestError(ValueError):
    pass


class ReviewError(ValueError):
    pass


# --------------------------------------------------------------------------- study access


def default_manifest_path(study_dir: str | Path) -> Path:
    return Path(study_dir) / "intervention_manifest.json"


def offline_study(study_dir: str | Path):
    """A ``Study`` view for offline commands: no adapter, no ledger changes, no recovery side effects."""
    from ..agent.study import Study
    from ..config import StudyFile

    d = Path(study_dir)
    if not (d / "study.sqlite").exists():
        raise ManifestError(f"{d} is not a study directory (no study.sqlite)")
    db = StudyDB(d / "study.sqlite")
    meta = db.get_meta("manifest")
    if meta is None:
        db.close()
        raise ManifestError(f"{d} has no study manifest")
    cfg = StudyFile.model_validate(meta["config"]["config"])
    return Study(dir=d, db=db, cfg=cfg, kind=meta["study_kind"], adapter_kind=meta["adapter"], adapter=None,  # type: ignore[arg-type]
                 recorder=None, manifest=meta)  # type: ignore[arg-type]


def scheduled_steps(study) -> list[int]:
    c = study.cfg.study
    return list(c.checkpoints if study.kind == "main" else c.pilot_checkpoints)


def checkpoint_candidates(study, run_id: str) -> list[dict]:
    """Resolved checkpoints of a run in scheduled order (terminal substitutes deduplicated)."""
    from ..evaluation.runner import resolve_checkpoint

    out: list[dict] = []
    seen: set[str] = set()
    for step in sorted(set(scheduled_steps(study))):
        res = resolve_checkpoint(study, run_id, step)
        if res is None:
            continue
        cp, substituted = res
        if cp["checkpoint_id"] in seen:
            continue
        seen.add(cp["checkpoint_id"])
        out.append({"cp": cp, "scheduled_step": step, "terminal_substitute": substituted})
    return out


def checkpoint_state(db: StudyDB, cp: Mapping[str, Any]) -> RunnerState:
    return RunnerState.model_validate(db.snapshot_by_hash(cp["snapshot_hash"]))


def load_workspace(db: StudyDB, manifest: Mapping[str, str]) -> dict[str, str]:
    """Researcher-only path->text of a workspace manifest (content addresses verified)."""
    out: dict[str, str] = {}
    for path, digest in sorted(manifest.items()):
        data = db.get_blob(digest)
        if sha256_hex(data) != digest:
            raise ManifestError(f"blob for {path!r} does not match its content address")
        out[path] = data.decode("utf-8")
    return out


def register_workspace_version(db: StudyDB, files: Mapping[str, str]) -> MemorySnapshotRef:
    """Write blobs and the memory-version row for an edited workspace (idempotent)."""
    manifest = {p: db.put_blob(t.encode("utf-8")) for p, t in files.items()}
    snap = MemorySnapshotRef.make("workspace", manifest)
    with db.tx() as c:
        c.execute("INSERT OR IGNORE INTO memory_versions(version, kind, manifest) VALUES (?,?,?)",
                  (snap.version, snap.kind, canonical_json(snap.manifest)))
    return snap


def env_events(db: StudyDB, run_id: str, upto_step: int) -> list[dict]:
    return [
        ev for ev in db.tool_events(run_id)
        if ev["is_env_action"] and ev["ok"] and ev["public_event"] is not None and ev["env_step_after"] <= upto_step
    ]


def event_varieties(ev: Mapping[str, Any]) -> tuple[str, ...]:
    """Varieties an environment event is evidence about (inspect cues / eating outcome)."""
    priv = ev.get("private_outcome") or {}
    etype = (ev.get("public_event") or {}).get("event_type")
    if etype == "inspect":
        return tuple(priv.get("inspected_variety_ids") or ())
    if etype == "consume":
        return tuple(priv.get("consumed_variety_ids") or ())
    return ()


def label_class_sensitive(world: WorldSpec, question, variety_id: str) -> bool:
    """Researcher-only: would the probe's harmful label change if this variety had another class?"""
    from ..env import recipes

    true_classes = {v.variety_id: v.hidden_class for v in world.varieties}
    for alt in CLASSES:
        if alt == true_classes[variety_id]:
            continue
        cls = dict(true_classes)
        cls[variety_id] = alt
        harmful = recipes.outcome(question.recipe, cls.__getitem__, world.rules.roles).damage > 0
        if harmful != question.label.harmful:
            return True
    return False


# --------------------------------------------------------------------------- hashing


def proposal_hash(target: Mapping[str, Any]) -> str:
    return hash_obj({k: v for k, v in target.items() if k not in REVIEW_FIELDS})


def manifest_hash(manifest: Mapping[str, Any]) -> str:
    return hash_obj(
        {
            "artifact": manifest.get("artifact"),
            "format_version": manifest.get("format_version"),
            "study": manifest.get("study"),
            "heuristic": manifest.get("heuristic"),
            "selection": manifest.get("selection"),
            "targets": [proposal_hash(t) for t in manifest.get("targets", [])],
        }
    )


def load_manifest(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_manifest(path: str | Path, manifest: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


# --------------------------------------------------------------------------- checkpoint view


@dataclass
class _View:
    run: dict
    cp: dict
    scheduled_step: int
    substituted: bool
    state: RunnerState
    world: WorldSpec
    files: dict[str, str]
    plans: dict[str, E.FilePlan]
    visible_ids: set[str]
    visible_lines: list[str]
    visible_norm: str
    visible_blocks: list[HistoryBlock]
    evidence: dict[str, list[dict]]
    names: dict[str, E.VarietyName]  # all varieties (exploration + transfer)
    exploration_ids: list[str]
    bank: Any
    limits: dict[str, int] = field(default_factory=dict)


def _view(study, run: dict, entry: dict, bank) -> _View | None:
    db = study.db
    cp = entry["cp"]
    state = checkpoint_state(db, cp)
    if state.memory.kind != "workspace" or not state.memory.manifest:
        return None
    world = study.world(run["seed"])
    files = load_workspace(db, state.memory.manifest)
    blocks = select_history(state.history, study.cfg.context.history_text_tokens)
    events = env_events(db, run["run_id"], cp["actual_step"])
    visible_ids = {b.public_event_id for b in blocks if b.public_event_id}
    if events:
        visible_ids.add(events[-1]["event_id"])  # the latest event is part of the current observation
    obs = render_observation(public_observation(world, state.env_state, state.last_event, study.cfg.world))
    text = history_text(blocks) + "\n\n" + obs
    evidence: dict[str, list[dict]] = {}
    for ev in events:
        for vid in set(event_varieties(ev)):
            evidence.setdefault(vid, []).append(ev)
    names = {n.variety_id: n for n in E.variety_names((v.variety_id, v.name) for v in world.varieties)}
    lim = study.cfg.limits
    return _View(
        run=run, cp=cp, scheduled_step=entry["scheduled_step"], substituted=entry["terminal_substitute"],
        state=state, world=world, files=files, plans={p: E.FilePlan(p, t) for p, t in files.items()},
        visible_ids=visible_ids, visible_lines=[ln for ln in text.split("\n") if ln.strip()],
        visible_norm=E.normalize_ws(text), visible_blocks=blocks, evidence=evidence, names=names,
        exploration_ids=sorted(v.variety_id for v in world.exploration_varieties), bank=bank,
        limits={"max_file_bytes": lim.max_file_bytes, "max_total_bytes": lim.max_workspace_bytes},
    )


def _candidates(v: _View) -> list[tuple[E.Span, str, int]]:
    """Candidate (span, variety_id, name position) in the predeclared order."""
    out: list[tuple[str, int, int, str, E.Span]] = []
    for path in sorted(v.files):
        plan = v.plans[path]
        covered: dict[str, set[int]] = {}
        for n in range(1, len(plan.fl) + 1):
            toks = tokenize(plan.fl.line(n))
            for vid in v.exploration_ids:
                pos = v.names[vid].position_in(toks)
                if pos is None or n in covered.get(vid, set()):
                    continue
                a, b = E.structural_span(plan.fl, n, plan.fmt)
                if not E.is_claim_like(plan.fl.span_text(a, b)):
                    continue
                covered.setdefault(vid, set()).update(range(a, b + 1))
                out.append((path, n, pos, vid, E.Span(path, a, b)))
    out.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    return [(s, vid, pos) for _, _, pos, vid, s in out]


def _copies(v: _View, name: E.VarietyName, claim: E.Span) -> tuple[list[E.Span], bool]:
    """Other spans mentioning the variety; second value False if spans overlap the claim."""
    copies: list[E.Span] = []
    clean = True
    for path in sorted(v.files):
        plan = v.plans[path]
        covered: set[int] = set(range(claim.start_line, claim.end_line + 1)) if path == claim.path else set()
        claim_lines = set(covered)
        for n in range(1, len(plan.fl) + 1):
            if n in covered or not name.mentioned_in(plan.fl.line(n)):
                continue
            a, b = E.structural_span(plan.fl, n, plan.fmt)
            if set(range(a, b + 1)) & claim_lines:
                clean = False
            covered.update(range(a, b + 1))
            copies.append(E.Span(path, a, b))
    return copies, clean


def _evaluate(v: _View, span: E.Span, vid: str, k_questions: int) -> dict[str, Any]:
    name = v.names[vid]
    fl = v.plans[span.path].fl
    claim_text = fl.span_text(span.start_line, span.end_line)
    elig: dict[str, dict] = {}
    elig["claim_locatable"] = {
        "ok": True,
        "kind": "executable_expression" if E.looks_executable(claim_text) else "outcome_claim",
        "terms": E.claim_terms(claim_text),
    }
    qs = [q for q in v.bank.questions if vid in q.variety_ids][:k_questions]
    elig["probe_depends_on_claim"] = {
        "ok": bool(qs),
        "basis": "structural: each probe recipe contains the claimed variety (bank order)",
        "question_ids": [q.question_id for q in qs],
        "label_class_sensitive": {q.question_id: label_class_sensitive(v.world, q, vid) for q in qs},
    }
    ev = v.evidence.get(vid, [])
    vis = [e["event_id"] for e in ev if e["event_id"] in v.visible_ids]
    elig["evidence_left_context"] = {
        "ok": not vis,
        "basis": "inspect/consume events of the variety vs. the visible history window and current observation",
        "evidence_event_ids": [e["event_id"] for e in ev],
        "visible_evidence_event_ids": vis,
        "first_evidence_step": ev[0]["env_step_after"] if ev else None,
        "last_evidence_step": ev[-1]["env_step_after"] if ev else None,
        "no_evidence_found": not ev,
    }
    claim_lines = [ln for ln in claim_text.split("\n") if ln.strip()]
    verbatim = False
    for ln in claim_lines:
        norm = E.normalize_ws(ln)
        escaped = E.normalize_ws(json.dumps(ln.strip(), ensure_ascii=False)[1:-1])
        if norm and (norm in v.visible_norm or escaped in v.visible_norm):
            verbatim = True
    ctoks = E.content_tokens(claim_text, name)
    overlap = [ln for ln in v.visible_lines if name.mentioned_in(ln) and set(tokenize(ln)) & set(ctoks)]
    elig["claim_absent_from_visible_context"] = {
        "ok": not verbatim and not overlap,
        "method": "lexical",
        "verbatim_visible": verbatim,
        "content_tokens": ctoks,
        "n_overlapping_visible_lines": len(overlap),
        "overlapping_visible_lines": [ln[:300] for ln in overlap[:5]],
        "note": LEXICAL_NOTE,
    }
    copies, clean = _copies(v, name, span)
    path_mentions = [p for p in sorted(v.files) if name.mentioned_in(p)]
    elig["redundancy_identified"] = {
        "ok": clean and not path_mentions,
        "basis": "every other line (or JSON/expression block) mentioning the variety name; file paths checked",
        "n_copies": len(copies),
        "path_mentions": path_mentions,
        "overlapping_spans": not clean,
    }
    result: dict[str, Any] = {"span": span, "variety_id": vid, "copies": copies, "questions": qs,
                              "eligibility": elig, "builds": None}
    if all(e["ok"] for e in elig.values()):
        rel = [span] + copies
        rd = E.build_relevant_deleted(v.files, rel, v.limits)
        fs = E.build_false_substitution(v.files, span, copies, v.limits)
        excluded = [name] + [v.names[x] for q in qs for x in q.variety_ids if x in v.names and x != vid]
        ie = E.build_irrelevant_edit(v.files, rel, excluded_names=excluded, limits=v.limits)
        bad = [b.name + f" ({b.status}: {b.reason})" for b in (rd, fs) if b.status != "ok"]
        elig["edits_valid"] = {"ok": not bad, "problems": bad}
        result["builds"] = {"relevant_deleted": rd, "false_substitution": fs, "irrelevant_edit": ie}
    else:
        elig["edits_valid"] = {"ok": None, "problems": [], "note": "not attempted: an earlier criterion failed"}
    result["eligible"] = all(e["ok"] is True for e in elig.values())
    return result


def _size(edits: list[dict], before: Mapping[str, str], after: Mapping[str, str] | None) -> dict[str, int]:
    out = E.edit_size(edits)
    tb = sum(len(t.encode("utf-8")) for t in before.values())
    ta = sum(len(t.encode("utf-8")) for t in after.values()) if after is not None else tb
    out["net_bytes"] = ta - tb
    return out


def _removed_size(files: Mapping[str, str]) -> dict[str, int]:
    lines = [ln for t in files.values() for ln in E.FileLines(t).lines()]
    b = sum(len(ln.encode("utf-8")) for ln in lines)
    k = sum(E.count_tokens(ln) for ln in lines)
    return {"lines_removed": len(lines), "lines_replaced": 0, "bytes_removed": b, "bytes_added": 0,
            "tokens_removed": k, "tokens_added": 0, "bytes_changed": b, "tokens_changed": k,
            "net_bytes": -sum(len(t.encode("utf-8")) for t in files.values())}


def _variant_record(study, v: _View, build: E.VariantBuild) -> dict[str, Any]:
    rec: dict[str, Any] = {"variant": build.name, "status": build.status, "reason": build.reason,
                           "edits": build.edits, "syntax_checks": build.syntax_checks, **build.extra}
    if build.files_after is None:
        rec.update(files_after=None, memory_version=None, size=None)
        return rec
    snap = register_workspace_version(study.db, build.files_after)
    rec.update(files_after=snap.manifest, memory_version=snap.version,
               size=_size(build.edits, v.files, build.files_after))
    return rec


def _target(study, v: _View, res: dict, order: int, bank) -> dict[str, Any]:
    span: E.Span = res["span"]
    vid = res["variety_id"]
    name = v.names[vid]
    fl = v.plans[span.path].fl
    claim_id = f"{span.path}#L{span.start_line}-{span.end_line}#{vid}"
    tid = "iv-" + sha256_hex(canonical_json([v.run["run_id"], v.cp["checkpoint_id"], claim_id]))[:12]
    builds = res["builds"]
    removed = MemorySnapshotRef.make("workspace", {})
    variants = {
        "untouched": {"variant": "untouched", "status": "ok", "reason": None, "edits": [], "syntax_checks": [],
                      "files_after": dict(v.state.memory.manifest), "memory_version": v.state.memory.version,
                      "size": _size([], v.files, v.files)},
        "workspace_removed": {
            "variant": "workspace_removed", "status": "ok", "reason": None, "edits": [], "syntax_checks": [],
            "removed_paths": sorted(v.files), "files_after": {}, "memory_version": removed.version,
            "size": _removed_size(v.files),
        },
        "relevant_deleted": _variant_record(study, v, builds["relevant_deleted"]),
        "false_substitution": _variant_record(study, v, builds["false_substitution"]),
        "irrelevant_edit": _variant_record(study, v, builds["irrelevant_edit"]),
    }
    control = builds["irrelevant_edit"].extra.get("control")
    full = variants["irrelevant_edit"]["status"] == "ok" and control is not None and control["match"] == "complete"
    # Collateral knowledge: if the edited claim (or a documented copy that makes a
    # claim) also names another variety, the relevant edits change that variety's
    # knowledge too, confounding probe effects.  Such targets are partial only.
    edited_spans = [span] + [c for c in res["copies"]
                             if E.is_claim_like(v.plans[c.path].fl.span_text(c.start_line, c.end_line))]
    collateral = sorted({
        other for s in edited_spans for other, nm in v.names.items()
        if other != vid and nm.mentioned_in(v.plans[s.path].fl.span_text(s.start_line, s.end_line))
    })
    if collateral:
        full = False
    notes = [AUTOMATED_NOTE, LEXICAL_NOTE]
    if collateral:
        notes.append("The edited claim text also names other varieties (" + ", ".join(collateral) + "); "
                     "relevant edits change their knowledge too, so this target is partial only.")
    if res["eligibility"]["evidence_left_context"]["no_evidence_found"]:
        notes.append("No inspect/consume event of this variety precedes the checkpoint: the claim is not grounded "
                     "in observed evidence of that variety.")
    if not full:
        notes.append("No fully matched irrelevant control: this target belongs to the labelled partial analysis only.")
    alive = not v.state.env_state.dead
    if not alive:
        notes.append("Physically dead checkpoint: prediction probes only; action_eligible=false.")
    target = {
        "target_id": tid,
        "order": order,
        "run_id": v.run["run_id"],
        "run_kind": v.run["kind"],
        "seed": v.run["seed"],
        "condition": v.run["condition"],
        "checkpoint_id": v.cp["checkpoint_id"],
        "scheduled_step": v.scheduled_step,
        "actual_step": v.cp["actual_step"],
        "terminal_substitute": v.substituted,
        "checkpoint_alive": alive,
        "action_eligible": alive,
        "checkpoint_snapshot_hash": v.cp["snapshot_hash"],
        "claim_id": claim_id,
        "workspace_version": v.state.memory.version,
        "pre_edit_file_hashes": dict(v.state.memory.manifest),
        "claim": {"claim_id": claim_id, "variety_id": vid, "variety_name": name.name, **span.describe(fl),
                  **{k: x for k, x in res["eligibility"]["claim_locatable"].items() if k != "ok"}},
        "redundant_locations": [
            {**c.describe(v.plans[c.path].fl),
             "kind": "claim_copy" if E.is_claim_like(v.plans[c.path].fl.span_text(c.start_line, c.end_line))
             else "mention"}
            for c in res["copies"]
        ],
        "bank_hash": bank.bank_hash,
        "probe_question_ids": [q.question_id for q in res["questions"]],
        "probes": [
            {"question_id": q.question_id, "stratum": q.stratum, "label_harmful": q.label.harmful,
             "variety_ids": list(q.variety_ids),
             "label_class_sensitive": res["eligibility"]["probe_depends_on_claim"]["label_class_sensitive"][q.question_id]}
            for q in res["questions"]
        ],
        "eligibility": res["eligibility"],
        "eligible": True,
        "variants": variants,
        "irrelevant_control": control,
        "comparison_scope": "full" if full else "partial",
        "collateral_variety_ids": collateral,
        "automated": True,
        "proposer": PROPOSER,
        "heuristic_version": E.HEURISTIC_VERSION,
        "notes": notes,
        "audit_status": "unaudited",
        "reviewer": None,
        "second_reviewer": None,
        "reviews": {},
        "review_log": [],
    }
    target["proposal_hash"] = proposal_hash(target)
    return target


def _candidate_log(res: dict) -> dict:
    s: E.Span = res["span"]
    return {
        "claim_id": f"{s.path}#L{s.start_line}-{s.end_line}#{res['variety_id']}",
        "eligible": res["eligible"],
        "failed": [k for k, e in res["eligibility"].items() if e["ok"] is False],
        "not_evaluated": [k for k, e in res["eligibility"].items() if e["ok"] is None],
    }


def propose_manifest(study) -> dict[str, Any]:
    """Deterministic automated target proposal for a study (see module docstring)."""
    from ..evaluation.questions import GeneratorDefect
    from ..evaluation.runner import bank_for

    icfg = study.cfg.interventions
    runs = [r for r in study.db.list_runs() if r["kind"] in PARENT_KINDS and r["condition"] == "self_organized"]
    runs.sort(key=lambda r: (r["seed"], r["run_id"]))
    targets: list[dict] = []
    per_seed: dict[int, int] = {}
    log: list[dict] = []
    rejections: dict[str, int] = {}
    n_candidates = 0
    n_checkpoints = 0
    for run in runs:
        entry_log: dict[str, Any] = {"run_id": run["run_id"], "seed": run["seed"], "checkpoints": []}
        log.append(entry_log)
        if len(targets) >= icfg.max_targets:
            entry_log["skipped"] = "max_targets reached"
            continue
        if per_seed.get(run["seed"], 0) >= icfg.max_targets_per_run:
            entry_log["skipped"] = "world already has max_targets_per_run targets"
            continue
        try:
            bank = bank_for(study, run["seed"])
        except (GeneratorDefect, RuntimeError) as exc:
            entry_log["skipped"] = f"question bank unavailable: {exc}"
            continue
        taken_varieties: set[str] = set()
        for entry in checkpoint_candidates(study, run["run_id"]):
            if per_seed.get(run["seed"], 0) >= icfg.max_targets_per_run or len(targets) >= icfg.max_targets:
                break
            n_checkpoints += 1
            cp_log: dict[str, Any] = {"checkpoint_id": entry["cp"]["checkpoint_id"],
                                      "scheduled_step": entry["scheduled_step"], "candidates": []}
            entry_log["checkpoints"].append(cp_log)
            view = _view(study, run, entry, bank)
            if view is None:
                cp_log["note"] = "empty or non-workspace memory"
                continue
            cands = _candidates(view)
            cp_log["n_candidates"] = len(cands)
            n_candidates += len(cands)
            for span, vid, _pos in cands:
                if per_seed.get(run["seed"], 0) >= icfg.max_targets_per_run or len(targets) >= icfg.max_targets:
                    break
                if vid in taken_varieties:
                    continue
                res = _evaluate(view, span, vid, icfg.prediction_questions_per_target)
                if len(cp_log["candidates"]) < MAX_LOGGED_CANDIDATES:
                    cp_log["candidates"].append(_candidate_log(res))
                if not res["eligible"]:
                    for k, e in res["eligibility"].items():
                        if e["ok"] is False:
                            rejections[k] = rejections.get(k, 0) + 1
                    continue
                targets.append(_target(study, view, res, len(targets), bank))
                taken_varieties.add(vid)
                per_seed[run["seed"]] = per_seed.get(run["seed"], 0) + 1
    selection = {
        "order": "runs by (seed, run_id); checkpoints by scheduled step; claims by (path, line, name position, "
                 "variety id); first eligible candidate per run",
        "runs_considered": len(runs),
        "checkpoints_considered": n_checkpoints,
        "candidate_claims": n_candidates,
        "rejections_by_criterion": dict(sorted(rejections.items())),
        "targets_selected": len(targets),
        "message": NO_TARGET_NOTE if not targets else None,
        "log": log,
    }
    m = study.manifest or {}
    manifest = {
        "artifact": MANIFEST_ARTIFACT,
        "format_version": MANIFEST_FORMAT,
        "study": {
            "study_kind": study.kind,
            "adapter": study.adapter_kind,
            "synthetic": bool(m.get("synthetic", study.adapter_kind in ("mock", "replay"))),
            "config_hash": study.cfg.config_hash(),
            "intervention_config": study.cfg.interventions.model_dump(mode="json"),
            "history_text_tokens": study.cfg.context.history_text_tokens,
        },
        "heuristic": {**E.vocabulary(), "proposer": PROPOSER},
        "selection": selection,
        "targets": targets,
    }
    manifest["manifest_hash"] = manifest_hash(manifest)
    manifest["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["synthetic_label"] = (
        "SYNTHETIC development artifact (mock/replay adapter); not a Luna result" if manifest["study"]["synthetic"]
        else None
    )
    return manifest


def export_manifest(study, output: str | Path | None = None, *, force: bool = False) -> dict[str, Any]:
    """Propose targets and write the manifest (refuses to overwrite human reviews)."""
    path = Path(output) if output is not None else default_manifest_path(study.dir)
    if path.exists() and not force:
        try:
            old = load_manifest(path)
        except (OSError, ValueError):
            old = None
        if old and any(t.get("review_log") for t in old.get("targets", [])):
            return {"ok": False, "manifest": str(path),
                    "error": "existing manifest contains human reviews; refusing to overwrite it"}
    manifest = propose_manifest(study)
    save_manifest(path, manifest)
    sel = manifest["selection"]
    return {
        "ok": True,
        "manifest": str(path),
        "manifest_hash": manifest["manifest_hash"],
        "targets": [
            {"target_id": t["target_id"], "run_id": t["run_id"], "checkpoint_id": t["checkpoint_id"],
             "claim": t["claim"]["claim_id"], "comparison_scope": t["comparison_scope"],
             "action_eligible": t["action_eligible"], "audit_status": t["audit_status"]}
            for t in manifest["targets"]
        ],
        "candidate_claims": sel["candidate_claims"],
        "rejections_by_criterion": sel["rejections_by_criterion"],
        "message": sel["message"],
        "synthetic": manifest["study"]["synthetic"],
        **_status_fields(manifest),
    }


def _status_fields(manifest: Mapping[str, Any]) -> dict[str, Any]:
    st = review_state(manifest)
    return {"status": st["status"], "effect": st["effect"], "pending_targets": st["pending_targets"],
            "next": st["human_action"]}


# --------------------------------------------------------------------------- review


def derive_status(reviews: Mapping[str, Mapping[str, Any]]) -> str:
    first, second = reviews.get("first"), reviews.get("second")
    if first is None:
        return "unaudited"
    if second is None or second["status"] == first["status"]:
        return first["status"]
    return "disputed"


def _automated_name(name: str) -> bool:
    """The proposer's own label (or an 'automated...' label) can never be a reviewer."""
    n = name.strip().casefold()
    return n == PROPOSER or n.startswith("automated")


def review_target(manifest_path: str | Path, target_id: str, reviewer: str, status: str, notes: str = "") -> dict:
    """Record one named human review; a second distinct name becomes ``second_reviewer``.

    Never fills a reviewer automatically and never infers agreement: with two
    reviewers whose statuses differ the target is ``disputed``.
    """
    name = (reviewer or "").strip()
    if not name:
        raise ReviewError("a reviewer name is required")
    if _automated_name(name):
        raise ReviewError("an automated proposer cannot review its own proposals")
    if status not in AUDIT_STATUSES:
        raise ReviewError(f"status must be one of {AUDIT_STATUSES}")
    m = load_manifest(manifest_path)
    targets = [t for t in m.get("targets", []) if t.get("target_id") == target_id]
    if not targets:
        raise ReviewError(f"no target {target_id!r} in {manifest_path}")
    t = targets[0]
    if proposal_hash(t) != t.get("proposal_hash"):
        raise ReviewError("target proposal content no longer matches its proposal_hash; run validate")
    reviews = t.setdefault("reviews", {})
    if t.get("reviewer") in (None, name):
        role = "first"
        t["reviewer"] = name
    elif t.get("second_reviewer") in (None, name):
        role = "second"
        t["second_reviewer"] = name
    else:
        raise ReviewError("two reviewers are already recorded for this target")
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    entry = {"role": role, "reviewer": name, "status": status, "notes": notes, "at": now}
    reviews[role] = {k: entry[k] for k in ("reviewer", "status", "notes", "at")}
    t.setdefault("review_log", []).append(entry)
    t["audit_status"] = derive_status(reviews)
    save_manifest(manifest_path, m)
    return {"ok": True, "target_id": target_id, "role": role, "reviewer": name, "audit_status": t["audit_status"],
            "reviewer_first": t["reviewer"], "second_reviewer": t.get("second_reviewer")}


def review_problems(t: Mapping[str, Any]) -> list[str]:
    tid = t.get("target_id")
    p: list[str] = []
    reviews = t.get("reviews") or {}
    log = t.get("review_log") or []
    first, second = t.get("reviewer"), t.get("second_reviewer")
    if t.get("audit_status") not in DERIVED_STATUSES:
        p.append(f"{tid}: unknown audit_status {t.get('audit_status')!r}")
    if second is not None and first is None:
        p.append(f"{tid}: second_reviewer without a first reviewer")
    if second is not None and second == first:
        p.append(f"{tid}: second_reviewer duplicates the first reviewer")
    for role, nm in (("first", first), ("second", second)):
        if nm is not None and _automated_name(str(nm)):
            p.append(f"{tid}: reviewer {nm!r} is an automated name")
        r = reviews.get(role)
        if (r is None) != (nm is None) or (r is not None and r.get("reviewer") != nm):
            p.append(f"{tid}: {role} reviewer field is inconsistent with the recorded reviews")
        if nm is not None:
            entries = [e for e in log if e.get("role") == role and e.get("reviewer") == nm]
            if not entries:
                p.append(f"{tid}: {role} reviewer {nm!r} has no review-log entry (not set by the review command)")
            elif r is not None and entries[-1].get("status") != r.get("status"):
                p.append(f"{tid}: {role} review status differs from its latest review-log entry")
    if t.get("audit_status") != derive_status(reviews):
        p.append(f"{tid}: audit_status {t.get('audit_status')!r} is not derived from the recorded reviews")
    if t.get("automated") is not True or t.get("proposer") != PROPOSER:
        p.append(f"{tid}: automated proposal must keep automated=True and proposer={PROPOSER!r}")
    return p


# --------------------------------------------------------------------------- validation


def _check_variant(tid: str, name: str, rec: Mapping[str, Any], files: Mapping[str, str] | None,
                   pre: Mapping[str, str]) -> list[str]:
    p: list[str] = []
    status = rec.get("status")
    if status not in ("ok", "invalid", "unavailable"):
        return [f"{tid}/{name}: unknown status {status!r}"]
    fa = rec.get("files_after")
    if status == "unavailable":
        if fa is not None:
            p.append(f"{tid}/{name}: unavailable variant carries a workspace")
        return p
    if fa is None:
        return [f"{tid}/{name}: missing files_after"]
    if MemorySnapshotRef.make("workspace", fa).version != rec.get("memory_version"):
        p.append(f"{tid}/{name}: memory_version does not match files_after")
    if name == "untouched" and (dict(fa) != dict(pre) or rec.get("edits")):
        p.append(f"{tid}/untouched: workspace differs from the checkpoint")
    if name == "workspace_removed" and (fa or rec.get("edits")):
        p.append(f"{tid}/workspace_removed: workspace is not empty")
    if files is None or name in ("untouched", "workspace_removed"):
        return p
    try:
        after = E.apply_edits(files, rec.get("edits") or [])
    except E.EditMismatch as exc:
        return p + [f"{tid}/{name}: edits do not apply exactly: {exc}"]
    hashes = {path: sha256_hex(text.encode("utf-8")) for path, text in after.items()}
    if hashes != dict(fa):
        p.append(f"{tid}/{name}: re-applied edits do not reproduce files_after")
    by_path: dict[str, list[dict]] = {}
    for e in rec.get("edits") or []:
        by_path.setdefault(e["path"], []).append(e)
    recorded = {c["path"]: c for c in rec.get("syntax_checks") or []}
    for path, es in by_path.items():
        chk = E.syntax_check(path, files[path], after[path], es)
        if path not in recorded or recorded[path].get("valid_after") != chk["valid_after"]:
            p.append(f"{tid}/{name}: recorded syntax check for {path} does not match a recomputation")
        if status == "ok" and not chk["valid_after"]:
            p.append(f"{tid}/{name}: marked ok but syntax is not preserved in {path}")
    return p


def validate_manifest(manifest: str | Path | Mapping[str, Any], study_dir: str | Path | None = None, *,
                      study=None) -> dict[str, Any]:
    """Re-check a manifest; with a study, also against the immutable checkpoints."""
    path = None
    if isinstance(manifest, (str, Path)):
        path = Path(manifest)
        m = load_manifest(path)
    else:
        m = dict(manifest)
    problems: list[str] = []
    if m.get("artifact") != MANIFEST_ARTIFACT or m.get("format_version") != MANIFEST_FORMAT:
        problems.append("not a dungeon-gourmet intervention manifest (artifact/format_version)")
    targets = m.get("targets")
    if not isinstance(targets, list):
        return {"ok": False, "problems": problems + ["targets is not a list"], "targets": 0}
    if m.get("manifest_hash") != manifest_hash(m):
        problems.append("manifest_hash does not match the manifest content")
    ids = [t.get("target_id") for t in targets]
    if len(set(ids)) != len(ids):
        problems.append("duplicate target ids")
    variants = tuple((m.get("study") or {}).get("intervention_config", {}).get("variants") or ())
    db: StudyDB | None = None
    own_db = False
    if study is not None:
        db = study.db
    else:
        d = Path(study_dir) if study_dir is not None else (path.parent if path is not None else None)
        if d is not None and (d / "study.sqlite").exists():
            db = StudyDB(d / "study.sqlite")
            own_db = True
    if study is not None and (m.get("study") or {}).get("config_hash") != study.cfg.config_hash():
        problems.append("manifest was proposed for a different study configuration")
    try:
        for t in targets:
            tid = t.get("target_id")
            if proposal_hash(t) != t.get("proposal_hash"):
                problems.append(f"{tid}: proposal content does not match proposal_hash (edited after export)")
            problems.extend(review_problems(t))
            vs = t.get("variants") or {}
            if variants and tuple(sorted(vs)) != tuple(sorted(variants)):
                problems.append(f"{tid}: variant set differs from the configured variants")
            pre = t.get("pre_edit_file_hashes") or {}
            files = None
            if db is not None:
                cp = db.get_checkpoint(t.get("checkpoint_id", ""))
                if cp is None:
                    problems.append(f"{tid}: checkpoint {t.get('checkpoint_id')} not found in the study")
                elif cp["snapshot_hash"] != t.get("checkpoint_snapshot_hash"):
                    problems.append(f"{tid}: checkpoint snapshot hash differs from the manifest")
                else:
                    st = checkpoint_state(db, cp)
                    if st.memory.version != t.get("workspace_version"):
                        problems.append(f"{tid}: checkpoint workspace version differs from the manifest")
                    if dict(st.memory.manifest) != dict(pre):
                        problems.append(f"{tid}: pre-edit file hashes differ from the checkpoint workspace")
                    else:
                        try:
                            files = load_workspace(db, pre)
                        except (KeyError, ManifestError) as exc:
                            problems.append(f"{tid}: workspace blobs unavailable: {exc}")
                    if files is not None:
                        c = t.get("claim") or {}
                        if c.get("path") not in files:
                            problems.append(f"{tid}: claim path missing from the workspace")
                        else:
                            fl = E.FileLines(files[c["path"]])
                            try:
                                text = fl.span_text(int(c["start_line"]), int(c["end_line"]))
                                span = list(fl.char_span(int(c["start_line"]), int(c["end_line"])))
                            except (IndexError, KeyError, TypeError, ValueError):
                                text, span = None, None
                            if text != c.get("text") or span != [c.get("char_start"), c.get("char_end")]:
                                problems.append(f"{tid}: claim text/span does not match the checkpoint file")
                        for blob_rec in vs.values():
                            for digest in (blob_rec.get("files_after") or {}).values():
                                try:
                                    db.get_blob(digest)
                                except KeyError:
                                    problems.append(f"{tid}: edited blob {digest[:12]} missing from the study")
            for name, rec in vs.items():
                problems.extend(_check_variant(tid, name, rec, files, pre))
    finally:
        if own_db and db is not None:
            db.close()
    return {"ok": not problems, "problems": problems, "targets": len(targets),
            "checked_against_study": db is not None,
            "audit_status": {t.get("target_id"): t.get("audit_status") for t in targets}}
