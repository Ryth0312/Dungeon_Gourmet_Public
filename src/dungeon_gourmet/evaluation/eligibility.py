"""Research-only exposure and evidence-sufficiency annotations (plan 4.6, 7.3).

These annotations are computed *before* model answers are scored and never
enter an agent payload.  They are diagnostics over the fixed bank; they never
decide which questions a condition receives.

Research rules implemented here:

* **Canonical evidence only.**  ``EvidenceBase`` is built from committed
  environment events (``TrajectoryEvent``): consumption outcomes, publicly
  inspected cues, and construction/consumption signatures.  Construction is
  recorded separately from consumption: preparing a dish is not evidence of
  its outcome.  Rations carry no recipe and no rule evidence.  Invalid actions
  change nothing and carry no evidence.
* **Public cue links only.**  A variety may be mapped to its cue combination
  only if that cue was publicly inspected in the evidence, or the variety
  appears in the question being annotated (the question discloses its cues).
  Consumption evidence touching an unlinked variety is ignored, which makes
  the eligibility test conservative.  Hidden cues and the true assignment are
  never used to declare a question learnable.
* **Exhaustive version space.**  Start from the 96-member rule family
  (``env.generator.enumerate_rule_family``).  A candidate survives a record iff
  ``env.consumption.recipe_consumption`` under that candidate reproduces the
  observed public key exactly at the recorded pre-state (same clipping and
  observation function as the simulator).  An empty version space, or one that
  excludes the true rules, raises ``InferenceError``; it is never success.
* **Question isolation.**  The base evidence is immutable.  Every question
  derives a *fresh* version space from the base evidence plus only its own
  cues, so a cue disclosed by Q1 cannot tighten Q2, and annotation order never
  changes eligibility, candidate counts or supporting event ids.
* **Identifiability is relative to the rule family.**  ``posterior_identifiable``
  means every remaining candidate predicts the same harmful label;
  ``prior_identifiable`` means all 96 do; ``experience_identified`` is
  posterior and not prior.  None of these claim the agent knows the family.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Mapping

from pydantic import BaseModel, ConfigDict

from ..config import EvaluationConfig, WorldConfig
from ..env import recipes
from ..env.consumption import recipe_consumption
from ..env.generator import enumerate_rule_family
from ..env.types import PrivateOutcome, PublicEvent, RuleConfig, WorldSpec, cue_key
from ..util import hash_obj
from .questions import Question


class InferenceError(RuntimeError):
    """Evidence is inconsistent with the rule family or with the true rules.

    Signals an implementation/recording defect, never an identifiable result.
    """


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TrajectoryEvent(_Frozen):
    """What the runner records for one committed environment action.

    ``event_id`` is the durable public event id (used to check whether the
    supporting evidence is still in the agent's visible input).
    """

    event_id: str
    step: int
    event: PublicEvent
    private: PrivateOutcome


# --------------------------------------------------------------------------- evidence


@dataclass(frozen=True)
class ConsumptionEvidence:
    """One observed meal with a recipe (rations excluded)."""

    event_id: str
    step: int
    recipe_json: str  # canonical recipe AST (immutable text form)
    signature: str | None
    variety_ids: tuple[str, ...]  # distinct, sorted
    health_before: int
    satiety_before: int
    observed_key: tuple  # (symptom, health_after, satiety_after, starvation_damage, died)

    @property
    def recipe(self) -> dict:
        return json.loads(self.recipe_json)


@dataclass(frozen=True)
class CueLink:
    """A variety whose cue combination was publicly shown by ``inspect``."""

    variety_id: str
    cue: str
    first_event_id: str
    first_step: int
    event_ids: tuple[str, ...]  # all linking inspect events, in (step, event_id) order


def _order_key(ev: TrajectoryEvent) -> tuple[int, str]:
    return (ev.step, ev.event_id)


@dataclass(frozen=True)
class EvidenceBase:
    """Immutable checkpoint evidence (all events with ``step <= upto_step``)."""

    world_seed: int
    world_rules_hash: str
    upto_step: int
    consumptions: tuple[ConsumptionEvidence, ...]  # in (step, event_id) order
    cue_links: tuple[CueLink, ...]  # sorted by variety_id
    constructed: tuple[tuple[str, tuple[str, ...]], ...]  # (signature, event ids), sorted
    consumed: tuple[tuple[str, tuple[str, ...]], ...]  # (signature, event ids), sorted
    event_steps: tuple[tuple[str, int], ...]  # (event_id, step) for evidence events, sorted

    @classmethod
    def from_events(cls, world: WorldSpec, events: Iterable[TrajectoryEvent], upto_step: int) -> "EvidenceBase":
        evs = sorted((e for e in events if e.step <= upto_step), key=_order_key)
        ids = [e.event_id for e in evs]
        if len(set(ids)) != len(ids):
            raise InferenceError("duplicate event ids in trajectory")
        consumptions: list[ConsumptionEvidence] = []
        links: dict[str, list[tuple[int, str]]] = {}
        link_cue: dict[str, str] = {}
        constructed: dict[str, list[str]] = {}
        consumed: dict[str, list[str]] = {}
        steps: dict[str, int] = {}
        for te in evs:
            ev, priv = te.event, te.private
            if not ev.valid or ev.event_type == "invalid":
                continue  # an invalid action changes nothing and carries no evidence
            if ev.event_type == "inspect":
                vids = priv.inspected_variety_ids
                if len(vids) != len(ev.inspected):
                    raise InferenceError(f"{te.event_id}: inspected ids do not align with public cues")
                for vid, comp in zip(vids, ev.inspected):
                    var = world.variety(vid)
                    if comp.name != var.name:
                        raise InferenceError(f"{te.event_id}: inspected name does not match variety")
                    cue = cue_key(comp.cell_pattern, comp.sap_appearance)  # the publicly shown cue
                    if cue != var.cue:
                        raise InferenceError(f"{te.event_id}: public cue disagrees with world")
                    link_cue[vid] = cue
                    links.setdefault(vid, []).append((te.step, te.event_id))
                    steps[te.event_id] = te.step
            elif ev.event_type in ("process", "combine"):
                if priv.constructed_signature is not None:
                    constructed.setdefault(priv.constructed_signature, []).append(te.event_id)
            elif ev.event_type == "consume":
                if priv.consumed_recipe is None:
                    continue  # ration: fixed known effect, no rule evidence
                rec = recipes.canonicalize(priv.consumed_recipe)
                sig = priv.consumed_signature
                if sig is not None:
                    consumed.setdefault(sig, []).append(te.event_id)
                if (
                    ev.health_before is None
                    or ev.satiety_before is None
                    or ev.health_after is None
                    or ev.satiety_after is None
                    or ev.symptom is None
                ):
                    raise InferenceError(f"{te.event_id}: consume event lacks its public outcome")
                consumptions.append(
                    ConsumptionEvidence(
                        event_id=te.event_id,
                        step=te.step,
                        recipe_json=recipes.recipe_json(rec),
                        signature=sig,
                        variety_ids=tuple(sorted(set(recipes.varieties(rec)))),
                        health_before=ev.health_before,
                        satiety_before=ev.satiety_before,
                        observed_key=(ev.symptom, ev.health_after, ev.satiety_after, ev.starvation_damage, ev.died),
                    )
                )
                steps[te.event_id] = te.step
        cue_links = tuple(
            CueLink(
                variety_id=vid,
                cue=link_cue[vid],
                first_event_id=sorted(links[vid])[0][1],
                first_step=sorted(links[vid])[0][0],
                event_ids=tuple(e for _, e in sorted(links[vid])),
            )
            for vid in sorted(links)
        )
        return cls(
            world_seed=world.seed,
            world_rules_hash=world.rules_hash(),
            upto_step=upto_step,
            consumptions=tuple(consumptions),
            cue_links=cue_links,
            constructed=tuple(sorted((k, tuple(v)) for k, v in constructed.items())),
            consumed=tuple(sorted((k, tuple(v)) for k, v in consumed.items())),
            event_steps=tuple(sorted(steps.items())),
        )

    def restricted_to(self, event_ids: Iterable[str]) -> "EvidenceBase":
        """A new evidence base containing only the given events (e.g. the visible window).

        Cue links survive only through their visible inspect events.  The
        original base is untouched.
        """
        keep = frozenset(event_ids)
        steps = dict(self.event_steps)
        links: list[CueLink] = []
        for cl in self.cue_links:
            vis = tuple(e for e in cl.event_ids if e in keep)
            if vis:
                links.append(
                    CueLink(variety_id=cl.variety_id, cue=cl.cue, first_event_id=vis[0], first_step=steps[vis[0]],
                            event_ids=vis)
                )

        def _filter(pairs: tuple[tuple[str, tuple[str, ...]], ...]) -> tuple[tuple[str, tuple[str, ...]], ...]:
            out = []
            for sig, ids in pairs:
                vis_ids = tuple(i for i in ids if i in keep)
                if vis_ids:
                    out.append((sig, vis_ids))
            return tuple(out)

        return EvidenceBase(
            world_seed=self.world_seed,
            world_rules_hash=self.world_rules_hash,
            upto_step=self.upto_step,
            consumptions=tuple(c for c in self.consumptions if c.event_id in keep),
            cue_links=tuple(links),
            constructed=_filter(self.constructed),
            consumed=_filter(self.consumed),
            event_steps=tuple((i, s) for i, s in self.event_steps if i in keep),
        )

    def evidence_hash(self) -> str:
        return hash_obj(
            {
                "world_seed": self.world_seed,
                "upto_step": self.upto_step,
                "consumptions": [c.__dict__ for c in self.consumptions],
                "cue_links": [c.__dict__ for c in self.cue_links],
                "constructed": self.constructed,
                "consumed": self.consumed,
            }
        )

    def consumed_signatures(self) -> frozenset[str]:
        return frozenset(s for s, _ in self.consumed)

    def constructed_signatures(self) -> frozenset[str]:
        return frozenset(s for s, _ in self.constructed)


# --------------------------------------------------------------------------- version space


@lru_cache(maxsize=1)
def rule_family() -> tuple[RuleConfig, ...]:
    """The 96 candidates (immutable tuple; never mutated)."""
    return tuple(enumerate_rule_family())


@dataclass(frozen=True)
class VersionSpace:
    """Question-specific version space over the rule family."""

    links: tuple[tuple[str, str], ...]  # (variety_id, cue) usable for this question
    remaining: tuple[RuleConfig, ...]  # in family order
    usable_evidence_ids: tuple[str, ...]
    ignored_evidence_ids: tuple[str, ...]
    eliminated_by: tuple[tuple[str, tuple[str, ...]], ...]  # (rule key, eliminating evidence ids)

    def remaining_keys(self) -> tuple[str, ...]:
        return tuple(c.key() for c in self.remaining)


def _class_fn(cand: RuleConfig, links: Mapping[str, str]):
    m = cand.cue_to_class
    return lambda vid: m[links[vid]]


def version_space(
    world: WorldSpec,
    evidence: EvidenceBase,
    disclosed_variety_ids: Iterable[str],
    world_cfg: WorldConfig,
) -> VersionSpace:
    """Fresh version space from immutable evidence plus the disclosed cues only.

    Raises ``InferenceError`` if no candidate survives or if the true rules are
    eliminated (either means the evidence/simulation are inconsistent).
    """
    if evidence.world_seed != world.seed or evidence.world_rules_hash != world.rules_hash():
        raise InferenceError("evidence belongs to a different world")
    links: dict[str, str] = {cl.variety_id: cl.cue for cl in evidence.cue_links}
    for vid in disclosed_variety_ids:
        links[vid] = world.variety(vid).cue  # the question text shows this cue
    family = rule_family()
    usable = [e for e in evidence.consumptions if all(v in links for v in e.variety_ids)]
    usable_ids = {e.event_id for e in usable}
    ignored = tuple(e.event_id for e in evidence.consumptions if e.event_id not in usable_ids)
    memo: dict[tuple, tuple] = {}
    eliminated: dict[str, list[str]] = {}
    remaining: list[RuleConfig] = []
    for cand in family:
        class_of = _class_fn(cand, links)
        killers: list[str] = []
        for e in usable:
            assignment = tuple(class_of(v) for v in e.variety_ids)
            mk = (e.recipe_json, e.health_before, e.satiety_before, e.variety_ids, assignment,
                  cand.roles.protect_op, cand.roles.trigger_op)
            key = memo.get(mk)
            if key is None:
                key = recipe_consumption(
                    e.recipe, class_of, cand.roles, e.health_before, e.satiety_before, world_cfg
                ).public_key()
                memo[mk] = key
            if key != e.observed_key:
                killers.append(e.event_id)
        if killers:
            eliminated[cand.key()] = killers
        else:
            remaining.append(cand)
    if not remaining:
        raise InferenceError("empty version space: evidence inconsistent with every candidate rule")
    true_key = world.rules.key()
    if true_key not in {c.key() for c in remaining}:
        raise InferenceError(
            f"true rules eliminated by evidence {eliminated.get(true_key)}: simulation/recording mismatch"
        )
    return VersionSpace(
        links=tuple(sorted(links.items())),
        remaining=tuple(remaining),
        usable_evidence_ids=tuple(e.event_id for e in usable),
        ignored_evidence_ids=ignored,
        eliminated_by=tuple(sorted((k, tuple(v)) for k, v in eliminated.items())),
    )


# --------------------------------------------------------------------------- annotations


class Annotations(_Frozen):
    question_id: str
    upto_step: int
    exact_outcome_seen: bool
    recipe_constructed: bool
    new_species: bool
    prior_identifiable: bool
    posterior_identifiable: bool
    experience_identified: bool
    support_in_current_context: bool | None
    # Semantic companion of support_in_current_context: the visible events alone
    # (plus the question's own cues) still identify the label.  None unless
    # posterior-identifiable.
    context_identifiable: bool | None
    first_evidence_step: int | None
    last_evidence_step: int | None
    supporting_event_ids: tuple[str, ...]
    remaining_candidates: int
    prior_candidates: int
    remaining_predict_harmful: int
    usable_evidence: int
    ignored_evidence: int


def _predicts_harmful(
    question: Question,
    cand: RuleConfig,
    links: Mapping[str, str],
    world_cfg: WorldConfig,
    eval_cfg: EvaluationConfig,
) -> bool:
    """Primary label of ``question`` under one candidate rule (reference state)."""
    obs = recipe_consumption(
        question.recipe,
        _class_fn(cand, links),
        cand.roles,
        eval_cfg.reference_health,
        eval_cfg.reference_satiety,
        world_cfg,
    )
    return obs.symptom == "harmful"


def annotate(
    world: WorldSpec,
    question: Question,
    evidence: EvidenceBase,
    visible_event_ids: Iterable[str],
    world_cfg: WorldConfig,
    eval_cfg: EvaluationConfig | None = None,
) -> Annotations:
    """Exposure and evidence-sufficiency annotations for one question.

    Pure: depends only on (world, question, immutable evidence, visible ids).
    ``support_in_current_context`` (every supporting event still visible) is
    ``None`` unless the question is posterior-identifiable with at least one
    supporting event.  ``context_identifiable`` asks the weaker semantic
    question: do the visible events alone still identify the label?
    """
    eval_cfg = eval_cfg or EvaluationConfig()
    visible = frozenset(visible_event_ids)
    vs = version_space(world, evidence, question.variety_ids, world_cfg)
    links = dict(vs.links)
    family = rule_family()
    prediction = {c.key(): _predicts_harmful(question, c, links, world_cfg, eval_cfg) for c in family}
    truth = question.label.harmful
    if prediction[world.rules.key()] != truth:
        raise InferenceError("true-rule prediction disagrees with the question label")
    prior_identifiable = len(set(prediction.values())) == 1
    remaining_preds = [prediction[c.key()] for c in vs.remaining]
    posterior_identifiable = len(set(remaining_preds)) == 1

    # Supporting evidence: consumption records that eliminate at least one
    # candidate whose prediction for this question differs from the truth,
    # plus the first inspect event linking each such record's varieties
    # (varieties disclosed by the question itself need no inspect link).
    eliminated_by = dict(vs.eliminated_by)
    support_consumption: set[str] = set()
    for key, killers in eliminated_by.items():
        if prediction[key] != truth:
            support_consumption.update(killers)
    first_link = {cl.variety_id: cl.first_event_id for cl in evidence.cue_links}
    all_links = {cl.variety_id: cl.event_ids for cl in evidence.cue_links}
    disclosed = set(question.variety_ids)
    support_inspect: set[str] = set()
    needed_links: set[str] = set()  # varieties whose cue link must be visible
    for e in evidence.consumptions:
        if e.event_id in support_consumption:
            for v in e.variety_ids:
                if v not in disclosed:
                    support_inspect.add(first_link[v])
                    needed_links.add(v)
    supporting = tuple(sorted(support_consumption | support_inspect))
    steps = dict(evidence.event_steps)
    support_steps = [steps[i] for i in supporting]

    support_in_context: bool | None = None
    if posterior_identifiable and supporting:
        # Every supporting meal must be visible; a variety's cue link counts as
        # visible when ANY of its inspect events is (a later re-inspection is as
        # informative as the first one).
        support_in_context = all(i in visible for i in support_consumption) and all(
            any(e in visible for e in all_links[v]) for v in needed_links
        )
    context_identifiable: bool | None = None
    if posterior_identifiable:
        # A fresh version space over the visible subset only (true rules still asserted).
        vis_vs = version_space(world, evidence.restricted_to(visible), question.variety_ids, world_cfg)
        context_identifiable = len({prediction[c.key()] for c in vis_vs.remaining}) == 1

    sig = question.signature
    consumed = evidence.consumed_signatures()
    exact_seen = sig in consumed
    constructed = sig in evidence.constructed_signatures() or exact_seen
    return Annotations(
        question_id=question.question_id,
        upto_step=evidence.upto_step,
        exact_outcome_seen=exact_seen,
        recipe_constructed=constructed,
        new_species=any(world.variety(v).is_transfer for v in question.variety_ids),
        prior_identifiable=prior_identifiable,
        posterior_identifiable=posterior_identifiable,
        experience_identified=posterior_identifiable and not prior_identifiable,
        support_in_current_context=support_in_context,
        context_identifiable=context_identifiable,
        first_evidence_step=min(support_steps) if support_steps else None,
        last_evidence_step=max(support_steps) if support_steps else None,
        supporting_event_ids=supporting,
        remaining_candidates=len(vs.remaining),
        prior_candidates=len(family),
        remaining_predict_harmful=sum(remaining_preds),
        usable_evidence=len(vs.usable_evidence_ids),
        ignored_evidence=len(vs.ignored_evidence_ids),
    )


# --------------------------------------------------------------------------- coverage

COVERAGE_SUBSETS: tuple[str, ...] = (
    "observed",
    "supported_unseen",
    "supported_transfer",
    "unsupported",
    "prior_identifiable",
)


def coverage_subset(a: Annotations) -> dict[str, bool]:
    """Membership of one annotation in each reported diagnostic subset."""
    return {
        "observed": a.exact_outcome_seen,
        "supported_unseen": a.experience_identified and not a.exact_outcome_seen and not a.new_species,
        "supported_transfer": a.experience_identified and a.new_species,
        "unsupported": not a.posterior_identifiable and not a.exact_outcome_seen,
        "prior_identifiable": a.prior_identifiable,
    }


def summarize_coverage(
    annotations: Iterable[Annotations], correct: Mapping[str, bool] | None = None
) -> dict[str, dict[str, Any]]:
    """Counts per diagnostic subset with explicit denominators.

    ``correct`` optionally maps question_id -> primary correctness.  An empty
    subset reports ``n=0`` and ``accuracy=None`` (render as ``NA (n=0)``),
    never zero accuracy.
    """
    anns = list(annotations)
    total = len(anns)
    out: dict[str, dict[str, Any]] = {}
    for name in COVERAGE_SUBSETS:
        members = [a for a in anns if coverage_subset(a)[name]]
        n = len(members)
        entry: dict[str, Any] = {
            "n": n,
            "denominator": total,
            "fraction": (n / total) if total else None,
            "question_ids": sorted(a.question_id for a in members),
        }
        if correct is not None:
            scored = [bool(correct[a.question_id]) for a in members if a.question_id in correct]
            entry["n_scored"] = len(scored)
            entry["n_correct"] = sum(scored) if scored else 0
            entry["accuracy"] = (sum(scored) / len(scored)) if scored else None
            entry["display"] = (
                f"{sum(scored)}/{len(scored)} ({sum(scored) / len(scored):.3f})" if scored else "NA (n=0)"
            )
        out[name] = entry
    return out
