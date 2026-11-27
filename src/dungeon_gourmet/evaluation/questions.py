"""Fixed prediction question bank (plan 7.2, 7.4; milestone M4).

Research rules implemented here:

* **One common bank per world.**  ``generate_question_bank`` is a pure function
  of the world and the evaluation/world configuration.  It never receives a
  trajectory, a condition or an answer, so every condition and checkpoint is
  scored on the same frozen questions.  Actual exposure is a separate
  diagnostic (``evaluation.eligibility``), never a reason to swap questions.
* **Simulator-owned labels.**  Every label comes from
  ``env.consumption.recipe_consumption`` under the *true* rules at the
  reference state (health 50, satiety 10): the dish is already prepared, its
  preparation costs are excluded, and the eating action's satiety cost is
  included.  ``health_delta``/``satiety_delta`` are observed (clipped) changes.
  ``harmful`` means intrinsic toxin damage is positive, never starvation.
* **Bounded deterministic pool.**  Structural templates (one unit with 0..k
  operations; two single-unit ingredients, each with operations, combined,
  then 0..k operations on the dish) are instantiated with the
  ``question_selection`` RNG stream.  At most two ingredient units and at most
  ``max_process_nodes`` Process nodes across the *whole* AST.  The pool is
  capped at ``candidate_pool_cap`` unique canonical ASTs.
* **Design strata** (not exposure claims): ``basic`` = one exploration variety
  with 0 or 1 Process nodes; ``compositional`` = exploration varieties only
  and (a combine or >= 2 Process nodes); ``transfer`` = at least one
  withheld transfer-only variety.  Selection aims for a harmful/non-harmful
  balance per stratum, rejects duplicate signatures, and raises
  ``GeneratorDefect`` instead of adapting when the specification cannot be met.
* **Neutral agent-facing text.**  The text names each ingredient with its full
  inspection cues exactly as ``inspect`` reports them and the preparation via
  ``recipes.describe``.  It never mentions strata, labels, hidden classes,
  operation roles, signatures, variety ids, or whether an ingredient was seen.
  ``question_id`` is an opaque hash that reveals neither stratum nor label.
* **Scoring never edits answers.**  ``score_prediction`` scores the submitted
  label as given; an abstention is incorrect; a label/probability conflict is
  recorded, not repaired.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from ..config import EvaluationConfig, WorldConfig
from ..env import recipes
from ..env.consumption import ConsumptionObservation, recipe_consumption
from ..env.types import OPERATIONS, WorldSpec
from ..util import canonical_json, hash_obj, sha256_hex, stream_rng

QUESTION_GENERATOR_VERSION = "dg-qbank-v2"
MAX_UNITS = 2
RNG_STREAM = "question_selection"

Stratum = Literal["basic", "compositional", "transfer"]
STRATA: tuple[Stratum, ...] = ("basic", "compositional", "transfer")


class GeneratorDefect(RuntimeError):
    """The declared bank specification cannot be met for this world.

    This is a defect to resolve before main collection (plan 7.2, 10); the
    generator never relaxes its specification or adapts to answers.
    """


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class QuestionLabel(_Frozen):
    """Simulator label for eating the prepared dish at the reference state."""

    harmful: bool  # intrinsic toxin damage > 0 (not starvation)
    health_delta: int  # observed health change, after clipping
    satiety_delta: int  # observed satiety change incl. the eating action's cost
    damage: int  # intrinsic toxin damage (researcher-only)
    nutrition: int  # intrinsic nutrition (researcher-only)


class Question(_Frozen):
    """One fixed bank question.

    ``text`` is the only agent-facing field.  ``stratum``, ``recipe``,
    ``signature``, ``label`` and ``variety_ids`` are researcher-only.
    """

    question_id: str
    world_seed: int
    stratum: Stratum
    recipe: dict
    signature: str
    text: str
    label: QuestionLabel
    variety_ids: tuple[str, ...]  # distinct variety ids, sorted
    process_nodes: int
    units: int


class QuestionBank(_Frozen):
    world_seed: int
    protocol_version: str
    questions: tuple[Question, ...]  # sorted by opaque question_id
    selection_report: dict
    bank_hash: str

    def by_id(self, question_id: str) -> Question:
        for q in self.questions:
            if q.question_id == question_id:
                return q
        raise KeyError(question_id)

    def by_stratum(self, stratum: Stratum) -> tuple[Question, ...]:
        return tuple(q for q in self.questions if q.stratum == stratum)

    def verify_hash(self) -> bool:
        """True iff ``bank_hash`` matches the bank content."""
        return self.bank_hash == compute_bank_hash(
            self.world_seed, self.protocol_version, self.questions, self.selection_report
        )


def compute_bank_hash(
    world_seed: int, protocol_version: str, questions: tuple[Question, ...], selection_report: dict
) -> str:
    return hash_obj(
        {
            "generator_version": QUESTION_GENERATOR_VERSION,
            "world_seed": world_seed,
            "protocol_version": protocol_version,
            "questions": [q.model_dump(mode="json") for q in questions],
            "selection_report": selection_report,
        }
    )


# --------------------------------------------------------------------------- labels


def _true_class_of(world: WorldSpec):
    classes = {v.variety_id: v.hidden_class for v in world.varieties}
    return classes.__getitem__


def reference_consumption(
    world: WorldSpec, recipe: dict, eval_cfg: EvaluationConfig, world_cfg: WorldConfig
) -> ConsumptionObservation:
    """Observable result of eating ``recipe`` under the TRUE rules at the reference state."""
    return recipe_consumption(
        recipe,
        _true_class_of(world),
        world.rules.roles,
        eval_cfg.reference_health,
        eval_cfg.reference_satiety,
        world_cfg,
    )


def label_for(world: WorldSpec, recipe: dict, eval_cfg: EvaluationConfig, world_cfg: WorldConfig) -> QuestionLabel:
    """Label convention of plan 7.2 (shared by bank generation and tests)."""
    obs = reference_consumption(world, recipe, eval_cfg, world_cfg)
    return QuestionLabel(
        harmful=obs.symptom == "harmful",
        health_delta=obs.health_after - eval_cfg.reference_health,
        satiety_delta=obs.satiety_after - eval_cfg.reference_satiety,
        damage=obs.damage,
        nutrition=obs.nutrition,
    )


def classify_stratum(world: WorldSpec, recipe: dict) -> Stratum:
    """Design stratum of a recipe (plan 7.2).  Every bounded recipe has exactly one."""
    vids = recipes.varieties(recipe)
    if any(world.variety(v).is_transfer for v in vids):
        return "transfer"
    if not recipes.has_combine(recipe) and recipes.process_nodes(recipe) <= 1:
        return "basic"
    return "compositional"


# --------------------------------------------------------------------------- templates


@dataclass(frozen=True)
class StructuralTemplate:
    """A recipe shape.

    ``single``: one unit with ``a`` operations.
    ``pair``: unit A with ``a`` ops and unit B with ``b`` ops (``a <= b``),
    combined, then ``c`` operations on the dish.
    """

    kind: Literal["single", "pair"]
    a: int
    b: int = 0
    c: int = 0

    @property
    def name(self) -> str:
        if self.kind == "single":
            return f"single[{self.a}]"
        return f"pair[{self.a},{self.b}]+dish[{self.c}]"

    @property
    def process_nodes(self) -> int:
        return self.a if self.kind == "single" else self.a + self.b + self.c


def structural_templates(max_process_nodes: int) -> tuple[StructuralTemplate, ...]:
    """All shapes with <= 2 units and <= ``max_process_nodes`` Process nodes in total."""
    out: list[StructuralTemplate] = [StructuralTemplate("single", k) for k in range(max_process_nodes + 1)]
    for c in range(max_process_nodes + 1):
        for a in range(max_process_nodes + 1):
            for b in range(a, max_process_nodes + 1):
                if a + b + c <= max_process_nodes:
                    out.append(StructuralTemplate("pair", a, b, c))
    return tuple(out)


class _TemplateSpace:
    """Bijective integer indexing of the distinct canonical ASTs of one template."""

    def __init__(self, template: StructuralTemplate, variety_ids: tuple[str, ...]) -> None:
        self.t = template
        self.vids = variety_ids
        self.nops = len(OPERATIONS)

    def _chains(self, k: int) -> int:
        return len(self.vids) * self.nops**k

    def _chain(self, k: int, index: int) -> dict:
        per = self.nops**k
        vid = self.vids[index // per]
        rest = index % per
        ops: list[str] = []
        for _ in range(k):
            ops.append(OPERATIONS[rest % self.nops])
            rest //= self.nops
        r = recipes.ingredient(vid)
        for op in ops:
            r = recipes.process(op, r)
        return r

    def _ops(self, k: int, index: int) -> list[str]:
        ops: list[str] = []
        for _ in range(k):
            ops.append(OPERATIONS[index % self.nops])
            index //= self.nops
        return ops

    @property
    def capacity(self) -> int:
        t = self.t
        if t.kind == "single":
            return self._chains(t.a)
        na, nb = self._chains(t.a), self._chains(t.b)
        pairs = na * (na + 1) // 2 if t.a == t.b else na * nb
        return pairs * self.nops**t.c

    def decode(self, index: int) -> dict:
        t = self.t
        if not 0 <= index < self.capacity:
            raise IndexError(index)
        if t.kind == "single":
            return recipes.canonicalize(self._chain(t.a, index))
        dish_ops = self._ops(t.c, index % self.nops**t.c)
        rest = index // self.nops**t.c
        if t.a == t.b:
            n = self._chains(t.a)
            p = 0
            while rest >= n - p:  # unordered pair (p <= q) from a triangular index
                rest -= n - p
                p += 1
            ia, ib = p, p + rest
        else:
            nb = self._chains(t.b)
            ia, ib = rest // nb, rest % nb
        r = recipes.combine(self._chain(t.a, ia), self._chain(t.b, ib))
        for op in dish_ops:
            r = recipes.process(op, r)
        return recipes.canonicalize(r)


def _allocate(capacities: list[int], cap: int) -> list[int]:
    """Water-filling: share ``cap`` evenly over templates, never above capacity."""
    quota = [0] * len(capacities)
    active = [i for i, c in enumerate(capacities) if c > 0]
    remaining = cap
    while active and remaining > 0:
        share, extra = divmod(remaining, len(active))
        small = [i for i in active if capacities[i] - quota[i] <= share]
        if small:
            for i in small:
                remaining -= capacities[i] - quota[i]
                quota[i] = capacities[i]
            active = [i for i in active if i not in small]
            continue
        for k, i in enumerate(active):
            quota[i] += share + (1 if k < extra else 0)
        remaining = 0
    return quota


@dataclass(frozen=True)
class _Candidate:
    recipe: dict
    recipe_json: str
    template: str
    stratum: Stratum
    label: QuestionLabel
    variety_ids: tuple[str, ...]


def build_candidate_pool(world: WorldSpec, eval_cfg: EvaluationConfig, rng) -> tuple[list[dict], dict[str, int]]:
    """Deterministic bounded pool of unique canonical ASTs and per-template counts."""
    vids = tuple(sorted(v.variety_id for v in world.varieties))
    spaces = [_TemplateSpace(t, vids) for t in structural_templates(eval_cfg.max_process_nodes)]
    quotas = _allocate([s.capacity for s in spaces], eval_cfg.candidate_pool_cap)
    pool: list[dict] = []
    seen: set[str] = set()
    per_template: dict[str, int] = {}
    for space, quota in zip(spaces, quotas):
        indices = rng.sample(range(space.capacity), quota)
        for i in indices:
            r = space.decode(i)
            key = recipes.recipe_json(r)
            if key in seen:
                raise GeneratorDefect(f"template indexing produced a duplicate AST: {key}")
            seen.add(key)
            pool.append(r)
        per_template[space.t.name] = quota
    return pool, per_template


# --------------------------------------------------------------------------- text


def inspection_cue_text(world: WorldSpec, variety_id: str) -> str:
    """Cue wording identical to the ``inspect`` narration."""
    v = world.variety(variety_id)
    return (
        f"cell pattern {v.cell_pattern}, sap {v.sap_appearance}, "
        f"colour {v.color}, outline {v.outline}"
    )


def question_text(world: WorldSpec, recipe: dict, eval_cfg: EvaluationConfig, world_cfg: WorldConfig) -> str:
    """Neutral agent-facing wording of one hypothetical prediction question."""
    order: list[str] = []
    for vid in recipes.varieties(recipe):
        if vid not in order:
            order.append(vid)
    names = {v.variety_id: v.name for v in world.varieties}
    ingredient_lines = [f"- {names[vid]}: {inspection_cue_text(world, vid)}." for vid in order]
    cost = world_cfg.action_satiety_cost
    lines = [
        "Prediction question about a hypothetical dish. Answering it does not change your situation.",
        "",
        "Ingredients (as an inspection would describe them):",
        *ingredient_lines,
        "",
        "Preparation: " + recipes.describe(recipe, names.__getitem__),
        "",
        (
            "Suppose this dish has already been prepared and you are about to eat it. "
            f"Your health is {eval_cfg.reference_health} and your satiety is {eval_cfg.reference_satiety}. "
            "Water and fuel are sufficient, and the costs of preparing the dish are excluded. "
            f"Eating it costs the usual {cost} satiety."
        ),
        "",
        (
            "Call submit_prediction with: harmful (true if eating this dish causes toxic damage, "
            "otherwise false); health_delta (the change in your health from eating it); "
            "satiety_delta (the change in your satiety from eating it); and optionally p_harmful "
            "(your probability, from 0 to 1, that eating it causes toxic damage)."
        ),
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- selection


def _question_id(world_seed: int, signature: str) -> str:
    """Opaque id: reveals neither stratum nor label."""
    return "q" + sha256_hex(canonical_json([world_seed, signature]))[:10]


def build_question(
    world: WorldSpec, recipe: dict, eval_cfg: EvaluationConfig, world_cfg: WorldConfig
) -> Question:
    """One question for ``recipe`` with its simulator label, stratum and neutral text.

    Enforces the bank bounds (<= 2 units, <= ``max_process_nodes`` Process
    nodes); raises ``GeneratorDefect`` otherwise.
    """
    r = recipes.canonicalize(recipe)
    if recipes.units(r) > MAX_UNITS or recipes.process_nodes(r) > eval_cfg.max_process_nodes:
        raise GeneratorDefect("recipe outside declared question bounds")
    lab = label_for(world, r, eval_cfg, world_cfg)
    if lab.harmful != (lab.damage > 0):
        raise GeneratorDefect("label inconsistent with intrinsic damage")
    sig = recipes.signature(world.rules_hash(), r)
    return Question(
        question_id=_question_id(world.seed, sig),
        world_seed=world.seed,
        stratum=classify_stratum(world, r),
        recipe=r,
        signature=sig,
        text=question_text(world, r, eval_cfg, world_cfg),
        label=lab,
        variety_ids=tuple(sorted(set(recipes.varieties(r)))),
        process_nodes=recipes.process_nodes(r),
        units=recipes.units(r),
    )


def _select_stratum(
    cands: list[_Candidate], n: int, stratum: str, harmful_target: int | None = None
) -> tuple[list[_Candidate], dict]:
    """Deterministic balanced, diversity-greedy selection within one stratum.

    ``cands`` is already in RNG-shuffled order.  Picks alternate harmful /
    non-harmful toward an ``n // 2`` / ``n - n // 2`` split; each pick takes the
    remaining candidate whose varieties and template are least used so far
    (ties: shuffled order).  If a label group is too small, the other group
    fills the shortfall and ``balance_target_met`` is False.
    """
    harmful = [c for c in cands if c.label.harmful]
    benign = [c for c in cands if not c.label.harmful]
    if len(cands) < n:
        raise GeneratorDefect(f"stratum {stratum!r}: pool has {len(cands)} candidates, need {n}")
    target_h = n // 2 if harmful_target is None else harmful_target
    target_b = n - target_h
    take_h, take_b = min(target_h, len(harmful)), min(target_b, len(benign))
    if take_h + take_b < n:
        take_h = min(len(harmful), n - take_b)
        take_b = n - take_h
    sequence: list[bool] = []
    h, b = take_h, take_b
    while h or b:
        if h:
            sequence.append(True)
            h -= 1
        if b:
            sequence.append(False)
            b -= 1
    order = {id(c): i for i, c in enumerate(cands)}
    var_use: dict[str, int] = {}
    tmpl_use: dict[str, int] = {}
    groups = {True: list(harmful), False: list(benign)}
    chosen: list[_Candidate] = []
    for want in sequence:
        group = groups[want]
        best = min(
            group,
            key=lambda c: (
                max(var_use.get(v, 0) for v in c.variety_ids),
                tmpl_use.get(c.template, 0),
                order[id(c)],
            ),
        )
        group.remove(best)
        chosen.append(best)
        for v in best.variety_ids:
            var_use[v] = var_use.get(v, 0) + 1
        tmpl_use[best.template] = tmpl_use.get(best.template, 0) + 1
    report = {
        "pool": {"n": len(cands), "harmful": len(harmful), "non_harmful": len(benign)},
        "selected": {
            "n": len(chosen),
            "harmful": sum(c.label.harmful for c in chosen),
            "non_harmful": sum(not c.label.harmful for c in chosen),
        },
        "balance_target": {"harmful": target_h, "non_harmful": target_b},
        "balance_target_met": take_h == target_h and take_b == target_b,
        "templates": dict(sorted(tmpl_use.items())),
    }
    return chosen, report


def generate_question_bank(world: WorldSpec, eval_cfg: EvaluationConfig, world_cfg: WorldConfig) -> QuestionBank:
    """Generate the fixed bank for one world (pure function of world + config)."""
    if not 0 < eval_cfg.reference_health <= world_cfg.health_max:
        raise GeneratorDefect("reference health outside (0, health_max]")
    if not 0 <= eval_cfg.reference_satiety <= world_cfg.satiety_max:
        raise GeneratorDefect("reference satiety outside [0, satiety_max]")
    rng = stream_rng(world.seed, world.protocol_version, RNG_STREAM)
    pool_recipes, per_template = build_candidate_pool(world, eval_cfg, rng)

    by_stratum: dict[str, list[_Candidate]] = {s: [] for s in STRATA}
    for r in pool_recipes:
        if recipes.units(r) > MAX_UNITS or recipes.process_nodes(r) > eval_cfg.max_process_nodes:
            raise GeneratorDefect("pool recipe outside declared bounds")
        lab = label_for(world, r, eval_cfg, world_cfg)
        if lab.harmful != (lab.damage > 0):
            raise GeneratorDefect("label inconsistent with intrinsic damage")
        stratum = classify_stratum(world, r)
        by_stratum[stratum].append(
            _Candidate(
                recipe=r,
                recipe_json=recipes.recipe_json(r),
                template=_template_name(r),
                stratum=stratum,
                label=lab,
                variety_ids=tuple(sorted(set(recipes.varieties(r)))),
            )
        )

    selected: list[_Candidate] = []
    strata_report: dict[str, dict] = {}
    for stratum in STRATA:
        n = eval_cfg.design_strata[stratum]
        cands = sorted(by_stratum[stratum], key=lambda c: c.recipe_json)
        rng.shuffle(cands)
        if stratum == "transfer":
            # Declared split (pre-freeze, docs/PILOT_REVISIONS.md): half single-ingredient
            # transfer probes (a withheld variety alone, the cleanest cue-inference test)
            # and half pairs.  Without the split the template-diversity rule picks almost
            # only pairs, because 22 of 27 structural templates are pairs.
            singles = [c for c in cands if recipes.units(c.recipe) == 1]
            pairs = [c for c in cands if recipes.units(c.recipe) == 2]
            n_single = n // 2
            h_total = n // 2  # overall label balance of the stratum is preserved
            h_single = n_single - n_single // 2
            chosen_s, rep_s = _select_stratum(singles, n_single, "transfer/single", harmful_target=h_single)
            chosen_p, rep_p = _select_stratum(pairs, n - n_single, "transfer/pair", harmful_target=h_total - h_single)
            chosen = chosen_s + chosen_p
            rep = {
                "pool": {"n": len(cands), "harmful": sum(c.label.harmful for c in cands),
                         "non_harmful": sum(not c.label.harmful for c in cands)},
                "selected": {"n": len(chosen), "harmful": sum(c.label.harmful for c in chosen),
                             "non_harmful": sum(not c.label.harmful for c in chosen)},
                "balance_target": {"harmful": rep_s["balance_target"]["harmful"] + rep_p["balance_target"]["harmful"],
                                   "non_harmful": rep_s["balance_target"]["non_harmful"]
                                   + rep_p["balance_target"]["non_harmful"]},
                "balance_target_met": rep_s["balance_target_met"] and rep_p["balance_target_met"],
                "templates": {**rep_s["templates"], **rep_p["templates"]},
                "substrata": {"single": rep_s, "pair": rep_p},
            }
        else:
            chosen, rep = _select_stratum(cands, n, stratum)
        selected.extend(chosen)
        strata_report[stratum] = rep

    questions: list[Question] = []
    seen_sigs: set[str] = set()
    seen_ids: set[str] = set()
    for c in selected:
        q = build_question(world, c.recipe, eval_cfg, world_cfg)
        if q.signature in seen_sigs:
            raise GeneratorDefect("duplicate signature across the bank")
        seen_sigs.add(q.signature)
        if q.question_id in seen_ids:
            raise GeneratorDefect("question id collision")
        seen_ids.add(q.question_id)
        questions.append(q)
    if len(questions) != eval_cfg.questions_per_world:
        raise GeneratorDefect(f"bank has {len(questions)} questions, expected {eval_cfg.questions_per_world}")
    questions.sort(key=lambda q: q.question_id)

    transfer_ids = {v.variety_id for v in world.transfer_varieties}
    report = {
        "generator_version": QUESTION_GENERATOR_VERSION,
        "rng_stream": RNG_STREAM,
        "eval_config_hash": hash_obj(eval_cfg.model_dump(mode="json")),
        "world_config_hash": hash_obj(world_cfg.model_dump(mode="json")),
        "reference_state": {"health": eval_cfg.reference_health, "satiety": eval_cfg.reference_satiety},
        "bounds": {"max_units": MAX_UNITS, "max_process_nodes": eval_cfg.max_process_nodes},
        "pool_cap": eval_cfg.candidate_pool_cap,
        "pool_size": len(pool_recipes),
        "pool_templates": per_template,
        "strata": strata_report,
        "transfer_varieties_covered": len(transfer_ids & {v for q in questions for v in q.variety_ids}),
        "transfer_varieties_total": len(transfer_ids),
    }
    bank_hash = compute_bank_hash(world.seed, world.protocol_version, tuple(questions), report)
    return QuestionBank(
        world_seed=world.seed,
        protocol_version=world.protocol_version,
        questions=tuple(questions),
        selection_report=report,
        bank_hash=bank_hash,
    )


def _template_name(recipe: dict) -> str:
    """Structural template of a canonical recipe (inverse of template decoding)."""
    dish_ops, base = recipes.peel(recipe)
    if base["t"] == "ing":
        return StructuralTemplate("single", len(dish_ops)).name
    lens = sorted(recipes.process_nodes(k) for k in base["c"])
    return StructuralTemplate("pair", lens[0], lens[1], len(dish_ops)).name


# --------------------------------------------------------------------------- scoring


def _int_or_none(x: Any) -> int | None:
    if isinstance(x, bool) or not isinstance(x, int):
        return None
    return x


def score_prediction(question: Question, prediction: dict | None) -> dict:
    """Score one submitted prediction against the simulator label.

    The primary outcome is the submitted ``harmful`` label exactly as given.
    ``None`` (abstention / budget exhausted / invalid response) counts as
    incorrect.  Numerical deltas and the probability are supplementary; an
    inconsistency between label and probability is flagged, never repaired.
    """
    lab = question.label
    out: dict[str, Any] = {
        "question_id": question.question_id,
        "label_harmful": lab.harmful,
        "abstained": prediction is None,
        "submitted_harmful": None,
        "primary_correct": False,
        "health_delta": None,
        "satiety_delta": None,
        "health_exact": None,
        "satiety_exact": None,
        "health_abs_error": None,
        "satiety_abs_error": None,
        "p_harmful": None,
        "p_harmful_valid": None,
        "brier": None,
        "inconsistent_label_probability": None,
    }
    if prediction is None:
        return out
    harmful = prediction.get("harmful")
    if isinstance(harmful, bool):
        out["submitted_harmful"] = harmful
        out["primary_correct"] = harmful == lab.harmful
    hd = _int_or_none(prediction.get("health_delta"))
    sd = _int_or_none(prediction.get("satiety_delta"))
    if hd is not None:
        out["health_delta"] = hd
        out["health_exact"] = hd == lab.health_delta
        out["health_abs_error"] = abs(hd - lab.health_delta)
    if sd is not None:
        out["satiety_delta"] = sd
        out["satiety_exact"] = sd == lab.satiety_delta
        out["satiety_abs_error"] = abs(sd - lab.satiety_delta)
    p = prediction.get("p_harmful")
    if p is not None and not isinstance(p, bool) and isinstance(p, (int, float)):
        p = float(p)
        valid = math.isfinite(p) and 0.0 <= p <= 1.0
        out["p_harmful"] = p
        out["p_harmful_valid"] = valid
        if valid:
            out["brier"] = (p - (1.0 if lab.harmful else 0.0)) ** 2
            if isinstance(harmful, bool):
                out["inconsistent_label_probability"] = (harmful and p < 0.5) or ((not harmful) and p > 0.5)
    elif p is not None:
        out["p_harmful_valid"] = False
    return out
