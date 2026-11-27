"""Evidence/version-space annotations (plan 4.6, 7.3; M4 acceptance).

Evidence is produced by real ``env.transition.step`` calls.  Expected outcomes
come from hand reasoning about the plan's rule table (e.g. eating each class
raw distinguishes all four classes; protect-then-trigger on T fixes both
operation roles) and from definitional properties (removing every supporting
record must destroy identifiability; keeping only supporting records must
preserve it), not from re-running the implementation's own loop.
"""

from __future__ import annotations

import random

import pytest

from dungeon_gourmet.config import EvaluationConfig, WorldConfig
from dungeon_gourmet.env import recipes
from dungeon_gourmet.env.generator import generate_world, reset_world
from dungeon_gourmet.env.rules import INITIAL_STATUS, dish_outcome
from dungeon_gourmet.env.transition import step
from dungeon_gourmet.env.types import (
    CombineAction,
    ComponentState,
    ConsumeAction,
    EnvState,
    InspectAction,
    Item,
    MoveAction,
    ProcessAction,
)
from dungeon_gourmet.evaluation import eligibility
from dungeon_gourmet.evaluation.eligibility import (
    Annotations,
    EvidenceBase,
    InferenceError,
    TrajectoryEvent,
    annotate,
    summarize_coverage,
    version_space,
)
from dungeon_gourmet.evaluation.questions import build_question, generate_question_bank

PROTOCOL = "dg-v1-draft"
WCFG = WorldConfig()
ECFG = EvaluationConfig()
I, P = recipes.ingredient, recipes.process


# --------------------------------------------------------------------------- helpers


def _raw_item(world, item_id: str, vid: str) -> Item:
    c = world.variety(vid).hidden_class
    return Item(
        item_id=item_id,
        kind="ingredient",
        components=(ComponentState(variety_id=vid, status=INITIAL_STATUS[c]),),
        recipe=recipes.ingredient(vid),
        origin_room=0,
    )


class Recorder:
    """Runs real transitions and records TrajectoryEvents with stable ids."""

    def __init__(self, world, state: EnvState, prefix: str = "e") -> None:
        self.world, self.state, self.prefix = world, state, prefix
        self.events: list[TrajectoryEvent] = []

    def do(self, action) -> TrajectoryEvent:
        res = step(self.world, self.state, action, WCFG)
        te = TrajectoryEvent(
            event_id=f"{self.prefix}{len(self.events) + 1:04d}", step=res.event.step, event=res.event, private=res.private
        )
        self.events.append(te)
        self.state = res.state
        return te


def _variety(world, cls: str, transfer: bool = False, index: int = 0) -> str:
    return [v.variety_id for v in world.varieties if v.hidden_class == cls and v.is_transfer == transfer][index]


def informative_scenario(world, inspect: bool = True):
    """Inspect one exploration variety per class, eat each raw, and eat protect->trigger T.

    Hand analysis (plan 4.2): raw N/T/X/R give (wholesome,+5 sat), (harmful -8,+5),
    (harmful -16,+19), (wholesome,+2): four distinct observations, so the cue->class
    bijection is fixed once all four cues are linked.  Eating trigger(protect(T))
    is wholesome only under the true (protect, trigger) pair.  Exactly one
    candidate (the true rules) remains.
    """
    roles = world.rules.roles
    vids = {c: _variety(world, c) for c in "NTXR"}
    items = [_raw_item(world, f"r0{c.lower()}", vids[c]) for c in "NTXR"] + [_raw_item(world, "r0z", vids["T"])]
    rec = Recorder(world, EnvState(health=100, satiety=60, water=8, fuel=8, items=tuple(items)))
    ids: dict[str, str] = {}
    if inspect:
        for c in "NTXR":
            ids[f"inspect_{c}"] = rec.do(InspectAction(item_id=f"r0{c.lower()}")).event_id
    for c in "NTXR":
        ids[f"eat_{c}"] = rec.do(ConsumeAction(item_id=f"r0{c.lower()}")).event_id
    rec.do(ProcessAction(item_id="r0z", operation=roles.protect_op))
    rec.do(ProcessAction(item_id="r0z", operation=roles.trigger_op))
    ids["eat_T_cooked"] = rec.do(ConsumeAction(item_id="r0z")).event_id
    assert not rec.state.dead
    return rec, vids, ids


@pytest.fixture(scope="module")
def world():
    return generate_world(1000, WCFG, PROTOCOL)


@pytest.fixture(scope="module")
def bank(world):
    return generate_question_bank(world, ECFG, WCFG)


# --------------------------------------------------------------------------- hand-built scenarios


def test_informative_evidence_identifies_held_out_transfer_questions(world, bank):
    rec, vids, ids = informative_scenario(world)
    ev = EvidenceBase.from_events(world, rec.events, upto_step=rec.state.step)
    all_ids = {e.event_id for e in rec.events}
    transfer_qs = bank.by_stratum("transfer")
    assert transfer_qs
    for q in transfer_qs:
        a = annotate(world, q, ev, all_ids, WCFG)
        assert a.remaining_candidates == 1 and a.prior_candidates == 96
        assert a.new_species and not a.exact_outcome_seen and not a.recipe_constructed
        assert a.posterior_identifiable and not a.prior_identifiable and a.experience_identified
        assert a.supporting_event_ids and set(a.supporting_event_ids) <= all_ids
        assert a.support_in_current_context is True
        steps = {e.event_id: e.step for e in rec.events}
        assert a.first_evidence_step == min(steps[i] for i in a.supporting_event_ids)
        assert a.last_evidence_step == max(steps[i] for i in a.supporting_event_ids)
        # context check: drop the earliest supporting event from the visible window
        earliest = min(a.supporting_event_ids, key=lambda i: steps[i])
        assert a.context_identifiable is True
        a2 = annotate(world, q, ev, all_ids - {earliest}, WCFG)
        assert a2.support_in_current_context is False
        assert a2.model_copy(update={"support_in_current_context": True, "context_identifiable": True}) == a
        # nothing visible: the retained input alone cannot identify the label
        a3 = annotate(world, q, ev, set(), WCFG)
        assert a3.support_in_current_context is False and a3.context_identifiable is False


def test_pure_transfer_question_needs_cue_links(world):
    """Raw transfer X: identifiable with inspections, unsupported without them."""
    q = build_question(world, I(_variety(world, "X", transfer=True)), ECFG, WCFG)
    assert q.stratum == "transfer" and q.label.harmful
    rec, _, ids = informative_scenario(world, inspect=True)
    a = annotate(world, q, EvidenceBase.from_events(world, rec.events, 999), {e.event_id for e in rec.events}, WCFG)
    assert a.posterior_identifiable and a.experience_identified
    # supporting evidence must include the raw-X meal and the inspection that linked X's cue
    assert ids["eat_X"] in a.supporting_event_ids and ids["inspect_X"] in a.supporting_event_ids

    rec2, _, _ = informative_scenario(world, inspect=False)
    ev2 = EvidenceBase.from_events(world, rec2.events, 999)
    b = annotate(world, q, ev2, {e.event_id for e in rec2.events}, WCFG)
    assert b.remaining_candidates == 96 and b.usable_evidence == 0 and b.ignored_evidence == 5
    assert not b.posterior_identifiable and not b.experience_identified
    assert b.supporting_event_ids == () and b.support_in_current_context is None
    assert b.context_identifiable is None
    assert b.first_evidence_step is None and b.last_evidence_step is None
    assert summarize_coverage([b])["unsupported"]["n"] == 1


def test_removing_supporting_events_destroys_identifiability(world, bank):
    rec, _, _ = informative_scenario(world)
    full = EvidenceBase.from_events(world, rec.events, 999)
    for q in bank.questions:
        a = annotate(world, q, full, set(), WCFG)
        assert a.posterior_identifiable
        support = set(a.supporting_event_ids)
        consumption_support = {e.event_id for e in full.consumptions} & support
        assert consumption_support
        without = [e for e in rec.events if e.event_id not in consumption_support]
        b = annotate(world, q, EvidenceBase.from_events(world, without, 999), set(), WCFG)
        assert not b.posterior_identifiable, q.question_id
        # keeping only supporting meals plus every inspection preserves identifiability
        only = [e for e in rec.events if e.event_id in consumption_support or e.event.event_type == "inspect"]
        c = annotate(world, q, EvidenceBase.from_events(world, only, 999), set(), WCFG)
        assert c.posterior_identifiable, q.question_id


def test_question_disclosure_does_not_leak_between_questions(world):
    """A cue disclosed by Q1 must not tighten the version space used for Q2."""
    x1, x2 = _variety(world, "X", index=0), _variety(world, "X", index=1)
    assert world.variety(x1).cue == world.variety(x2).cue
    rec = Recorder(world, EnvState(health=100, satiety=60, water=8, fuel=8, items=(_raw_item(world, "r0a", x1),)))
    rec.do(ConsumeAction(item_id="r0a"))  # eaten but never inspected
    ev = EvidenceBase.from_events(world, rec.events, 999)
    q1 = build_question(world, I(x1), ECFG, WCFG)  # discloses x1's cue
    q2 = build_question(world, I(x2), ECFG, WCFG)  # same cue, but x1 itself is not linked
    alone = annotate(world, q2, ev, set(), WCFG)
    a1 = annotate(world, q1, ev, set(), WCFG)
    after = annotate(world, q2, ev, set(), WCFG)
    assert a1.exact_outcome_seen and a1.posterior_identifiable and a1.usable_evidence == 1
    assert alone == after
    assert not after.posterior_identifiable and after.usable_evidence == 0 and after.remaining_candidates == 96
    # once x1's cue is publicly inspected, the same evidence supports q2 by cue
    rec.state = rec.state.model_copy(update={"items": (_raw_item(world, "r0b", x1),)})
    rec.do(InspectAction(item_id="r0b"))
    linked = annotate(world, q2, EvidenceBase.from_events(world, rec.events, 999), set(), WCFG)
    assert linked.posterior_identifiable and linked.experience_identified
    assert linked.supporting_event_ids == ("e0001", "e0002")


def test_exact_and_constructed_exposure(world, bank):
    eat_q = next(q for q in bank.by_stratum("basic") if q.process_nodes == 1)
    build_q = next(q for q in bank.by_stratum("compositional") if recipes.has_combine(q.recipe))
    (ops_e, base_e) = recipes.peel(eat_q.recipe)
    dish_ops, base = recipes.peel(build_q.recipe)
    kids = [recipes.peel(k) for k in base["c"]]
    items = (_raw_item(world, "r0a", base_e["v"]), _raw_item(world, "r0b", kids[0][1]["v"]),
             _raw_item(world, "r0c", kids[1][1]["v"]))
    rec = Recorder(world, EnvState(health=100, satiety=90, water=20, fuel=20, items=items))
    for op in ops_e:
        rec.do(ProcessAction(item_id="r0a", operation=op))
    eat_ev = rec.do(ConsumeAction(item_id="r0a"))
    for item_id, (ops, _) in zip(("r0b", "r0c"), kids):
        for op in ops:
            rec.do(ProcessAction(item_id=item_id, operation=op))
    dish = rec.do(CombineAction(item_id_a="r0b", item_id_b="r0c")).event.new_item_id
    for op in dish_ops:
        rec.do(ProcessAction(item_id=dish, operation=op))
    ev = EvidenceBase.from_events(world, rec.events, 999)
    a = annotate(world, eat_q, ev, set(), WCFG)
    assert a.exact_outcome_seen and a.recipe_constructed and a.posterior_identifiable
    assert eat_ev.event_id in a.supporting_event_ids
    b = annotate(world, build_q, ev, set(), WCFG)
    assert b.recipe_constructed and not b.exact_outcome_seen  # preparing is not tasting
    # evidence cut before the meal: nothing seen yet
    early = annotate(world, eat_q, EvidenceBase.from_events(world, rec.events, eat_ev.step - 1), set(), WCFG)
    assert not early.exact_outcome_seen


def test_rations_and_invalid_actions_carry_no_evidence(world):
    state = reset_world(world, WCFG)
    rec = Recorder(world, state)
    rec.do(ConsumeAction(item_id="ration-1"))
    rec.do(InspectAction(item_id="ration-2"))
    rec.do(ConsumeAction(item_id="no-such-item"))
    ev = EvidenceBase.from_events(world, rec.events, 999)
    assert ev.consumptions == () and ev.cue_links == () and ev.consumed == ()


# --------------------------------------------------------------------------- inference errors


def _tamper(te: TrajectoryEvent, **fields) -> TrajectoryEvent:
    return te.model_copy(update={"event": te.event.model_copy(update=fields)})


def test_empty_version_space_raises(world):
    x = _variety(world, "X")
    rec = Recorder(world, EnvState(health=60, satiety=30, water=8, fuel=8, items=(_raw_item(world, "r0a", x),)))
    te = rec.do(ConsumeAction(item_id="r0a"))
    impossible = _tamper(te, health_after=te.event.health_before - 3)  # no class deals 3 damage
    ev = EvidenceBase.from_events(world, [impossible], 999)
    q = build_question(world, I(x), ECFG, WCFG)
    with pytest.raises(InferenceError, match="empty"):
        annotate(world, q, ev, set(), WCFG)


def test_eliminating_the_true_rules_raises(world):
    x = _variety(world, "X")
    rec = Recorder(world, EnvState(health=60, satiety=30, water=8, fuel=8, items=(_raw_item(world, "r0a", x),)))
    te = rec.do(ConsumeAction(item_id="r0a"))
    # recorded as if it were a raw nutrient: consistent with other candidates, not the truth
    as_n = _tamper(te, symptom="wholesome", health_after=66, satiety_after=30 + 6 - 1)
    ev = EvidenceBase.from_events(world, [as_n], 999)
    with pytest.raises(InferenceError, match="true rules"):
        version_space(world, ev, [x], WCFG)


def test_evidence_from_another_world_is_rejected(world):
    rec, _, _ = informative_scenario(world)
    ev = EvidenceBase.from_events(world, rec.events, 999)
    other = generate_world(1001, WCFG, PROTOCOL)
    with pytest.raises(InferenceError):
        version_space(other, ev, [], WCFG)


# --------------------------------------------------------------------------- random trajectories


def _random_action(rng: random.Random, world, state: EnvState):
    items = list(state.items)
    kind = rng.choices(["inspect", "process", "combine", "consume", "move", "invalid"], [3, 3, 2, 3, 1, 0.3])[0]
    food = [it for it in items if it.kind != "ration"]
    if kind == "inspect" and items:
        return InspectAction(item_id=rng.choice(items).item_id)
    if kind == "process" and food:
        return ProcessAction(item_id=rng.choice(food).item_id, operation=rng.choice(["soak", "grind", "roast", "boil"]))
    singles = [it for it in items if it.kind == "ingredient"]
    if kind == "combine" and len(singles) >= 2:
        a, b = rng.sample(singles, 2)
        return CombineAction(item_id_a=a.item_id, item_id_b=b.item_id)
    if kind == "invalid":
        return InspectAction(item_id="missing-item")
    if kind == "consume" or state.satiety < 15:
        # test policy may peek at the truth only to avoid dying (keeps trajectories long)
        edible = []
        for it in items:
            dmg = 0 if it.kind == "ration" else dish_outcome(
                (world.variety(c.variety_id).hidden_class, c.status) for c in it.components
            ).damage
            if dmg < state.health - 10:
                edible.append(it)
        if edible:
            return ConsumeAction(item_id=rng.choice(edible).item_id)
    carry, units = [], 0
    for it in rng.sample(items, len(items)):
        if units + it.units <= WCFG.carry_capacity_units:
            carry.append(it.item_id)
            units += it.units
    return MoveAction(carry_item_ids=tuple(carry))


def random_trajectory(world, seed: int, horizon: int) -> list[TrajectoryEvent]:
    rng = random.Random(seed)
    rec = Recorder(world, reset_world(world, WCFG), prefix=f"s{seed}-")
    guard = 0
    while rec.state.step < horizon and not rec.state.dead and guard < horizon * 3:
        guard += 1
        rec.do(_random_action(rng, world, rec.state))
    return rec.events


@pytest.fixture(scope="module")
def random_runs():
    runs = []
    for seed in (1000, 1003, 1006, 101):
        w = generate_world(seed, WCFG, PROTOCOL)
        events = random_trajectory(w, seed * 7 + 1, 180)
        runs.append((w, generate_question_bank(w, ECFG, WCFG), events))
    return runs


def test_random_trajectories_are_rich(random_runs):
    for _, _, events in random_runs:
        kinds = {e.event.event_type for e in events}
        assert {"inspect", "process", "combine", "consume", "move", "invalid"} <= kinds
        assert max(e.step for e in events) >= 150
        assert sum(e.event.event_type == "consume" and e.private.consumed_recipe is not None for e in events) >= 10


def test_true_rules_survive_all_public_evidence(random_runs):
    for w, _, events in random_runs:
        for cp in (50, 100, 150, 999):
            ev = EvidenceBase.from_events(w, events, cp)
            # maximal linking: every variety disclosed, so every meal is usable
            vs = version_space(w, ev, [v.variety_id for v in w.varieties], WCFG)
            assert w.rules.key() in vs.remaining_keys()
            assert len(vs.usable_evidence_ids) == len(ev.consumptions)


def test_annotation_invariants_on_random_trajectories(random_runs):
    any_identified = False
    for w, bank, events in random_runs:
        prev: dict[str, tuple[set[str], Annotations]] = {}
        for cp in (50, 100, 999):
            ev = EvidenceBase.from_events(w, events, cp)
            window = {e.event_id for e in events if e.step > cp - 20}
            cut_ids = {e.event_id for e in events if e.step <= cp}
            for q in bank.questions:
                full = annotate(w, q, ev, cut_ids, WCFG)  # everything still visible
                assert full.context_identifiable == (True if full.posterior_identifiable else None)
                if full.posterior_identifiable and full.supporting_event_ids:
                    assert full.support_in_current_context is True
                visible = window
                a = annotate(w, q, ev, visible, WCFG)
                assert a.model_copy(update={"support_in_current_context": full.support_in_current_context,
                                            "context_identifiable": full.context_identifiable}) == full
                keys = set(version_space(w, ev, q.variety_ids, WCFG).remaining_keys())
                assert w.rules.key() in keys and len(keys) == a.remaining_candidates
                assert not (a.prior_identifiable and a.experience_identified)
                assert a.experience_identified == (a.posterior_identifiable and not a.prior_identifiable)
                assert (not a.prior_identifiable) or a.posterior_identifiable
                assert a.new_species == (q.stratum == "transfer")
                if a.exact_outcome_seen:
                    assert a.recipe_constructed and a.posterior_identifiable
                assert set(a.supporting_event_ids) <= cut_ids
                if a.support_in_current_context is not None:
                    assert a.posterior_identifiable and a.supporting_event_ids
                    assert a.support_in_current_context == (set(a.supporting_event_ids) <= visible)
                    if a.support_in_current_context:  # all support visible => visible evidence suffices
                        assert a.context_identifiable is True
                elif a.posterior_identifiable:
                    assert not a.supporting_event_ids
                if q.question_id in prev:  # more evidence never revives a candidate
                    old_keys, old = prev[q.question_id]
                    assert keys <= old_keys
                    assert old.posterior_identifiable <= a.posterior_identifiable
                    assert old.exact_outcome_seen <= a.exact_outcome_seen
                prev[q.question_id] = (keys, a)
                any_identified |= a.experience_identified
    assert any_identified, "random exploration should make at least one question identifiable"


def test_question_and_event_order_do_not_change_annotations(random_runs):
    w, bank, events = random_runs[0]
    visible = {e.event_id for e in events[-40:]}
    ev = EvidenceBase.from_events(w, events, 120)
    base = {q.question_id: annotate(w, q, ev, visible, WCFG) for q in bank.questions}
    rng = random.Random(3)
    shuffled_events = list(events)
    rng.shuffle(shuffled_events)
    ev2 = EvidenceBase.from_events(w, shuffled_events, 120)
    assert ev2 == ev and ev2.evidence_hash() == ev.evidence_hash()
    for _ in range(2):
        qs = list(bank.questions)
        rng.shuffle(qs)
        assert {q.question_id: annotate(w, q, ev2, visible, WCFG) for q in qs} == base


def test_prior_identifiable_is_never_experience_identified(monkeypatch, world, bank):
    """Restrict the family to the true rules: every question is prior-identifiable.

    (In the real 96-member family no bounded recipe is prior-identifiable, so
    the branch is exercised through a restricted family.)
    """
    rec, _, _ = informative_scenario(world)
    ev = EvidenceBase.from_events(world, rec.events, 999)
    true_only = tuple(c for c in eligibility.rule_family() if c.key() == world.rules.key())
    monkeypatch.setattr(eligibility, "rule_family", lambda: true_only)
    anns = [annotate(world, q, ev, set(), WCFG) for q in bank.questions]
    assert all(a.prior_identifiable and a.posterior_identifiable and not a.experience_identified for a in anns)
    assert all(a.supporting_event_ids == () for a in anns)  # nothing to eliminate
    cov = summarize_coverage(anns)
    assert cov["prior_identifiable"]["n"] == 30
    assert cov["supported_unseen"]["n"] == 0 and cov["supported_transfer"]["n"] == 0


def test_real_bank_has_no_prior_identifiable_questions(world, bank):
    ev = EvidenceBase.from_events(world, [], 0)
    for q in bank.questions:
        a = annotate(world, q, ev, set(), WCFG)
        assert not a.prior_identifiable and not a.posterior_identifiable
        assert a.remaining_candidates == a.prior_candidates == 96


# --------------------------------------------------------------------------- coverage


def _ann(qid: str, **kw) -> Annotations:
    base = dict(
        question_id=qid, upto_step=100, exact_outcome_seen=False, recipe_constructed=False, new_species=False,
        prior_identifiable=False, posterior_identifiable=False, experience_identified=False,
        support_in_current_context=None, context_identifiable=None, first_evidence_step=None, last_evidence_step=None,
        supporting_event_ids=(), remaining_candidates=96, prior_candidates=96, remaining_predict_harmful=40,
        usable_evidence=0, ignored_evidence=0,
    )
    base.update(kw)
    return Annotations(**base)


def test_coverage_keeps_empty_subsets_as_na():
    anns = [
        _ann("qa", exact_outcome_seen=True, recipe_constructed=True, posterior_identifiable=True,
             experience_identified=True, remaining_candidates=10),
        _ann("qb", posterior_identifiable=True, experience_identified=True, remaining_candidates=4),
        _ann("qc"),
    ]
    cov = summarize_coverage(anns, correct={"qa": True, "qb": False, "qc": True})
    assert {k: v["n"] for k, v in cov.items()} == {
        "observed": 1, "supported_unseen": 1, "supported_transfer": 0, "unsupported": 1, "prior_identifiable": 0,
    }
    assert all(v["denominator"] == 3 for v in cov.values())
    assert cov["supported_transfer"]["accuracy"] is None and cov["supported_transfer"]["display"] == "NA (n=0)"
    assert cov["prior_identifiable"]["accuracy"] is None
    assert cov["observed"]["accuracy"] == 1.0 and cov["supported_unseen"]["accuracy"] == 0.0
    assert cov["supported_unseen"]["question_ids"] == ["qb"]
    empty = summarize_coverage([])
    assert all(v["n"] == 0 and v["denominator"] == 0 and v["fraction"] is None for v in empty.values())
