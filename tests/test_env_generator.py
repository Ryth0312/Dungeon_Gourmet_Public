"""Seeded world generation (plan 4.1, 4.3) and stream independence."""

from __future__ import annotations

from collections import Counter

import pytest

from dungeon_gourmet import util
from dungeon_gourmet.config import WorldConfig
from dungeon_gourmet.env import generator
from dungeon_gourmet.env.generator import enumerate_rule_family, generate_world, reset_world, room_supply
from dungeon_gourmet.env.oracle import candidate_class_of
from dungeon_gourmet.env.transition import step
from dungeon_gourmet.env.types import ALL_CUE_KEYS, CLASSES, InspectAction, MoveAction, ProcessAction

CFG = WorldConfig()
PV = "dg-v1-draft"
SEEDS = [101, 202, 1000, 1005, 9001, 9003, 31337]


def test_generation_is_deterministic():
    for s in SEEDS:
        a, b = generate_world(s, CFG, PV), generate_world(s, CFG, PV)
        assert a == b
        assert a.rules_hash() == b.rules_hash()
        assert [room_supply(a, r, CFG) for r in range(40)] == [room_supply(b, r, CFG) for r in range(40)]
        assert reset_world(a, CFG).state_hash() == reset_world(b, CFG).state_hash()


def test_different_seeds_and_protocols_give_different_worlds():
    worlds = [generate_world(s, CFG, PV) for s in SEEDS]
    assert len({w.rules_hash() for w in worlds}) == len(worlds)
    assert len({tuple(v.name for v in w.varieties) for w in worlds}) == len(worlds)
    # The protocol version scopes every stream.
    assert generate_world(101, CFG, "dg-v1-other").rules_hash() != worlds[0].rules_hash()


@pytest.mark.parametrize("seed", SEEDS)
def test_world_structure(seed):
    w = generate_world(seed, CFG, PV)
    assert sorted(v.variety_id for v in w.varieties) == [f"v{k:02d}" for k in range(1, 13)]
    per_class = Counter(v.hidden_class for v in w.varieties)
    assert per_class == {c: 3 for c in CLASSES}
    for c in CLASSES:
        members = [v for v in w.varieties if v.hidden_class == c]
        assert sum(not v.is_transfer for v in members) == 2
        assert sum(v.is_transfer for v in members) == 1
        # All three varieties of a class (incl. the transfer one) share one cue.
        assert len({v.cue for v in members}) == 1
    assert len(w.exploration_varieties) == 8 and len(w.transfer_varieties) == 4
    assert len({v.name for v in w.varieties}) == 12  # names unique


@pytest.mark.parametrize("seed", SEEDS)
def test_cue_mapping_is_a_bijection_consistent_with_rules(seed):
    w = generate_world(seed, CFG, PV)
    class_to_cue = {}
    for v in w.varieties:
        class_to_cue.setdefault(v.hidden_class, set()).add(v.cue)
    assert all(len(cues) == 1 for cues in class_to_cue.values())
    cues = [next(iter(c)) for c in class_to_cue.values()]
    assert sorted(cues) == sorted(ALL_CUE_KEYS)  # bijection onto the four combinations
    assert set(w.rules.cue_to_class) == set(ALL_CUE_KEYS)
    assert sorted(w.rules.cue_to_class.values()) == sorted(CLASSES)
    true_by_cue = candidate_class_of(w, w.rules)
    for v in w.varieties:
        assert w.rules.cue_to_class[v.cue] == v.hidden_class
        assert true_by_cue(v.variety_id) == v.hidden_class
    roles = w.rules.roles
    assert {roles.protect_op, roles.activate_op} == {"soak", "grind"}
    assert {roles.trigger_op, roles.detox_op} == {"roast", "boil"}


def test_rule_family_has_96_distinct_members_with_truth_exactly_once():
    family = enumerate_rule_family()
    keys = [r.key() for r in family]
    assert len(family) == 96 and len(set(keys)) == 96
    for r in family:
        assert sorted(r.cue_to_class.values()) == sorted(CLASSES)
        assert set(r.cue_to_class) == set(ALL_CUE_KEYS)
    for s in SEEDS:
        w = generate_world(s, CFG, PV)
        assert keys.count(w.rules.key()) == 1


def test_rules_vary_across_worlds():
    """Mappings and roles are randomized per world, not fixed."""
    pairs, roles, first_id_class = set(), set(), set()
    for s in range(300):
        w = generate_world(s, CFG, PV)
        pairs.update(w.rules.cue_to_class.items())
        roles.add((w.rules.roles.protect_op, w.rules.roles.trigger_op))
        first_id_class.add(w.variety("v01").hidden_class)
    assert len(pairs) == 16  # every cue combination meets every class
    assert len(roles) == 4
    assert first_id_class == set(CLASSES)  # opaque ids carry no class order


def test_names_are_not_class_bearing():
    nouns_by_class: dict[str, set[str]] = {c: set() for c in CLASSES}
    for s in range(200):
        for v in generate_world(s, CFG, PV).varieties:
            nouns_by_class[v.hidden_class].add(v.name.split()[-1])
    all_nouns = set().union(*nouns_by_class.values())
    for c in CLASSES:
        assert nouns_by_class[c] == all_nouns  # every noun occurs for every class


@pytest.mark.parametrize("seed", SEEDS)
def test_transfer_varieties_never_spawn(seed):
    w = generate_world(seed, CFG, PV)
    transfer = {v.variety_id for v in w.transfer_varieties}
    exploration = {v.variety_id for v in w.exploration_varieties}
    seen = set()
    for room in range(0, 401):
        supply = room_supply(w, room, CFG)
        assert not (set(supply) & transfer)
        seen.update(supply)
    assert seen == exploration  # every exploration variety is reachable


@pytest.mark.parametrize("seed", SEEDS)
def test_room_supply_block_balance(seed):
    w = generate_world(seed, CFG, PV)
    cls = lambda vid: w.variety(vid).hidden_class  # noqa: E731
    for block in range(50):  # rooms 1..400
        rooms = range(1 + block * CFG.rooms_per_block, 1 + (block + 1) * CFG.rooms_per_block)
        counts = Counter()
        for r in rooms:
            supply = room_supply(w, r, CFG)
            assert len(supply) == CFG.items_per_room
            counts.update(cls(v) for v in supply)
        assert counts == {c: 4 for c in CLASSES}


@pytest.mark.parametrize("seed", SEEDS)
def test_first_room_has_one_per_class_and_two_rations(seed):
    w = generate_world(seed, CFG, PV)
    s = reset_world(w, CFG)
    ingredients = [it for it in s.items if it.kind == "ingredient"]
    rations = [it for it in s.items if it.kind == "ration"]
    assert sorted(w.variety(it.components[0].variety_id).hidden_class for it in ingredients) == sorted(CLASSES)
    assert all(not w.variety(it.components[0].variety_id).is_transfer for it in ingredients)
    assert len(rations) == 2 and all(it.units == 0 for it in rations)
    assert (s.health, s.satiety, s.water, s.fuel, s.step, s.room) == (100, 60, 8, 8, 0, 0)
    assert len({it.item_id for it in s.items}) == len(s.items)


def test_room_supply_independent_of_actions_taken():
    """Divergent action counts must not change what a given room contains."""
    w = generate_world(1003, CFG, PV)

    def reach(room: int, busy: bool) -> list[str]:
        s = reset_world(w, CFG)
        while s.room < room:
            if busy:  # spend several actions in each room before moving
                for it in list(s.items)[:2]:
                    if it.kind == "ingredient":
                        s = step(w, s, InspectAction(item_id=it.item_id), CFG).state
                        s = step(w, s, ProcessAction(item_id=it.item_id, operation="grind"), CFG).state
            s = step(w, s, MoveAction(carry_item_ids=()), CFG).state
            s = s.model_copy(update={"satiety": 100})
        return [it.components[0].variety_id for it in s.items if it.origin_room == room]

    for room in (1, 5, 9, 17):
        assert reach(room, busy=False) == reach(room, busy=True) == room_supply(w, room, CFG)


def _perturbed(monkeypatch, stream_name: str):
    real = util.stream_rng

    def fake(seed, protocol_version, stream, *extra):
        if stream == stream_name:
            return real(seed + 999_983, protocol_version, stream, *extra)
        return real(seed, protocol_version, stream, *extra)

    monkeypatch.setattr(generator, "stream_rng", fake)


def _class_supply(w, rooms=range(0, 60)):
    return [[w.variety(v).hidden_class for v in room_supply(w, r, CFG)] for r in rooms]


@pytest.mark.parametrize("seed", [101, 1004, 9002])
def test_name_stream_does_not_change_rules_or_supply_classes(monkeypatch, seed):
    base = generate_world(seed, CFG, PV)
    base_supply = _class_supply(base)
    _perturbed(monkeypatch, "names")
    w = generate_world(seed, CFG, PV)
    assert [v.name for v in w.varieties] != [v.name for v in base.varieties]  # perturbation took effect
    assert w.rules == base.rules
    assert _class_supply(w) == base_supply
    assert sorted((v.hidden_class, v.cue, v.is_transfer) for v in w.varieties) == sorted(
        (v.hidden_class, v.cue, v.is_transfer) for v in base.varieties
    )


@pytest.mark.parametrize("seed", [101, 1004, 9002])
def test_nuisance_stream_does_not_change_rules_names_or_supply(monkeypatch, seed):
    base = generate_world(seed, CFG, PV)
    base_supply = [room_supply(base, r, CFG) for r in range(60)]
    _perturbed(monkeypatch, "nuisance")
    w = generate_world(seed, CFG, PV)
    assert [(v.color, v.outline) for v in w.varieties] != [(v.color, v.outline) for v in base.varieties]
    assert w.rules == base.rules
    assert [(v.variety_id, v.name, v.hidden_class, v.cue) for v in w.varieties] == [
        (v.variety_id, v.name, v.hidden_class, v.cue) for v in base.varieties
    ]
    assert [room_supply(w, r, CFG) for r in range(60)] == base_supply


@pytest.mark.parametrize("seed", [101, 1004, 9002])
def test_supply_stream_does_not_change_world(monkeypatch, seed):
    base = generate_world(seed, CFG, PV)
    base_supply = [room_supply(base, r, CFG) for r in range(60)]
    _perturbed(monkeypatch, "room_supply")
    w = generate_world(seed, CFG, PV)
    assert w == base
    assert [room_supply(w, r, CFG) for r in range(60)] != base_supply


@pytest.mark.parametrize("seed", [101, 1004, 9002])
def test_rules_stream_changes_only_rules_and_cues(monkeypatch, seed):
    base = generate_world(seed, CFG, PV)
    _perturbed(monkeypatch, "rules")
    w = generate_world(seed, CFG, PV)
    assert [(v.variety_id, v.name, v.color, v.outline) for v in w.varieties] == [
        (v.variety_id, v.name, v.color, v.outline) for v in base.varieties
    ]
