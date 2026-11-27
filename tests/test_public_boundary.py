"""Public information boundary (plan 4.5): hidden-state canaries never leak.

Every ``PublicObservation``/``PublicEvent`` (as JSON) and every narration string
produced along random and oracle trajectories is scanned for researcher-only
material: opaque variety ids, hidden state-machine statuses, class letters,
operation-role names, the rules hash, recipe signatures and the world seed.
Canary words that could collide with ordinary English are matched on word
boundaries; the narration templates must simply never use them.
"""

from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path

import pytest

from dungeon_gourmet.config import WorldConfig
from dungeon_gourmet.env.baselines import rollout
from dungeon_gourmet.env.generator import generate_world, reset_world
from dungeon_gourmet.env.narration import narrate_event, render_observation
from dungeon_gourmet.env.observation import public_observation
from dungeon_gourmet.env.oracle import oracle_policy
from dungeon_gourmet.env.rules import VALID_STATUSES
from dungeon_gourmet.env.transition import ERROR_MESSAGES, step
from dungeon_gourmet.env.types import (
    OPERATIONS,
    CombineAction,
    ConsumeAction,
    EnvState,
    InspectAction,
    MoveAction,
    ProcessAction,
    PublicEvent,
)

CFG = WorldConfig()
PV = "dg-v1-draft"
# Seeds larger than any step/room/health number that can legitimately appear.
SEEDS = [31337, 27182, 16180]

VARIETY_ID_RE = re.compile(r"\bv(0[1-9]|1[0-2])\b", re.IGNORECASE)
STATUS_WORD_RE = re.compile(
    r"\b(overheated|unprotected|protected|detoxed|toxic|inactive|active|raw)\b", re.IGNORECASE
)
STATUS_SUBSTRINGS = ("cooked:", "triggered_", "triggered")
ROLE_RE = re.compile(
    r"\b(protect_op|trigger_op|activate_op|detox_op|protect|trigger|activate|detox|neutrali[sz]e\w*)\b",
    re.IGNORECASE,
)
HEX64_RE = re.compile(r"\b[0-9a-f]{64}\b")
CLASS_LETTERS = {"N", "T", "X", "R"}
FORBIDDEN_KEYS = {
    "class", "hidden_class", "status", "variety_id", "variety", "recipe", "signature", "rules", "roles",
    "cue_to_class", "seed", "is_transfer", "protocol_version", "rules_hash", "world_config_hash",
    "intrinsic_damage", "intrinsic_nutrition", "consumed_signature", "constructed_signature",
    "consumed_recipe", "constructed_recipe", "harmful", "damage", "nutrition", "cue",
}


def test_canary_patterns_detect_planted_leaks():
    """The scanners themselves must catch what they are meant to catch."""
    assert VARIETY_ID_RE.search("item v07 here") and not VARIETY_ID_RE.search("Vaelo root")
    assert STATUS_WORD_RE.search("it is now active.") and not STATUS_WORD_RE.search("proactively interactive")
    assert ROLE_RE.search("the protect step") and ROLE_RE.search("it was protected") is None
    planted = {"items": [{"status": "toxic", "tag": "X", "note": "world 31337", "h": "ab" * 32}]}
    leaks = _scan_json(planted, seed=31337, rules_hash="ab" * 32, signatures=set())
    for kind in ("forbidden key: status", "class letter value: X", "status word: toxic", "seed value", "rules hash"):
        assert kind in leaks, (kind, leaks)
    assert not _scan_json({"items": [{"name": "Vaelo root", "note": "It sits well."}]}, seed=31337,
                          rules_hash="ab" * 32, signatures=set())


def _walk(obj, keys: list[str], strings: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(k)
            _walk(v, keys, strings)
    elif isinstance(obj, list):
        for v in obj:
            _walk(v, keys, strings)
    elif isinstance(obj, str):
        strings.append(obj)


def _scan_text(text: str, *, seed: int, rules_hash: str, signatures: set[str]) -> list[str]:
    leaks = []
    if VARIETY_ID_RE.search(text):
        leaks.append(f"variety id: {VARIETY_ID_RE.search(text).group(0)}")
    if STATUS_WORD_RE.search(text):
        leaks.append(f"status word: {STATUS_WORD_RE.search(text).group(0)}")
    leaks.extend(f"status substring: {s}" for s in STATUS_SUBSTRINGS if s in text.lower())
    if ROLE_RE.search(text):
        leaks.append(f"role name: {ROLE_RE.search(text).group(0)}")
    if rules_hash in text:
        leaks.append("rules hash")
    if HEX64_RE.search(text):
        leaks.append("64-hex digest")
    leaks.extend("recipe signature" for sig in signatures if sig in text)
    if re.search(rf"\b{seed}\b", text):
        leaks.append("seed value")
    return leaks


def _scan_json(obj, *, seed: int, rules_hash: str, signatures: set[str]) -> list[str]:
    keys: list[str] = []
    strings: list[str] = []
    _walk(obj, keys, strings)
    leaks = [f"forbidden key: {k}" for k in keys if k in FORBIDDEN_KEYS]
    leaks.extend(f"class letter value: {s}" for s in strings if s in CLASS_LETTERS)
    leaks.extend(_scan_text(json.dumps(obj, sort_keys=True), seed=seed, rules_hash=rules_hash, signatures=signatures))
    return leaks


def _random_action(rng: random.Random, state: EnvState):
    ids = [it.item_id for it in state.items]
    roll = rng.random()
    if roll < 0.05:
        return rng.choice([ConsumeAction(item_id="missing"), MoveAction(carry_item_ids=tuple(ids) * 2 or ("x", "x"))])
    if not ids or roll < 0.2:
        return MoveAction(carry_item_ids=tuple(rng.sample(ids, rng.randint(0, min(3, len(ids))))))
    if roll < 0.45:
        return InspectAction(item_id=rng.choice(ids))
    if roll < 0.75:
        return ProcessAction(item_id=rng.choice(ids), operation=rng.choice(OPERATIONS))
    if roll < 0.85 and len(ids) >= 2:
        a, b = rng.sample(ids, 2)
        return CombineAction(item_id_a=a, item_id_b=b)
    return ConsumeAction(item_id=rng.choice(ids))


def _random_policy(rng: random.Random):
    def policy(world, state, cfg):
        return _random_action(rng, state)

    return policy


def _trajectories(seed: int):
    """(state, transition) pairs: the start state, then random and oracle play."""
    world = generate_world(seed, CFG, PV)
    yield reset_world(world, CFG), None
    for policy in (_random_policy(random.Random(seed)), _random_policy(random.Random(seed + 1)), oracle_policy):
        for res in rollout(world, policy, 200, CFG):
            yield res.state, res


@pytest.mark.parametrize("seed", SEEDS)
def test_no_hidden_state_in_public_records_or_narration(seed):
    world = generate_world(seed, CFG, PV)
    rules_hash = world.rules_hash()
    kinds: set[str] = set()
    signatures: set[str] = set()
    records = []
    for state, res in _trajectories(seed):
        if res is not None:
            for sig in (res.private.consumed_signature, res.private.constructed_signature):
                if sig:
                    signatures.add(sig)
        records.append((state, res))
    leaks: list[str] = []
    for state, res in records:
        event = res.event if res is not None else PublicEvent(event_type="start", step=0)
        kinds.add(event.event_type)
        obs = public_observation(world, state, event, CFG)
        obs_json = obs.model_dump(mode="json")
        assert json.dumps(obs_json).count('"event_type"') == 1  # only the latest event is attached
        leaks += _scan_json(obs_json, seed=seed, rules_hash=rules_hash, signatures=signatures)
        leaks += _scan_json(event.model_dump(mode="json"), seed=seed, rules_hash=rules_hash, signatures=signatures)
        leaks += _scan_text(narrate_event(event), seed=seed, rules_hash=rules_hash, signatures=signatures)
        leaks += _scan_text(render_observation(obs), seed=seed, rules_hash=rules_hash, signatures=signatures)
    assert not leaks, sorted(set(leaks))[:20]
    assert {"start", "inspect", "process", "combine", "consume", "move", "invalid"} <= kinds
    assert signatures  # the scan really had signatures to look for


def test_every_error_message_and_rejection_is_clean():
    world = generate_world(SEEDS[0], CFG, PV)
    for code, message in ERROR_MESSAGES.items():
        ev = PublicEvent(event_type="invalid", step=3, valid=False, error_code=code, action={"kind": "consume"})
        text = narrate_event(ev)
        assert message in text
        assert not _scan_text(text, seed=SEEDS[0], rules_hash=world.rules_hash(), signatures=set())


def test_status_vocabulary_is_covered_by_canaries():
    """Every hidden status in the state machine is caught by some canary."""
    for statuses in VALID_STATUSES.values():
        for status in statuses:
            caught = bool(STATUS_WORD_RE.search(status)) or any(s in status for s in STATUS_SUBSTRINGS)
            assert caught, status


def test_inspection_reveals_cues_but_not_class():
    world = generate_world(SEEDS[1], CFG, PV)
    state = reset_world(world, CFG)
    for it in state.items:
        res = step(world, state, InspectAction(item_id=it.item_id), CFG)
        ev = res.event.model_dump(mode="json")
        if it.kind == "ration":
            assert ev["inspected"] == []
            continue
        (comp,) = ev["inspected"]
        v = world.variety(it.components[0].variety_id)
        assert comp == {
            "name": v.name, "cell_pattern": v.cell_pattern, "sap_appearance": v.sap_appearance,
            "color": v.color, "outline": v.outline,
        }


AGENT_FACING = ("agent", "tools", "memory", "models")


def test_agent_facing_packages_do_not_import_research_only_modules():
    root = Path(__file__).resolve().parents[1] / "src" / "dungeon_gourmet"
    offenders = []
    for pkg in AGENT_FACING:
        for path in sorted((root / pkg).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.ImportFrom):
                    names = [node.module or ""] + [a.name for a in node.names]
                elif isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                if any(n.split(".")[-1] in ("oracle", "baselines") for n in names):
                    offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not offenders, offenders
