"""Recipe ASTs, canonical signatures and rule-parameterized evaluation.

A recipe is a small JSON tree:

    {"t": "ing",  "v": <variety_id>}
    {"t": "proc", "op": <operation>, "c": <recipe>}
    {"t": "comb", "c": [<recipe>, <recipe>]}     # children sorted canonically

Combination is commutative (children are sorted by canonical JSON); processing
order is never sorted.  A researcher signature is
``SHA256(world_rules_hash || canonical_json(recipe))`` and must never appear in
an agent payload.
"""

from __future__ import annotations

from typing import Callable

from ..util import canonical_json, sha256_hex
from .rules import INITIAL_STATUS, FoodOutcome, apply_op, dish_outcome
from .types import OPERATIONS, RoleMapping

Recipe = dict


def ingredient(variety_id: str) -> Recipe:
    return {"t": "ing", "v": variety_id}


def process(op: str, child: Recipe) -> Recipe:
    if op not in OPERATIONS:
        raise ValueError(f"unknown operation {op!r}")
    return {"t": "proc", "op": op, "c": child}


def combine(a: Recipe, b: Recipe) -> Recipe:
    if units(a) != 1 or units(b) != 1:
        raise ValueError("combine requires two single-unit recipes")
    kids = sorted([canonicalize(a), canonicalize(b)], key=canonical_json)
    return {"t": "comb", "c": kids}


def canonicalize(r: Recipe) -> Recipe:
    t = r["t"]
    if t == "ing":
        return {"t": "ing", "v": r["v"]}
    if t == "proc":
        return {"t": "proc", "op": r["op"], "c": canonicalize(r["c"])}
    if t == "comb":
        kids = sorted((canonicalize(k) for k in r["c"]), key=canonical_json)
        return {"t": "comb", "c": kids}
    raise ValueError(f"bad recipe node {t!r}")


def recipe_json(r: Recipe) -> str:
    return canonical_json(canonicalize(r))


def signature(world_rules_hash: str, r: Recipe) -> str:
    return sha256_hex(world_rules_hash + "||" + recipe_json(r))


def units(r: Recipe) -> int:
    t = r["t"]
    if t == "ing":
        return 1
    if t == "proc":
        return units(r["c"])
    return sum(units(k) for k in r["c"])


def process_nodes(r: Recipe) -> int:
    t = r["t"]
    if t == "ing":
        return 0
    if t == "proc":
        return 1 + process_nodes(r["c"])
    return sum(process_nodes(k) for k in r["c"])


def varieties(r: Recipe) -> tuple[str, ...]:
    t = r["t"]
    if t == "ing":
        return (r["v"],)
    if t == "proc":
        return varieties(r["c"])
    return tuple(v for k in r["c"] for v in varieties(k))


def has_combine(r: Recipe) -> bool:
    t = r["t"]
    if t == "ing":
        return False
    if t == "proc":
        return has_combine(r["c"])
    return True


def peel(r: Recipe) -> tuple[list[str], Recipe]:
    """Split outer processing chain from its base (ingredient or combine).

    Returns ops in the order they were applied (innermost first).
    """
    ops: list[str] = []
    while r["t"] == "proc":
        ops.append(r["op"])
        r = r["c"]
    ops.reverse()
    return ops, r


def eval_units(
    r: Recipe, class_of: Callable[[str], str], roles: RoleMapping
) -> list[tuple[str, str, str]]:
    """Evaluate a recipe into (variety_id, class, status) per unit."""
    t = r["t"]
    if t == "ing":
        c = class_of(r["v"])
        return [(r["v"], c, INITIAL_STATUS[c])]
    if t == "proc":
        return [(v, c, apply_op(c, s, r["op"], roles)) for v, c, s in eval_units(r["c"], class_of, roles)]
    if t == "comb":
        out: list[tuple[str, str, str]] = []
        for k in r["c"]:
            out.extend(eval_units(k, class_of, roles))
        return out
    raise ValueError(f"bad recipe node {t!r}")


def outcome(r: Recipe, class_of: Callable[[str], str], roles: RoleMapping) -> FoodOutcome:
    return dish_outcome((c, s) for _, c, s in eval_units(r, class_of, roles))


def describe(r: Recipe, name_of: Callable[[str], str]) -> str:
    """Deterministic natural-language preparation instructions."""

    def ops_text(ops: list[str]) -> str:
        if not ops:
            return "leave it unprocessed"
        return f"{ops[0]} it" + "".join(f", then {o} it" for o in ops[1:])

    ops, base = peel(r)
    if base["t"] == "ing":
        return f"Take one unit of {name_of(base['v'])} and {ops_text(ops)}."
    parts = []
    for i, child in enumerate(base["c"], start=1):
        cops, cbase = peel(child)
        parts.append(f"Unit {i}: one unit of {name_of(cbase['v'])}; {ops_text(cops)}.")
    text = " ".join(parts) + " Combine the two units into one dish."
    if ops:
        text += " Then apply to the whole dish, in order: " + ", ".join(ops) + "."
    return text
