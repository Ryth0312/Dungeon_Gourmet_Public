"""Small deterministic helpers shared by every module.

* ``canonical_json`` defines the single serialization used for hashing.
* ``stream_rng`` derives independent, platform-stable random streams from a
  seed, the protocol version and a stream name.  Python's process-randomized
  ``hash()`` is never used.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, is_dataclass
from typing import Any

from pydantic import BaseModel


def _default(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, UTF-8 preserved."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_default)


def sha256_hex(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def hash_obj(obj: Any) -> str:
    return sha256_hex(canonical_json(obj))


def stable_int(*parts: Any) -> int:
    """A 64-bit integer derived from the canonical form of ``parts``."""
    digest = hashlib.sha256(canonical_json([str(p) for p in parts]).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def stream_rng(seed: int, protocol_version: str, stream: str, *extra: Any) -> random.Random:
    """Independent deterministic RNG stream.

    Streams never share state: advancing ``stream_rng(s, p, "names")`` cannot
    change ``stream_rng(s, p, "rules")``.  ``extra`` scopes a stream further, e.g.
    by room block index, so divergent action counts never change supplies.
    """
    return random.Random(stable_int(seed, protocol_version, stream, *extra))
