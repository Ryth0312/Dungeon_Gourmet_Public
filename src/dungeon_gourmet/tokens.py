"""Reproducible local text-token budget (o200k_base via tiktoken).

This defines the *history/result text budget*; it is not a claim about how the
provider bills.  Complete request input is checked separately with the
provider's counting endpoint (live) or the adapter's own counter (mock).

The encoding file is cached on disk.  Offline tests require a warm cache;
``dg doctor`` reports whether it is present.  Run ``dg doctor --warm-tokenizer``
(network) once on a new machine.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

ENCODING_NAME = "o200k_base"
TRUNCATION_MARKER = "\n[output truncated]"


def tokenizer_cache_dir() -> Path:
    env = os.environ.get("TIKTOKEN_CACHE_DIR")
    if env:
        return Path(env)
    return Path.home() / ".cache" / "dungeon_gourmet" / "tiktoken"


os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(tokenizer_cache_dir()))


@lru_cache(maxsize=1)
def get_encoding():
    import tiktoken

    try:
        return tiktoken.get_encoding(ENCODING_NAME)
    except Exception as exc:  # pragma: no cover - depends on machine state
        raise RuntimeError(
            f"tokenizer {ENCODING_NAME} unavailable (cache dir {tokenizer_cache_dir()}); "
            "run `dg doctor --warm-tokenizer` once with network access"
        ) from exc


def count_tokens(text: str) -> int:
    return len(get_encoding().encode(text, disallowed_special=()))


def truncate_to_tokens(text: str, max_tokens: int, marker: str = TRUNCATION_MARKER) -> tuple[str, bool]:
    """Deterministically truncate ``text`` to at most ``max_tokens`` tokens.

    The marker is included within the budget.  Returns (text, truncated).
    """
    enc = get_encoding()
    toks = enc.encode(text, disallowed_special=())
    if len(toks) <= max_tokens:
        return text, False
    marker_toks = enc.encode(marker, disallowed_special=())
    keep = max(0, max_tokens - len(marker_toks))
    head = enc.decode(toks[:keep])
    # A cut can split a multi-byte character; drop a trailing replacement char.
    head = head.rstrip("�")
    return head + marker, True
