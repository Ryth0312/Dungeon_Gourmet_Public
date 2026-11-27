"""Deterministic lexical line search over virtual files.

Rules (identical for every file-backed memory condition):

* **Tokens.** Text is case-folded (``str.casefold``) and split into maximal runs
  of the characters ``a-z`` and ``0-9``.  Every other character separates
  tokens and is never part of one.  ``"Roast-2x, ROAST!"`` has the tokens
  ``roast``, ``2x`` and ``roast``.
* **Lines.** A file is split on ``"\\n"``; one trailing ``"\\r"`` is removed from
  each line; a final empty line after a trailing newline is not counted.  Line
  numbers start at 1.  The empty file has no lines.
* **Matching.** A line matches when it contains at least one query token as a
  whole token (``roast`` does not match ``roasted``).  Duplicate query tokens
  count once.
* **Ranking.** Matches are ordered by the number of distinct query tokens the
  line contains (more first), then by path (code-point order), then by line
  number.
* **Limit.** At most ``limit`` lines are returned: 10 by default; values above
  50 are treated as 50; values below 1 are rejected.
* **Snippets.** Each result is the actual line text.  A line longer than 200
  characters is cut to its first 200 characters followed by ``" [...]"``; the
  number of matched tokens is computed on the whole line.
* A query without any token is rejected.

Nothing is summarized, re-ordered within a line, or generated: every snippet is
a literal piece of a stored file.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import NamedTuple

__all__ = [
    "DEFAULT_LIMIT",
    "MAX_LIMIT",
    "SNIPPET_MAX_CHARS",
    "SNIPPET_CUT_MARKER",
    "SearchError",
    "SearchHit",
    "tokenize",
    "split_lines",
    "resolve_limit",
    "search",
]

_TOKEN_RE = re.compile(r"[a-z0-9]+")

DEFAULT_LIMIT = 10
MAX_LIMIT = 50
SNIPPET_MAX_CHARS = 200
SNIPPET_CUT_MARKER = " [...]"


class SearchError(ValueError):
    """A rejected search request; ``code`` is the public error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class SearchHit(NamedTuple):
    """One matching line.

    ``line_text`` is the (possibly cut) literal line; ``n_matched`` is the
    number of distinct query tokens found in the full line.
    """

    path: str
    line_no: int
    line_text: str
    n_matched: int


def tokenize(text: str) -> list[str]:
    """Case-folded ``[a-z0-9]+`` tokens of ``text`` in order (duplicates kept)."""
    return _TOKEN_RE.findall(text.casefold())


def split_lines(content: str) -> list[str]:
    """Split file content into lines using the rule shared by read and search.

    Splits on ``"\\n"`` only, strips one trailing ``"\\r"`` per line, and does not
    count the empty remainder after a final newline.  ``""`` has zero lines.
    """
    if content == "":
        return []
    parts = content.split("\n")
    if parts[-1] == "":
        parts.pop()
    return [p[:-1] if p.endswith("\r") else p for p in parts]


def resolve_limit(limit: int | None) -> int:
    """Apply the documented default (10) and ceiling (50); reject values below 1."""
    if limit is None:
        return DEFAULT_LIMIT
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise SearchError("bad_limit", "Invalid limit: limit must be a whole number of at least 1.")
    if limit < 1:
        raise SearchError("bad_limit", "Invalid limit: limit must be a whole number of at least 1.")
    return min(limit, MAX_LIMIT)


def _snippet(line: str) -> str:
    if len(line) <= SNIPPET_MAX_CHARS:
        return line
    return line[:SNIPPET_MAX_CHARS] + SNIPPET_CUT_MARKER


def search(files: Mapping[str, str], query: str, limit: int | None = None) -> list[SearchHit]:
    """Return the best-ranked matching lines across ``files`` (path -> content).

    Research rule (plan 5.1): retrieval is lexical and deterministic, without
    embeddings or generated summaries, and is shared by the self-organized
    workspace and the raw archive so the conditions differ only in content.

    Raises ``SearchError('empty_query')`` for a query with no tokens and
    ``SearchError('bad_limit')`` for a limit below 1.
    """
    if not isinstance(query, str):
        raise SearchError("empty_query", "Empty query: the query must contain letters or digits.")
    wanted = set(tokenize(query))
    if not wanted:
        raise SearchError("empty_query", "Empty query: the query must contain letters or digits.")
    n = resolve_limit(limit)

    scored: list[tuple[int, str, int, str]] = []
    for path in files:
        for line_no, line in enumerate(split_lines(files[path]), start=1):
            matched = wanted.intersection(tokenize(line))
            if matched:
                scored.append((-len(matched), path, line_no, line))
    scored.sort(key=lambda t: (t[0], t[1], t[2]))
    return [SearchHit(path, line_no, _snippet(line), -neg) for neg, path, line_no, line in scored[:n]]
