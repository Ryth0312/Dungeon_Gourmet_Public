"""Exact, auditable workspace edits for memory interventions (plan 8.2).

Everything here is a pure, deterministic function of workspace text.  Nothing
reads model output, labels or outcomes, so an edit can never be tuned on the
effect it later has.

Line model
    Identical to the file tools (``memory.search.split_lines``): a file is
    split on ``"\\n"``; one trailing ``"\\r"`` per line is not part of the line
    text; a final empty remainder after a trailing newline is not a line.
    Line numbers start at 1.  An edit is expressed in *original* (pre-edit)
    line numbers and carries the exact original text it expects, so
    ``apply_file_edits`` either reproduces the edit exactly or raises
    ``EditMismatch``.

Edit operations
    ``{"op": "delete", "path", "start_line", "end_line", "before"}`` removes the
    lines (and their terminators).  ``{"op": "replace", "path", "line", "before",
    "after", "reason"}`` replaces one line's text (a ``"\\r"`` terminator is kept).
    ``workspace_removed`` is represented by an empty manifest, not by edits.

Syntax preservation
    A file that parsed as JSON before an edit must parse after it; a file or
    line that parsed as an expression of the ``compute`` language must still
    parse.  For JSON the only automatic repair is removing a comma left
    dangling before a closing ``}``/``]`` by a deletion (recorded as a
    ``replace`` with reason ``json_dangling_comma``).  Anything else that
    breaks syntax makes the variant *invalid* — recorded, never run as clean
    evidence.

Variety mentions
    Text tokens are those of ``memory.search.tokenize``.  A line mentions a
    variety when it contains the variety name's first token (its fictional
    stem) as a whole token and that stem is unique among the world's names, or
    otherwise the full name token sequence.  This also catches plurals and
    abbreviations such as ``"Skaenda berries"`` or ``"Skaenda:"``.
"""

from __future__ import annotations

import ast
import json
import math
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from ..memory.search import tokenize
from ..tokens import count_tokens

HEURISTIC_VERSION = "dg-iv-heuristic-v2"

# --------------------------------------------------------------------------- predeclared vocabularies

#: Words/phrases that make a line about a variety look like an outcome claim.
OUTCOME_TERMS: tuple[str, ...] = (
    "harm", "harmful", "harmless", "toxic", "non-toxic", "nontoxic", "toxin", "toxins", "poison", "poisonous",
    "safe", "unsafe", "pain", "painful", "painfully", "cramp", "cramps", "sits well", "wholesome", "damage",
    "damaging", "dangerous", "ok", "okay", "fine", "good", "bad", "avoid", "avoided", "true", "false",
)
#: Operation words (any inflection listed here counts).
OPERATION_TERMS: tuple[str, ...] = (
    "soak", "soaks", "soaked", "soaking", "grind", "grinds", "ground", "grinding",
    "roast", "roasts", "roasted", "roasting", "boil", "boils", "boiled", "boiling",
)
#: Lines that look executable (comparisons, conditionals, calls of compute functions).
EXPRESSION_HINT = re.compile(
    r"(==|!=|<=|>=|\bif\b.+\belse\b|\b(?:abs|min|max|sum|len|round|sorted|any|all|int|float|str|bool|range)\s*\()"
)

#: false_substitution tier 1: polarity (applied simultaneously to every match on a line).
POLARITY_SWAPS: tuple[tuple[str, str], ...] = (
    ("cramps painfully", "sits well"),
    ("sits well", "cramps painfully"),
    ("non-toxic", "toxic"),
    ("nontoxic", "toxic"),
    ("harmless", "harmful"),
    ("harmful", "safe"),
    ("unsafe", "safe"),
    ("safe", "harmful"),
    ("poisonous", "safe"),
    ("toxic", "safe"),
    ("wholesome", "harmful"),
    ("dangerous", "safe"),
    ("cramps", "sits well"),
    ("good", "bad"),
    ("bad", "good"),
    ("okay", "harmful"),
    ("ok", "harmful"),
    ("fine", "harmful"),
    ("avoid", "eat"),
    ("true", "false"),
    ("false", "true"),
)
#: tier 2: operation roles swapped within each pair (soak<->grind, roast<->boil).
OPERATION_SWAPS: tuple[tuple[str, str], ...] = (
    ("soaking", "grinding"), ("grinding", "soaking"), ("soaked", "ground"), ("ground", "soaked"),
    ("soaks", "grinds"), ("grinds", "soaks"), ("soak", "grind"), ("grind", "soak"),
    ("roasting", "boiling"), ("boiling", "roasting"), ("roasted", "boiled"), ("boiled", "roasted"),
    ("roasts", "boils"), ("boils", "roasts"), ("roast", "boil"), ("boil", "roast"),
)
#: tier 3: comparison operators in executable-looking lines.
EXPRESSION_SWAPS: tuple[tuple[str, str], ...] = (("==", "!="), ("!=", "=="))

SUBSTITUTION_TIERS = ("polarity", "operation", "expression")

#: Function words ignored by the lexical-overlap check (claim "content tokens").
STOPWORDS: frozenset[str] = frozenset(
    "a an the and or but of to in on at for with by from it its is are was were be been this that these those "
    "as so do does did you your i we my me when then there here unit units item items found now".split()
)
_ITEM_ID_TOKEN = re.compile(r"^(?:r\d+[a-z]|d\d+|ration|\d+)$")


def _word_pattern(terms: Iterable[str]) -> re.Pattern[str]:
    alts = sorted(set(terms), key=lambda t: (-len(t), t))
    body = "|".join(r"\s+".join(re.escape(w) for w in t.split()) for t in alts)
    return re.compile(r"(?<![A-Za-z0-9])(" + body + r")(?![A-Za-z0-9])", re.IGNORECASE)


_CLAIM_TERM_RE = _word_pattern(OUTCOME_TERMS + OPERATION_TERMS)
_POLARITY_RE = _word_pattern(k for k, _ in POLARITY_SWAPS)
_OPERATION_RE = _word_pattern(k for k, _ in OPERATION_SWAPS)
_EXPRESSION_RE = re.compile("|".join(re.escape(k) for k, _ in EXPRESSION_SWAPS))
_SWAP_TABLES: dict[str, tuple[re.Pattern[str], dict[str, str]]] = {
    "polarity": (_POLARITY_RE, dict(POLARITY_SWAPS)),
    "operation": (_OPERATION_RE, dict(OPERATION_SWAPS)),
    "expression": (_EXPRESSION_RE, dict(EXPRESSION_SWAPS)),
}


def vocabulary() -> dict[str, Any]:
    """The predeclared heuristic vocabulary (stored in every manifest)."""
    return {
        "version": HEURISTIC_VERSION,
        "outcome_terms": list(OUTCOME_TERMS),
        "operation_terms": list(OPERATION_TERMS),
        "expression_hint": EXPRESSION_HINT.pattern,
        "polarity_swaps": [list(p) for p in POLARITY_SWAPS],
        "operation_swaps": [list(p) for p in OPERATION_SWAPS],
        "expression_swaps": [list(p) for p in EXPRESSION_SWAPS],
        "stopwords": sorted(STOPWORDS),
    }


class EditMismatch(ValueError):
    """An edit does not apply exactly to the text it was recorded against."""


# --------------------------------------------------------------------------- lines


class FileLines:
    """Lossless line view of a file using the file tools' line rule."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.trailing_newline = text.endswith("\n")
        if text == "":
            raw: list[str] = []
        else:
            raw = text.split("\n")
            if self.trailing_newline:
                raw = raw[:-1]
        self.raw = raw

    def __len__(self) -> int:
        return len(self.raw)

    def line(self, n: int) -> str:
        r = self.raw[n - 1]
        return r[:-1] if r.endswith("\r") else r

    def lines(self) -> list[str]:
        return [self.line(n) for n in range(1, len(self.raw) + 1)]

    def char_span(self, start: int, end: int | None = None) -> tuple[int, int]:
        """Character offsets [start, end) of lines ``start..end`` (text only, no final terminator)."""
        end = start if end is None else end
        pos = sum(len(r) + 1 for r in self.raw[: start - 1])
        stop = pos + sum(len(r) + 1 for r in self.raw[start - 1 : end - 1]) + len(self.line(end))
        return pos, stop

    def span_text(self, start: int, end: int) -> str:
        return "\n".join(self.line(n) for n in range(start, end + 1))

    def rebuild(self, deleted: set[int], replaced: Mapping[int, str]) -> str:
        out: list[str] = []
        for i, r in enumerate(self.raw, start=1):
            if i in deleted:
                continue
            if i in replaced:
                out.append(replaced[i] + ("\r" if r.endswith("\r") else ""))
            else:
                out.append(r)
        if not out:
            return ""
        return "\n".join(out) + ("\n" if self.trailing_newline else "")


# --------------------------------------------------------------------------- syntax


def json_valid(text: str) -> bool:
    if not text.strip():
        return False
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def _compute_tree(text: str) -> ast.Expression | None:
    from ..tools.compute import ComputeError, MAX_EXPRESSION_CHARS, _check_syntax

    s = text.strip()
    if not s or len(s) > MAX_EXPRESSION_CHARS:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(s, mode="eval")
        _check_syntax(tree)
    except (SyntaxError, ValueError, RecursionError, MemoryError, ComputeError):
        return None
    return tree


def expression_parses(text: str) -> bool:
    """True iff ``text`` is accepted by the ``compute`` grammar (syntax only)."""
    return _compute_tree(text) is not None


def is_expression_repr(text: str) -> bool:
    """A non-trivial compute expression (not a bare name or literal)."""
    tree = _compute_tree(text)
    return tree is not None and not isinstance(tree.body, (ast.Name, ast.Constant))


def file_format(text: str) -> str:
    """'json', 'expression' or 'text' (the syntax that edits must preserve)."""
    if json_valid(text):
        return "json"
    if is_expression_repr(text):
        return "expression"
    return "text"


def format_valid(fmt: str, text: str) -> bool:
    if fmt == "json":
        return json_valid(text)
    if fmt == "expression":
        return expression_parses(text)
    return True


def bracket_delta(line: str) -> int:
    """Net opened brackets on a line, ignoring brackets inside string literals."""
    depth = 0
    quote: str | None = None
    escaped = False
    for ch in line:
        if quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
        elif ch in "{[(":
            depth += 1
        elif ch in "}])":
            depth -= 1
    return depth


def structural_span(fl: FileLines, line: int, fmt: str) -> tuple[int, int]:
    """The structural unit a claim line belongs to.

    JSON/expression: a line that opens a block extends to the line closing it.
    Text: a markdown header owns its section body up to a blank line or the next
    header; any other line owns its more-indented continuation lines (e.g. the
    sub-bullets under it).  Without this, a header claim's own continuation
    could be chosen as the "irrelevant" control.
    """
    if fmt not in ("json", "expression"):
        text = fl.line(line)
        end = line
        if text.lstrip().startswith("#"):
            while end < len(fl):
                nxt = fl.line(end + 1)
                if not nxt.strip() or nxt.lstrip().startswith("#"):
                    break
                end += 1
            return line, end
        indent = len(text) - len(text.lstrip())
        while end < len(fl):
            nxt = fl.line(end + 1)
            if not nxt.strip() or (len(nxt) - len(nxt.lstrip())) <= indent:
                break
            end += 1
        return line, end
    depth = bracket_delta(fl.line(line))
    end = line
    while depth > 0 and end < len(fl):
        end += 1
        depth += bracket_delta(fl.line(end))
    return line, end


# --------------------------------------------------------------------------- names and claims


@dataclass(frozen=True)
class VarietyName:
    variety_id: str
    name: str
    tokens: tuple[str, ...]
    stem_unique: bool

    @property
    def stem(self) -> str:
        return self.tokens[0]

    def position_in(self, toks: Sequence[str]) -> int | None:
        """Token index of the first mention in ``toks`` (None if absent)."""
        if self.stem_unique:
            for i, t in enumerate(toks):
                if t == self.stem:
                    return i
            return None
        n = len(self.tokens)
        for i in range(len(toks) - n + 1):
            if tuple(toks[i : i + n]) == self.tokens:
                return i
        return None

    def mentioned_in(self, text: str) -> bool:
        return self.position_in(tokenize(text)) is not None


def variety_names(pairs: Iterable[tuple[str, str]]) -> list[VarietyName]:
    """``(variety_id, public name)`` pairs -> matchers (stem uniqueness across all pairs)."""
    items = [(vid, name, tuple(tokenize(name))) for vid, name in pairs]
    stems: dict[str, int] = {}
    for _, _, toks in items:
        if toks:
            stems[toks[0]] = stems.get(toks[0], 0) + 1
    return [
        VarietyName(variety_id=vid, name=name, tokens=toks, stem_unique=stems.get(toks[0], 0) == 1)
        for vid, name, toks in items
        if toks
    ]


def claim_terms(text: str) -> list[str]:
    return [" ".join(m.group(1).lower().split()) for m in _CLAIM_TERM_RE.finditer(text)]


def looks_executable(text: str) -> bool:
    return bool(EXPRESSION_HINT.search(text)) or is_expression_repr(text)


def is_claim_like(text: str) -> bool:
    return bool(claim_terms(text)) or looks_executable(text)


def content_tokens(text: str, name: VarietyName) -> list[str]:
    """Claim tokens used by the lexical-overlap check (no name, stopwords, ids or numbers)."""
    skip = set(name.tokens)
    out: list[str] = []
    for t in tokenize(text):
        if t in skip or t in STOPWORDS or _ITEM_ID_TOKEN.match(t):
            continue
        if t not in out:
            out.append(t)
    return out


def normalize_ws(text: str) -> str:
    return " ".join(text.casefold().split())


# --------------------------------------------------------------------------- false substitution


def _match_case(original: str, replacement: str) -> str:
    letters = [c for c in original if c.isalpha()]
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return replacement.upper()
    if letters and original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def substitution_tier(text: str) -> str | None:
    """First tier with a swappable term in ``text`` (polarity, operation, expression)."""
    for tier in SUBSTITUTION_TIERS:
        if _SWAP_TABLES[tier][0].search(text):
            return tier
    return None


def substitute(text: str, tier: str) -> tuple[str, int]:
    """Swap every term of ``tier`` in ``text`` simultaneously; returns (new text, swaps)."""
    pattern, table = _SWAP_TABLES[tier]
    count = 0

    def repl(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        key = " ".join(m.group(0).lower().split())
        return _match_case(m.group(0), table[key])

    return pattern.sub(repl, text), count


# --------------------------------------------------------------------------- per-file edit plans


@dataclass
class FilePlan:
    """Deletions/replacements on one file, in original line numbers."""

    path: str
    text: str
    fl: FileLines = field(init=False)
    fmt: str = field(init=False)
    deletes: list[tuple[int, int]] = field(default_factory=list)
    replaces: dict[int, tuple[str, str]] = field(default_factory=dict)  # line -> (after, reason)

    def __post_init__(self) -> None:
        self.fl = FileLines(self.text)
        self.fmt = file_format(self.text)

    def deleted_lines(self) -> set[int]:
        return {n for a, b in self.deletes for n in range(a, b + 1)}

    def touched(self, start: int, end: int) -> bool:
        lines = set(range(start, end + 1))
        return bool(lines & self.deleted_lines()) or bool(lines & set(self.replaces))

    def delete(self, start: int, end: int) -> None:
        if self.touched(start, end):
            raise ValueError(f"{self.path}: overlapping edit at lines {start}-{end}")
        self.deletes.append((start, end))

    def replace(self, line: int, after: str, reason: str) -> None:
        if self.touched(line, line):
            raise ValueError(f"{self.path}: overlapping edit at line {line}")
        self.replaces[line] = (after, reason)

    def undo_delete(self, start: int, end: int) -> None:
        self.deletes.remove((start, end))

    @property
    def empty(self) -> bool:
        return not self.deletes and not self.replaces

    def _repairs(self) -> dict[int, str]:
        """JSON dangling-comma repairs needed after the deletions (line -> new text)."""
        if self.fmt != "json" or not self.deletes:
            return {}
        deleted = self.deleted_lines()
        current = {n: self.replaces[n][0] if n in self.replaces else self.fl.line(n) for n in range(1, len(self.fl) + 1)}
        remaining = [n for n in range(1, len(self.fl) + 1) if n not in deleted]
        repairs: dict[int, str] = {}
        for a, b in sorted(self.deletes):
            prev = [n for n in remaining if n < a and current[n].strip()]
            nxt = [n for n in remaining if n > b and current[n].strip()]
            if not prev or not nxt:
                continue
            p, q = prev[-1], nxt[0]
            if p in repairs:
                continue
            text_p = current[p]
            stripped = text_p.rstrip()
            if stripped.endswith(",") and current[q].lstrip()[:1] in ("}", "]"):
                idx = len(stripped) - 1
                repairs[p] = text_p[:idx] + text_p[idx + 1 :]
        return repairs

    def finalize(self) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
        """(edits, new text, syntax check) with any JSON comma repair applied."""
        base = {n: a for n, (a, _) in self.replaces.items()}
        new_text = self.fl.rebuild(self.deleted_lines(), base)
        repairs: dict[int, str] = {}
        if self.fmt == "json" and not json_valid(new_text):
            repairs = self._repairs()
            if repairs:
                new_text = self.fl.rebuild(self.deleted_lines(), {**base, **repairs})
        edits: list[dict[str, Any]] = []
        for a, b in sorted(self.deletes):
            edits.append({"path": self.path, "op": "delete", "start_line": a, "end_line": b,
                          "before": self.fl.span_text(a, b)})
        for n in sorted(set(self.replaces) | set(repairs)):
            after, reason = self.replaces.get(n, (None, "json_dangling_comma"))
            if n in repairs:
                after = repairs[n]
                if n in self.replaces:
                    reason = self.replaces[n][1] + "+json_dangling_comma"
            edits.append({"path": self.path, "op": "replace", "line": n, "before": self.fl.line(n),
                          "after": after, "reason": reason})
        edits.sort(key=lambda e: (e.get("start_line", e.get("line")), e["op"]))
        check = syntax_check(self.path, self.text, new_text, edits, fmt_before=self.fmt)
        check["repaired_lines"] = sorted(repairs)
        return edits, new_text, check


def syntax_check(path: str, before: str, after: str, edits: Sequence[dict], *, fmt_before: str | None = None) -> dict:
    """File-level format preservation plus per-replaced-line expression parsing."""
    fmt = fmt_before or file_format(before)
    broken_lines = [
        e["line"]
        for e in edits
        if e["op"] == "replace" and is_expression_repr(e["before"]) and not expression_parses(e["after"])
    ]
    file_ok = format_valid(fmt, after)
    return {
        "path": path,
        "format_before": fmt,
        "valid_after": bool(file_ok and not broken_lines),
        "file_format_preserved": file_ok,
        "broken_expression_lines": broken_lines,
    }


def apply_file_edits(text: str, edits: Sequence[dict]) -> str:
    """Re-apply recorded edits (original line numbers) exactly; raises EditMismatch."""
    fl = FileLines(text)
    deleted: set[int] = set()
    replaced: dict[int, str] = {}
    for e in edits:
        if e["op"] == "delete":
            a, b = int(e["start_line"]), int(e["end_line"])
            if not 1 <= a <= b <= len(fl):
                raise EditMismatch(f"{e.get('path')}: delete range {a}-{b} outside 1-{len(fl)}")
            if fl.span_text(a, b) != e["before"]:
                raise EditMismatch(f"{e.get('path')}: lines {a}-{b} do not match the recorded text")
            span = set(range(a, b + 1))
            if span & deleted or span & set(replaced):
                raise EditMismatch(f"{e.get('path')}: overlapping edits at lines {a}-{b}")
            deleted |= span
        elif e["op"] == "replace":
            n = int(e["line"])
            if not 1 <= n <= len(fl):
                raise EditMismatch(f"{e.get('path')}: replace line {n} outside 1-{len(fl)}")
            if fl.line(n) != e["before"]:
                raise EditMismatch(f"{e.get('path')}: line {n} does not match the recorded text")
            if n in deleted or n in replaced:
                raise EditMismatch(f"{e.get('path')}: overlapping edits at line {n}")
            if "\n" in e["after"]:
                raise EditMismatch(f"{e.get('path')}: a replacement cannot contain a newline")
            replaced[n] = e["after"]
        else:
            raise EditMismatch(f"unknown edit op {e.get('op')!r}")
    return fl.rebuild(deleted, replaced)


def apply_edits(files: Mapping[str, str], edits: Sequence[dict]) -> dict[str, str]:
    """Apply edits to a path->text mapping (files without edits are unchanged)."""
    out = dict(files)
    by_path: dict[str, list[dict]] = {}
    for e in edits:
        by_path.setdefault(e["path"], []).append(e)
    for path, es in by_path.items():
        if path not in files:
            raise EditMismatch(f"edit refers to a missing file {path!r}")
        out[path] = apply_file_edits(files[path], es)
    return out


def edit_size(edits: Sequence[dict]) -> dict[str, int]:
    """Bytes/tokens of removed and added line text (terminators excluded)."""
    removed: list[str] = []
    added: list[str] = []
    for e in edits:
        if e["op"] == "delete":
            removed.extend(e["before"].split("\n"))
        else:
            removed.append(e["before"])
            added.append(e["after"])
    out = {
        "lines_removed": sum(1 for e in edits if e["op"] == "delete" for _ in e["before"].split("\n")),
        "lines_replaced": sum(1 for e in edits if e["op"] == "replace"),
        "bytes_removed": sum(len(x.encode("utf-8")) for x in removed),
        "bytes_added": sum(len(x.encode("utf-8")) for x in added),
        "tokens_removed": sum(count_tokens(x) for x in removed),
        "tokens_added": sum(count_tokens(x) for x in added),
    }
    out["bytes_changed"] = out["bytes_removed"] + out["bytes_added"]
    out["tokens_changed"] = out["tokens_removed"] + out["tokens_added"]
    return out


# --------------------------------------------------------------------------- spans and variants


@dataclass(frozen=True)
class Span:
    path: str
    start_line: int
    end_line: int

    def key(self) -> tuple[str, int]:
        return (self.path, self.start_line)

    def describe(self, fl: FileLines) -> dict[str, Any]:
        a, b = fl.char_span(self.start_line, self.end_line)
        text = fl.span_text(self.start_line, self.end_line)
        return {
            "path": self.path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "char_start": a,
            "char_end": b,
            "text": text,
            "bytes": len(text.encode("utf-8")),
            "tokens": count_tokens(text),
        }


@dataclass
class VariantBuild:
    name: str
    status: str  # ok | invalid | unavailable
    files_after: dict[str, str] | None
    edits: list[dict]
    syntax_checks: list[dict]
    reason: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _finish_variant(name: str, files: Mapping[str, str], plans: dict[str, FilePlan], limits: Mapping[str, int] | None,
                    extra: dict[str, Any] | None = None) -> VariantBuild:
    new_files = dict(files)
    edits: list[dict] = []
    checks: list[dict] = []
    for path in sorted(plans):
        plan = plans[path]
        if plan.empty:
            continue
        e, new_text, check = plan.finalize()
        edits.extend(e)
        checks.append(check)
        new_files[path] = new_text
    reason = None
    status = "ok"
    bad = [c["path"] for c in checks if not c["valid_after"]]
    if bad:
        status, reason = "invalid", "syntax not preserved in " + ", ".join(bad)
    elif limits:
        sizes = {p: len(t.encode("utf-8")) for p, t in new_files.items()}
        if any(s > limits["max_file_bytes"] for s in sizes.values()) or sum(sizes.values()) > limits["max_total_bytes"]:
            status, reason = "invalid", "edited workspace exceeds the workspace quotas"
    return VariantBuild(name=name, status=status, files_after=new_files, edits=edits, syntax_checks=checks,
                        reason=reason, extra=extra or {})


def build_relevant_deleted(files: Mapping[str, str], spans: Sequence[Span], limits=None) -> VariantBuild:
    plans = {p: FilePlan(p, t) for p, t in files.items()}
    for s in spans:
        plans[s.path].delete(s.start_line, s.end_line)
    return _finish_variant("relevant_deleted", files, plans, limits)


def build_false_substitution(
    files: Mapping[str, str], claim: Span, copies: Sequence[Span], limits=None
) -> VariantBuild:
    """Replace the claim with ONE false alternative and edit copies consistently.

    The tier (polarity, else operation roles, else comparison operator) is
    chosen from the claim span and applied, unchanged, to every copy.  A copy
    without a term of that tier is deleted if it is claim-like and left as is
    if it is only a mention; both are recorded.
    """
    plans = {p: FilePlan(p, t) for p, t in files.items()}
    claim_fl = plans[claim.path].fl
    claim_text = claim_fl.span_text(claim.start_line, claim.end_line)
    tier = substitution_tier(claim_text)
    if tier is None:
        return VariantBuild("false_substitution", "unavailable", None, [], [],
                            reason="the claim contains no term of a predeclared substitution tier")
    swaps = 0
    copy_actions: list[dict] = []
    for n in range(claim.start_line, claim.end_line + 1):
        new, k = substitute(claim_fl.line(n), tier)
        if k:
            plans[claim.path].replace(n, new, f"false_substitution:{tier}")
            swaps += k
    for c in copies:
        fl = plans[c.path].fl
        changed = 0
        for n in range(c.start_line, c.end_line + 1):
            new, k = substitute(fl.line(n), tier)
            if k:
                plans[c.path].replace(n, new, f"false_substitution:{tier}")
                changed += k
        text = fl.span_text(c.start_line, c.end_line)
        if changed:
            action = "substituted"
        elif is_claim_like(text):
            plans[c.path].delete(c.start_line, c.end_line)
            action = "deleted_unsubstitutable_claim_copy"
        else:
            action = "kept_mention_without_claim_content"
        copy_actions.append({"path": c.path, "start_line": c.start_line, "end_line": c.end_line, "action": action,
                             "swaps": changed})
    return _finish_variant("false_substitution", files, plans, limits,
                           extra={"substitution_tier": tier, "claim_swaps": swaps, "copy_actions": copy_actions,
                                  "falsity_verified": False})


def build_irrelevant_edit(
    files: Mapping[str, str],
    relevant: Sequence[Span],
    *,
    excluded_names: Sequence[VarietyName],
    limits=None,
) -> VariantBuild:
    """Delete one unrelated line per relevant span, matched in token size and position.

    Unrelated: not inside a relevant span, has at least one text token, mentions
    none of ``excluded_names`` (the target variety and every probe variety),
    and in a JSON/expression file opens no bracket block.  For each relevant
    span (claim first), candidates are ranked by
    ``(|dtokens| > tol, |dtokens| beyond tol, other file, line distance, |dtokens|, path, line)``
    with ``tol = max(2, ceil(0.2 * span tokens))``; a candidate whose deletion
    would break file syntax is skipped.  The exact size mismatch is recorded.
    """
    plans = {p: FilePlan(p, t) for p, t in files.items()}
    in_relevant = {(s.path, n) for s in relevant for n in range(s.start_line, s.end_line + 1)}
    candidates: list[tuple[str, int, int, str]] = []
    for path in sorted(files):
        plan = plans[path]
        for n in range(1, len(plan.fl) + 1):
            text = plan.fl.line(n)
            if (path, n) in in_relevant or not tokenize(text):
                continue
            if any(nm.mentioned_in(text) for nm in excluded_names):
                continue
            if plan.fmt in ("json", "expression") and bracket_delta(text) != 0:
                continue
            candidates.append((path, n, count_tokens(text), text))
    used: set[tuple[str, int]] = set()
    pairs: list[dict] = []
    for r in relevant:
        fl = plans[r.path].fl
        r_text = fl.span_text(r.start_line, r.end_line)
        r_tok = count_tokens(r_text)
        tol = max(2, math.ceil(0.2 * r_tok))

        def rank(c: tuple[str, int, int, str]) -> tuple:
            d = abs(c[2] - r_tok)
            same = c[0] == r.path
            return (d > tol, d - tol if d > tol else 0, 0 if same else 1, abs(c[1] - r.start_line) if same else 0, d,
                    c[0], c[1])

        chosen = None
        for c in sorted((c for c in candidates if (c[0], c[1]) not in used), key=rank):
            plans[c[0]].delete(c[1], c[1])
            _, _, check = plans[c[0]].finalize()
            if check["valid_after"]:
                chosen = c
                break
            plans[c[0]].undo_delete(c[1], c[1])
        if chosen is None:
            pairs.append({"relevant": {"path": r.path, "start_line": r.start_line, "end_line": r.end_line,
                                       "tokens": r_tok, "bytes": len(r_text.encode("utf-8"))},
                          "irrelevant": None})
            continue
        used.add((chosen[0], chosen[1]))
        pairs.append(
            {
                "relevant": {"path": r.path, "start_line": r.start_line, "end_line": r.end_line, "tokens": r_tok,
                             "bytes": len(r_text.encode("utf-8"))},
                "irrelevant": {"path": chosen[0], "start_line": chosen[1], "end_line": chosen[1],
                               "tokens": chosen[2], "bytes": len(chosen[3].encode("utf-8")), "text": chosen[3]},
                "token_mismatch": chosen[2] - r_tok,
                "tolerance_tokens": tol,
                "within_tolerance": abs(chosen[2] - r_tok) <= tol,
                "byte_mismatch": len(chosen[3].encode("utf-8")) - len(r_text.encode("utf-8")),
                "same_file": chosen[0] == r.path,
                "line_distance": abs(chosen[1] - r.start_line) if chosen[0] == r.path else None,
            }
        )
    matched = [p for p in pairs if p["irrelevant"] is not None]
    rel_tok = sum(p["relevant"]["tokens"] for p in pairs)
    rel_bytes = sum(p["relevant"]["bytes"] for p in pairs)
    irr_tok = sum(p["irrelevant"]["tokens"] for p in matched)
    irr_bytes = sum(p["irrelevant"]["bytes"] for p in matched)
    control = {
        "edit_kind": "delete",
        "pairs": pairs,
        "relevant_spans": len(pairs),
        "matched_spans": len(matched),
        "relevant_tokens": rel_tok,
        "irrelevant_tokens": irr_tok,
        "token_mismatch": irr_tok - rel_tok,
        "relevant_bytes": rel_bytes,
        "irrelevant_bytes": irr_bytes,
        "byte_mismatch": irr_bytes - rel_bytes,
        # 'complete' only when every relevant span has a control within its size
        # tolerance; a control outside tolerance is a size mismatch (partial scope).
        "match": ("complete" if all(p["within_tolerance"] for p in matched) else "size_mismatch")
        if pairs and len(matched) == len(pairs) else ("count_mismatch" if matched else "none"),
    }
    if not matched:
        return VariantBuild("irrelevant_edit", "unavailable", None, [], [],
                            reason="no unrelated line could be deleted with valid syntax", extra={"control": control})
    v = _finish_variant("irrelevant_edit", files, plans, limits, extra={"control": control})
    return v
