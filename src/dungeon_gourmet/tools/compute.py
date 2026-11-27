"""compute: evaluate one expression in a small calculator language.

``compute(expression, bindings_json)`` evaluates a single expression and
returns ``result: <value>`` or ``error: <message>``.  Nothing is kept between
calls: every name used in an expression must be supplied in ``bindings_json``
of the same call.

Values
    Integers, floats, strings, ``True``, ``False``, ``None``, lists ``[a, b]``,
    tuples ``(a, b)`` and dicts ``{key: value}``.  Dict keys are strings,
    numbers, Booleans, ``None`` or tuples of these.

Operators (Python semantics)
    Unary ``+``, ``-``, ``not``.  Arithmetic ``+ - * / // % **`` on numbers.
    ``+`` also joins two strings, two lists or two tuples; ``*`` repeats a
    string, list or tuple by an integer.  Comparisons ``== != < <= > >= in``
    ``not in``, which can be chained (``0 <= x < 10``).  ``and`` / ``or``.
    Conditional ``a if condition else b``.  Indexing ``x[i]`` and slicing
    ``x[a:b:c]`` on lists, tuples and strings; ``d[key]`` on dicts.

Comprehensions
    ``[expr for name in iterable if condition]`` with exactly one ``for``
    clause and any number of ``if`` clauses.  The target can be a name or a
    tuple of names (``for a, b in pairs``).  ``(expr for ...)`` is evaluated the
    same way and gives a list.  Iterating a dict gives its keys in order.

Functions
    ``abs(x)``; ``all(xs)``; ``any(xs)``; ``bool(x)``; ``float(x)`` (number or
    decimal string); ``int(x)`` (number, truncated toward zero, or a string of
    digits with an optional sign); ``len(x)``; ``max(xs)`` or ``max(a, b, ...)``;
    ``min(xs)`` or ``min(a, b, ...)``; ``range(stop)``, ``range(start, stop)``,
    ``range(start, stop, step)`` (gives a list); ``round(x)``, ``round(x, ndigits)``;
    ``sorted(xs)``, ``sorted(xs, reverse=True)``; ``str(x)`` (number, Boolean,
    ``None`` or string); ``sum(xs)``, ``sum(xs, start)`` (numbers, added left to
    right).

Bindings
    ``bindings_json`` is a JSON object whose keys are identifiers, for example
    ``{"a": 3, "rows": [[1, 2], [3, 4]]}``.  JSON ``null``/``true``/``false``
    become ``None``/``True``/``False``.  ``null`` or an empty string means no
    bindings.  Keys cannot be Python keywords or function names and cannot start
    with ``__``.

Not available
    Attribute access (``x.y``), assignment (including ``:=``), ``lambda``,
    f-strings, sets, dict comprehensions, starred arguments, ``is``, bitwise
    operators, imports, statements, and functions not listed above.

Limits
    Expression: at most 4000 characters, 500 syntax nodes and nesting depth
    100.  Bindings: at most 20000 characters and nesting depth 20.  Strings,
    lists, tuples and dicts: at most 10000 characters or elements.  Integers:
    at most 10**100 in absolute value.  Floats must stay finite.  Operations:
    at most 10000 by default, where every evaluated sub-expression, every
    comprehension step, and every element created, copied or scanned by an
    operator or function counts as one operation.  Exceeding a limit gives an
    error.

Output
    ``result: `` followed by the value in JSON-like form: ``null``, ``true``,
    ``false``, integers, floats in shortest round-trip form (``0.1``, ``1e+100``),
    double-quoted strings, lists and tuples as ``[...]``, dicts as ``{...}`` with
    keys in sorted order (string keys quoted).  Long output is cut to the
    result budget and ends with ``[output truncated]``.
"""

# Research rules implemented by this module (plan 5.2, 11 M2), kept out of the
# docstring above because that docstring is the neutral tool documentation:
# * an allowlisted AST is checked statically and walked by this interpreter;
#   Python eval/exec/compile are never used;
# * no interpreter state survives a call (all state lives in a per-call
#   ``_Interpreter``; bindings are re-parsed from JSON every call);
# * AST size, nesting, collection sizes, integer growth (checked before
#   computing ``**`` and repetition), operations and output length are bounded;
# * results are deterministic: no sets (hash-order), ``sum`` is a left fold
#   (independent of CPython's float-summation algorithm), dict output is
#   sorted, and error messages are this module's own fixed strings rather
#   than Python exception text.

from __future__ import annotations

import ast
import json
import keyword
import math
import re
import warnings
from collections.abc import Callable
from typing import Any

from ..memory.base import PublicToolResult
from ..tokens import TRUNCATION_MARKER, get_encoding, truncate_to_tokens

__all__ = [
    "evaluate",
    "ComputeError",
    "render_value",
    "TOOL_NAME",
    "TOOL_DOCUMENTATION",
    "FUNCTIONS",
    "MAX_EXPRESSION_CHARS",
    "MAX_AST_NODES",
    "MAX_NESTING_DEPTH",
    "MAX_COLLECTION_SIZE",
    "MAX_INT_MAGNITUDE",
    "MAX_BINDINGS_CHARS",
    "MAX_BINDINGS_DEPTH",
    "DEFAULT_MAX_OPERATIONS",
    "DEFAULT_RESULT_TOKEN_BUDGET",
]

TOOL_NAME = "compute"
TOOL_DOCUMENTATION: str = __doc__ or ""

MAX_EXPRESSION_CHARS = 4000
MAX_AST_NODES = 500
MAX_NESTING_DEPTH = 100
MAX_COLLECTION_SIZE = 10_000
MAX_INT_MAGNITUDE = 10**100
MAX_BINDINGS_CHARS = 20_000
MAX_BINDINGS_DEPTH = 20
DEFAULT_MAX_OPERATIONS = 10_000
DEFAULT_RESULT_TOKEN_BUDGET = 512

FUNCTIONS: tuple[str, ...] = (
    "abs", "all", "any", "bool", "float", "int", "len", "max", "min",
    "range", "round", "sorted", "str", "sum",
)
_FUNCTION_SET = frozenset(FUNCTIONS)

_INT_MAX_BITS = MAX_INT_MAGNITUDE.bit_length()  # 333
_INT_MAX_DIGITS = len(str(MAX_INT_MAGNITUDE))  # 101
_MAX_TOKEN_CHARS = 128  # longest o200k_base token is 128 bytes (>= its characters)

_INT_STR_RE = re.compile(r"\s*[+-]?[0-9]+\s*", re.ASCII)
_FLOAT_STR_RE = re.compile(r"\s*[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\s*", re.ASCII)

_BINOP_SYMBOL: dict[type, str] = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.FloorDiv: "//",
    ast.Mod: "%", ast.Pow: "**",
}
_CMP_SYMBOL: dict[type, str] = {
    ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
    ast.In: "in", ast.NotIn: "not in",
}
_REJECTED_NODES: dict[type, str] = {
    ast.Attribute: "attribute access is not supported",
    ast.Lambda: "lambda expressions are not supported",
    ast.NamedExpr: "assignment expressions (:=) are not supported",
    ast.Starred: "starred expressions are not supported",
    ast.JoinedStr: "f-strings are not supported",
    ast.FormattedValue: "f-strings are not supported",
    ast.Set: "sets are not supported",
    ast.SetComp: "sets are not supported",
    ast.DictComp: "dict comprehensions are not supported",
    ast.Await: "await is not supported",
    ast.Yield: "yield is not supported",
    ast.YieldFrom: "yield is not supported",
}
_UNSUPPORTED_OPERATOR = {
    ast.MatMult: "@", ast.LShift: "<<", ast.RShift: ">>", ast.BitOr: "|", ast.BitXor: "^",
    ast.BitAnd: "&", ast.Invert: "~", ast.Is: "is", ast.IsNot: "is not",
}


class ComputeError(Exception):
    """A rejected or failed evaluation; ``message`` is the fixed public text."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


def _type_name(v: Any) -> str:
    if v is None:
        return "None"
    return {bool: "bool", int: "int", float: "float", str: "str", list: "list", tuple: "tuple", dict: "dict"}.get(
        type(v), "value"
    )


def _is_num(v: Any) -> bool:
    return type(v) in (int, float, bool)


def _is_int(v: Any) -> bool:
    return type(v) in (int, bool)


def _hashable(v: Any) -> bool:
    if v is None or type(v) in (str, int, float, bool):
        return True
    if type(v) is tuple:
        return all(_hashable(x) for x in v)
    return False


# ------------------------------------------------------------------ static check


def _check_syntax(tree: ast.Expression) -> int:
    """Reject every node outside the allowlist; return the counted node total.

    Counted nodes are expressions, comprehension clauses and keywords (context
    and operator marker objects are not counted).  Iterative, so a deep tree
    cannot exhaust the Python stack here.
    """
    count = 0
    stack: list[tuple[ast.AST, int, str]] = [(tree.body, 1, "value")]
    while stack:
        node, depth, role = stack.pop()
        if depth > MAX_NESTING_DEPTH:
            raise ComputeError("limit", f"expression is nested too deeply (more than {MAX_NESTING_DEPTH} levels)")
        count += 1
        if count > MAX_AST_NODES:
            raise ComputeError("limit", f"expression has more than {MAX_AST_NODES} syntax nodes")
        t = type(node)
        if t in _REJECTED_NODES:
            raise ComputeError("syntax", _REJECTED_NODES[t])
        children: list[tuple[ast.AST, str]] = []
        if t is ast.Constant:
            v = node.value  # type: ignore[attr-defined]
            if v is not None and type(v) not in (int, float, str, bool):
                raise ComputeError("syntax", f"literals of type {type(v).__name__} are not supported")
            if type(v) is int and abs(v) > MAX_INT_MAGNITUDE:
                raise ComputeError("limit", "integer exceeds 10**100 in absolute value")
            if type(v) is float and not math.isfinite(v):
                raise ComputeError("limit", "float literal is not finite")
        elif t is ast.Name:
            name = node.id  # type: ignore[attr-defined]
            if name.startswith("__"):
                raise ComputeError("syntax", "names starting with '__' are not supported")
            if role == "target" and name in _FUNCTION_SET:
                raise ComputeError("syntax", f"'{name}' is a function name and cannot be used as a variable")
            if role != "target" and name in _FUNCTION_SET:
                raise ComputeError("syntax", f"'{name}' is a function and can only be called")
        elif t in (ast.List, ast.Tuple):
            if role == "target":
                children += [(e, "target") for e in node.elts]  # type: ignore[attr-defined]
            else:
                children += [(e, "value") for e in node.elts]  # type: ignore[attr-defined]
        elif t is ast.Dict:
            for k, v in zip(node.keys, node.values):  # type: ignore[attr-defined]
                if k is None:
                    raise ComputeError("syntax", "dict unpacking (**) is not supported")
                children += [(k, "value"), (v, "value")]
        elif t is ast.UnaryOp:
            op = type(node.op)  # type: ignore[attr-defined]
            if op not in (ast.UAdd, ast.USub, ast.Not):
                raise ComputeError("syntax", f"operator '{_UNSUPPORTED_OPERATOR.get(op, '?')}' is not supported")
            children.append((node.operand, "value"))  # type: ignore[attr-defined]
        elif t is ast.BinOp:
            op = type(node.op)  # type: ignore[attr-defined]
            if op not in _BINOP_SYMBOL:
                raise ComputeError("syntax", f"operator '{_UNSUPPORTED_OPERATOR.get(op, '?')}' is not supported")
            children += [(node.left, "value"), (node.right, "value")]  # type: ignore[attr-defined]
        elif t is ast.BoolOp:
            children += [(v, "value") for v in node.values]  # type: ignore[attr-defined]
        elif t is ast.Compare:
            for op in node.ops:  # type: ignore[attr-defined]
                if type(op) not in _CMP_SYMBOL:
                    sym = _UNSUPPORTED_OPERATOR.get(type(op), "?")
                    raise ComputeError("syntax", f"comparison '{sym}' is not supported; use == or !=")
            children.append((node.left, "value"))  # type: ignore[attr-defined]
            children += [(c, "value") for c in node.comparators]  # type: ignore[attr-defined]
        elif t is ast.IfExp:
            children += [(node.test, "value"), (node.body, "value"), (node.orelse, "value")]  # type: ignore[attr-defined]
        elif t is ast.Subscript:
            children += [(node.value, "value"), (node.slice, "slice")]  # type: ignore[attr-defined]
        elif t is ast.Slice:
            if role != "slice":
                raise ComputeError("syntax", "slices can only be used directly inside [...]")
            for part in (node.lower, node.upper, node.step):  # type: ignore[attr-defined]
                if part is not None:
                    children.append((part, "value"))
        elif t is ast.Call:
            func = node.func  # type: ignore[attr-defined]
            if type(func) is not ast.Name:
                if type(func) is ast.Attribute:
                    raise ComputeError("syntax", "attribute access is not supported")
                raise ComputeError("syntax", "only the listed functions can be called")
            if func.id not in _FUNCTION_SET:
                raise ComputeError("syntax", f"unknown function '{func.id}'")
            for kw in node.keywords:  # type: ignore[attr-defined]
                if kw.arg is None:
                    raise ComputeError("syntax", "keyword unpacking (**) is not supported")
                if not (func.id == "sorted" and kw.arg == "reverse"):
                    raise ComputeError("syntax", f"{func.id}() does not accept the keyword argument '{kw.arg}'")
                count += 1
                children.append((kw.value, "value"))
            children += [(a, "value") for a in node.args]  # type: ignore[attr-defined]
        elif t in (ast.ListComp, ast.GeneratorExp):
            gens = node.generators  # type: ignore[attr-defined]
            if len(gens) != 1:
                raise ComputeError("syntax", "comprehensions must have exactly one 'for' clause")
            gen = gens[0]
            if gen.is_async:
                raise ComputeError("syntax", "async comprehensions are not supported")
            if type(gen.target) not in (ast.Name, ast.Tuple, ast.List):
                raise ComputeError("syntax", "comprehension targets must be names or tuples of names")
            count += 1  # the comprehension clause
            children += [(node.elt, "value"), (gen.target, "target"), (gen.iter, "value")]  # type: ignore[attr-defined]
            children += [(c, "value") for c in gen.ifs]
        else:
            raise ComputeError("syntax", f"unsupported syntax: {t.__name__}")
        if role == "target" and t not in (ast.Name, ast.Tuple, ast.List):
            raise ComputeError("syntax", "comprehension targets must be names or tuples of names")
        for child, child_role in reversed(children):
            stack.append((child, depth + 1, child_role))
    if count > MAX_AST_NODES:
        raise ComputeError("limit", f"expression has more than {MAX_AST_NODES} syntax nodes")
    return count


# ----------------------------------------------------------------------- bindings


class _JsonLimit(Exception):
    pass


def _json_int(s: str) -> int:
    digits = s.lstrip("-")
    if len(digits) > _INT_MAX_DIGITS:
        raise _JsonLimit()
    return int(s)


def _json_constant(s: str) -> Any:
    raise _JsonLimit()


def _check_binding_value(v: Any, depth: int) -> None:
    if depth > MAX_BINDINGS_DEPTH:
        raise ComputeError("bindings", f"bindings are nested too deeply (more than {MAX_BINDINGS_DEPTH} levels)")
    if v is None or type(v) is bool:
        return
    if type(v) is int:
        if abs(v) > MAX_INT_MAGNITUDE:
            raise ComputeError("bindings", "bindings contain an integer exceeding 10**100 in absolute value")
        return
    if type(v) is float:
        if not math.isfinite(v):
            raise ComputeError("bindings", "bindings contain a number that is not finite")
        return
    if type(v) is str:
        if len(v) > MAX_COLLECTION_SIZE:
            raise ComputeError("bindings", f"bindings contain a string longer than {MAX_COLLECTION_SIZE} characters")
        return
    if type(v) is list:
        if len(v) > MAX_COLLECTION_SIZE:
            raise ComputeError("bindings", f"bindings contain a list with more than {MAX_COLLECTION_SIZE} elements")
        for x in v:
            _check_binding_value(x, depth + 1)
        return
    if type(v) is dict:
        if len(v) > MAX_COLLECTION_SIZE:
            raise ComputeError("bindings", f"bindings contain an object with more than {MAX_COLLECTION_SIZE} keys")
        for k, x in v.items():
            _check_binding_value(k, depth + 1)
            _check_binding_value(x, depth + 1)
        return
    raise ComputeError("bindings", "bindings contain an unsupported value")  # pragma: no cover - json types only


def _parse_bindings(bindings_json: Any) -> dict[str, Any]:
    """Parse the per-call bindings; nothing else can bind a name."""
    if bindings_json is None:
        return {}
    if not isinstance(bindings_json, str):
        raise ComputeError("bindings", "bindings_json must be a string containing a JSON object")
    if len(bindings_json) > MAX_BINDINGS_CHARS:
        raise ComputeError("bindings", f"bindings_json is longer than {MAX_BINDINGS_CHARS} characters")
    if bindings_json.strip() == "":
        return {}
    try:
        data = json.loads(bindings_json, parse_int=_json_int, parse_constant=_json_constant)
    except _JsonLimit:
        raise ComputeError("bindings", "bindings contain a number that is too large or not finite") from None
    except RecursionError:
        raise ComputeError(
            "bindings", f"bindings are nested too deeply (more than {MAX_BINDINGS_DEPTH} levels)"
        ) from None
    except ValueError:
        raise ComputeError("bindings", "bindings_json is not valid JSON") from None
    if not isinstance(data, dict):
        raise ComputeError("bindings", "bindings_json must be a JSON object")
    for key in data:
        if not key.isidentifier() or not key.isascii():
            raise ComputeError("bindings", "binding names must be identifiers made of ASCII letters, digits and '_'")
        if keyword.iskeyword(key):
            raise ComputeError("bindings", f"binding name '{key}' is a keyword")
        if key.startswith("__"):
            raise ComputeError("bindings", "binding names cannot start with '__'")
        if key in _FUNCTION_SET:
            raise ComputeError("bindings", f"binding name '{key}' is a function name")
        _check_binding_value(data[key], 1)
    return data


# -------------------------------------------------------------------- interpreter


class _Interpreter:
    """Per-call evaluator; discarded after the call (no state survives)."""

    def __init__(self, bindings: dict[str, Any], max_operations: int) -> None:
        self.bindings = bindings
        self.max_operations = max_operations
        self.ops = 0
        self._dispatch: dict[type, Callable[[Any, dict[str, Any]], Any]] = {
            ast.Constant: self._constant,
            ast.Name: self._name,
            ast.List: self._list,
            ast.Tuple: self._tuple,
            ast.Dict: self._dict,
            ast.UnaryOp: self._unary,
            ast.BinOp: self._binop,
            ast.BoolOp: self._boolop,
            ast.Compare: self._compare,
            ast.IfExp: self._ifexp,
            ast.Subscript: self._subscript,
            ast.Call: self._call,
            ast.ListComp: self._comprehension,
            ast.GeneratorExp: self._comprehension,
        }
        # Explicit allowlist table (no name-based attribute lookup).
        self._functions: dict[str, Callable[[list[Any], dict[str, Any]], Any]] = {
            "abs": self._fn_abs, "all": self._fn_all, "any": self._fn_any, "bool": self._fn_bool,
            "float": self._fn_float, "int": self._fn_int, "len": self._fn_len, "max": self._fn_max,
            "min": self._fn_min, "range": self._fn_range, "round": self._fn_round,
            "sorted": self._fn_sorted, "str": self._fn_str, "sum": self._fn_sum,
        }
        assert set(self._functions) == _FUNCTION_SET

    # ------------------------------------------------------------ accounting

    def charge(self, n: int) -> None:
        self.ops += n
        if self.ops > self.max_operations:
            raise ComputeError("limit", f"operation limit exceeded (more than {self.max_operations} operations)")

    def eval(self, node: ast.AST, env: dict[str, Any]) -> Any:
        self.charge(1)
        handler = self._dispatch.get(type(node))
        if handler is None:  # pragma: no cover - excluded by _check_syntax
            raise ComputeError("syntax", f"unsupported syntax: {type(node).__name__}")
        return handler(node, env)

    @staticmethod
    def check(v: Any) -> Any:
        t = type(v)
        if t is int:
            if abs(v) > MAX_INT_MAGNITUDE:
                raise ComputeError("limit", "integer result exceeds 10**100 in absolute value")
        elif t is float:
            if not math.isfinite(v):
                raise ComputeError("limit", "numeric overflow: float result is not finite")
        elif t is str:
            if len(v) > MAX_COLLECTION_SIZE:
                raise ComputeError("limit", f"string result is longer than {MAX_COLLECTION_SIZE} characters")
        elif t in (list, tuple, dict):
            if len(v) > MAX_COLLECTION_SIZE:
                raise ComputeError("limit", f"{_type_name(v)} result has more than {MAX_COLLECTION_SIZE} elements")
        elif t is complex:
            raise ComputeError("math", "result is not a real number")
        return v

    def _size_guard(self, n: int, what: str) -> None:
        if n > MAX_COLLECTION_SIZE:
            unit = "characters" if what == "string" else "elements"
            raise ComputeError("limit", f"{what} result would have more than {MAX_COLLECTION_SIZE} {unit}")

    # ------------------------------------------------------------ leaves

    def _constant(self, node: ast.Constant, env: dict[str, Any]) -> Any:
        return node.value

    def _name(self, node: ast.Name, env: dict[str, Any]) -> Any:
        if node.id in env:
            return env[node.id]
        if node.id in self.bindings:
            return self.bindings[node.id]
        raise ComputeError("name", f"unknown name '{node.id}'")

    def _list(self, node: ast.List, env: dict[str, Any]) -> list[Any]:
        return self.check([self.eval(e, env) for e in node.elts])

    def _tuple(self, node: ast.Tuple, env: dict[str, Any]) -> tuple[Any, ...]:
        return self.check(tuple(self.eval(e, env) for e in node.elts))

    def _dict(self, node: ast.Dict, env: dict[str, Any]) -> dict[Any, Any]:
        out: dict[Any, Any] = {}
        for k_node, v_node in zip(node.keys, node.values):
            k = self.eval(k_node, env)  # type: ignore[arg-type]
            if not _hashable(k):
                raise ComputeError("type", f"a value of type {_type_name(k)} cannot be a dict key")
            out[k] = self.eval(v_node, env)
        return self.check(out)

    # ------------------------------------------------------------ operators

    def _unary(self, node: ast.UnaryOp, env: dict[str, Any]) -> Any:
        v = self.eval(node.operand, env)
        if type(node.op) is ast.Not:
            return not v
        if not _is_num(v):
            sym = "-" if type(node.op) is ast.USub else "+"
            raise ComputeError("type", f"unary '{sym}' requires a number, not {_type_name(v)}")
        return self.check(-v if type(node.op) is ast.USub else +v)

    def _binop(self, node: ast.BinOp, env: dict[str, Any]) -> Any:
        a = self.eval(node.left, env)
        b = self.eval(node.right, env)
        return self.apply_binop(type(node.op), a, b)

    def apply_binop(self, op: type, a: Any, b: Any) -> Any:
        sym = _BINOP_SYMBOL[op]

        def type_error() -> ComputeError:
            return ComputeError("type", f"unsupported operand types for {sym}: {_type_name(a)} and {_type_name(b)}")

        if op is ast.Add:
            if _is_num(a) and _is_num(b):
                return self._arith(lambda: a + b)
            if type(a) is type(b) and type(a) in (str, list, tuple):
                n = len(a) + len(b)
                self._size_guard(n, _type_name(a) if type(a) is not str else "string")
                self.charge(n)
                return a + b
            raise type_error()
        if op is ast.Mult:
            if _is_num(a) and _is_num(b):
                return self._arith(lambda: a * b)
            seq, times = (a, b) if type(a) in (str, list, tuple) else (b, a)
            if type(seq) in (str, list, tuple) and _is_int(times):
                n = len(seq) * max(int(times), 0)
                self._size_guard(n, _type_name(seq) if type(seq) is not str else "string")
                self.charge(n)
                return seq * int(times)
            raise type_error()
        if not (_is_num(a) and _is_num(b)):
            raise type_error()
        if op is ast.Sub:
            return self._arith(lambda: a - b)
        if op in (ast.Div, ast.FloorDiv, ast.Mod):
            if b == 0:
                raise ComputeError("math", "division by zero")
            if op is ast.Div:
                return self._arith(lambda: a / b)
            if op is ast.FloorDiv:
                return self._arith(lambda: a // b)
            return self._arith(lambda: a % b)
        # op is ast.Pow
        if _is_int(a) and _is_int(b):
            ia, ib = int(a), int(b)
            if ib < 0:
                if ia == 0:
                    raise ComputeError("math", "division by zero")
                return self._arith(lambda: float(ia) ** ib)
            if abs(ia) >= 2 and ib * (abs(ia).bit_length() - 1) > _INT_MAX_BITS:
                raise ComputeError("limit", "integer result exceeds 10**100 in absolute value")
            if abs(ia) <= 1:
                # 0, 1 or -1 raised to any power: no growth.
                return 1 if ib == 0 else (ia if ia != -1 else (1 if ib % 2 == 0 else -1))
            return self._arith(lambda: ia**ib)
        if a == 0 and b < 0:
            raise ComputeError("math", "division by zero")
        return self._arith(lambda: a**b)

    def _arith(self, fn: Callable[[], Any]) -> Any:
        try:
            r = fn()
        except OverflowError:
            raise ComputeError("limit", "numeric overflow: result is too large") from None
        except ZeroDivisionError:
            raise ComputeError("math", "division by zero") from None
        return self.check(r)

    def _boolop(self, node: ast.BoolOp, env: dict[str, Any]) -> Any:
        is_and = type(node.op) is ast.And
        v: Any = None
        for value_node in node.values:
            v = self.eval(value_node, env)
            if is_and and not v:
                return v
            if not is_and and v:
                return v
        return v

    def _compare(self, node: ast.Compare, env: dict[str, Any]) -> bool:
        left = self.eval(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = self.eval(comp, env)
            if not self.apply_compare(type(op), left, right):
                return False
            left = right
        return True

    def apply_compare(self, op: type, a: Any, b: Any) -> bool:
        sym = _CMP_SYMBOL[op]
        if op in (ast.Eq, ast.NotEq):
            if type(a) in (str, list, tuple, dict) and type(b) in (str, list, tuple, dict):
                self.charge(min(len(a), len(b)))
            return (a == b) if op is ast.Eq else (a != b)
        if op in (ast.In, ast.NotIn):
            if type(b) is str:
                if type(a) is not str:
                    raise ComputeError("type", f"'{sym}' with a string on the right requires a string on the left")
                self.charge(len(b))
                found = a in b
            elif type(b) in (list, tuple):
                self.charge(len(b))
                found = a in b
            elif type(b) is dict:
                if not _hashable(a):
                    raise ComputeError("type", f"a value of type {_type_name(a)} cannot be a dict key")
                found = a in b
            else:
                raise ComputeError("type", f"'{sym}' requires a string, list, tuple or dict on the right, not {_type_name(b)}")
            return found if op is ast.In else not found
        ok_types = (_is_num(a) and _is_num(b)) or (type(a) is type(b) and type(a) in (str, list, tuple))
        if not ok_types:
            raise ComputeError("type", f"cannot compare {_type_name(a)} and {_type_name(b)} with '{sym}'")
        if type(a) in (str, list, tuple):
            self.charge(min(len(a), len(b)))
        try:
            if op is ast.Lt:
                return a < b
            if op is ast.LtE:
                return a <= b
            if op is ast.Gt:
                return a > b
            return a >= b
        except TypeError:
            raise ComputeError("type", f"cannot compare {_type_name(a)} and {_type_name(b)} with '{sym}'") from None

    def _ifexp(self, node: ast.IfExp, env: dict[str, Any]) -> Any:
        return self.eval(node.body, env) if self.eval(node.test, env) else self.eval(node.orelse, env)

    def _subscript(self, node: ast.Subscript, env: dict[str, Any]) -> Any:
        container = self.eval(node.value, env)
        if type(node.slice) is ast.Slice:
            if type(container) not in (list, tuple, str):
                raise ComputeError("type", f"a value of type {_type_name(container)} cannot be sliced")
            parts = []
            for part in (node.slice.lower, node.slice.upper, node.slice.step):
                if part is None:
                    parts.append(None)
                    continue
                pv = self.eval(part, env)
                if pv is not None and not _is_int(pv):
                    raise ComputeError("type", "slice bounds must be integers or None")
                parts.append(None if pv is None else int(pv))
            if parts[2] == 0:
                raise ComputeError("math", "slice step cannot be zero")
            result = container[slice(parts[0], parts[1], parts[2])]
            self.charge(len(result))
            return result
        key = self.eval(node.slice, env)
        if type(container) in (list, tuple, str):
            if not _is_int(key):
                raise ComputeError("type", f"{_type_name(container)} indices must be integers, not {_type_name(key)}")
            try:
                return container[int(key)]
            except (IndexError, OverflowError):
                raise ComputeError("index", "index out of range") from None
        if type(container) is dict:
            if not _hashable(key):
                raise ComputeError("type", f"a value of type {_type_name(key)} cannot be a dict key")
            if key not in container:
                shown = render_value(key, 120)
                raise ComputeError("index", f"key not found: {shown}")
            return container[key]
        raise ComputeError("type", f"a value of type {_type_name(container)} cannot be indexed")

    # ------------------------------------------------------------ comprehensions

    def _iter_items(self, v: Any) -> list[Any]:
        if type(v) in (list, tuple, str):
            return list(v)
        if type(v) is dict:
            return list(v.keys())
        raise ComputeError("type", f"a value of type {_type_name(v)} is not iterable")

    def _bind(self, target: ast.AST, value: Any, env: dict[str, Any]) -> None:
        if type(target) is ast.Name:
            env[target.id] = value  # type: ignore[attr-defined]
            return
        elts = target.elts  # type: ignore[attr-defined]
        if type(value) not in (list, tuple) or len(value) != len(elts):
            raise ComputeError("type", f"cannot unpack a value of type {_type_name(value)} into {len(elts)} names")
        for t, v in zip(elts, value):
            self._bind(t, v, env)

    def _comprehension(self, node: ast.ListComp | ast.GeneratorExp, env: dict[str, Any]) -> list[Any]:
        gen = node.generators[0]
        items = self._iter_items(self.eval(gen.iter, env))
        out: list[Any] = []
        for item in items:
            self.charge(1)
            local = dict(env)
            self._bind(gen.target, item, local)
            if all(self.eval(cond, local) for cond in gen.ifs):
                out.append(self.eval(node.elt, local))
                if len(out) > MAX_COLLECTION_SIZE:
                    raise ComputeError("limit", f"list result has more than {MAX_COLLECTION_SIZE} elements")
        return out

    # ------------------------------------------------------------ functions

    def _call(self, node: ast.Call, env: dict[str, Any]) -> Any:
        name = node.func.id  # type: ignore[attr-defined]
        args = [self.eval(a, env) for a in node.args]
        kwargs = {kw.arg: self.eval(kw.value, env) for kw in node.keywords}
        return self.check(self._functions[name](args, kwargs))

    @staticmethod
    def _arity(name: str, args: list[Any], lo: int, hi: int) -> None:
        if not lo <= len(args) <= hi:
            if lo == hi:
                want = f"exactly {lo} argument" + ("" if lo == 1 else "s")
            else:
                want = f"{lo} to {hi} arguments"
            raise ComputeError("call", f"{name}() takes {want}")

    def _iterable_arg(self, name: str, v: Any) -> list[Any]:
        if type(v) not in (list, tuple, str, dict):
            raise ComputeError("type", f"{name}() requires a list, tuple, string or dict, not {_type_name(v)}")
        items = self._iter_items(v)
        self.charge(len(items))
        return items

    def _fn_abs(self, args: list[Any], kw: dict[str, Any]) -> Any:
        self._arity("abs", args, 1, 1)
        if not _is_num(args[0]):
            raise ComputeError("type", f"abs() requires a number, not {_type_name(args[0])}")
        return abs(args[0])

    def _fn_len(self, args: list[Any], kw: dict[str, Any]) -> int:
        self._arity("len", args, 1, 1)
        if type(args[0]) not in (list, tuple, str, dict):
            raise ComputeError("type", f"len() requires a list, tuple, string or dict, not {_type_name(args[0])}")
        return len(args[0])

    def _minmax(self, name: str, args: list[Any]) -> Any:
        if not args:
            raise ComputeError("call", f"{name}() takes at least 1 argument")
        items = self._iterable_arg(name, args[0]) if len(args) == 1 else list(args)
        if len(args) > 1:
            self.charge(len(items))
        if not items:
            raise ComputeError("math", f"{name}() of an empty sequence")
        try:
            return min(items) if name == "min" else max(items)
        except TypeError:
            raise ComputeError("type", f"{name}() cannot order values of these types") from None

    def _fn_min(self, args: list[Any], kw: dict[str, Any]) -> Any:
        return self._minmax("min", args)

    def _fn_max(self, args: list[Any], kw: dict[str, Any]) -> Any:
        return self._minmax("max", args)

    def _fn_sum(self, args: list[Any], kw: dict[str, Any]) -> Any:
        self._arity("sum", args, 1, 2)
        items = self._iterable_arg("sum", args[0])
        acc = args[1] if len(args) == 2 else 0
        if not _is_num(acc):
            raise ComputeError("type", "sum() can only add numbers")
        for x in items:
            if not _is_num(x):
                raise ComputeError("type", "sum() can only add numbers")
            acc = self.apply_binop(ast.Add, acc, x)
        return acc

    def _fn_round(self, args: list[Any], kw: dict[str, Any]) -> Any:
        self._arity("round", args, 1, 2)
        x = args[0]
        if not _is_num(x):
            raise ComputeError("type", f"round() requires a number, not {_type_name(x)}")
        if len(args) == 1 or args[1] is None:
            return self._arith(lambda: round(x))
        nd = args[1]
        if not _is_int(nd):
            raise ComputeError("type", "round() ndigits must be an integer")
        if _is_int(x) and int(nd) < -_INT_MAX_DIGITS:
            # CPython would build 10**(-ndigits); |x| <= 10**100 rounds to 0 here.
            return 0
        return self._arith(lambda: round(x, int(nd)))

    def _fn_sorted(self, args: list[Any], kw: dict[str, Any]) -> list[Any]:
        self._arity("sorted", args, 1, 1)
        reverse = kw.get("reverse", False)
        if type(reverse) is not bool:
            raise ComputeError("type", "sorted() reverse must be True or False")
        items = self._iterable_arg("sorted", args[0])
        try:
            return sorted(items, reverse=reverse)
        except TypeError:
            raise ComputeError("type", "sorted() cannot order values of these types") from None

    def _fn_any(self, args: list[Any], kw: dict[str, Any]) -> bool:
        self._arity("any", args, 1, 1)
        return any(self._iterable_arg("any", args[0]))

    def _fn_all(self, args: list[Any], kw: dict[str, Any]) -> bool:
        self._arity("all", args, 1, 1)
        return all(self._iterable_arg("all", args[0]))

    def _fn_bool(self, args: list[Any], kw: dict[str, Any]) -> bool:
        self._arity("bool", args, 1, 1)
        return bool(args[0])

    def _fn_int(self, args: list[Any], kw: dict[str, Any]) -> int:
        self._arity("int", args, 1, 1)
        x = args[0]
        if _is_num(x):
            return self._arith(lambda: int(x))
        if type(x) is str:
            self.charge(len(x))
            if not _INT_STR_RE.fullmatch(x):
                raise ComputeError("value", "int() requires a string of digits with an optional sign")
            digits = x.strip().lstrip("+-")
            if len(digits.lstrip("0")) > _INT_MAX_DIGITS:
                raise ComputeError("limit", "integer exceeds 10**100 in absolute value")
            return int(x.strip())
        raise ComputeError("type", f"int() requires a number or a string, not {_type_name(x)}")

    def _fn_float(self, args: list[Any], kw: dict[str, Any]) -> float:
        self._arity("float", args, 1, 1)
        x = args[0]
        if _is_num(x):
            return self._arith(lambda: float(x))
        if type(x) is str:
            self.charge(len(x))
            if not _FLOAT_STR_RE.fullmatch(x):
                raise ComputeError("value", "float() requires a decimal number string such as '1.5' or '2e3'")
            return self._arith(lambda: float(x.strip()))
        raise ComputeError("type", f"float() requires a number or a string, not {_type_name(x)}")

    def _fn_str(self, args: list[Any], kw: dict[str, Any]) -> str:
        self._arity("str", args, 1, 1)
        x = args[0]
        if type(x) is str:
            return x
        if x is None or type(x) in (bool, int):
            return str(x)
        if type(x) is float:
            return repr(x)
        raise ComputeError("type", f"str() requires a number, Boolean, None or string, not {_type_name(x)}")

    def _fn_range(self, args: list[Any], kw: dict[str, Any]) -> list[int]:
        self._arity("range", args, 1, 3)
        if not all(_is_int(a) for a in args):
            raise ComputeError("type", "range() arguments must be integers")
        ints = [int(a) for a in args]
        if len(ints) == 3 and ints[2] == 0:
            raise ComputeError("math", "range() step cannot be zero")
        r = range(*ints)
        try:
            n = len(r)
        except OverflowError:
            n = MAX_COLLECTION_SIZE + 1
        if n > MAX_COLLECTION_SIZE:
            raise ComputeError("limit", f"range() would produce more than {MAX_COLLECTION_SIZE} values")
        if n and max(abs(r[0]), abs(r[-1])) > MAX_INT_MAGNITUDE:
            raise ComputeError("limit", "integer result exceeds 10**100 in absolute value")
        self.charge(n)
        return list(r)


# ---------------------------------------------------------------------- rendering


class _RenderCap(Exception):
    pass


def _key_order(k: Any) -> tuple[int, Any]:
    if type(k) is str:
        return (0, k)
    if k is None:
        return (1, 0)
    if type(k) is bool:
        return (2, int(k))
    if type(k) in (int, float):
        return (3, k)
    return (4, render_value(k, 10_000))


def render_value(v: Any, max_chars: int) -> str:
    """Canonical JSON-like rendering of a value, cut after ``max_chars`` characters.

    Matches ``json.dumps(v, sort_keys=True, ensure_ascii=False)`` for values
    with string dict keys; tuples render as lists; non-string keys render
    unquoted.  The cut is a plain prefix (no marker).
    """
    out: list[str] = []
    size = 0

    def emit(s: str) -> None:
        nonlocal size
        out.append(s)
        size += len(s)
        if size > max_chars:
            raise _RenderCap()

    def walk(x: Any) -> None:
        if x is None:
            emit("null")
        elif x is True:
            emit("true")
        elif x is False:
            emit("false")
        elif type(x) is int:
            emit(str(x))
        elif type(x) is float:
            emit(repr(x))
        elif type(x) is str:
            emit(json.dumps(x, ensure_ascii=False))
        elif type(x) in (list, tuple):
            emit("[")
            for i, e in enumerate(x):
                if i:
                    emit(", ")
                walk(e)
            emit("]")
        elif type(x) is dict:
            emit("{")
            for i, k in enumerate(sorted(x, key=_key_order)):
                if i:
                    emit(", ")
                if type(k) is str:
                    emit(json.dumps(k, ensure_ascii=False))
                else:
                    walk(k)
                emit(": ")
                walk(x[k])
            emit("}")
        else:  # pragma: no cover - interpreter never produces other types
            emit("null")

    try:
        walk(v)
    except _RenderCap:
        pass
    return "".join(out)[:max_chars]


def _cut_to_budget(text: str, budget: int, force: bool) -> tuple[str, bool]:
    """``truncate_to_tokens`` that can also force the marker (text pre-cut by characters)."""
    out, truncated = truncate_to_tokens(text, budget)
    if truncated or not force:
        return out, truncated
    enc = get_encoding()
    toks = enc.encode(text, disallowed_special=())
    keep = max(0, min(len(toks), budget - len(enc.encode(TRUNCATION_MARKER, disallowed_special=()))))
    return enc.decode(toks[:keep]).rstrip("�") + TRUNCATION_MARKER, True


# -------------------------------------------------------------------------- entry


def evaluate(
    expression: str,
    bindings_json: str | None = None,
    *,
    max_operations: int = DEFAULT_MAX_OPERATIONS,
    result_token_budget: int = DEFAULT_RESULT_TOKEN_BUDGET,
) -> PublicToolResult:
    """Evaluate one expression statelessly and return the public tool result.

    Research rule (plan 5.2): bounded, allowlisted interpretation with
    bindings supplied explicitly per call; no host Python execution; no
    state across calls.  ``text`` is deterministic for given arguments.
    ``meta`` (researcher-only) records operation count, node count, binding
    names, error kind and truncation.
    """
    if isinstance(max_operations, bool) or not isinstance(max_operations, int) or max_operations < 1:
        raise ValueError("max_operations must be a positive int")
    if isinstance(result_token_budget, bool) or not isinstance(result_token_budget, int) or result_token_budget < 16:
        raise ValueError("result_token_budget must be an int >= 16")

    meta: dict[str, Any] = {
        "op": "compute",
        "expression_chars": len(expression) if isinstance(expression, str) else None,
        "bindings_chars": len(bindings_json) if isinstance(bindings_json, str) else None,
        "max_operations": max_operations,
        "operations": 0,
        "ast_nodes": None,
        "binding_names": [],
    }
    interp: _Interpreter | None = None
    try:
        if not isinstance(expression, str):
            raise ComputeError("syntax", "expression must be a string")
        if len(expression) > MAX_EXPRESSION_CHARS:
            raise ComputeError("limit", f"expression is longer than {MAX_EXPRESSION_CHARS} characters")
        try:
            # Warnings (e.g. invalid string escapes) must not change the outcome
            # under a stricter warnings filter, so they are ignored here.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(expression.strip(), mode="eval")
        except (RecursionError, MemoryError):
            raise ComputeError("limit", f"expression is nested too deeply (more than {MAX_NESTING_DEPTH} levels)") from None
        except (SyntaxError, ValueError):
            raise ComputeError("syntax", "syntax error: the expression could not be parsed") from None
        meta["ast_nodes"] = _check_syntax(tree)
        bindings = _parse_bindings(bindings_json)
        meta["binding_names"] = sorted(bindings)
        interp = _Interpreter(bindings, max_operations)
        try:
            value = interp.eval(tree.body, {})
        except RecursionError:
            raise ComputeError("limit", "expression is nested too deeply") from None
        cap = result_token_budget * _MAX_TOKEN_CHARS + 4096
        rendered = render_value(value, cap + 1)
        char_cut = len(rendered) > cap
        text, truncated = _cut_to_budget("result: " + rendered[:cap], result_token_budget, force=char_cut)
        meta.update(ok=True, result_type=_type_name(value), truncated=truncated, operations=interp.ops)
        return PublicToolResult(ok=True, text=text, error_code=None, meta=meta)
    except ComputeError as exc:
        if interp is not None:
            meta["operations"] = interp.ops
        text, truncated = truncate_to_tokens("error: " + exc.message, result_token_budget)
        meta.update(ok=False, error_kind=exc.kind, truncated=truncated)
        return PublicToolResult(ok=False, text=text, error_code="compute_error", meta=meta)
