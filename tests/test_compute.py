"""Stateless compute tool: language semantics, determinism, statelessness,
security rejections, resource bounds, and stable output/error texts.

Expected values are written out by hand from the documented language (module
docstring of ``tools/compute.py``) and ordinary arithmetic.
"""

from __future__ import annotations

import builtins
import functools
import operator
import re
import time

import pytest

from dungeon_gourmet.tools import compute
from dungeon_gourmet.tools.compute import TOOL_DOCUMENTATION, evaluate
from dungeon_gourmet.tokens import TRUNCATION_MARKER, count_tokens


def ok(expr: str, bindings: str | None = None, **kw) -> str:
    r = evaluate(expr, bindings, **kw)
    assert r.ok, r.text
    assert r.error_code is None
    assert r.text.startswith("result: ")
    return r.text[len("result: "):]


def err(expr: str, bindings: str | None = None, **kw) -> str:
    r = evaluate(expr, bindings, **kw)
    assert not r.ok, r.text
    assert r.error_code == "compute_error"
    assert r.text.startswith("error: ")
    return r.text[len("error: "):]


# --------------------------------------------------------------- semantics


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("1 + 2 * 3", "7"),
        ("(1 + 2) * 3", "9"),
        ("7 // 2", "3"),
        ("-7 // 2", "-4"),
        ("-7 % 3", "2"),
        ("7.5 % 2", "1.5"),
        ("2 ** 10", "1024"),
        ("2 ** -1", "0.5"),
        ("1 / 4", "0.25"),
        ("6 / 3", "2.0"),
        ("0.1 + 0.2", "0.30000000000000004"),
        ("-(3)", "-3"),
        ("+4.0", "4.0"),
        ("True + True", "2"),
        ("1e100", "1e+100"),
        ("10 ** 100", "1" + "0" * 100),
        ("abs(-3.5)", "3.5"),
        ("round(2.5), round(3.5), round(-0.5)", "[2, 4, 0]"),
        ("round(2.675, 2)", "2.67"),
        ("int(-3.9), int('  +42 '), int('007')", "[-3, 42, 7]"),
        ("float('1.5e3'), float(2)", "[1500.0, 2.0]"),
        ("str(1.0) + str(7) + str(True) + str(None)", '"1.07TrueNone"'),
        ("bool(''), bool([0]), bool({})", "[false, true, false]"),
        ("len('abc') + len([1, 2]) + len({'a': 1})", "6"),
        ("min(4, 2, 8), max([1, 9, 3]), min('bca')", '[2, 9, "a"]'),
        ("sorted([3, 1, 2]), sorted('cab', reverse=True)", '[[1, 2, 3], ["c", "b", "a"]]'),
        ("any([0, '', 3]), all([1, 'x']), all([])", "[true, true, true]"),
        ("range(3), range(1, 7, 2), range(3, 0, -1)", "[[0, 1, 2], [1, 3, 5], [3, 2, 1]]"),
        ("sum([1, 2, 3]), sum([1, 2], 10), sum([])", "[6, 13, 0]"),
    ],
)
def test_arithmetic_and_functions(expr, expected):
    assert ok(expr) == expected


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("1 < 2 < 3", "true"),
        ("1 < 3 < 2", "false"),
        ("1 < 2 > 1.5", "true"),
        ("1 == 1.0", "true"),
        ("'a' < 'b' <= 'b'", "true"),
        ("[1, 2] < [1, 3]", "true"),
        ("(1, 2) == (1, 2) != (2, 1)", "true"),
        ("'oa' in 'roast'", "true"),
        ("3 not in [1, 2]", "true"),
        ("'k' in {'k': 1}", "true"),
        ("[1] in [[1], [2]]", "true"),
    ],
)
def test_comparisons(expr, expected):
    assert ok(expr) == expected


def test_boolean_operators_short_circuit_and_return_operands():
    assert ok("0 or 'fallback'") == '"fallback"'
    assert ok("1 and 0") == "0"
    assert ok("not []") == "true"
    assert ok("False and (1 / 0)") == "false"  # right side never evaluated
    assert ok("True or undefined_name") == "true"
    assert ok("'big' if x > 10 else 'small'", '{"x": 11}') == '"big"'
    assert ok("'big' if x > 10 else 1 / 0 if False else 'small'", '{"x": 3}') == '"small"'


def test_indexing_and_slicing():
    b = '{"xs": [10, 20, 30, 40], "s": "dungeon", "d": {"moss": {"heat": 18}}}'
    assert ok("xs[0], xs[-1], xs[1:3], xs[::-2]", b) == "[10, 40, [20, 30], [40, 20]]"
    assert ok("s[:4], s[-3:]", b) == '["dung", "eon"]'
    assert ok("d['moss']['heat']", b) == "18"
    assert ok("(1, 2, 3)[1:]") == "[2, 3]"
    assert err("xs[9]", b) == "index out of range"
    assert err("d['fern']", b) == 'key not found: "fern"'
    assert err("xs[::0]", b) == "slice step cannot be zero"
    assert err("xs['a']", b) == "list indices must be integers, not str"
    assert err("d[1:2]", b) == "a value of type dict cannot be sliced"
    assert err("5[0]") == "a value of type int cannot be indexed"


def test_comprehensions():
    assert ok("[x * x for x in range(6) if x % 2 == 1]") == "[1, 9, 25]"
    assert ok("[x for x in range(10) if x > 2 if x < 5]") == "[3, 4]"
    assert ok("[[i * j for j in range(3)] for i in range(2)]") == "[[0, 0, 0], [0, 1, 2]]"
    assert ok("[a * b for a, b in pairs]", '{"pairs": [[2, 3], [4, 5]]}') == "[6, 20]"
    assert ok("[k for k in d]", '{"d": {"b": 1, "a": 2}}') == '["b", "a"]'  # dict keys, insertion order
    assert ok("[c for c in 'abc']") == '["a", "b", "c"]'
    assert ok("sum(v for v in vals if v > 0)", '{"vals": [3, -1, 4.5]}') == "7.5"
    # The comprehension variable does not leak out of the comprehension.
    assert err("[x for x in [1]] + [x]") == "unknown name 'x'"
    assert err("[a for a, b in [[1, 2, 3]]]") == "cannot unpack a value of type list into 2 names"
    assert err("[x for x in 5]") == "a value of type int is not iterable"


def test_bindings():
    assert ok("a + b", '{"a": 1, "b": 2.5}') == "3.5"
    assert ok("rows[1][0]", '{"rows": [[1, 2], [3, 4]]}') == "3"
    assert ok("n == None and t and not f", '{"n": null, "t": true, "f": false}') == "true"
    assert ok("1", None) == ok("1", "") == ok("1", "   ") == "1"
    assert err("1", "[1, 2]") == "bindings_json must be a JSON object"
    assert err("1", "{not json}") == "bindings_json is not valid JSON"
    assert err("1", '{"a b": 1}') == "binding names must be identifiers made of ASCII letters, digits and '_'"
    assert err("1", '{"for": 1}') == "binding name 'for' is a keyword"
    assert err("1", '{"__class__": 1}') == "binding names cannot start with '__'"
    assert err("1", '{"sum": 1}') == "binding name 'sum' is a function name"
    assert err("1", '{"a": NaN}') == "bindings contain a number that is too large or not finite"
    assert err("1", '{"a": 1e400}') == "bindings contain a number that is not finite"
    assert err("1", '{"a": ' + "9" * 102 + "}") == "bindings contain a number that is too large or not finite"
    assert err("1", '{"a": ' + "[" * 25 + "]" * 25 + "}") == "bindings are nested too deeply (more than 20 levels)"
    assert err("1", '{"a": "' + "x" * 19_995 + '"}') == "bindings_json is longer than 20000 characters"
    assert err("1", 5) == "bindings_json must be a string containing a JSON object"  # type: ignore[arg-type]
    assert err("missing") == "unknown name 'missing'"


def test_output_rendering_is_canonical():
    assert ok("{'b': 1, 'a': [1.5, None, True, 'q']}") == '{"a": [1.5, null, true, "q"], "b": 1}'
    assert ok("{'a': 2, 'b': 1}") == ok("{'b': 1, 'a': 2}")  # insertion order does not matter
    assert ok("{2: 'x', 'k': 1, None: 0, (1, 2): 3}") == '{"k": 1, null: 0, 2: "x", [1, 2]: 3}'
    assert ok("(1, 'two')") == '[1, "two"]'
    assert ok("'quote \" and \\\\ backslash'") == '"quote \\" and \\\\ backslash"'
    assert ok("'é'") == '"é"'


def test_sum_is_a_left_fold_independent_of_python_version():
    expected = repr(functools.reduce(operator.add, [0.1] * 10))  # 0.9999999999999999
    assert ok("sum([0.1] * 10)") == expected


# --------------------------------------------------------------- determinism / statelessness


def test_deterministic_text_and_meta():
    expr, b = "[sorted(v) for v in rows]", '{"rows": [[3, 1], [2, 2, 0]]}'
    first, second = evaluate(expr, b), evaluate(expr, b)
    assert first.text == second.text == "result: [[1, 3], [0, 2, 2]]"
    assert first.meta == second.meta
    assert first.meta["binding_names"] == ["rows"]
    assert first.meta["operations"] > 0 and first.meta["ast_nodes"] > 0


def test_no_state_survives_between_calls():
    module_names = set(vars(compute))
    assert ok("a * 2", '{"a": 21}') == "42"
    assert err("a") == "unknown name 'a'"
    assert ok("sorted(xs)", '{"xs": [3, 2, 1]}') == "[1, 2, 3]"
    assert ok("xs", '{"xs": [3, 2, 1]}') == "[3, 2, 1]"
    assert set(vars(compute)) == module_names


def test_python_eval_exec_are_never_used(monkeypatch):
    """compile() may only produce an AST (ast.parse); eval/exec are never called."""
    real_compile = builtins.compile

    def guarded_compile(source, filename, mode, flags=0, *a, **k):
        import ast as _ast

        assert flags & _ast.PyCF_ONLY_AST, "compile() used to produce code"
        return real_compile(source, filename, mode, flags, *a, **k)

    def forbidden(*a, **k):
        raise AssertionError("eval/exec called")

    monkeypatch.setattr(builtins, "compile", guarded_compile)
    monkeypatch.setattr(builtins, "eval", forbidden)
    monkeypatch.setattr(builtins, "exec", forbidden)
    assert ok("[x + 1 for x in range(3)]") == "[1, 2, 3]"
    assert err("__import__('os').system('echo hi')") == "attribute access is not supported"


# --------------------------------------------------------------- security rejections


@pytest.mark.parametrize(
    "expr, message",
    [
        ("().__class__", "attribute access is not supported"),
        ("().__class__.__bases__[0].__subclasses__()", "attribute access is not supported"),
        ("[].append(1)", "attribute access is not supported"),
        ("__import__('os')", "unknown function '__import__'"),
        ("__builtins__", "names starting with '__' are not supported"),
        ("eval('1')", "unknown function 'eval'"),
        ("open('/etc/passwd')", "unknown function 'open'"),
        ("globals()", "unknown function 'globals'"),
        ("getattr(1, 'real')", "unknown function 'getattr'"),
        ("lambda: 1", "lambda expressions are not supported"),
        ("(lambda: 1)()", "only the listed functions can be called"),
        ("len", "'len' is a function and can only be called"),
        ("[len for x in [1]]", "'len' is a function and can only be called"),
        ("[1 for len in [1]]", "'len' is a function name and cannot be used as a variable"),
        ("(x := 5)", "assignment expressions (:=) are not supported"),
        ("f'{1}'", "f-strings are not supported"),
        ("f'{x:>10}'", "f-strings are not supported"),
        ("[*xs]", "starred expressions are not supported"),
        ("{**d}", "dict unpacking (**) is not supported"),
        ("sorted(xs, key=len)", "sorted() does not accept the keyword argument 'key'"),
        ("max(**d)", "keyword unpacking (**) is not supported"),
        ("{1, 2}", "sets are not supported"),
        ("{x for x in [1]}", "sets are not supported"),
        ("{x: 1 for x in [1]}", "dict comprehensions are not supported"),
        ("[x for x in [1] for y in [2]]", "comprehensions must have exactly one 'for' clause"),
        ("1 is 1", "comparison 'is' is not supported; use == or !="),
        ("~1", "operator '~' is not supported"),
        ("1 << 2", "operator '<<' is not supported"),
        ("b'x'", "literals of type bytes are not supported"),
        ("1j", "literals of type complex are not supported"),
        ("...", "literals of type ellipsis are not supported"),
        ("xs[1:2, 3]", "slices can only be used directly inside [...]"),
        ("yield 1", "syntax error: the expression could not be parsed"),
        ("import os", "syntax error: the expression could not be parsed"),
        ("x = 1", "syntax error: the expression could not be parsed"),
        ("", "syntax error: the expression could not be parsed"),
        ("1 +", "syntax error: the expression could not be parsed"),
        ("'%s' % 1", "unsupported operand types for %: str and int"),
        ("'%10000000s' % 'a'", "unsupported operand types for %: str and str"),
    ],
)
def test_rejections_have_stable_messages(expr, message):
    assert err(expr) == message
    assert err(expr) == message  # stable across calls


@pytest.mark.parametrize(
    "expr, message",
    [
        ("9**9**9", "integer result exceeds 10**100 in absolute value"),
        ("10**1000", "integer result exceeds 10**100 in absolute value"),
        ("10**101", "integer result exceeds 10**100 in absolute value"),
        ("-10**100 - 1", "integer result exceeds 10**100 in absolute value"),
        ("(10**60) * (10**60)", "integer result exceeds 10**100 in absolute value"),
        ("[0]*10**9", "list result would have more than 10000 elements"),
        ("'a'*10**9", "string result would have more than 10000 characters"),
        ("(1,)*10001", "tuple result would have more than 10000 elements"),
        ("range(10**9)", "range() would produce more than 10000 values"),
        ("range(10**100)", "range() would produce more than 10000 values"),
        ("2.0 ** 10000", "numeric overflow: result is too large"),
        ("1e308 * 10", "numeric overflow: float result is not finite"),
        ("float('1e400')", "numeric overflow: float result is not finite"),
        ("int(1e300)", "integer result exceeds 10**100 in absolute value"),
        ("round(1e300)", "integer result exceeds 10**100 in absolute value"),
        ("int('1' * 102)", "integer exceeds 10**100 in absolute value"),
        ("1 / 0", "division by zero"),
        ("5 % 0.0", "division by zero"),
        ("0 ** -1", "division by zero"),
        ("(-8) ** 0.5", "result is not a real number"),
        ("[" * 150 + "]" * 150, "expression is nested too deeply (more than 100 levels)"),
        ("-" * 3000 + "1", "expression is nested too deeply (more than 100 levels)"),
        ("+".join(["1"] * 260), "expression is nested too deeply (more than 100 levels)"),
        ("[" + ", ".join(["1"] * 600) + "]", "expression has more than 500 syntax nodes"),
        ("1" + " " * 4000, "expression is longer than 4000 characters"),
    ],
)
def test_resource_bounds(expr, message):
    start = time.perf_counter()
    assert err(expr) == message
    assert time.perf_counter() - start < 2.0


def test_parser_level_nesting_limit_is_an_error():
    # CPython's tokenizer refuses >200 nested parentheses; either fixed message is acceptable.
    assert err("(" * 300 + "1" + ")" * 300) in {
        "syntax error: the expression could not be parsed",
        "expression is nested too deeply (more than 100 levels)",
    }


def test_boundary_values_are_allowed():
    assert ok("10**100") == "1" + "0" * 100
    assert ok("-(10**100)") == "-1" + "0" * 100
    assert ok("len([0] * 10000)", max_operations=20_000) == "10000"
    assert ok("len('ab' * 5000)", max_operations=20_000) == "10000"
    assert ok("len(range(10000))", max_operations=20_000) == "10000"
    assert ok("round(5, -10**100), round(1.5, 10**100), round(1234, -2)") == "[0, 1.5, 1200]"
    assert ok("2 ** 332 < 10 ** 100") == "true"  # 2**332 ~ 8.7e99 is inside the bound
    assert err("2 ** 333") == "integer result exceeds 10**100 in absolute value"  # ~1.7e100
    assert ok("[" * 99 + "]" * 99).startswith("[[")  # depth 99 is within the limit


def test_type_errors_are_reported_not_raised():
    assert err("'a' + 1") == "unsupported operand types for +: str and int"
    assert err("[1] * 'a'") == "unsupported operand types for *: list and str"
    assert err("'a' - 'b'") == "unsupported operand types for -: str and str"
    assert err("-'a'") == "unary '-' requires a number, not str"
    assert err("1 < 'a'") == "cannot compare int and str with '<'"
    assert err("[1] < ['a']") == "cannot compare list and list with '<'"
    assert err("1 in 5") == "'in' requires a string, list, tuple or dict on the right, not int"
    assert err("1 in 'abc'") == "'in' with a string on the right requires a string on the left"
    assert err("{[1]: 2}") == "a value of type list cannot be a dict key"
    assert err("len(5)") == "len() requires a list, tuple, string or dict, not int"
    assert err("min([])") == "min() of an empty sequence"
    assert err("sorted([1, 'a'])") == "sorted() cannot order values of these types"
    assert err("sum(['a'])") == "sum() can only add numbers"
    assert err("abs()") == "abs() takes exactly 1 argument"
    assert err("range()") == "range() takes 1 to 3 arguments"
    assert err("range(1, 2, 0)") == "range() step cannot be zero"
    assert err("int('1.5')") == "int() requires a string of digits with an optional sign"
    assert err("float('inf')") == "float() requires a decimal number string such as '1.5' or '2e3'"
    assert err("str([1])") == "str() requires a number, Boolean, None or string, not list"
    assert err("sorted([1], reverse=1)") == "sorted() reverse must be True or False"


# --------------------------------------------------------------- operation accounting


def test_operation_count_follows_documented_rule():
    # BinOp + two constants = 3 evaluated sub-expressions.
    assert evaluate("1 + 2").meta["operations"] == 3
    assert ok("1 + 2", max_operations=3) == "3"
    assert err("1 + 2", max_operations=2) == "operation limit exceeded (more than 2 operations)"
    # ListComp(1) + list literal(1) + 3 constants + 3 steps + 3 element evaluations = 11.
    assert evaluate("[x for x in [1, 2, 3]]").meta["operations"] == 11
    assert ok("[x for x in [1, 2, 3]]", max_operations=11) == "[1, 2, 3]"
    assert err("[x for x in [1, 2, 3]]", max_operations=10).startswith("operation limit exceeded")
    # Created elements are charged: range(n) costs n on top of its nodes.
    assert evaluate("range(100)").meta["operations"] == 102


def test_operation_limit_stops_unbounded_work():
    start = time.perf_counter()
    assert err("[[i * j for j in range(5000)] for i in range(5000)]") == (
        "operation limit exceeded (more than 10000 operations)")
    assert err("sum(range(9000))") == "operation limit exceeded (more than 10000 operations)"
    assert ok("sum(range(9000))", max_operations=20_000) == str(sum(range(9000)))
    assert time.perf_counter() - start < 5.0


def test_invalid_tool_parameters_raise():
    with pytest.raises(ValueError):
        evaluate("1", None, max_operations=0)
    with pytest.raises(ValueError):
        evaluate("1", None, result_token_budget=4)


# --------------------------------------------------------------- output truncation


def test_output_truncation_is_deterministic_and_within_budget():
    texts = [evaluate("range(3000)", None, max_operations=20_000).text for _ in range(2)]
    assert texts[0] == texts[1]
    text = texts[0]
    assert text.startswith("result: [0, 1, 2, 3") and text.endswith(TRUNCATION_MARKER)
    assert count_tokens(text) <= 512
    small = evaluate("range(3000)", None, max_operations=20_000, result_token_budget=40)
    assert count_tokens(small.text) <= 40 and small.meta["truncated"] is True
    assert text.startswith(small.text[: -len(TRUNCATION_MARKER)])
    long_space = evaluate("' ' * 9000", None, max_operations=20_000, result_token_budget=16)
    assert count_tokens(long_space.text) <= 16 and long_space.text.endswith(TRUNCATION_MARKER)
    assert evaluate("1").meta["truncated"] is False


# --------------------------------------------------------------- neutral documentation


def test_tool_documentation_is_neutral():
    doc = TOOL_DOCUMENTATION.lower()
    words = set(re.findall(r"[a-z]+", doc))
    for banned in ("note", "notes", "remember", "memory", "reflect", "save", "research", "hypothesis",
                   "hidden", "dungeon", "ingredient", "recipe", "learn", "knowledge", "archive",
                   "workspace", "file", "files", "should", "recommend"):
        assert banned not in words, banned
    assert "compute(expression, bindings_json)" in TOOL_DOCUMENTATION
