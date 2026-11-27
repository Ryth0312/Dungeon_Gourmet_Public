"""Provider tool schemas (strict function tools) and Python-side validation.

The three exploration conditions receive *identical* schemas; permissions are
enforced by the memory backend and stated in the capability block.  Strict
mode requires every property to be listed in ``required`` and
``additionalProperties: false``; optional values are nullable.  Arguments are
validated again in Python (a well-formed id can still name nothing).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from ..env.types import OPERATIONS

ENV_TOOLS = ("inspect", "process", "combine", "consume", "move")
FILE_TOOLS = ("files_list", "files_read", "files_search", "files_write", "files_delete")
COMPUTE_TOOL = "compute"
PREDICTION_TOOL = "submit_prediction"


def _fn(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


_STR = {"type": "string"}
_NSTR = {"type": ["string", "null"]}
_NINT = {"type": ["integer", "null"]}

TOOL_DEFS: dict[str, dict[str, Any]] = {
    "inspect": _fn(
        "inspect",
        "Examine one accessible item closely and report its observable features. Takes one step.",
        {"item_id": {**_STR, "description": "Id of an accessible item."}},
    ),
    "process": _fn(
        "process",
        "Apply one operation to an accessible ingredient or dish. Takes one step. Resource use: soak 1 water; "
        "grind none; roast 1 fuel; boil 1 water and 1 fuel.",
        {
            "item_id": {**_STR, "description": "Id of an accessible ingredient or dish."},
            "operation": {"type": "string", "enum": list(OPERATIONS)},
        },
    ),
    "combine": _fn(
        "combine",
        "Combine two different accessible single-ingredient items into one dish. Takes one step.",
        {"item_id_a": _STR, "item_id_b": _STR},
    ),
    "consume": _fn(
        "consume",
        "Eat one accessible item. Takes one step.",
        {"item_id": _STR},
    ),
    "move": _fn(
        "move",
        "Move forward to the next room, carrying only the listed accessible items (at most 6 ingredient units). "
        "Unlisted items are left behind. Takes one step.",
        {"carry_item_ids": {"type": "array", "items": _STR}},
    ),
    "files_list": _fn(
        "files_list",
        "List files in the file store, optionally only those whose path starts with prefix.",
        {"prefix": _NSTR},
    ),
    "files_read": _fn(
        "files_read",
        "Read a file as numbered lines. start_line is 1-based (default 1); max_lines defaults to 200 (maximum 500).",
        {"path": _STR, "start_line": _NINT, "max_lines": _NINT},
    ),
    "files_search": _fn(
        "files_search",
        "Search file contents. Returns lines containing any of the query's words, ranked by the number of "
        "distinct query words they contain, then by path and line number. limit defaults to 10 (maximum 50).",
        {"query": _STR, "limit": _NINT},
    ),
    "files_write": _fn(
        "files_write",
        "Create or overwrite a whole file with UTF-8 content. Paths are relative and may use letters, digits, "
        "'.', '_', '-', ' ' and '/'. Limits: 64 files, 128 KiB per file, 1 MiB in total.",
        {"path": _STR, "content": _STR},
    ),
    "files_delete": _fn(
        "files_delete",
        "Delete one file.",
        {"path": _STR},
    ),
    "compute": _fn(
        "compute",
        "Evaluate one expression in a small stateless expression language: numbers, strings, booleans, None, "
        "lists, tuples, dicts, arithmetic (+ - * / // % **), comparisons, and/or/not, x if c else y, indexing, "
        "slicing, list comprehensions, and the functions abs, min, max, sum, len, round, sorted, any, all, int, "
        "float, str, bool, range. Variables come only from bindings_json, a JSON object (or null). Nothing "
        "persists between calls.",
        {"expression": _STR, "bindings_json": _NSTR},
    ),
    "submit_prediction": _fn(
        "submit_prediction",
        "Submit your prediction for this question. harmful: whether eating the dish causes toxic damage. "
        "health_delta and satiety_delta: the changes caused by eating it. p_harmful: your probability (0 to 1) "
        "that it is harmful, or null.",
        {
            "harmful": {"type": "boolean"},
            "health_delta": {"type": "integer"},
            "satiety_delta": {"type": "integer"},
            "p_harmful": {"type": ["number", "null"]},
        },
    ),
}

EXPLORATION_TOOLS: tuple[str, ...] = ENV_TOOLS + FILE_TOOLS + (COMPUTE_TOOL,)
EVALUATION_TOOLS: tuple[str, ...] = FILE_TOOLS + (COMPUTE_TOOL, PREDICTION_TOOL)


def tool_list(names: tuple[str, ...]) -> list[dict[str, Any]]:
    return [TOOL_DEFS[n] for n in names]


# --------------------------------------------------------------------------- validation


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class InspectArgs(_Args):
    item_id: str


class ProcessArgs(_Args):
    item_id: str
    operation: Literal["soak", "grind", "roast", "boil"]


class CombineArgs(_Args):
    item_id_a: str
    item_id_b: str


class ConsumeArgs(_Args):
    item_id: str


class MoveArgs(_Args):
    carry_item_ids: list[str]


class FilesListArgs(_Args):
    prefix: str | None


class FilesReadArgs(_Args):
    path: str
    start_line: int | None
    max_lines: int | None


class FilesSearchArgs(_Args):
    query: str
    limit: int | None


class FilesWriteArgs(_Args):
    path: str
    content: str


class FilesDeleteArgs(_Args):
    path: str


class ComputeArgs(_Args):
    expression: str
    bindings_json: str | None


class PredictionArgs(_Args):
    harmful: bool
    health_delta: int
    satiety_delta: int
    p_harmful: float | None

    @field_validator("p_harmful", mode="before")
    @classmethod
    def _p(cls, v: Any) -> Any:
        if isinstance(v, int) and not isinstance(v, bool):
            v = float(v)
        if v is not None and not isinstance(v, float):
            raise ValueError("p_harmful must be a number or null")
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError("p_harmful must be between 0 and 1")
        return v


ARG_MODELS: dict[str, type[_Args]] = {
    "inspect": InspectArgs,
    "process": ProcessArgs,
    "combine": CombineArgs,
    "consume": ConsumeArgs,
    "move": MoveArgs,
    "files_list": FilesListArgs,
    "files_read": FilesReadArgs,
    "files_search": FilesSearchArgs,
    "files_write": FilesWriteArgs,
    "files_delete": FilesDeleteArgs,
    "compute": ComputeArgs,
    "submit_prediction": PredictionArgs,
}


class ArgumentError(ValueError):
    pass


def validate_args(name: str, arguments: dict[str, Any] | None) -> _Args:
    """Validate parsed arguments; raises ArgumentError with a deterministic message."""
    if arguments is None:
        raise ArgumentError("arguments must be a JSON object")
    model = ARG_MODELS.get(name)
    if model is None:
        raise ArgumentError("unknown tool")
    try:
        return model.model_validate(arguments)
    except ValidationError as exc:
        fields = sorted({".".join(str(p) for p in e["loc"]) or "(root)" for e in exc.errors()})
        raise ArgumentError("invalid or missing fields: " + ", ".join(fields)) from None
