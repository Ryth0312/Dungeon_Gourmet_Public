"""Capability-checked routing of non-environment tools.

Environment actions are executed by the runner (they end a decision episode
and commit simulator state); this module routes file and compute tools to the
condition's memory backend and the stateless interpreter.  Permissions are
enforced *inside* the backend (read_write / read_only / unavailable), so the
same schemas can be exposed in every condition.
"""

from __future__ import annotations

from ..agent import tool_schemas as ts
from ..memory.base import MemoryBackend, PublicToolResult


def run_file_tool(backend: MemoryBackend, name: str, args) -> PublicToolResult:
    if name == "files_list":
        return backend.list_files(args.prefix)
    if name == "files_read":
        return backend.read(args.path, args.start_line, args.max_lines)
    if name == "files_search":
        return backend.search(args.query, args.limit)
    if name == "files_write":
        return backend.write(args.path, args.content)
    if name == "files_delete":
        return backend.delete(args.path)
    raise ValueError(f"not a file tool: {name}")


def run_compute(args: ts.ComputeArgs, *, max_operations: int, result_token_budget: int) -> PublicToolResult:
    from .compute import evaluate

    return evaluate(
        args.expression,
        args.bindings_json,
        max_operations=max_operations,
        result_token_budget=result_token_budget,
    )
