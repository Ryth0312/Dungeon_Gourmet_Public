"""File access for the ``no_memory`` condition: every call is denied.

Research rule (plan 5.1): the three conditions expose identical file-tool
schemas; here each call returns the same deterministic permission error as an
``unavailable`` workspace, so the agent's only persistent information is the
permitted visible history and the current physical observation.  The backend
has no storage at all, so nothing can leak into it or out of it.
"""

from __future__ import annotations

from typing import Any, Literal

from .base import MemorySnapshotRef, PublicToolResult
from .workspace import PERMISSION_UNAVAILABLE_TEXT, audit_repr

__all__ = ["NoMemoryBackend"]

_EMPTY = MemorySnapshotRef.make("none", {})


class NoMemoryBackend:
    """Backend with capability ``unavailable`` and an empty, constant snapshot."""

    kind: Literal["none"] = "none"

    def __init__(self) -> None:
        self.capability: Literal["unavailable"] = "unavailable"

    @property
    def version(self) -> str:
        return _EMPTY.version

    @property
    def manifest(self) -> dict[str, str]:
        return {}

    def snapshot(self) -> MemorySnapshotRef:
        return MemorySnapshotRef.make("none", {})

    def storage_bytes(self) -> int:
        return 0

    def _deny(self, op: str, path: Any = None, **extra: Any) -> PublicToolResult:
        meta: dict[str, Any] = {
            "op": op,
            "kind": "none",
            "capability": "unavailable",
            "path": audit_repr(path),
            "paths": [],
            "version_before": _EMPTY.version,
            "version_after": _EMPTY.version,
            "bytes": 0,
            "denied": True,
            "error": "permission_denied",
            "truncated": False,
        }
        meta.update(extra)
        return PublicToolResult(ok=False, text=PERMISSION_UNAVAILABLE_TEXT, error_code="permission_denied", meta=meta)

    def list_files(self, prefix: str | None = None) -> PublicToolResult:
        return self._deny("list", prefix)

    def read(self, path: str, start_line: int | None = None, max_lines: int | None = None) -> PublicToolResult:
        return self._deny("read", path)

    def search(self, query: str, limit: int | None = None) -> PublicToolResult:
        return self._deny("search", None, query=audit_repr(query))

    def write(self, path: str, content: str) -> PublicToolResult:
        return self._deny("write", path)

    def delete(self, path: str) -> PublicToolResult:
        return self._deny("delete", path)
