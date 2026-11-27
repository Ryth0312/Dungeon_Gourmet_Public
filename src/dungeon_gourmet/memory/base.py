"""Memory backend contract shared by the three conditions.

All three exploration conditions expose identical file-tool schemas.  The
backend enforces the condition's capability; a disallowed call returns a
deterministic permission error.  State is an immutable *manifest*
(path -> content hash) over a content-addressed ``BlobStore``; a version id is
the hash of the manifest.  Mutations produce a new manifest in memory; the
runner commits the new version pointer in the same database transaction as the
tool event, so a write and its pointer are never half-committed.
"""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ..util import hash_obj, sha256_hex

Capability = Literal["read_write", "read_only", "unavailable"]


class BlobStore(Protocol):
    def put_blob(self, data: bytes) -> str: ...

    def get_blob(self, digest: str) -> bytes: ...


class DictBlobStore:
    """In-memory blob store (tests / ephemeral branches)."""

    def __init__(self) -> None:
        self._blobs: dict[str, bytes] = {}

    def put_blob(self, data: bytes) -> str:
        h = sha256_hex(data)
        self._blobs.setdefault(h, data)
        return h

    def get_blob(self, digest: str) -> bytes:
        return self._blobs[digest]


class MemorySnapshotRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["workspace", "archive", "none"]
    manifest: dict[str, str]  # path -> blob sha256
    version: str  # hash of (kind, manifest)

    @classmethod
    def make(cls, kind: str, manifest: dict[str, str]) -> "MemorySnapshotRef":
        return cls(kind=kind, manifest=dict(sorted(manifest.items())), version=hash_obj([kind, sorted(manifest.items())]))


class PublicToolResult(BaseModel):
    """Result of a file/compute tool.

    ``text`` is exactly what the agent sees.  ``meta`` is researcher-only
    (matched paths, bytes, versions) and never enters a model payload.
    """

    model_config = ConfigDict(extra="forbid")

    ok: bool
    text: str
    error_code: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class MemoryBackend(Protocol):
    capability: Capability

    def list_files(self, prefix: str | None) -> PublicToolResult: ...

    def read(self, path: str, start_line: int | None, max_lines: int | None) -> PublicToolResult: ...

    def search(self, query: str, limit: int | None) -> PublicToolResult: ...

    def write(self, path: str, content: str) -> PublicToolResult: ...

    def delete(self, path: str) -> PublicToolResult: ...

    def snapshot(self) -> MemorySnapshotRef: ...
