"""Read-only chronological records for the ``raw_archive`` condition.

Research rules implemented here (plan 4.4, 5.1, 11 M2):

* The agent can only list, read and search the records; every ``write`` or
  ``delete`` returns a deterministic permission error.  There is no agent tool
  that can add, change or remove a record, so the archive is not a writable
  channel for agent prose, reasoning, file contents, compute output, or
  rejected action attempts.
* ``append_record`` is called by the runner only, after an environment action
  has been validated and committed.  The runner passes the canonical action
  and its public result; this module stores that text verbatim as the
  immutable virtual file ``steps/step_NNNN.txt``.
* Records are never dropped or rewritten: there is no authoring quota (the
  archive is bounded by the horizon and the event schema), steps must be
  strictly increasing, and an existing step cannot be appended again.
  ``storage_bytes()`` reports the archive size separately.
* list/read/search share their implementation (and output formats) with the
  self-organized workspace, so the conditions differ in content, not tooling.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, ClassVar, Literal

from ..util import sha256_hex
from .base import BlobStore, MemorySnapshotRef, PublicToolResult
from .workspace import FileView, MemoryIntegrityError

__all__ = ["ARCHIVE_READ_ONLY_TEXT", "ArchiveAppendError", "ArchiveBackend", "record_path", "MAX_STEP"]

ARCHIVE_READ_ONLY_TEXT = "Permission denied: these records are read-only."
MAX_STEP = 9999  # four-digit step numbers keep path order equal to step order

_RECORD_RE = re.compile(r"steps/step_(\d{4})\.txt")


class ArchiveAppendError(ValueError):
    """The runner attempted an invalid append (duplicate/out-of-order step, bad text)."""


def record_path(step: int) -> str:
    """Virtual path of the record for environment step ``step``."""
    return f"steps/step_{step:04d}.txt"


class ArchiveBackend(FileView):
    """Immutable step-numbered records; capability is always ``read_only``."""

    kind: ClassVar[Literal["archive"]] = "archive"
    read_only_text: ClassVar[str] = ARCHIVE_READ_ONLY_TEXT

    def __init__(
        self,
        blobs: BlobStore,
        result_token_budget: int = 1000,
        manifest: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(blobs, manifest, result_token_budget, "read_only")
        for p in self._manifest:
            if not _RECORD_RE.fullmatch(p):
                raise ValueError(f"archive manifest contains a non-record path {p!r}")

    @classmethod
    def from_snapshot(cls, blobs: BlobStore, snap: MemorySnapshotRef, result_token_budget: int = 1000) -> "ArchiveBackend":
        """Restore from a committed snapshot (version re-verified)."""
        if snap.kind != "archive":
            raise ValueError(f"snapshot kind {snap.kind!r} is not an archive")
        if MemorySnapshotRef.make("archive", snap.manifest).version != snap.version:
            raise MemoryIntegrityError("snapshot version does not match its manifest")
        return cls(blobs, result_token_budget=result_token_budget, manifest=snap.manifest)

    @property
    def steps(self) -> list[int]:
        """Recorded environment steps in increasing order."""
        return [int(m.group(1)) for p in self._manifest if (m := _RECORD_RE.fullmatch(p))]

    # ------------------------------------------------------------------ runner only

    def append_record(self, step: int, text: str) -> MemorySnapshotRef:
        """Store ``text`` as the immutable record for ``step``; return the new snapshot.

        Runner-only (never exposed as an agent tool).  Raises
        ``ArchiveAppendError`` for a non-int or out-of-range step, a step that is
        not greater than every recorded step (including a duplicate), or text
        that is not encodable UTF-8.  Nothing is stored when it raises.
        """
        if isinstance(step, bool) or not isinstance(step, int):
            raise ArchiveAppendError("step must be an int")
        if not 0 <= step <= MAX_STEP:
            raise ArchiveAppendError(f"step must be in [0, {MAX_STEP}]")
        path = record_path(step)
        if path in self._manifest:
            raise ArchiveAppendError(f"record for step {step} already exists")
        existing = self.steps
        if existing and step < existing[-1]:
            raise ArchiveAppendError(f"step {step} precedes the last recorded step {existing[-1]}")
        if not isinstance(text, str):
            raise ArchiveAppendError("record text must be a str")
        try:
            data = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ArchiveAppendError("record text is not encodable as UTF-8") from exc
        digest = self._blobs.put_blob(data)
        if digest != sha256_hex(data):
            raise MemoryIntegrityError("blob store returned a digest that is not the content sha256")
        self._texts.setdefault(digest, text)
        new_manifest = dict(self._manifest)
        new_manifest[path] = digest
        self._manifest = dict(sorted(new_manifest.items()))
        return self.snapshot()

    # --------------------------------------------------------------- agent mutations

    def _deny(self, op: str, path: Any) -> PublicToolResult:
        # Unconditional: does not depend on the (public) capability attribute.
        text = self.unavailable_text if self.capability == "unavailable" else self.read_only_text
        return self._error(op, "permission_denied", text, path=path, denied=True)

    def write(self, path: str, content: str) -> PublicToolResult:
        """Always denied: the agent cannot author archive records."""
        return self._deny("write", path)

    def delete(self, path: str) -> PublicToolResult:
        """Always denied: records are immutable."""
        return self._deny("delete", path)

    def _meta(self, op: str, **kw: Any) -> dict[str, Any]:  # type: ignore[override]
        meta = super()._meta(op, **kw)
        meta["record_count"] = len(self._manifest)
        return meta
