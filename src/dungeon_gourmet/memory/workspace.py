"""Versioned virtual files: the self-organized workspace and shared read logic.

Research rules implemented here (plan 5.1, 6.3, 11 M2):

* A per-run *logical* filesystem.  Paths are only keys of an immutable
  manifest (path -> blob sha256) over a content-addressed ``BlobStore``.  No
  operation touches the host filesystem, so there is no ancestor directory,
  symlink, repository file, researcher log, or credential to reach.
* Every mutation produces a *new* manifest; snapshots taken earlier stay valid
  and the version id (hash of kind + manifest) changes exactly when the
  manifest changes.  The runner commits the new version pointer in the same
  database transaction as the tool event.
* File names and contents are free-form UTF-8 within quotas.  The tool texts
  are neutral: they report what happened, never how or when to organize notes.
* ``text`` of every ``PublicToolResult`` is what the agent sees and is a
  deterministic function of (manifest contents, arguments, budget); ``meta`` is
  researcher-only provenance (versions, bytes, returned paths/lines).

Output formats (exact):

* list:   ``"N files:"`` then one ``"path (B bytes, L lines)"`` per file in path
  order, or ``"No files."``.
* read:   ``"path, lines A-B of T:"`` then ``"N| text"`` per line, or
  ``"path is empty."``.
* search: one ``"path:line: text"`` per hit (see ``memory.search``), or
  ``"No matches."``.
* write:  ``"Wrote path (B bytes)."``;  delete: ``"Deleted path."``.

All texts are cut to the result token budget with ``tokens.truncate_to_tokens``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from ..config import LimitsConfig
from ..tokens import TRUNCATION_MARKER, truncate_to_tokens
from ..util import sha256_hex
from .base import BlobStore, Capability, MemorySnapshotRef, PublicToolResult
from .search import SearchError, resolve_limit, search as lexical_search, split_lines, tokenize

__all__ = [
    "PERMISSION_READ_ONLY_TEXT",
    "PERMISSION_UNAVAILABLE_TEXT",
    "DEFAULT_READ_LINES",
    "MAX_READ_LINES",
    "MAX_PATH_CHARS",
    "MIN_RESULT_TOKEN_BUDGET",
    "MemoryIntegrityError",
    "validate_path",
    "audit_repr",
    "is_valid_path",
    "render_entries",
    "FileView",
    "WorkspaceBackend",
]

PERMISSION_READ_ONLY_TEXT = "Permission denied: files are read-only here."
PERMISSION_UNAVAILABLE_TEXT = "Permission denied: file access is unavailable in this run."

INVALID_PATH_TEXT = (
    "Invalid path: use a relative path of 1-128 characters from letters, digits, "
    "'.', '_', '-', ' ' and '/', without a leading '/' and without empty, '.' or '..' segments."
)
INVALID_CONTENT_TEXT = "Invalid content: content must be text that can be encoded as UTF-8."
BAD_RANGE_ARGS_TEXT = "Invalid line range: start_line and max_lines must be whole numbers of at least 1."

DEFAULT_READ_LINES = 200
MAX_READ_LINES = 500
MAX_PATH_CHARS = 128
MIN_RESULT_TOKEN_BUDGET = 16

_PATH_RE = re.compile(r"[A-Za-z0-9._ /-]{1,128}")
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_CAPABILITIES: tuple[str, ...] = ("read_write", "read_only", "unavailable")


class MemoryIntegrityError(RuntimeError):
    """A stored blob is missing or does not match its content address.

    This is an infrastructure fault (corrupted study storage), never an agent
    error, so it is raised instead of being turned into a tool result.
    """


# --------------------------------------------------------------------------- paths


def validate_path(path: object) -> str | None:
    """Return ``None`` if ``path`` is a valid virtual path, else the reason.

    Rule: a ``str`` of 1-128 characters from ``[A-Za-z0-9._ /-]``; no leading
    ``/``; split on ``/`` there is no empty segment and no ``.`` or ``..``
    segment.  Backslashes, drive letters (``:``), control characters and
    non-ASCII characters are outside the character set.
    """
    if not isinstance(path, str):
        return "not a string"
    if not _PATH_RE.fullmatch(path):
        return "length or character set"
    if path.startswith("/"):
        return "leading slash"
    for seg in path.split("/"):
        if seg == "":
            return "empty segment"
        if seg in (".", ".."):
            return "dot segment"
    return None


def is_valid_path(path: object) -> bool:
    return validate_path(path) is None


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def audit_repr(value: object) -> Any:
    """Researcher-only record of an argument, bounded in size."""
    if isinstance(value, str):
        return value if len(value) <= 512 else value[:512] + "...<cut>"
    if value is None or isinstance(value, (int, float, bool)):
        return value
    r = repr(value)
    return r if len(r) <= 512 else r[:512] + "...<cut>"


# ------------------------------------------------------------------------ rendering


def render_entries(
    header: str | None, entries: Sequence[str], budget: int
) -> tuple[str, bool, list[Literal["full", "partial", "hidden"]]]:
    """Join ``header`` and ``entries`` with newlines and cut to ``budget`` tokens.

    Returns ``(text, truncated, visibility)`` where ``visibility[i]`` says
    whether entry ``i`` is fully, partially or not at all present in the text
    the agent receives.  This is what the runner logs as returned provenance.
    """
    parts = ([header] if header is not None else []) + list(entries)
    full = "\n".join(parts)
    out, truncated = truncate_to_tokens(full, budget)
    if not truncated:
        return out, False, ["full"] * len(entries)
    head = out[: len(out) - len(TRUNCATION_MARKER)] if out.endswith(TRUNCATION_MARKER) else out
    visible = len(head) if full.startswith(head) else len(os.path.commonprefix([full, head]))
    pos = (len(header) + 1) if header is not None else 0
    vis: list[Literal["full", "partial", "hidden"]] = []
    for e in entries:
        end = pos + len(e)
        if end <= visible:
            vis.append("full")
        elif pos < visible:
            vis.append("partial")
        else:
            vis.append("hidden")
        pos = end + 1
    return out, True, vis


# ------------------------------------------------------------------------ file view


class FileView:
    """Read operations (list/read/search) over a manifest, shared by backends.

    Subclasses set ``kind`` and the permission texts and implement mutations.
    The manifest dict is never mutated in place: a mutation installs a new
    dict, so a ``MemorySnapshotRef`` taken before it is unaffected.
    """

    kind: ClassVar[Literal["workspace", "archive"]]
    read_only_text: ClassVar[str] = PERMISSION_READ_ONLY_TEXT
    unavailable_text: ClassVar[str] = PERMISSION_UNAVAILABLE_TEXT

    capability: Capability

    def __init__(
        self,
        blobs: BlobStore,
        manifest: Mapping[str, str] | None,
        result_token_budget: int,
        capability: Capability,
        _text_cache: dict[str, str] | None = None,
    ) -> None:
        if capability not in _CAPABILITIES:
            raise ValueError(f"unknown capability {capability!r}")
        if isinstance(result_token_budget, bool) or not isinstance(result_token_budget, int):
            raise ValueError("result_token_budget must be an int")
        if result_token_budget < MIN_RESULT_TOKEN_BUDGET:
            raise ValueError(f"result_token_budget must be >= {MIN_RESULT_TOKEN_BUDGET}")
        man = dict(manifest or {})
        for p, d in man.items():
            reason = validate_path(p)
            if reason is not None:
                raise ValueError(f"manifest contains an invalid path {p!r} ({reason})")
            if not isinstance(d, str) or not _DIGEST_RE.fullmatch(d):
                raise ValueError(f"manifest digest for {p!r} is not a sha256 hex digest")
        self._blobs = blobs
        self._manifest: dict[str, str] = dict(sorted(man.items()))
        self._budget = result_token_budget
        self.capability = capability
        # digest -> decoded text; safe to share because blobs are content-addressed.
        self._texts: dict[str, str] = _text_cache if _text_cache is not None else {}

    # ---------------------------------------------------------------- researcher API

    @property
    def result_token_budget(self) -> int:
        return self._budget

    @property
    def manifest(self) -> dict[str, str]:
        """Copy of the current manifest (path -> sha256)."""
        return dict(self._manifest)

    @property
    def version(self) -> str:
        return MemorySnapshotRef.make(self.kind, self._manifest).version

    def snapshot(self) -> MemorySnapshotRef:
        return MemorySnapshotRef.make(self.kind, self._manifest)

    def file_text(self, path: str) -> str:
        """Researcher-only full text of a file (raises ``KeyError`` if absent)."""
        return self._text_of(self._manifest[path])

    def files(self) -> dict[str, str]:
        """Researcher-only mapping path -> text for the current version."""
        return {p: self._text_of(d) for p, d in self._manifest.items()}

    def storage_bytes(self) -> int:
        """Total UTF-8 bytes of all files in the current version."""
        return sum(self._size_of(d) for d in self._manifest.values())

    # -------------------------------------------------------------------- internals

    def _text_of(self, digest: str) -> str:
        cached = self._texts.get(digest)
        if cached is not None:
            return cached
        try:
            data = self._blobs.get_blob(digest)
        except KeyError as exc:
            raise MemoryIntegrityError(f"blob {digest} is missing") from exc
        if sha256_hex(data) != digest:
            raise MemoryIntegrityError(f"blob {digest} does not match its content address")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MemoryIntegrityError(f"blob {digest} is not UTF-8") from exc
        self._texts[digest] = text
        return text

    def _size_of(self, digest: str) -> int:
        return len(self._text_of(digest).encode("utf-8"))

    def _meta(self, op: str, *, path: Any = None, paths: Sequence[str] = (),
              version_before: str, version_after: str | None = None, nbytes: int = 0,
              **extra: Any) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "op": op,
            "kind": self.kind,
            "capability": self.capability,
            "path": audit_repr(path),
            "paths": list(paths),
            "version_before": version_before,
            "version_after": version_before if version_after is None else version_after,
            "bytes": nbytes,
        }
        meta.update(extra)
        return meta

    def _finish(self, ok: bool, text: str, error_code: str | None, meta: dict[str, Any]) -> PublicToolResult:
        out, truncated = truncate_to_tokens(text, self._budget)
        meta.setdefault("truncated", truncated)
        return PublicToolResult(ok=ok, text=out, error_code=error_code, meta=meta)

    def _error(self, op: str, code: str, text: str, **meta_kw: Any) -> PublicToolResult:
        v = self.version
        meta = self._meta(op, version_before=v, version_after=v, **meta_kw)
        meta["error"] = code
        return self._finish(False, text, code, meta)

    def _gate(self, op: str, *, mutating: bool, path: Any = None) -> PublicToolResult | None:
        """Capability check, applied before any argument validation."""
        if self.capability == "unavailable":
            return self._error(op, "permission_denied", self.unavailable_text, path=path, denied=True)
        if mutating and self.capability != "read_write":
            return self._error(op, "permission_denied", self.read_only_text, path=path, denied=True)
        return None

    # --------------------------------------------------------------------- read ops

    def list_files(self, prefix: str | None = None) -> PublicToolResult:
        """List files (optionally those whose path starts with ``prefix``)."""
        denied = self._gate("list", mutating=False, path=prefix)
        if denied is not None:
            return denied
        if prefix is not None and not isinstance(prefix, str):
            return self._error("list", "invalid_path", INVALID_PATH_TEXT, path=prefix)
        pre = prefix or ""
        v = self.version
        selected = [p for p in self._manifest if p.startswith(pre)]
        if not selected:
            meta = self._meta("list", path=prefix, version_before=v, prefix=pre, listed_paths=[])
            return self._finish(True, "No files.", None, meta)
        entries: list[str] = []
        total = 0
        for p in selected:
            text = self._text_of(self._manifest[p])
            b = len(text.encode("utf-8"))
            total += b
            entries.append(f"{p} ({_plural(b, 'byte')}, {_plural(len(split_lines(text)), 'line')})")
        out, truncated, vis = render_entries(f"{_plural(len(selected), 'file')}:", entries, self._budget)
        visible_paths = [p for p, s in zip(selected, vis) if s != "hidden"]
        meta = self._meta(
            "list", path=prefix, paths=visible_paths, version_before=v, nbytes=total,
            prefix=pre, listed_paths=selected, visibility=dict(zip(selected, vis)), truncated=truncated,
        )
        return PublicToolResult(ok=True, text=out, error_code=None, meta=meta)

    def read(self, path: str, start_line: int | None = None, max_lines: int | None = None) -> PublicToolResult:
        """Return numbered lines ``start_line .. start_line+max_lines-1`` of a file.

        Defaults: start 1, 200 lines; ``max_lines`` above 500 is treated as 500.
        A start beyond the last line is ``bad_range`` unless the file is empty.
        """
        denied = self._gate("read", mutating=False, path=path)
        if denied is not None:
            return denied
        if validate_path(path) is not None:
            return self._error("read", "invalid_path", INVALID_PATH_TEXT, path=path)
        start = 1 if start_line is None else start_line
        count = DEFAULT_READ_LINES if max_lines is None else max_lines
        for x in (start, count):
            if isinstance(x, bool) or not isinstance(x, int) or x < 1:
                return self._error("read", "bad_range", BAD_RANGE_ARGS_TEXT, path=path,
                                   start_line=audit_repr(start_line), max_lines=audit_repr(max_lines))
        count = min(count, MAX_READ_LINES)
        digest = self._manifest.get(path)
        if digest is None:
            return self._error("read", "not_found", f"No such file: {path}.", path=path)
        text = self._text_of(digest)
        nbytes = len(text.encode("utf-8"))
        lines = split_lines(text)
        v = self.version
        if not lines:
            meta = self._meta("read", path=path, paths=[path], version_before=v, nbytes=nbytes,
                              digest=digest, total_lines=0, lines_returned=None)
            return self._finish(True, f"{path} is empty.", None, meta)
        if start > len(lines):
            return self._error(
                "read", "bad_range",
                f"Line range out of bounds: {path} has {_plural(len(lines), 'line')}; "
                f"start_line must be between 1 and {len(lines)}.",
                path=path, start_line=start, total_lines=len(lines),
            )
        end = min(len(lines), start + count - 1)
        entries = [f"{n}| {lines[n - 1]}" for n in range(start, end + 1)]
        out, truncated, vis = render_entries(f"{path}, lines {start}-{end} of {len(lines)}:", entries, self._budget)
        shown = [start + i for i, s in enumerate(vis) if s != "hidden"]
        meta = self._meta(
            "read", path=path, paths=[path] if shown else [], version_before=v, nbytes=nbytes,
            digest=digest, total_lines=len(lines), lines_requested=[start, start + count - 1],
            lines_returned=[shown[0], shown[-1]] if shown else None,
            last_line_partial=bool(shown) and vis[shown[-1] - start] == "partial",
            truncated=truncated,
        )
        return PublicToolResult(ok=True, text=out, error_code=None, meta=meta)

    def search(self, query: str, limit: int | None = None) -> PublicToolResult:
        """Deterministic lexical line search (rules in ``memory.search``)."""
        denied = self._gate("search", mutating=False)
        if denied is not None:
            return denied
        try:
            n = resolve_limit(limit)
            files = {p: self._text_of(d) for p, d in self._manifest.items()}
            hits = lexical_search(files, query, n)
        except SearchError as exc:
            return self._error("search", exc.code, exc.message, query=audit_repr(query), limit=audit_repr(limit))
        v = self.version
        searched = sum(len(t.encode("utf-8")) for t in files.values())
        if not hits:
            meta = self._meta("search", version_before=v, nbytes=searched, query=query,
                              query_tokens=sorted(set(tokenize(query))), limit=n, hits=[])
            return self._finish(True, "No matches.", None, meta)
        entries = [f"{h.path}:{h.line_no}: {h.line_text}" for h in hits]
        out, truncated, vis = render_entries(None, entries, self._budget)
        hit_meta = [
            {"path": h.path, "line": h.line_no, "n_matched": h.n_matched, "visibility": s}
            for h, s in zip(hits, vis)
        ]
        visible_paths = sorted({h.path for h, s in zip(hits, vis) if s != "hidden"})
        meta = self._meta(
            "search", paths=visible_paths, version_before=v, nbytes=searched, query=query,
            query_tokens=sorted(set(tokenize(query))), limit=n, hits=hit_meta, truncated=truncated,
        )
        return PublicToolResult(ok=True, text=out, error_code=None, meta=meta)


# ------------------------------------------------------------------------ workspace


class WorkspaceBackend(FileView):
    """Self-organized virtual files (condition ``self_organized``).

    Starts empty unless a manifest is supplied (checkpoint restore or an
    audited intervention edit).  Only explicit agent ``write``/``delete`` calls
    change it.  Quotas apply to writes: per-file bytes, total bytes, and file
    count; exact boundary values are allowed.  ``capability='read_only'`` is
    used in evaluation branches (reads allowed, persistent writes denied);
    ``'unavailable'`` denies every call.
    """

    kind: ClassVar[Literal["workspace"]] = "workspace"

    def __init__(
        self,
        blobs: BlobStore,
        *,
        max_files: int,
        max_file_bytes: int,
        max_total_bytes: int,
        result_token_budget: int = 1000,
        manifest: Mapping[str, str] | None = None,
        capability: Capability = "read_write",
        _text_cache: dict[str, str] | None = None,
    ) -> None:
        for name, val in (("max_files", max_files), ("max_file_bytes", max_file_bytes),
                          ("max_total_bytes", max_total_bytes)):
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be a non-negative int")
        super().__init__(blobs, manifest, result_token_budget, capability, _text_cache)
        self.max_files = max_files
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes

    @classmethod
    def from_limits(
        cls,
        blobs: BlobStore,
        limits: LimitsConfig,
        *,
        result_token_budget: int = 1000,
        manifest: Mapping[str, str] | None = None,
        capability: Capability = "read_write",
    ) -> "WorkspaceBackend":
        """Construct with the quotas of a ``LimitsConfig``."""
        return cls(
            blobs,
            max_files=limits.max_workspace_files,
            max_file_bytes=limits.max_file_bytes,
            max_total_bytes=limits.max_workspace_bytes,
            result_token_budget=result_token_budget,
            manifest=manifest,
            capability=capability,
        )

    @classmethod
    def from_snapshot(cls, blobs: BlobStore, snap: MemorySnapshotRef, **limits: Any) -> "WorkspaceBackend":
        """Restore a workspace from a committed snapshot (version re-verified)."""
        if snap.kind != "workspace":
            raise ValueError(f"snapshot kind {snap.kind!r} is not a workspace")
        if MemorySnapshotRef.make("workspace", snap.manifest).version != snap.version:
            raise MemoryIntegrityError("snapshot version does not match its manifest")
        return cls(blobs, manifest=snap.manifest, **limits)

    def limits(self) -> dict[str, int]:
        return {
            "max_files": self.max_files,
            "max_file_bytes": self.max_file_bytes,
            "max_total_bytes": self.max_total_bytes,
            "result_token_budget": self._budget,
        }

    def with_capability(self, capability: Capability) -> "WorkspaceBackend":
        """A new backend over the same blobs and the same current manifest.

        The two backends are independent afterwards: a write through one never
        changes the other's manifest.
        """
        return WorkspaceBackend(
            self._blobs,
            max_files=self.max_files,
            max_file_bytes=self.max_file_bytes,
            max_total_bytes=self.max_total_bytes,
            result_token_budget=self._budget,
            manifest=self._manifest,
            capability=capability,
            _text_cache=self._texts,
        )

    # ------------------------------------------------------------------ mutations

    def write(self, path: str, content: str) -> PublicToolResult:
        """Create or overwrite a whole file with UTF-8 ``content``.

        Checks, in order: permission, path, content encoding, per-file bytes
        (``file_too_large``), file count for a new path (``quota_files``), total
        bytes after the write (``quota_bytes``).  A failed write stores nothing
        and leaves the version unchanged.
        """
        denied = self._gate("write", mutating=True, path=path)
        if denied is not None:
            return denied
        if validate_path(path) is not None:
            return self._error("write", "invalid_path", INVALID_PATH_TEXT, path=path)
        if not isinstance(content, str):
            return self._error("write", "invalid_content", INVALID_CONTENT_TEXT, path=path)
        try:
            data = content.encode("utf-8")
        except UnicodeEncodeError:
            return self._error("write", "invalid_content", INVALID_CONTENT_TEXT, path=path)
        size = len(data)
        if size > self.max_file_bytes:
            return self._error(
                "write", "file_too_large",
                f"File too large: the content is {_plural(size, 'byte')}; "
                f"the per-file limit is {_plural(self.max_file_bytes, 'byte')}.",
                path=path, attempted_bytes=size,
            )
        old_digest = self._manifest.get(path)
        if old_digest is None and len(self._manifest) + 1 > self.max_files:
            return self._error(
                "write", "quota_files",
                f"File limit reached: at most {_plural(self.max_files, 'file')} can exist.",
                path=path, attempted_bytes=size,
            )
        old_size = self._size_of(old_digest) if old_digest is not None else 0
        new_total = self.storage_bytes() - old_size + size
        if new_total > self.max_total_bytes:
            return self._error(
                "write", "quota_bytes",
                f"Storage limit reached: total file size would be {_plural(new_total, 'byte')}; "
                f"the limit is {_plural(self.max_total_bytes, 'byte')}.",
                path=path, attempted_bytes=size,
            )
        v_before = self.version
        digest = self._blobs.put_blob(data)
        if digest != sha256_hex(data):
            raise MemoryIntegrityError("blob store returned a digest that is not the content sha256")
        self._texts.setdefault(digest, content)
        new_manifest = dict(self._manifest)
        new_manifest[path] = digest
        self._manifest = dict(sorted(new_manifest.items()))
        v_after = self.version
        meta = self._meta(
            "write", path=path, paths=[path], version_before=v_before, version_after=v_after, nbytes=size,
            digest=digest, previous_digest=old_digest, created=old_digest is None,
            changed=v_before != v_after, total_bytes=new_total, file_count=len(self._manifest),
        )
        return self._finish(True, f"Wrote {path} ({_plural(size, 'byte')}).", None, meta)

    def delete(self, path: str) -> PublicToolResult:
        """Remove a file; ``not_found`` if it does not exist."""
        denied = self._gate("delete", mutating=True, path=path)
        if denied is not None:
            return denied
        if validate_path(path) is not None:
            return self._error("delete", "invalid_path", INVALID_PATH_TEXT, path=path)
        old_digest = self._manifest.get(path)
        if old_digest is None:
            return self._error("delete", "not_found", f"No such file: {path}.", path=path)
        v_before = self.version
        size = self._size_of(old_digest)
        self._manifest = {p: d for p, d in self._manifest.items() if p != path}
        meta = self._meta(
            "delete", path=path, paths=[path], version_before=v_before, version_after=self.version,
            nbytes=size, previous_digest=old_digest, file_count=len(self._manifest),
        )
        return self._finish(True, f"Deleted {path}.", None, meta)
