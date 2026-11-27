"""Memory backends: path safety, isolation, versioning, quotas, reads, search,
truncation, raw-archive immutability, and condition-level permission rules.

Expected values below are derived by hand from the documented rules (plan 5.1,
``memory/search.py`` and ``memory/workspace.py`` docstrings), not by calling
the implementation a second time.
"""

from __future__ import annotations

import builtins
import hashlib
import io
import os
import pathlib

import pytest

from dungeon_gourmet.config import LimitsConfig
from dungeon_gourmet.memory.archive import ARCHIVE_READ_ONLY_TEXT, ArchiveAppendError, ArchiveBackend
from dungeon_gourmet.memory.base import DictBlobStore, MemorySnapshotRef
from dungeon_gourmet.memory.none import NoMemoryBackend
from dungeon_gourmet.memory.search import SearchError, search, split_lines, tokenize
from dungeon_gourmet.memory.workspace import (
    PERMISSION_READ_ONLY_TEXT,
    PERMISSION_UNAVAILABLE_TEXT,
    MemoryIntegrityError,
    WorkspaceBackend,
    validate_path,
)
from dungeon_gourmet.tokens import TRUNCATION_MARKER, count_tokens

TOOL_OPS = ("list_files", "read", "search", "write", "delete")


class CountingBlobs(DictBlobStore):
    """Blob store that records every put, to prove failed writes store nothing."""

    def __init__(self) -> None:
        super().__init__()
        self.puts = 0

    def put_blob(self, data: bytes) -> str:
        self.puts += 1
        return super().put_blob(data)


def ws(blobs=None, **kw) -> WorkspaceBackend:
    limits = dict(max_files=64, max_file_bytes=131072, max_total_bytes=1048576)
    limits.update(kw)
    return WorkspaceBackend(blobs if blobs is not None else DictBlobStore(), **limits)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ path rules

INVALID_PATHS = [
    "",
    "/etc/passwd",
    "/abs.txt",
    "../secret",
    "a/../../b",
    "notes/..",
    "./a",
    "a/./b",
    ".",
    "..",
    "a//b",
    "a/",
    "C:/Windows/x",
    "C:\\x",
    "a\\b",
    "x" * 129,
    "a\nb",
    "tab\tname",
    "na\u00efve.txt",
    "nul\x00byte",
    "~/.ssh/id_rsa",
    "a:b",
    "$HOME",
    "*",
    None,
    5,
    ["a"],
]

VALID_PATHS = ["a", "notes/rules.txt", "x" * 128, "a b/c-d_e.f", "...", "a..b/c", ".hidden", "1/2/3/4"]


@pytest.mark.parametrize("path", INVALID_PATHS, ids=repr)
def test_invalid_paths_rejected_everywhere_without_side_effects(path):
    blobs = CountingBlobs()
    w = ws(blobs)
    assert w.write("ok.txt", "keep").ok
    v, puts = w.version, blobs.puts
    for result in (w.write(path, "data"), w.read(path), w.delete(path)):
        assert not result.ok
        assert result.error_code == "invalid_path"
        assert result.text.startswith("Invalid path:")
        assert result.meta["version_before"] == result.meta["version_after"] == v
    assert w.version == v and blobs.puts == puts
    assert sorted(w.manifest) == ["ok.txt"]


@pytest.mark.parametrize("path", VALID_PATHS)
def test_valid_paths_round_trip(path):
    w = ws()
    assert validate_path(path) is None
    r = w.write(path, "content\n")
    assert r.ok, r.text
    assert w.read(path).text == f"{path}, lines 1-1 of 1:\n1| content"


def test_no_host_filesystem_access(monkeypatch):
    """Tool operations never touch host files: paths are only manifest keys.

    A real repository file name (``pyproject.toml``) is not readable, and a
    write creates nothing on disk, while every host file/directory primitive
    is patched to fail.
    """
    assert os.path.exists("pyproject.toml")  # pytest runs from the repository root
    w = ws()
    w.write("seed.txt", "alpha beta")
    count_tokens("warm the tokenizer cache before forbidding file access")

    def forbidden(*a, **k):
        raise AssertionError(f"host file access attempted: {a!r}")

    for target, name in ((builtins, "open"), (io, "open"), (os, "open"), (os, "listdir"),
                         (os, "scandir"), (os, "stat"), (pathlib.Path, "open")):
        monkeypatch.setattr(target, name, forbidden)

    assert w.read("pyproject.toml").error_code == "not_found"
    assert w.search("dependencies").text == "No matches."
    assert w.write("escape_canary.txt", "x").ok
    assert w.list_files().text.splitlines()[0] == "2 files:"
    assert w.delete("escape_canary.txt").ok
    monkeypatch.undo()
    assert not os.path.exists("escape_canary.txt")


# ------------------------------------------------------------------ isolation


def test_two_workspaces_on_one_blob_store_are_independent():
    blobs = DictBlobStore()
    a, b = ws(blobs), ws(blobs)
    a.write("shared.txt", "from run A")
    b.write("shared.txt", "from run B")
    a.write("only_a.txt", "A private")
    assert a.read("shared.txt").text.endswith("1| from run A")
    assert b.read("shared.txt").text.endswith("1| from run B")
    assert b.read("only_a.txt").error_code == "not_found"
    assert b.search("private").text == "No matches."
    assert "only_a.txt" not in b.list_files().text
    # Identical content shares a blob, but deleting in one run leaves the other intact.
    b.write("same.txt", "A private")
    a.delete("only_a.txt")
    assert b.read("same.txt").text.endswith("1| A private")
    assert a.version != b.version


def test_with_capability_copy_does_not_follow_later_writes():
    w = ws()
    w.write("a.txt", "one")
    ro = w.with_capability("read_only")
    assert ro.version == w.version
    w.write("b.txt", "two")
    w.write("a.txt", "changed")
    assert ro.read("b.txt").error_code == "not_found"
    assert ro.read("a.txt").text.endswith("1| one")
    assert ro.version != w.version


# ------------------------------------------------------------------ versions


def test_version_changes_exactly_on_successful_mutation():
    w = ws(max_files=2, max_file_bytes=10, max_total_bytes=15)
    empty = MemorySnapshotRef.make("workspace", {}).version
    assert w.version == empty

    def step(result, should_change):
        before = result.meta["version_before"]
        after = result.meta["version_after"]
        assert after == w.version
        assert (before != after) is should_change, result
        return result

    step(w.write("a", "12345"), True)  # create
    v_a = w.version
    step(w.write("a", "12345"), False)  # identical content -> identical manifest
    step(w.write("a", "123456"), True)  # overwrite
    step(w.write("big", "x" * 11), False)  # file_too_large
    step(w.write("b", "x" * 10), False)  # 6 + 10 > 15 total
    step(w.write("b", "x" * 9), True)
    step(w.write("c", "x"), False)  # third file
    step(w.read("a"), False)
    step(w.list_files(), False)
    step(w.search("x"), False)
    step(w.delete("missing"), False)
    step(w.delete("b"), True)
    step(w.write("a", "12345"), True)
    assert w.version == v_a  # same manifest as before -> same version id
    step(w.delete("a"), True)
    assert w.version == empty


def test_snapshots_are_immutable_and_restorable():
    blobs = DictBlobStore()
    w = ws(blobs)
    w.write("rules.txt", "line one\nline two\n")
    snap = w.snapshot()
    w.write("rules.txt", "overwritten")
    w.write("extra.txt", "more")
    assert snap.manifest == {"rules.txt": sha("line one\nline two\n")}
    assert snap.version == MemorySnapshotRef.make("workspace", {"rules.txt": sha("line one\nline two\n")}).version
    restored = WorkspaceBackend.from_snapshot(blobs, snap, max_files=64, max_file_bytes=131072, max_total_bytes=1048576)
    assert restored.read("rules.txt").text == "rules.txt, lines 1-2 of 2:\n1| line one\n2| line two"
    assert restored.read("extra.txt").error_code == "not_found"
    tampered = MemorySnapshotRef(kind="workspace", manifest=w.manifest, version=snap.version)
    with pytest.raises(MemoryIntegrityError):
        WorkspaceBackend.from_snapshot(blobs, tampered, max_files=64, max_file_bytes=131072, max_total_bytes=1048576)
    with pytest.raises(ValueError):
        WorkspaceBackend.from_snapshot(blobs, MemorySnapshotRef.make("archive", {}), max_files=1,
                                       max_file_bytes=1, max_total_bytes=1)


def test_corrupted_blob_is_an_integrity_error_not_a_tool_result():
    class Corrupt(DictBlobStore):
        def get_blob(self, digest):
            return b"tampered"

    blobs = Corrupt()
    w = ws(blobs)
    w.write("a.txt", "original")
    fresh = WorkspaceBackend(blobs, max_files=4, max_file_bytes=100, max_total_bytes=100, manifest=w.manifest)
    with pytest.raises(MemoryIntegrityError):
        fresh.read("a.txt")


# ------------------------------------------------------------------ quotas


def test_per_file_byte_quota_is_exact_and_counts_utf8_bytes():
    blobs = CountingBlobs()
    w = ws(blobs, max_file_bytes=10)
    assert w.write("a", "x" * 10).ok
    r = w.write("b", "x" * 11)
    assert r.error_code == "file_too_large"
    assert r.text == "File too large: the content is 11 bytes; the per-file limit is 10 bytes."
    assert w.write("c", "\u00e9" * 5).ok  # 5 characters, 10 bytes
    puts = blobs.puts
    assert w.write("d", "\u00e9" * 5 + "a").error_code == "file_too_large"  # 11 bytes
    assert blobs.puts == puts


def test_file_count_quota_is_exact_and_allows_overwrite():
    w = ws(max_files=2)
    assert w.write("one", "1").ok and w.write("two", "2").ok
    r = w.write("three", "3")
    assert (r.ok, r.error_code, r.text) == (False, "quota_files", "File limit reached: at most 2 files can exist.")
    assert w.write("two", "overwrite is fine").ok
    assert w.delete("one").ok
    assert w.write("three", "3").ok


def test_total_byte_quota_is_exact_and_overwrite_frees_space():
    blobs = CountingBlobs()
    w = ws(blobs, max_total_bytes=25, max_file_bytes=20)
    assert w.write("a", "x" * 20).ok
    assert w.write("b", "x" * 5).ok  # total exactly 25
    puts = blobs.puts
    r = w.write("c", "x")
    assert r.error_code == "quota_bytes"
    assert r.text == "Storage limit reached: total file size would be 26 bytes; the limit is 25 bytes."
    assert blobs.puts == puts
    assert w.write("a", "x" * 10).ok  # replaces 20 bytes with 10 -> total 15
    assert w.write("c", "x" * 10).ok  # total 25 again
    assert w.storage_bytes() == 25


def test_quota_error_precedence():
    w = ws(max_files=1, max_file_bytes=5, max_total_bytes=5)
    w.write("a", "x")
    assert w.write("b", "x" * 6).error_code == "file_too_large"  # checked before file count
    assert w.write("b", "x").error_code == "quota_files"  # checked before total bytes


def test_from_limits_uses_config_quotas():
    limits = LimitsConfig(max_workspace_files=1, max_file_bytes=3, max_workspace_bytes=3)
    w = WorkspaceBackend.from_limits(DictBlobStore(), limits)
    assert (w.max_files, w.max_file_bytes, w.max_total_bytes) == (1, 3, 3)
    assert w.write("a", "abcd").error_code == "file_too_large"


def test_invalid_content_rejected():
    w = ws()
    assert w.write("a", "lone surrogate \ud800").error_code == "invalid_content"
    assert w.write("a", None).error_code == "invalid_content"  # type: ignore[arg-type]
    assert w.manifest == {}


# ------------------------------------------------------------------ reading


def test_line_splitting_rule():
    assert split_lines("") == []
    assert split_lines("a") == ["a"]
    assert split_lines("a\n") == ["a"]
    assert split_lines("a\n\n") == ["a", ""]
    assert split_lines("a\r\nb\r\n") == ["a", "b"]
    assert split_lines("\n") == [""]


def test_read_ranges():
    w = ws()
    w.write("f.txt", "l1\nl2\nl3\nl4\nl5\n")
    assert w.read("f.txt").text == "f.txt, lines 1-5 of 5:\n1| l1\n2| l2\n3| l3\n4| l4\n5| l5"
    assert w.read("f.txt", 2, 2).text == "f.txt, lines 2-3 of 5:\n2| l2\n3| l3"
    assert w.read("f.txt", 4, 100).text == "f.txt, lines 4-5 of 5:\n4| l4\n5| l5"
    assert w.read("f.txt", 5).text == "f.txt, lines 5-5 of 5:\n5| l5"
    r = w.read("f.txt", 6)
    assert (r.error_code, r.text) == (
        "bad_range", "Line range out of bounds: f.txt has 5 lines; start_line must be between 1 and 5.")
    for start, count in ((0, None), (-1, None), (1, 0), (True, None), (1.5, None), ("2", None)):
        assert w.read("f.txt", start, count).error_code == "bad_range"
    meta = w.read("f.txt", 2, 2).meta
    assert meta["lines_returned"] == [2, 3] and meta["total_lines"] == 5 and meta["paths"] == ["f.txt"]
    assert w.read("nope.txt").error_code == "not_found"


def test_read_empty_file_and_blank_lines():
    w = ws()
    w.write("empty.txt", "")
    assert w.read("empty.txt").text == "empty.txt is empty."
    assert w.read("empty.txt", 7).ok  # out-of-range start is not an error for an empty file
    w.write("blank.txt", "a\n\nb")
    assert w.read("blank.txt").text == "blank.txt, lines 1-3 of 3:\n1| a\n2| \n3| b"


def test_read_line_count_default_and_ceiling():
    w = WorkspaceBackend(DictBlobStore(), max_files=4, max_file_bytes=10**6, max_total_bytes=10**6,
                         result_token_budget=100_000)
    w.write("long.txt", "".join(f"row {i}\n" for i in range(1, 601)))
    assert w.read("long.txt").text.splitlines()[0] == "long.txt, lines 1-200 of 600:"
    capped = w.read("long.txt", 1, 10_000).text.splitlines()
    assert capped[0] == "long.txt, lines 1-500 of 600:" and capped[-1] == "500| row 500"
    assert w.read("long.txt", 550, 10_000).text.splitlines()[-1] == "600| row 600"


def test_list_format_and_prefix():
    w = ws()
    assert w.list_files().text == "No files."
    w.write("notes/b.txt", "x")
    w.write("notes/a.txt", "two\nlines\n")
    w.write("top.txt", "")
    assert w.list_files().text == (
        "3 files:\nnotes/a.txt (10 bytes, 2 lines)\nnotes/b.txt (1 byte, 1 line)\ntop.txt (0 bytes, 0 lines)")
    assert w.list_files("notes/").text == "2 files:\nnotes/a.txt (10 bytes, 2 lines)\nnotes/b.txt (1 byte, 1 line)"
    assert w.list_files("zzz").text == "No files."
    w.write("Z.txt", "z")
    assert w.list_files().text.splitlines()[1].startswith("Z.txt")  # code-point order: 'Z' < 'n'


def test_write_and_delete_texts_and_meta():
    w = ws()
    r = w.write("a.txt", "h\u00e9")
    assert r.text == "Wrote a.txt (3 bytes)."
    assert r.meta["digest"] == sha("h\u00e9") and r.meta["created"] is True and r.meta["bytes"] == 3
    assert r.meta["op"] == "write" and r.meta["paths"] == ["a.txt"]
    r2 = w.write("a.txt", "x")
    assert r2.meta["created"] is False and r2.meta["previous_digest"] == sha("h\u00e9")
    d = w.delete("a.txt")
    assert d.text == "Deleted a.txt." and d.meta["bytes"] == 1
    assert w.delete("a.txt").text == "No such file: a.txt."


# ------------------------------------------------------------------ search


def test_tokenization_rule():
    assert tokenize("Roast-2x, ROAST!") == ["roast", "2x", "roast"]
    assert tokenize("Cr\u00e8me br\u00fbl\u00e9e") == ["cr", "me", "br", "l", "e"]  # only a-z0-9 form tokens
    assert tokenize("  ... ") == []


def test_search_ranking_and_tie_breaking_by_hand():
    files = {
        "b.txt": "boil the moss\nroast moss then boil\nnothing here",
        "a.txt": "Moss: ROAST.\nroasted moss\nboil",
    }
    # distinct matches: b:2 -> 3; a:1 -> 2 (moss, roast); b:1 -> 2 (boil, moss);
    # a:2 -> 1 ('roasted' is not 'roast'); a:3 -> 1; b:3 -> 0.
    hits = search(files, "roast boil moss")
    assert [(h.path, h.line_no, h.n_matched) for h in hits] == [
        ("b.txt", 2, 3), ("a.txt", 1, 2), ("b.txt", 1, 2), ("a.txt", 2, 1), ("a.txt", 3, 1)]
    w = ws()
    for p, c in files.items():
        w.write(p, c)
    assert w.search("roast boil moss").text == (
        "b.txt:2: roast moss then boil\na.txt:1: Moss: ROAST.\nb.txt:1: boil the moss\n"
        "a.txt:2: roasted moss\na.txt:3: boil")
    assert w.search("roast boil moss", 2).text == "b.txt:2: roast moss then boil\na.txt:1: Moss: ROAST."
    assert w.search("MOSS moss Moss").text == w.search("moss").text  # duplicates count once
    assert w.search("zebra").text == "No matches."
    upper = search({"a.txt": "k", "B.txt": "k"}, "k")
    assert [h.path for h in upper] == ["B.txt", "a.txt"]


def test_search_limit_rules():
    files = {f"f{i:02d}": "match" for i in range(60)}
    assert len(search(files, "match")) == 10
    assert len(search(files, "match", 100)) == 50
    assert len(search(files, "match", 3)) == 3
    for bad in (0, -1, True, 2.5):
        with pytest.raises(SearchError) as exc:
            search(files, "match", bad)
        assert exc.value.code == "bad_limit"
    w = ws()
    w.write("a", "match")
    assert w.search("match", 0).error_code == "bad_limit"


@pytest.mark.parametrize("query", ["", "   ", "!!! ---", "\u00e9\u00e8"])
def test_search_empty_query(query):
    w = ws()
    w.write("a", "anything")
    r = w.search(query)
    assert (r.ok, r.error_code) == (False, "empty_query")


def test_search_snippet_cut_but_matching_uses_full_line():
    line = "a" * 230 + " needle"
    hits = search({"f": line}, "needle")
    assert len(hits) == 1
    assert hits[0].line_text == "a" * 200 + " [...]"
    assert hits[0].n_matched == 1


# ------------------------------------------------------------------ truncation


def test_truncation_is_deterministic_and_within_budget():
    content = "".join(f"entry {i}: roast the moss before boiling it, then rest\n" for i in range(400))
    outs = []
    for _ in range(2):
        w = WorkspaceBackend(DictBlobStore(), max_files=4, max_file_bytes=10**6, max_total_bytes=10**6,
                             result_token_budget=60)
        w.write("log.txt", content)
        outs.append((w.read("log.txt").text, w.search("moss", 50).text, w.list_files().text))
    assert outs[0] == outs[1]
    read_text, search_text, _ = outs[0]
    for text in (read_text, search_text):
        assert text.endswith(TRUNCATION_MARKER)
        assert count_tokens(text) <= 60
    # Provenance: every line reported as returned is actually present, and the next is not.
    w = WorkspaceBackend(DictBlobStore(), max_files=4, max_file_bytes=10**6, max_total_bytes=10**6,
                         result_token_budget=60)
    w.write("log.txt", content)
    r = w.read("log.txt")
    first, last = r.meta["lines_returned"]
    assert first == 1 and r.meta["truncated"] is True
    full_lines = last - 1 if r.meta["last_line_partial"] else last
    for n in range(1, full_lines + 1):
        assert f"{n}| entry {n - 1}: roast the moss before boiling it, then rest" in r.text
    assert f"\n{last + 1}| " not in r.text


def test_untruncated_result_has_no_marker():
    w = ws()
    w.write("a", "short")
    r = w.read("a")
    assert not r.text.endswith(TRUNCATION_MARKER) and r.meta["truncated"] is False


# ------------------------------------------------------------------ capabilities


def test_read_only_workspace_denies_mutation_but_reads():
    rw = ws()
    rw.write("rules.txt", "alpha\nbeta gamma\n")
    ro = rw.with_capability("read_only")
    v = ro.version
    for r in (ro.write("rules.txt", "x"), ro.write("new.txt", "y"), ro.delete("rules.txt"),
              ro.write("../bad", "z"), ro.delete("")):
        assert (r.ok, r.error_code, r.text) == (False, "permission_denied", PERMISSION_READ_ONLY_TEXT)
        assert r.meta["version_before"] == r.meta["version_after"] == v
    assert ro.version == v
    assert ro.read("rules.txt").text == rw.read("rules.txt").text
    assert ro.search("gamma").text == rw.search("gamma").text == "rules.txt:2: beta gamma"
    assert ro.list_files().text == rw.list_files().text


def test_unavailable_workspace_and_no_memory_backend_deny_everything_identically():
    w = ws()
    w.write("a", "hidden content")
    unavailable = w.with_capability("unavailable")
    none = NoMemoryBackend()
    calls = {
        "list_files": ((None,), ("a",)),
        "read": (("a", None, None), ("a", 1, 1)),
        "search": (("hidden", None),),
        "write": (("a", "x"), ("b", "y")),
        "delete": (("a",),),
    }
    for backend in (unavailable, none):
        assert backend.capability == "unavailable"
        for op, arg_sets in calls.items():
            for args in arg_sets:
                r = getattr(backend, op)(*args)
                assert (r.ok, r.error_code, r.text) == (False, "permission_denied", PERMISSION_UNAVAILABLE_TEXT)
                assert "hidden" not in r.text
    assert unavailable.manifest == w.manifest  # nothing changed underneath
    snap = none.snapshot()
    assert (snap.kind, snap.manifest) == ("none", {})
    assert snap.version == MemorySnapshotRef.make("none", {}).version == none.version
    assert none.storage_bytes() == 0


def test_all_backends_expose_identical_tool_operations():
    blobs = DictBlobStore()
    for backend in (ws(blobs), ArchiveBackend(blobs), NoMemoryBackend()):
        for op in TOOL_OPS + ("snapshot",):
            assert callable(getattr(backend, op))


# ------------------------------------------------------------------ archive


def record_text(step: int) -> str:
    return f"step {step}: consume r{step}a -> health 100 (+0); satiety 59 (-1)\nevent id ev{step:04d}"


def test_archive_holds_300_records_without_dropping_early_steps():
    a = ArchiveBackend(DictBlobStore())
    for step in range(1, 301):
        snap = a.append_record(step, record_text(step))
        assert snap.kind == "archive" and len(snap.manifest) == step
    assert a.steps == list(range(1, 301))
    assert a.read("steps/step_0001.txt").text == (
        "steps/step_0001.txt, lines 1-2 of 2:\n1| " + record_text(1).replace("\n", "\n2| "))
    assert a.file_text("steps/step_0300.txt") == record_text(300)
    assert a.list_files().text.splitlines()[0] == "300 files:"
    assert a.list_files().text.splitlines()[1].startswith("steps/step_0001.txt")
    assert a.search("ev0001").text == "steps/step_0001.txt:2: event id ev0001"
    assert a.storage_bytes() == sum(len(record_text(s).encode()) for s in range(1, 301))


def test_archive_cannot_be_written_through_any_agent_operation():
    blobs = CountingBlobs()
    a = ArchiveBackend(blobs)
    a.append_record(1, record_text(1))
    v, puts = a.version, blobs.puts
    prose = "AGENT NOTE: class N is heat sensitive"
    results = [
        a.write("steps/step_0001.txt", prose),
        a.write("steps/step_0002.txt", prose),
        a.write("notes.txt", prose),
        a.delete("steps/step_0001.txt"),
        a.delete("nothing"),
    ]
    a.capability = "read_write"  # tampering with the attribute must not open a channel
    results += [a.write("notes.txt", prose), a.delete("steps/step_0001.txt")]
    for r in results:
        assert (r.ok, r.error_code, r.text) == (False, "permission_denied", ARCHIVE_READ_ONLY_TEXT)
    # Reads that carry agent text as arguments must not store anything either.
    assert a.list_files(prose).text == "No files."
    assert a.read(prose).error_code == "invalid_path"
    assert a.search(prose).text == "No matches."
    assert a.version == v and blobs.puts == puts
    assert a.search("heat sensitive").text == "No matches."
    assert a.file_text("steps/step_0001.txt") == record_text(1)


def test_archive_append_rules():
    a = ArchiveBackend(DictBlobStore())
    a.append_record(0, "start")
    a.append_record(5, "five")
    with pytest.raises(ArchiveAppendError):
        a.append_record(5, "duplicate")
    with pytest.raises(ArchiveAppendError):
        a.append_record(3, "out of order")
    for bad_step in (-1, 10_000, 2.0, True, "7"):
        with pytest.raises(ArchiveAppendError):
            a.append_record(bad_step, "x")  # type: ignore[arg-type]
    with pytest.raises(ArchiveAppendError):
        a.append_record(6, "bad \ud800")
    assert a.steps == [0, 5]
    assert a.file_text("steps/step_0005.txt") == "five"
    a.append_record(9999, "last")
    assert a.steps[-1] == 9999


def test_archive_stores_runner_text_verbatim_and_restores_from_snapshot():
    blobs = DictBlobStore()
    a = ArchiveBackend(blobs, result_token_budget=200)
    text = "move [r1a] -> room 2\r\n  trailing spaces  \n\u00e9"
    snap = a.append_record(1, text)
    assert a.file_text("steps/step_0001.txt") == text
    assert snap.manifest == {"steps/step_0001.txt": sha(text)}
    restored = ArchiveBackend.from_snapshot(blobs, snap, result_token_budget=200)
    assert restored.read("steps/step_0001.txt").text == a.read("steps/step_0001.txt").text
    with pytest.raises(ValueError):
        ArchiveBackend(blobs, manifest={"notes.txt": sha("x")})
    with pytest.raises(ValueError):
        ArchiveBackend.from_snapshot(blobs, MemorySnapshotRef.make("workspace", {}))


def test_archive_and_workspace_share_read_formats():
    blobs = DictBlobStore()
    a = ArchiveBackend(blobs)
    w = ws(blobs)
    a.append_record(1, "inspect r1a: cell pattern banded")
    w.write("steps/step_0001.txt", "inspect r1a: cell pattern banded")
    for op, args in (("list_files", (None,)), ("read", ("steps/step_0001.txt",)), ("search", ("banded",))):
        assert getattr(a, op)(*args).text == getattr(w, op)(*args).text


def test_constructor_validation():
    with pytest.raises(ValueError):
        WorkspaceBackend(DictBlobStore(), max_files=1, max_file_bytes=1, max_total_bytes=1, capability="admin")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        WorkspaceBackend(DictBlobStore(), max_files=1, max_file_bytes=1, max_total_bytes=1, result_token_budget=3)
    with pytest.raises(ValueError):
        WorkspaceBackend(DictBlobStore(), max_files=1, max_file_bytes=1, max_total_bytes=1,
                         manifest={"../x": "0" * 64})
    with pytest.raises(ValueError):
        WorkspaceBackend(DictBlobStore(), max_files=-1, max_file_bytes=1, max_total_bytes=1)
