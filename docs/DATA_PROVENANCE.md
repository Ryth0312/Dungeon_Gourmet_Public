# Data provenance (post-main step A0)

This file records where each live study came from, how it was preserved, what is shared in the repository,
and what can only be checked against the private originals. It contains no absolute local paths and no
credentials. All studies below used the live `luna` adapter (`gpt-6-luna`, Responses API) with identical
model request parameters: `store=false`, `parallel_tool_calls=false`, `tool_choice=required`,
`reasoning.effort=low`, `max_output_tokens=2048`, `include=["reasoning.encrypted_content"]`,
`prompt_cache_options={"mode":"explicit"}` (no breakpoints).

## Studies

| study directory | role | collection commit | tree at collection | config hash | protocol hash | `study.sqlite` bytes | source sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `artifacts/preflight` | live preflight | `f538857` | code untracked on top of the docs-only commit `f538857` | `1ff82cab…` | — | 352,256 | `b8f19aba6c4e8f76…` |
| `artifacts/pilot_r1` | pilot round 1 (3-call question limit, bank v1) | `f538857` | code untracked on top of `f538857` | `1ff82cab…` | — | 119,373,824 | `783b4cfc26dee291…` |
| `artifacts/pilot_r2` | pilot round 2 | `a59b432` | clean | `6169b99e…` | — | 188,747,776 | `a0217a2e6c9757c5…` |
| `artifacts/pilot` | pilot round 3 (the pilot named in the frozen protocol) | `bbeb5e5` | only `docs/PILOT_REPORT.md` modified | `6169b99e…` | — | 143,085,568 | `78ddcd85da2cdce8…` |
| `artifacts/main` | main collection and evaluation | `009ad68` | clean | `6169b99e…` | `d1d44cdd…` | 1,512,267,776 | `54d6d8b086e8914e…` |

Full 64-hex source and backup hashes, the backup checks, per-table database row counts and attempts by
status are in each bundle's `bundle_info.json` (under `source`; hashes also in `EXPORT.md`); spend ledger totals
are in each bundle's `ledger_summary.json`; the private `provenance.json` next to the backups holds the same
fields for all studies.

Code identity. The study manifests record per-component code hashes. Pilot round 3 and main have identical
hashes for every component that affects collection (`src/agent`, `src/env`, `src/evaluation`, `src/memory`,
`src/models`, `src/storage`, `src/tools`, `src/interventions`, `src/config.py`, `src/protocol.py`, prompts,
tool schemas, `uv.lock`); they differ only in `src/analysis` (offline analysis fixes made in `009ad68`).
Pilot rounds 1 and 2 ran on earlier code (see `docs/PILOT_REVISIONS.md`). The preflight and pilot round 1 both
ran on code that was not yet committed (the repository then held only the handoff documents); their manifests
differ from each other only in `src/tools`. The freeze commit `009ad68` and the
review head `bae89e9` have identical `src/`, `configs/`, `tests/`, `pyproject.toml` and `uv.lock`.

## Preservation

1. No study writer was active (no `dg` process; each study's exclusive lock was free; no non-empty WAL file).
2. `scripts/backup_studies.py` hashed every original `study.sqlite`, copied it with the SQLite online-backup
   API from a read-only, immutable connection, ran `PRAGMA integrity_check` on the copy (all `ok`), compared
   the per-table row counts (all equal) and re-hashed the original afterwards (unchanged for all five).
3. The backups, the sidecar files (study manifests, audits, reports, intervention manifests, run logs) and the
   frozen protocol are kept outside version control under `artifacts/backups/2026-11-26/`; a second copy of each
   database (`artifacts/work/<study>/`) is the working copy on which every later report and export ran. The
   original study directories were not opened read-write again.
4. Nothing in an original study was edited: no protocol hash, freeze check or study metadata was changed.
5. After review, `scripts/backup_studies.py` was hardened: it now holds each study's writer lock for the whole
   copy, writes to a temporary file and replaces an existing backup only after verification, re-checks the WAL,
   and refuses an output or working-copy location that overlaps an original study directory. The backups of
   record (2026-11-26) were made with the earlier version, under the conditions in step 1; every check passed.

The backups live on the same disk as the originals. Copying `artifacts/backups/` to separate storage is the
one preservation step left to the owner (see the pull request).

## What is shared and what is not

| shared in the repository (`results/`) | kept private (original environment only) |
| --- | --- |
| run, prediction, annotation, memory-operation, checkpoint-manifest and intervention tables; every tool event (agent-visible text, researcher metadata, simulator outcome); request/attempt metadata with usage, cost, latency and payload hashes (provider ids one-way hashed); stored question banks with labels; study manifests; ledger summaries; the collection-code audit; reports; the frozen protocol; a derived processing-history diagnostic; `SHA256SUMS` | request payload text, provider output items and `turn_items`, encrypted reasoning, raw provider usage objects, the SQLite databases and blob stores, `.env` |

Two verification tiers:

- **Bundle tier (anyone).** `scripts/reproduce_paper.py` recomputes every measured count, accuracy, paired
  difference, bootstrap interval, cost (including the preflight, `results/preflight`) and diagnostic in the paper
  from `results/` alone, without an API key.
  `SHA256SUMS` checks file integrity; it does not prove the authenticity of the collection.
- **Private tier (original data environment).** The full payload-isolation audit (`dg audit`: hidden-state
  canaries, decision isolation, history budget, label isolation, workspace replay, ledger, prediction
  re-derivation) needs the private databases. It was run on the working copies of main and the three pilot
  rounds; the complete results are in each bundle's `audit.json` (11/11 checks pass for all four). For main the
  auditing code is identical to the collection commit (`code_hashes_match: true`). For the pilots it is later
  code: for round 3 only `src/analysis` (the package that contains the audit) differs from its collection code;
  round 1 differs in 13 of the 16 hashed components (its manifest predates four of them) and round 2 in six
  (`src/agent`, `src/analysis`, `src/env`, `src/evaluation`, `src/interventions`, `src/protocol.py`). The preflight study was not audited.

## Missing data

None. Every study database listed above was present, readable and intact on 2026-11-26.
