# Result bundle `pilot_r3`

Live GPT-6 Luna study data (study kind `pilot`).

- format: `dg-results-bundle/1`
- collection commit: `bbeb5e5f66d144353d2e0f632877dea3b6542ccd`; protocol hash: `None`; config hash: `6169b99e3e050b5ef0f880ee4188668175e3e070ecd26892e6863156a8f560d3`
- source database sha256 (original, before any analysis): `78ddcd85da2cdce8fa472904f2847a74687c6b9b47926080ae5ca9a639d71da3`
- backup sha256 (SQLite online-backup copy): `cda4f23d35171ddb7c466ef01df0068ae027421d55013d943d5891e50801c7c5`
- exported with: `scripts/build_bundles.py (dungeon_gourmet.analysis.bundle.build_bundle)` at analysis commit `16371a0ff6f82f01914e07a858d6cafef418920e`

## Contents

| file | rows |
| --- | --- |
| `events.jsonl.gz` | 1512 |
| `interventions.csv` | 0 |
| `memory_operations.csv` | 517 |
| `prediction_annotations.jsonl.gz` | 420 |
| `predictions.csv` | 420 |
| `processing_history.csv` | 581 |
| `question_banks.jsonl` | 2 |
| `requests.jsonl.gz` | 1512 |
| `runs.csv` | 6 |
| `snapshot_manifests.jsonl` | 17 |

## What was removed

Request payload text, provider output items, `turn_items`, `reasoning.encrypted_content`, raw provider usage objects, the SQLite database and its blob store, and any credentials. Provider request, response and function-call ids are one-way hashed (`h:` prefix). Local absolute paths replaced: 0; e-mail-like strings replaced: 0. An API-key-like string aborts the export.

## What this bundle supports

- Recomputing every reported count, accuracy, paired difference and bootstrap interval (`scripts/reproduce_paper.py`), and checking file operations and trajectory metrics from the events.
- It does **not** support the full payload-isolation audit, which needs the private database; `audit.json` is the audit produced in the original-data environment and is copied here verbatim (apart from path scrubbing).
- `SHA256SUMS` verifies file integrity only; it does not independently prove the authenticity of the collection.

`processing_history.csv` is a derived diagnostic (see `analysis/bundle.py::processing_history_rows`).
