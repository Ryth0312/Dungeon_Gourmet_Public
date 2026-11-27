# Result bundle `preflight`

Live GPT-6 Luna study data (study kind `preflight`).

- format: `dg-results-bundle/1`
- collection commit: `f5388571691f897eb79732374153c225a4152bec`; protocol hash: `None`; config hash: `1ff82cab9aada7cc7003e1f500a7d3752504bc70806cae79f3951eb57d7c8fc2`
- source database sha256 (original, before any analysis): `b8f19aba6c4e8f7645830232c74268c55449b685ea43d40968e8975ac94b4c02`
- backup sha256 (SQLite online-backup copy): `993be01f2b864132faae43b88d59e59992fc7c816b323dc4255b87cff172efc7`
- exported with: `scripts/build_bundles.py (dungeon_gourmet.analysis.bundle.build_bundle)` at analysis commit `16371a0ff6f82f01914e07a858d6cafef418920e`

## Contents

| file | rows |
| --- | --- |
| `events.jsonl.gz` | 6 |
| `interventions.csv` | 0 |
| `memory_operations.csv` | 1 |
| `prediction_annotations.jsonl.gz` | 0 |
| `predictions.csv` | 0 |
| `processing_history.csv` | 4 |
| `question_banks.jsonl` | 0 |
| `requests.jsonl.gz` | 8 |
| `runs.csv` | 1 |
| `snapshot_manifests.jsonl` | 1 |

## What was removed

Request payload text, provider output items, `turn_items`, `reasoning.encrypted_content`, raw provider usage objects, the SQLite database and its blob store, and any credentials. Provider request, response and function-call ids are one-way hashed (`h:` prefix). Local absolute paths replaced: 0; e-mail-like strings replaced: 0. An API-key-like string aborts the export.

## What this bundle supports

- Recomputing every reported count, accuracy, paired difference and bootstrap interval (`scripts/reproduce_paper.py`), and checking file operations and trajectory metrics from the events.
- It does **not** support the full payload-isolation audit, which needs the private database; `audit.json` is the audit produced in the original-data environment and is copied here verbatim (apart from path scrubbing).
- `SHA256SUMS` verifies file integrity only; it does not independently prove the authenticity of the collection.

`processing_history.csv` is a derived diagnostic (see `analysis/bundle.py::processing_history_rows`).
