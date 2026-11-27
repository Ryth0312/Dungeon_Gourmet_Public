# Result bundle `pilot_r1`

Live GPT-6 Luna study data (study kind `pilot`).

- format: `dg-results-bundle/1`
- collection commit: `f5388571691f897eb79732374153c225a4152bec`; protocol hash: `None`; config hash: `1ff82cab9aada7cc7003e1f500a7d3752504bc70806cae79f3951eb57d7c8fc2`
- source database sha256 (original, before any analysis): `783b4cfc26dee291fcd131e416efc5c9959784b048aaa4668b05aefcd041b5ac`
- backup sha256 (SQLite online-backup copy): `86de67ebe02442aa52386cf3d9e3a78c7e335a6b3558a48823aa509a9bca44db`
- exported with: `scripts/build_bundles.py (dungeon_gourmet.analysis.bundle.build_bundle)` at analysis commit `16371a0ff6f82f01914e07a858d6cafef418920e`

## Contents

| file | rows |
| --- | --- |
| `events.jsonl.gz` | 1321 |
| `interventions.csv` | 0 |
| `memory_operations.csv` | 375 |
| `prediction_annotations.jsonl.gz` | 420 |
| `predictions.csv` | 420 |
| `processing_history.csv` | 600 |
| `question_banks.jsonl` | 2 |
| `requests.jsonl.gz` | 1321 |
| `runs.csv` | 6 |
| `snapshot_manifests.jsonl` | 18 |

## What was removed

Request payload text, provider output items, `turn_items`, `reasoning.encrypted_content`, raw provider usage objects, the SQLite database and its blob store, and any credentials. Provider request, response and function-call ids are one-way hashed (`h:` prefix). Local absolute paths replaced: 0; e-mail-like strings replaced: 0. An API-key-like string aborts the export.

## What this bundle supports

- Recomputing every reported count, accuracy, paired difference and bootstrap interval (`scripts/reproduce_paper.py`), and checking file operations and trajectory metrics from the events.
- It does **not** support the full payload-isolation audit, which needs the private database; `audit.json` is the audit produced in the original-data environment and is copied here verbatim (apart from path scrubbing).
- `SHA256SUMS` verifies file integrity only; it does not independently prove the authenticity of the collection.

`processing_history.csv` is a derived diagnostic (see `analysis/bundle.py::processing_history_rows`).
