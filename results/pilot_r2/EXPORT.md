# Result bundle `pilot_r2`

Live GPT-6 Luna study data (study kind `pilot`).

- format: `dg-results-bundle/1`
- collection commit: `a59b432a0f0a441e5ec8b8f31cb8bc97c829e546`; protocol hash: `None`; config hash: `6169b99e3e050b5ef0f880ee4188668175e3e070ecd26892e6863156a8f560d3`
- source database sha256 (original, before any analysis): `a0217a2e6c9757c5a16517288c5d10d2e00f9a279474f1b556f24cea5419a318`
- backup sha256 (SQLite online-backup copy): `1024604bda91fc9b9fcd7ae9d9b17782548ad207e6a7301488d5f1a099ad8be3`
- exported with: `scripts/build_bundles.py (dungeon_gourmet.analysis.bundle.build_bundle)` at analysis commit `16371a0ff6f82f01914e07a858d6cafef418920e`

## Contents

| file | rows |
| --- | --- |
| `events.jsonl.gz` | 1574 |
| `interventions.csv` | 0 |
| `memory_operations.csv` | 561 |
| `prediction_annotations.jsonl.gz` | 420 |
| `predictions.csv` | 420 |
| `processing_history.csv` | 600 |
| `question_banks.jsonl` | 2 |
| `requests.jsonl.gz` | 1574 |
| `runs.csv` | 6 |
| `snapshot_manifests.jsonl` | 18 |

## What was removed

Request payload text, provider output items, `turn_items`, `reasoning.encrypted_content`, raw provider usage objects, the SQLite database and its blob store, and any credentials. Provider request, response and function-call ids are one-way hashed (`h:` prefix). Local absolute paths replaced: 0; e-mail-like strings replaced: 0. An API-key-like string aborts the export.

## What this bundle supports

- Recomputing every reported count, accuracy, paired difference and bootstrap interval (`scripts/reproduce_paper.py`), and checking file operations and trajectory metrics from the events.
- It does **not** support the full payload-isolation audit, which needs the private database; `audit.json` is the audit produced in the original-data environment and is copied here verbatim (apart from path scrubbing).
- `SHA256SUMS` verifies file integrity only; it does not independently prove the authenticity of the collection.

`processing_history.csv` is a derived diagnostic (see `analysis/bundle.py::processing_history_rows`).
