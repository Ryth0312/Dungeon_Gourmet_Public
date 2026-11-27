# Result bundle `main_v1`

Live GPT-6 Luna study data (study kind `main`).

- format: `dg-results-bundle/1`
- collection commit: `009ad6868fb5024958a0f74dec243c51f4f2362a`; protocol hash: `d1d44cdd5c843d42205edbc81411d929b70c95a5d4f523317b29a14dd206f1ed`; config hash: `6169b99e3e050b5ef0f880ee4188668175e3e070ecd26892e6863156a8f560d3`
- source database sha256 (original, before any analysis): `54d6d8b086e8914e5a1be04576204e3c8461497b1e911ab8dba8b1d98f3d0ef7`
- backup sha256 (SQLite online-backup copy): `416f73bfd8fe28362939197fb972ae85b8976d3d8b5a8f037805c414d75f1186`
- exported with: `scripts/build_bundles.py (dungeon_gourmet.analysis.bundle.build_bundle)` at analysis commit `16371a0ff6f82f01914e07a858d6cafef418920e`

## Contents

| file | rows |
| --- | --- |
| `events.jsonl.gz` | 12540 |
| `interventions.csv` | 0 |
| `memory_operations.csv` | 3825 |
| `prediction_annotations.jsonl.gz` | 3000 |
| `predictions.csv` | 3000 |
| `processing_history.csv` | 5800 |
| `question_banks.jsonl` | 10 |
| `requests.jsonl.gz` | 12541 |
| `runs.csv` | 30 |
| `snapshot_manifests.jsonl` | 115 |

## What was removed

Request payload text, provider output items, `turn_items`, `reasoning.encrypted_content`, raw provider usage objects, the SQLite database and its blob store, and any credentials. Provider request, response and function-call ids are one-way hashed (`h:` prefix). Local absolute paths replaced: 0; e-mail-like strings replaced: 0. An API-key-like string aborts the export.

## What this bundle supports

- Recomputing every reported count, accuracy, paired difference and bootstrap interval (`scripts/reproduce_paper.py`), and checking file operations and trajectory metrics from the events.
- It does **not** support the full payload-isolation audit, which needs the private database; `audit.json` is the audit produced in the original-data environment and is copied here verbatim (apart from path scrubbing).
- `SHA256SUMS` verifies file integrity only; it does not independently prove the authenticity of the collection.

`processing_history.csv` is a derived diagnostic (see `analysis/bundle.py::processing_history_rows`).
