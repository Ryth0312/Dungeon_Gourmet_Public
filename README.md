# Dungeon Gourmet

Investigating autonomous external knowledge organization in a fixed-weight LLM agent.

An agent explores a text dungeon whose fictional ingredients follow hidden, learnable
food-processing rules. It has an external file store but no instruction to take notes.
The benchmark separates three things that survival alone cannot: **retaining** experience,
**organizing** it into transferable knowledge, and **using** external representations to
choose predictions or actions.

Implementation contracts are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The exact
agent-facing prompts and tool schemas are generated into [docs/PROTOCOL.md](docs/PROTOCOL.md).
Pilot-to-freeze changes are logged in [docs/PILOT_REVISIONS.md](docs/PILOT_REVISIONS.md).

## Status

| Component | State |
| --- | --- |
| Deterministic simulator, rule state machine, oracle and blind baselines | implemented, tested |
| Three memory conditions behind one tool interface | implemented, tested |
| Stateless expression interpreter (`compute`) | implemented, tested |
| Mock, replay and Luna (`gpt-6-luna`, Responses API) adapters | implemented, tested offline; live preflight passed |
| Durable runner, spend ledger, exclusive study lock, recovery, checkpoints | implemented, tested |
| Fixed 30-question bank per world, 96-candidate evidence version space | implemented, tested |
| Isolated checkpoint and no-experience evaluation | implemented, tested, run live |
| Memory interventions, edit manifests, review command, coding forms | implemented, tested; automated proposals stay unaudited until a named human reviews them |
| Offline metrics, paired bootstrap, report, exports, data audit | implemented, tested; the 11-check audit passes on the main study and all three pilots |
| Protocol freeze and verification | implemented; main protocol frozen (`d1d44cdd…`, commit `009ad68`) |
| Live runs | preflight, three pilot rounds and main collection; see [docs/RESULTS_MAIN.md](docs/RESULTS_MAIN.md) and [docs/PILOT_REPORT.md](docs/PILOT_REPORT.md) |
| Shareable result bundles | `results/main_v1`, `results/pilot_r1`–`r3`: sanitized, checksummed; see [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) |
| Main-study interventions | `not_applicable: no_eligible_targets` (no workspace was ever written); effect not estimable |
| Main-study memory coding | `not_applicable: no_nonempty_artifacts`; agreement NA; no coders needed |

Mock and replay results are synthetic development artifacts and are labelled as such in
every manifest and report. They are never Luna results.

## Quick start (offline, no API key)

```bash
uv sync --dev
uv run dg doctor --offline --warm-tokenizer   # caches the o200k_base encoding once
uv run pytest                                  # network is blocked inside tests
uv run dg smoke --adapter mock --config configs/smoke.yaml --study-dir artifacts/smoke
uv run dg replay --study-dir artifacts/smoke   # exact replay from recorded responses
uv run dg audit --study-dir artifacts/smoke
uv run dg report --study-dir artifacts/smoke
uv run dg baselines --config configs/pilot.yaml --horizon 200
```

## Live commands

The API key is read only from `OPENAI_API_KEY` in the process environment, never from a
file in the repository, and never printed. Every live command needs `--adapter luna` and an
explicit `--max-cost-usd`. The cap is persisted per study directory and is never reset by
later subcommands.

```bash
uv run dg preflight --adapter luna --config configs/pilot.yaml --max-cost-usd 1
uv run dg pilot     --adapter luna --config configs/pilot.yaml --max-cost-usd 5
uv run dg report    --study-dir artifacts/pilot
uv run dg freeze    --config configs/main.yaml --pilot-dir artifacts/pilot --output artifacts/frozen_protocol.json
uv run dg run       --adapter luna --protocol artifacts/frozen_protocol.json --study-dir artifacts/main --max-cost-usd 75
uv run dg evaluate  --study-dir artifacts/main --protocol artifacts/frozen_protocol.json
uv run dg interventions export   --study-dir artifacts/main
uv run dg interventions validate --manifest artifacts/main/intervention_manifest.json
uv run dg interventions run      --study-dir artifacts/main --manifest artifacts/main/intervention_manifest.json
uv run dg coding export --study-dir artifacts/main
uv run dg report --study-dir artifacts/main
uv run dg audit  --study-dir artifacts/main
```

Interrupted collection resumes from the last committed snapshot: re-run the same command.
A saved model response is never requested again, and each local tool effect is applied once.

## Design summary

- **World.** Four hidden classes, each with two exploration varieties and one withheld
  transfer variety. Two binary inspection cues map to classes by a per-world bijection.
  Operation roles (protect/activate, trigger/detox) are also randomized. Together they form
  a 96-member candidate rule family. No single blind processing sequence makes all four
  classes harmless.
- **Conditions.** `self_organized` (empty writable files), `raw_archive` (read-only
  canonical records of committed environment actions), `no_memory`. All three use the same
  model settings, tool schemas, history window, horizon and budgets.
- **Context.** A 3,072-token visible-history suffix of complete tool exchanges. There are
  no summaries and no truncation notices. Provider continuation items, including encrypted
  reasoning, live only within one decision episode.
- **Evaluation.** The same fixed 30-question bank goes to every condition and checkpoint.
  Each question runs in its own branch from the checkpoint, with simulator labels. Exposure
  and identifiability annotations are computed from public evidence only.
- **Interventions.** Five variants on self-organized workspaces (untouched, workspace
  removed, relevant claim deleted, false substitution, matched irrelevant edit). Automated
  proposals stay *unaudited* until a named human reviews them.

## Live runs and results

Live runs actually performed, observed costs and pilot-to-freeze protocol changes are in
[docs/RESULTS_MAIN.md](docs/RESULTS_MAIN.md), [docs/PILOT_REPORT.md](docs/PILOT_REPORT.md) and
[docs/PILOT_REVISIONS.md](docs/PILOT_REVISIONS.md). In brief: across the ten main-study worlds, the
`self_organized` agent never attempted a workspace write (`0/10` runs, despite issuing 528 read-only lookup
calls during evaluation and writing notes in both Pilot Round 3 runs under the identical interface). Although
the predeclared primary contrast `self_organized - raw_archive` at step 200 is `+0.087 [+0.030, +0.157]`,
empty workspaces rule out any benefit from written notes; instead, `raw_archive` underperformed `no_memory`
(`-0.107 [-0.153, -0.057]`) as 74/300 step-200 probes exhausted all six evaluation calls on file searches and
reads, while `self_organized` and `no_memory` performed comparably (`-0.020 [-0.100, +0.070]`) and both
exceeded the cold no-experience baseline by ~9–11 percentage points via in-context evidence. Total live API
spend (recorded generation usage times the configured price table): **$8.28** across preflight, three pilot
rounds, and the main study.

Study directories under `artifacts/` are not tracked (they contain provider continuation
material). The shareable bundles in `results/` reproduce every reported number without them:

```bash
uv sync --locked --dev
uv run python scripts/reproduce_paper.py --results results --out paper/generated
```

Rebuilding the bundles themselves needs the private databases (`scripts/backup_studies.py`, then
`scripts/build_bundles.py`); see [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md).
