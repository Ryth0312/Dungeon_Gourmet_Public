# Main study results (live Luna)

Frozen protocol `d1d44cdd5c843d42205edbc81411d929b70c95a5d4f523317b29a14dd206f1ed` (collection commit `009ad68`,
clean tree). Model requested and reported on every attempt: `gpt-6-luna` ×12,541.

**Where the numbers come from.** Every number below is recomputed from the shareable bundle
`results/main_v1/` by `uv run python scripts/reproduce_paper.py` (no database, no API key); the generated
tables, figures and `numbers.json` are in `paper/generated/`. The private database
`artifacts/main/study.sqlite` is not tracked (it holds provider continuation material). The 11-check data
audit (`dg audit`) was run on a hashed working copy of that database with code identical to the collection
commit, and passes all 11 checks; its full output is `results/main_v1/audit.json`. The predeclared tables
below have the same values as the original `dg report` output (which printed
one upper bound of 0 as `-0.000`, a floating-point residue).

**Status labels.** *Predeclared* = the frozen primary and secondary contrasts (`protocol.ANALYSIS_SPEC`) at the
primary checkpoint, step 200. *Frozen report* = the same contrasts at steps 50 and 100, computed by the frozen
report code but not predeclared endpoints (the plan lists earlier checkpoints as secondary analyses). The
trajectory, accuracy-by-checkpoint, strata, coverage and spend summaries are secondary descriptive analyses listed
in the plan and computed by the frozen report; the numerical health/satiety predictions and their calibration are
reported only in `results/main_v1/report.md`. *Exploratory (post-collection)* marks what was added after the data
existed (the same-world no-experience comparison, the blind-policy selection, the
processing-history diagnostic); none replaces the primary endpoint. The unit of replication is the world: 10 paired worlds, not 30 runs and not 3,000 questions.

## Collection

- 30 exploration trajectories (10 worlds × 3 conditions), each planned for up to 200 valid environment actions.
  25 runs reached 200; 5 died (self-organized worlds 1007 and 1009 at steps 117 and 121; raw-archive worlds
  1005, 1002 and 1004 at steps 171, 193 and 198). In total there were **5,800 valid actions** (of 6,000 planned),
  plus 45 invalid ones that changed nothing.
- 3,000 isolated prediction branches: 30 runs × 3 checkpoints × 30 fixed questions, plus 300 no-experience
  questions. Dead runs are evaluated at later checkpoints from their terminal snapshot (marked
  `terminal_substitute`), and stay in the primary analysis.
- 12,541 generation attempts, 0 retries, 0 pauses, 0 missing predictions; 47 minutes collection span.
- **Spend: $6.17** (live total with the pilots and preflight: $8.28), computed from the recorded generation usage
  of every attempt and the configured price table
  ($0.10 / M input, $0.50 / M output tokens; all 12,541 attempts reconciled, $0.00 unknown). By phase:
  exploration $2.54, checkpoint evaluation $3.55, no-experience $0.08. The input-token counting calls
  (`/v1/responses/input_tokens`) are outside this ledger, and the figure was not reconciled against the
  provider's billing page.

## Trajectories

| condition | runs alive at 200 | mean rooms | mean harmful meals | mean repeated recipes | mean model calls | runs that wrote files | mean file searches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 8/10 | 56.7 | 20.4 | 58.1 | 186 | 0/10 | 0.5 |
| raw_archive | 7/10 | 64.2 | 24.7 | 67.9 | 214 | 0/10 | 12.4 |
| no_memory | 10/10 | 67.9 | 21.6 | 65.0 | 201 | 0/10 | 0.0 |

## Fixed-bank prediction accuracy (all worlds pooled for overview; inference below is per world)

| condition | checkpoint | accuracy (unanswered = wrong) | unanswered | answer coverage | accuracy among answered (descriptive, selection-biased) |
| --- | --- | --- | --- | --- | --- |
| no_experience | 0 | 0.587 (176/300) | 0 | 100% | 0.587 |
| no_memory | 50 | 0.693 (208/300) | 0 | 100% | 0.693 |
| no_memory | 100 | 0.710 (213/300) | 0 | 100% | 0.710 |
| no_memory | 200 | 0.700 (210/300) | 0 | 100% | 0.700 |
| raw_archive | 50 | 0.633 (190/300) | 14 | 95.3% | 0.664 (190/286) |
| raw_archive | 100 | 0.637 (191/300) | 44 | 85.3% | 0.746 (191/256) |
| raw_archive | 200 | 0.593 (178/300) | 74 | 75.3% | 0.788 (178/226) |
| self_organized | 50 | 0.647 (194/300) | 0 | 100% | 0.647 |
| self_organized | 100 | 0.693 (208/300) | 0 | 100% | 0.693 |
| self_organized | 200 | 0.680 (204/300) | 0 | 100% | 0.680 |

## Paired contrasts (world = unit; 95% seed-block bootstrap, 10,000 draws)

| contrast | checkpoint | worlds | mean diff | median diff | interval | status |
| --- | --- | --- | --- | --- | --- | --- |
| self_organized - raw_archive **(primary)** | 200 | 10 | +0.087 | +0.050 | [+0.030, +0.157] | predeclared |
| raw_archive - no_memory | 200 | 10 | -0.107 | -0.100 | [-0.153, -0.057] | predeclared |
| self_organized - no_memory | 200 | 10 | -0.020 | -0.033 | [-0.100, +0.070] | predeclared |
| raw_archive - no_memory | 50 | 10 | -0.060 | -0.067 | [-0.117, +0.000] | frozen report |
| self_organized - no_memory | 50 | 10 | -0.047 | -0.050 | [-0.110, +0.030] | frozen report |
| self_organized - raw_archive | 50 | 10 | +0.013 | +0.000 | [-0.030, +0.060] | frozen report |
| raw_archive - no_memory | 100 | 10 | -0.073 | -0.067 | [-0.177, +0.040] | frozen report |
| self_organized - no_memory | 100 | 10 | -0.017 | -0.050 | [-0.090, +0.060] | frozen report |
| self_organized - raw_archive | 100 | 10 | +0.057 | +0.067 | [-0.037, +0.153] | frozen report |

## Exploratory (post-collection): each condition minus the same world's no-experience accuracy

Same bootstrap settings; no multiplicity correction (nine comparisons), so the intervals are descriptive.

| contrast | step 50 | step 100 | step 200 |
| --- | --- | --- | --- |
| self_organized - no_experience | +0.060 [-0.007, +0.137] | +0.107 [+0.013, +0.193] | +0.093 [+0.067, +0.123] |
| raw_archive - no_experience | +0.047 [+0.003, +0.090] | +0.050 [-0.053, +0.157] | +0.007 [-0.057, +0.060] |
| no_memory - no_experience | +0.107 [+0.037, +0.170] | +0.123 [+0.070, +0.183] | +0.113 [+0.033, +0.190] |

## Summary of findings

- **Absence of spontaneous workspace writes (`0/10` runs) alongside evaluation lookup.** Across all 12,541 main responses, the model never emitted `files_write` or `files_delete`; all 38 stored workspace snapshots (28 checkpoint, 10 terminal) remained empty with zero version changes. Tool permissions and schemas worked as designed: `self_organized` exploration runs made 11 successful read/list/search calls, evaluation branches issued 528 read-only workspace lookups across 900 branches, and under identical exploration code, prompts, and model settings in Pilot Round 3 (100-step horizon), both `self_organized` runs spontaneously created and revised notes (`6` writes starting at steps 7 and 11). Because pilot rounds used two reused worlds and a 100-step horizon (writing runs: `0/2` in Round 1, `0/2` in Round 2, `2/2` in Round 3), they are reported separately without pooled significance tests. With no written artifacts in the main study, causal interventions and human coding are `not_applicable` (intervention effect `not_estimable`, agreement `NA`).
- **Why the positive primary contrast reflects raw-archive retrieval overhead rather than organized memory.** At step 200, `self_organized - raw_archive` is `+0.087 [+0.030, +0.157]`. Because workspaces were empty, this difference cannot reflect benefits of written notes; instead, `raw_archive` underperformed `no_memory` (`-0.107 [-0.153, -0.057]`), whereas `self_organized` and `no_memory` showed no clear difference (`-0.020 [-0.100, +0.070]`, a wide interval over 10 worlds that does not establish formal equivalence).
- **Growing unanswered probes under the six-call retrieval budget.** All 132 unanswered `raw_archive` probes (`14`, `44`, and `74` of 300 at steps 50, 100, and 200) terminated at the 6-call per-question limit after issuing exclusively file-tool calls (`files_search`, `files_list`, `files_read`), with zero input-overflow or infrastructure errors. Conditioned on answering, `raw_archive` accuracy rose from `66.4%` to `78.8%` (selection-biased, descriptive). While this pattern aligns closely with a retrieval-budget bottleneck, isolating call-limit effects from trajectory differences would require a separate unified higher-budget branch evaluation (e.g., 12 calls across all conditions).
- **In-context gains over the cold diagnostic (exploratory).** At step 200, `self_organized` (`+0.093 [+0.067, +0.123]`) and `no_memory` (`+0.113 [+0.033, +0.190]`) both exceeded same-world `no_experience` accuracy (`58.7%`), whereas `raw_archive` (`+0.007 [-0.057, +0.060]`) gained virtually nothing overall once unanswered probes counted wrong. Because weights are fixed and continuation items reset each step, these gains come from in-context reasoning over the inherited 3,072-token window of recent exchanges.
- **Decoupling of survival gameplay from rule discovery (exploratory).** While the rule-aware oracle reached `123.6` mean rooms with `0.0` harmful meals (`10/10` survival), `4` of `91` scripted rule-blind policies (`@hungry<=50` fixed-recipe heuristics) exceeded every agent condition on mean rooms (`69.9–78.0` vs. `56.7–67.9`) with fewer mean harmful meals (`9.1–11.8` vs. `20.4–24.7`), surviving `7–9/10` worlds (`2` cautious blind policies survived `10/10` with `26.0–30.0` rooms; hungry-mode medians: `39.3` rooms, `6.7` harmful meals). Gameplay progress alone therefore cannot diagnose rule learning (`paper/generated/tab_baselines.tex`).
- **Scope boundaries.** Ten paired worlds, one undated model alias (`gpt-6-luna`) at `low` reasoning effort, a 3,072-token sliding window, a 96-member rule family, an item processing-history channel shared across conditions (`paper/generated/tab_processing.tex`), and no eligible main-study intervention targets.

## Revisions to this document

2026-11-26 (post-main review, analysis branch): numbers re-derived from the result bundle (unchanged);
collection wording corrected to "up to 200 actions" with the realized 5,800; spend described as usage times the
price table; "performed like no_memory" replaced by "no clear difference observed"; "all conditions beat the
no-experience diagnostic" replaced by the exploratory same-world comparison; abstentions checked by status
and call count; zero writes verified as never attempted; gameplay compared with CPU baselines.
