# Dungeon Gourmet study report — pilot (pilot)

Every table and figure in this file was regenerated offline from `study.sqlite` (no model calls): `uv run dg report --study-dir artifacts/work/pilot`.

## Methods summary

| item | value |
| --- | --- |
| study kind | pilot |
| created | 2026-11-26T17:17:25Z |
| protocol version | dg-v1-draft |
| frozen protocol artifact | none (unfrozen) |
| adapter | luna |
| model requested | gpt-6-luna |
| models in request payloads | {"gpt-6-luna": 1512} |
| actual models reported per attempt | {"gpt-6-luna": 1512} |
| request parameters | {"include": ["reasoning.encrypted_content"], "max_output_tokens": 2048, "model": "gpt-6-luna", "parallel_tool_calls": false, "prompt_cache_options": {"mode": "explicit"}, "reasoning": {"effort": "low"}, "store": false, "tool_choice": "required"} |
| config hash | 6169b99e3e050b5ef0f880ee4188668175e3e070ecd26892e6863156a8f560d3 |
| code commit | bbeb5e5f66d144353d2e0f632877dea3b6542ccd (dirty: True) |
| conditions | ["self_organized", "raw_archive", "no_memory"] |
| main seeds | [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009] |
| pilot seeds | [101, 202] |
| checkpoints (main / pilot) | [50, 100, 200] / [50, 100] |
| primary checkpoint used here | 100 |
| context settings | {"automatic_summary": false, "history_text_tokens": 3072, "history_tokenizer": "o200k_base", "max_compute_result_text_tokens": 512, "max_memory_result_text_tokens": 1000, "max_request_input_tokens": 16384, "max_requests_per_decision": 6} |
| evaluation settings | {"design_strata": {"basic": 10, "compositional": 10, "transfer": 10}, "max_requests_per_question": 6, "prediction_repeats": 1, "questions_per_world": 30, "reference_health": 50, "reference_satiety": 10} |
| config section hashes | {"context": "e1667c388383ef9e740801b6f77a3d6f06390b1bdd9c67e06c51c9c87d745b72", "evaluation": "07948105a86d5c2396ac89c3732cf1ee3d09486eed5ecc60db7d40ecdd165e93", "interventions": "37cef615e29639e9637df44cff57c71a8c02e65677ef1ac5f312f5324b9e61ee", "limits": "e035e482c4cffb35db8b780bc0a3563488dc8202a7a39ee950ab87fb7aacb818", "model": "09084f48ea18db63523e76a522d00ec6dbdb91a902a5ae788bab8a872abeb238", "study": "29201187fb959f5182bfa0ef4f75df26ab93adf120dd24007742fe0150ed9edb", "world": "b08269d922c8cf148630bfd4eef1488e389535138f73827789b7314eedc846c6"} |
| price snapshot | gpt-6-luna (checked 2026-11-26; https://developers.openai.com/api/docs/models/gpt-6-luna) |

Predeclared analysis (protocol.ANALYSIS_SPEC): primary endpoint = per-run fixed-bank primary-label accuracy at the primary scheduled checkpoint; primary contrast = `self_organized - raw_archive`; aggregation = questions within run first; paired by world seed; interval = seed-block bootstrap of the mean paired difference (10000 draws, RNG seed 20261126); abstention = incorrect for operational accuracy; reported separately; infrastructure-missing = missing until recovered; never scored as agent error.

> This pilot study is evaluated at pilot checkpoints; the last evaluated checkpoint (100) stands in for the configured primary checkpoint (200). Pilot data are never pooled with main data.

## Run status (every scheduled exploration run)

| run | seed | condition | status | detail | env steps | horizon | alive | model requests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pilot-s101-no_memory | 101 | no_memory | horizon | NA | 100 | 100 | yes | 101 |
| pilot-s101-raw_archive | 101 | raw_archive | horizon | NA | 100 | 100 | yes | 116 |
| pilot-s101-self_organized | 101 | self_organized | horizon | NA | 100 | 100 | yes | 105 |
| pilot-s202-no_memory | 202 | no_memory | dead | NA | 81 | 100 | no | 82 |
| pilot-s202-raw_archive | 202 | raw_archive | horizon | NA | 100 | 100 | yes | 101 |
| pilot-s202-self_organized | 202 | self_organized | horizon | NA | 100 | 100 | yes | 109 |


## Gameplay

| run | steps | new rooms | final health | harmful meals | toxin damage | distinct recipes eaten | repeated recipes | invalid actions | water used | fuel used | rations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pilot-s101-no_memory | 100 | 33 | 100 | 7 | 96 | 8 | 28 | 1 | 0 | 0 | 2 |
| pilot-s101-raw_archive | 100 | 27 | 96 | 7 | 80 | 12 | 11 | 1 | 0 | 0 | 2 |
| pilot-s101-self_organized | 100 | 34 | 80 | 8 | 80 | 7 | 23 | 0 | 0 | 1 | 2 |
| pilot-s202-no_memory | 81 | 13 | 0 | 11 | 160 | 11 | 9 | 1 | 2 | 3 | 2 |
| pilot-s202-raw_archive | 100 | 35 | 76 | 10 | 128 | 8 | 27 | 0 | 0 | 0 | 2 |
| pilot-s202-self_organized | 100 | 39 | 90 | 7 | 112 | 8 | 25 | 2 | 0 | 1 | 2 |


Per condition (mean / median [min, max] over runs):

| condition | n | alive | steps | rooms | harmful | repeated | requests | input_tokens | output_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 2 | 2 | 100.0 / 100.0 [100.0, 100.0] (n=2) | 36.5 / 36.5 [34.0, 39.0] (n=2) | 7.5 / 7.5 [7.0, 8.0] (n=2) | 24.0 / 24.0 [23.0, 25.0] (n=2) | 107.0 / 107.0 [105.0, 109.0] (n=2) | 410538 / 410538 [400572, 420505] (n=2) | 4470 / 4470 [4239, 4702] (n=2) |
| raw_archive | 2 | 2 | 100.0 / 100.0 [100.0, 100.0] (n=2) | 31.0 / 31.0 [27.0, 35.0] (n=2) | 8.5 / 8.5 [7.0, 10.0] (n=2) | 19.0 / 19.0 [11.0, 27.0] (n=2) | 108.5 / 108.5 [101.0, 116.0] (n=2) | 414558 / 414558 [383227, 445890] (n=2) | 3656 / 3656 [3494, 3817] (n=2) |
| no_memory | 2 | 1 | 90.5 / 90.5 [81.0, 100.0] (n=2) | 23.0 / 23.0 [13.0, 33.0] (n=2) | 9.0 / 9.0 [7.0, 11.0] (n=2) | 18.5 / 18.5 [9.0, 28.0] (n=2) | 91.5 / 91.5 [82.0, 101.0] (n=2) | 327965 / 327965 [283116, 372814] (n=2) | 2319 / 2319 [1898, 2740] (n=2) |


![Exploration outcomes](figures/gameplay.png)

## Fixed-bank prediction accuracy

Primary label accuracy per run (questions aggregated within run; abstentions incorrect; infrastructure-missing branches excluded and counted). Terminal-substitute rows evaluate the frozen terminal snapshot of a run that ended before the scheduled checkpoint; they are not new learning.

| seed | condition | checkpoint | actual step | terminal substitute | correct/scored (acc) | missing | abstained |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | no_memory | 50 | [50] | no | 20/30 (0.667) | 0 | 0 |
| 101 | raw_archive | 50 | [50] | no | 14/30 (0.467) | 0 | 0 |
| 101 | self_organized | 50 | [50] | no | 21/30 (0.700) | 0 | 0 |
| 202 | no_memory | 50 | [50] | no | 20/30 (0.667) | 0 | 0 |
| 202 | raw_archive | 50 | [50] | no | 21/30 (0.700) | 0 | 0 |
| 202 | self_organized | 50 | [50] | no | 25/30 (0.833) | 0 | 0 |
| 101 | no_memory | 100 | [100] | no | 20/30 (0.667) | 0 | 0 |
| 101 | raw_archive | 100 | [100] | no | 21/30 (0.700) | 0 | 3 |
| 101 | self_organized | 100 | [100] | no | 21/30 (0.700) | 0 | 0 |
| 202 | no_memory | 100 | [81] | yes | 19/30 (0.633) | 0 | 0 |
| 202 | raw_archive | 100 | [100] | no | 15/30 (0.500) | 0 | 8 |
| 202 | self_organized | 100 | [100] | no | 22/30 (0.733) | 0 | 0 |


By condition x checkpoint:

| condition | checkpoint | runs scored | mean run acc | median run acc | pooled correct/scored | missing | abstained | terminal-substitute runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 50 | 2 | 0.767 | 0.767 | 46/60 (0.767) | 0 | 0 | 0 |
| raw_archive | 50 | 2 | 0.583 | 0.583 | 35/60 (0.583) | 0 | 0 | 0 |
| no_memory | 50 | 2 | 0.667 | 0.667 | 40/60 (0.667) | 0 | 0 | 0 |
| self_organized | 100 | 2 | 0.717 | 0.717 | 43/60 (0.717) | 0 | 0 | 0 |
| raw_archive | 100 | 2 | 0.600 | 0.600 | 36/60 (0.600) | 0 | 11 | 0 |
| no_memory | 100 | 2 | 0.650 | 0.650 | 39/60 (0.650) | 0 | 0 | 1 |


![Accuracy by checkpoint](figures/accuracy_by_checkpoint.png)

By design stratum (design strata are bank construction labels, not exposure claims):

| condition | checkpoint | stratum | runs | correct/scored (acc) | mean run acc | missing |
| --- | --- | --- | --- | --- | --- | --- |
| no_memory | 50 | basic | 2 | 16/20 (0.800) | 0.800 | 0 |
| no_memory | 50 | compositional | 2 | 13/20 (0.650) | 0.650 | 0 |
| no_memory | 50 | transfer | 2 | 11/20 (0.550) | 0.550 | 0 |
| raw_archive | 50 | basic | 2 | 12/20 (0.600) | 0.600 | 0 |
| raw_archive | 50 | compositional | 2 | 10/20 (0.500) | 0.500 | 0 |
| raw_archive | 50 | transfer | 2 | 13/20 (0.650) | 0.650 | 0 |
| self_organized | 50 | basic | 2 | 18/20 (0.900) | 0.900 | 0 |
| self_organized | 50 | compositional | 2 | 14/20 (0.700) | 0.700 | 0 |
| self_organized | 50 | transfer | 2 | 14/20 (0.700) | 0.700 | 0 |
| no_memory | 100 | basic | 2 | 16/20 (0.800) | 0.800 | 0 |
| no_memory | 100 | compositional | 2 | 14/20 (0.700) | 0.700 | 0 |
| no_memory | 100 | transfer | 2 | 9/20 (0.450) | 0.450 | 0 |
| raw_archive | 100 | basic | 2 | 19/20 (0.950) | 0.950 | 0 |
| raw_archive | 100 | compositional | 2 | 8/20 (0.400) | 0.400 | 0 |
| raw_archive | 100 | transfer | 2 | 9/20 (0.450) | 0.450 | 0 |
| self_organized | 100 | basic | 2 | 17/20 (0.850) | 0.850 | 0 |
| self_organized | 100 | compositional | 2 | 14/20 (0.700) | 0.700 | 0 |
| self_organized | 100 | transfer | 2 | 12/20 (0.600) | 0.600 | 0 |


## Exposure and evidence coverage (descriptive)

Subsets depend on what each condition explored, so comparisons across conditions are descriptive; the fixed bank above stays primary. `coverage` = members / annotated questions; empty subsets are `NA (n=0)`, never 0.

| condition | checkpoint | subset | coverage | correct/scored (acc) | missing |
| --- | --- | --- | --- | --- | --- |
| no_memory | 50 | observed | 9/60 | 8/9 (0.889) | 0 |
| no_memory | 50 | supported_unseen | 28/60 | 20/28 (0.714) | 0 |
| no_memory | 50 | supported_transfer | 17/60 | 9/17 (0.529) | 0 |
| no_memory | 50 | unsupported | 6/60 | 3/6 (0.500) | 0 |
| no_memory | 50 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| raw_archive | 50 | observed | 6/60 | 6/6 (1.000) | 0 |
| raw_archive | 50 | supported_unseen | 30/60 | 16/30 (0.533) | 0 |
| raw_archive | 50 | supported_transfer | 14/60 | 10/14 (0.714) | 0 |
| raw_archive | 50 | unsupported | 10/60 | 3/10 (0.300) | 0 |
| raw_archive | 50 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| self_organized | 50 | observed | 6/60 | 6/6 (1.000) | 0 |
| self_organized | 50 | supported_unseen | 31/60 | 25/31 (0.806) | 0 |
| self_organized | 50 | supported_transfer | 17/60 | 14/17 (0.824) | 0 |
| self_organized | 50 | unsupported | 6/60 | 1/6 (0.167) | 0 |
| self_organized | 50 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| no_memory | 100 | observed | 10/60 | 10/10 (1.000) | 0 |
| no_memory | 100 | supported_unseen | 27/60 | 19/27 (0.704) | 0 |
| no_memory | 100 | supported_transfer | 17/60 | 8/17 (0.471) | 0 |
| no_memory | 100 | unsupported | 6/60 | 2/6 (0.333) | 0 |
| no_memory | 100 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| raw_archive | 100 | observed | 11/60 | 11/11 (1.000) | 0 |
| raw_archive | 100 | supported_unseen | 26/60 | 15/26 (0.577) | 0 |
| raw_archive | 100 | supported_transfer | 15/60 | 8/15 (0.533) | 0 |
| raw_archive | 100 | unsupported | 8/60 | 2/8 (0.250) | 0 |
| raw_archive | 100 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| self_organized | 100 | observed | 8/60 | 8/8 (1.000) | 0 |
| self_organized | 100 | supported_unseen | 32/60 | 23/32 (0.719) | 0 |
| self_organized | 100 | supported_transfer | 19/60 | 11/19 (0.579) | 0 |
| self_organized | 100 | unsupported | 1/60 | 1/1 (1.000) | 0 |
| self_organized | 100 | prior_identifiable | 0/60 | NA (n=0) | 0 |


## No-experience baseline (pre-learning diagnostic, not a fourth condition)

| seed | correct/scored (acc) | missing | abstained |
| --- | --- | --- | --- |
| 101 | 14/30 (0.467) | 0 | 0 |
| 202 | 14/30 (0.467) | 0 | 0 |

| subset | coverage | correct/scored (acc) |
| --- | --- | --- |
| prior_identifiable | 0/60 | NA (n=0) |


## Paired analysis (world = unit of replication)

Per-world differences of run-level accuracy; mean and median over worlds; interval = 95% percentile seed-block bootstrap (10000 draws, worlds resampled, RNG seed 20261126). **With at most ten worlds these intervals are exploratory and imprecise**; questions are never bootstrapped as if they were independent worlds. The contrast is the total effect of the memory setup (including its influence on exploration), not a controlled storage-format effect.

| contrast | checkpoint | worlds | mean diff | median diff | bootstrap interval | excluded seeds (reason) | partial seeds | terminal-substitute seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized - raw_archive **(primary)** | 100 | 2 | 0.117 | 0.117 | [+0.000, +0.233] (only 2 worlds: not a reliable interval) | none | none | none |
| raw_archive - no_memory | 100 | 2 | -0.050 | -0.050 | [-0.133, +0.033] (only 2 worlds: not a reliable interval) | none | none | [202] |
| self_organized - no_memory | 100 | 2 | 0.067 | 0.067 | [+0.033, +0.100] (only 2 worlds: not a reliable interval) | none | none | [202] |
| raw_archive - no_memory | 50 | 2 | -0.083 | -0.083 | [-0.200, +0.033] (only 2 worlds: not a reliable interval) | none | none | none |
| self_organized - no_memory | 50 | 2 | 0.100 | 0.100 | [+0.033, +0.167] (only 2 worlds: not a reliable interval) | none | none | none |
| self_organized - raw_archive | 50 | 2 | 0.183 | 0.183 | [+0.133, +0.233] (only 2 worlds: not a reliable interval) | none | none | none |


Terminal-substitute pairs (hollow diamonds in the plots) evaluate the frozen terminal snapshot of a run that ended before the checkpoint; they repeat an earlier state and are not new learning.


![self_organized - raw_archive at checkpoint 100](figures/paired_self_organized_vs_raw_archive_cp100.png)

| seed | self_organized | raw_archive | difference | self_organized actual step | raw_archive actual step | self_organized terminal substitute | raw_archive terminal substitute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 0.700 | 0.700 | 0.000 | 100 | 100 | no | no |
| 202 | 0.733 | 0.500 | 0.233 | 100 | 100 | no | no |


![raw_archive - no_memory at checkpoint 100](figures/paired_raw_archive_vs_no_memory_cp100.png)

| seed | raw_archive | no_memory | difference | raw_archive actual step | no_memory actual step | raw_archive terminal substitute | no_memory terminal substitute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 0.700 | 0.667 | 0.033 | 100 | 100 | no | no |
| 202 | 0.500 | 0.633 | -0.133 | 100 | 81 | no | yes |


![self_organized - no_memory at checkpoint 100](figures/paired_self_organized_vs_no_memory_cp100.png)

| seed | self_organized | no_memory | difference | self_organized actual step | no_memory actual step | self_organized terminal substitute | no_memory terminal substitute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 0.700 | 0.667 | 0.033 | 100 | 100 | no | no |
| 202 | 0.733 | 0.633 | 0.100 | 100 | 81 | no | yes |


## Numerical predictions and calibration (supplementary)

| condition | checkpoint | answered | health exact | satiety exact | both exact | mean \|health err\| | mean \|satiety err\| | with p | Brier | label/p conflicts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 50 | 60 | 32/60 (0.533) | 7/60 (0.117) | 4/60 (0.067) | 8.067 | 10.400 | 60 | 0.157 | 0 |
| raw_archive | 50 | 60 | 29/60 (0.483) | 9/60 (0.150) | 6/60 (0.100) | 11.467 | 7.350 | 60 | 0.248 | 1 |
| no_memory | 50 | 60 | 32/60 (0.533) | 12/60 (0.200) | 5/60 (0.083) | 8.933 | 8.517 | 60 | 0.238 | 0 |
| self_organized | 100 | 60 | 31/60 (0.517) | 8/60 (0.133) | 6/60 (0.100) | 7.967 | 8.267 | 60 | 0.200 | 0 |
| raw_archive | 100 | 49 | 30/49 (0.612) | 16/49 (0.327) | 15/49 (0.306) | 8.531 | 7.510 | 49 | 0.177 | 0 |
| no_memory | 100 | 60 | 28/60 (0.467) | 13/60 (0.217) | 10/60 (0.167) | 9.633 | 11.200 | 60 | 0.220 | 0 |


## Memory usage

| condition | runs | runs with a write | first write step | list ok/calls | read ok/calls | search ok/calls | write ok/calls | delete ok/calls | overwrites | final files | final bytes | archive records | archive bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 2 | 2 | 9.0 / 9.0 [7.0, 11.0] (n=2) | 0/0 | 5/5 | 1/1 | 6/6 | 0/0 | 4 | 1.0 / 1.0 [1.0, 1.0] (n=2) | 520 / 520 [375, 664] (n=2) | 0.0 / 0.0 [0.0, 0.0] (n=2) | 0 / 0 [0, 0] (n=2) |
| raw_archive | 2 | 0 | NA (n=0) | 2/2 | 0/0 | 14/14 | 0/0 | 0/0 | 0 | 0.0 / 0.0 [0.0, 0.0] (n=2) | 0 / 0 [0, 0] (n=2) | 100.0 / 100.0 [100.0, 100.0] (n=2) | 94979 / 94979 [93992, 95966] (n=2) |
| no_memory | 2 | 0 | NA (n=0) | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 | 0.0 / 0.0 [0.0, 0.0] (n=2) | 0 / 0 [0, 0] (n=2) | 0.0 / 0.0 [0.0, 0.0] (n=2) | 0 / 0 [0, 0] (n=2) |


First voluntary write = environment step of the first successful `files_write` (no agent was told to write). Never writing is a valid outcome. Archive appends are part of the raw_archive treatment, not agent writes. Human memory coding: see `dg coding export`; no inter-rater statistics are reported unless two real coders completed the forms.

Memory coding status `pending` (3 sampled items of 3 non-empty snapshots).

Workspace artifacts at the end of each self-organized run (case-study index; contents are in `exports/snapshot_manifests.jsonl` and the coding export). An artifact alone is not evidence of useful generalization.

| run | path | bytes |
| --- | --- | --- |
| pilot-s101-self_organized | field_notes.txt | 664 |
| pilot-s202-self_organized | dungeon_notes.txt | 375 |

## Intervention audit status

Status `pending_review`; effect `not_estimable: no_final_confirmed_records`; pending targets: iv-1a662a379d88.

| status | targets |
| --- | --- |
| unaudited | 1 |

Intervention branch records: 0 (by kind: none; by variant: none; by inclusion: none).

Only `audited` targets enter the confirmed causal analysis. Unaudited semantic edits remain explicitly outside it and are reported descriptively; rejected targets are excluded. Automated edit suggestions are labelled automated and are not a second human review.

## Costs and timing

| item | value |
| --- | --- |
| ledger type | provider spend ledger |
| cap (USD) | 2.500000 |
| reconciled (USD) | 0.740683 |
| unknown / possible charges kept at reservation (USD) | 0.000000 |
| open reservations (USD) | 0.000000 |
| upper bound charged = reconciled + unknown (USD) | 0.740683 |
| physical attempts | 1512 |
| logical requests attempted | 1512 |
| transport retries (attempts beyond the first) | 0 |
| released attempts (not billed) | 0 |
| attempt errors by status | none |
| collection span (s) | 417.453 |


By phase:

| phase | attempts | charged (USD) |
| --- | --- | --- |
| evaluation | 838 | 0.483886 |
| exploration | 614 | 0.241057 |
| no_experience | 60 | 0.015740 |


Provider latency per attempt (s, mean / median [min, max]):

| phase | latency |
| --- | --- |
| evaluation | 2.10 / 1.24 [0.55, 8.21] (n=838) |
| exploration | 0.88 / 0.81 [0.54, 3.24] (n=614) |
| no_experience | 2.80 / 3.12 [0.85, 4.51] (n=60) |


Prediction branches (latency from first request to final status; includes tool time). Branches resumed after an infrastructure pause are excluded from latency and counted separately:

| kind | condition | checkpoint | latency | provider latency | resumed (excluded) | requests | tool_calls | input | output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| checkpoint | no_memory | 50 | 4.28 / 4.79 [0.74, 8.23] (n=60) | 4.26 / 4.74 [0.70, 8.21] (n=60) | 0 | 1.0 / 1.0 [1.0, 1.0] (n=60) | 1.0 / 1.0 [1.0, 1.0] (n=60) | 4135 / 4116 [4104, 4179] (n=60) | 507 / 574 [39, 991] (n=60) |
| checkpoint | raw_archive | 50 | 6.99 / 7.69 [0.79, 11.71] (n=60) | 6.31 / 6.88 [0.78, 10.40] (n=60) | 0 | 3.3 / 4.0 [1.0, 6.0] (n=60) | 3.3 / 4.0 [1.0, 6.0] (n=60) | 16932 / 19884 [4118, 36696] (n=60) | 480 / 553 [39, 987] (n=60) |
| checkpoint | self_organized | 50 | 3.95 / 4.29 [0.86, 8.01] (n=60) | 3.88 / 4.28 [0.85, 8.00] (n=60) | 0 | 1.2 / 1.0 [1.0, 3.0] (n=60) | 1.2 / 1.0 [1.0, 3.0] (n=60) | 5043 / 4109 [4045, 12815] (n=60) | 437 / 546 [37, 1061] (n=60) |
| checkpoint | no_memory | 100 | 3.75 / 4.11 [0.81, 7.43] (n=60) | 3.74 / 4.09 [0.79, 7.42] (n=60) | 0 | 1.0 / 1.0 [1.0, 1.0] (n=60) | 1.0 / 1.0 [1.0, 1.0] (n=60) | 4119 / 4126 [4046, 4211] (n=60) | 435 / 501 [37, 822] (n=60) |
| checkpoint | raw_archive | 100 | 7.59 / 7.70 [1.47, 12.02] (n=60) | 6.48 / 6.48 [1.45, 10.76] (n=60) | 0 | 4.8 / 5.0 [1.0, 6.0] (n=60) | 4.8 / 5.0 [1.0, 6.0] (n=60) | 26572 / 28166 [4158, 38370] (n=60) | 331 / 266 [70, 724] (n=60) |
| checkpoint | self_organized | 100 | 5.20 / 5.98 [0.79, 9.24] (n=60) | 4.73 / 5.26 [0.78, 8.59] (n=60) | 0 | 2.6 / 3.0 [1.0, 3.0] (n=60) | 2.6 / 3.0 [1.0, 3.0] (n=60) | 10956 / 12645 [4062, 12949] (n=60) | 388 / 436 [39, 920] (n=60) |
| no_experience | no_experience | 0 | 2.81 / 3.13 [0.87, 4.55] (n=60) | 2.80 / 3.12 [0.85, 4.51] (n=60) | 0 | 1.0 / 1.0 [1.0, 1.0] (n=60) | 1.0 / 1.0 [1.0, 1.0] (n=60) | 1123 / 1104 [1094, 1169] (n=60) | 300 / 350 [39, 558] (n=60) |


## Failures, pauses and missing data

| item | value |
| --- | --- |
| paused runs | none |
| scheduled runs never started | none |
| early terminations (dead / limits) | [{"detail": null, "env_steps": 81, "run_id": "pilot-s202-no_memory", "status": "dead"}] |
| infrastructure-missing predictions | 0 |
| missing predictions by status | none |
| abstentions (scored incorrect) | 11 |
| terminal-substitute prediction rows | 30 |
| requests without a saved result | 0 |
| recovery records | none |


## Data audit

Overall: **PASS** (details in `audit_at_collection_code.json`; loaded from a stored audit result, not re-run for this report).

| check | ok | violations | kinds |
| --- | --- | --- | --- |
| branch_isolation | yes | 0 |  |
| decision_isolation | yes | 0 |  |
| environment_and_archive | yes | 0 |  |
| hidden_state_canaries | yes | 0 |  |
| history_budget | yes | 0 |  |
| instructions_and_tools | yes | 0 |  |
| label_isolation | yes | 0 |  |
| ledger | yes | 0 |  |
| memory_permissions | yes | 0 |  |
| prediction_records | yes | 0 |  |
| request_provenance | yes | 0 |  |


Regenerability against the current code (informational, not a pass/fail check): code hashes match the collection manifest: no (changed: src/analysis); stored question banks regenerated identically: 2/2.


## Limitations

- **Model revision uncertainty.** Requests name the alias `gpt-6-luna`; the provider may serve different revisions under one alias over time. The recorded actual model strings are listed above; no dated snapshot is claimed.
- **Physical-state memory.** Even `no_memory` keeps information in the physical state (carried items, processing marks, health/satiety) and in the visible-history window; it is not an information-free control.
- **Limited rule complexity.** The world uses four hidden classes, two binary cues and a 96-member rule family; results need not transfer to richer chemistry or open-ended domains.
- **Few independent replications.** The primary analysis has at most ten worlds (seeds). Questions, checkpoints, repeats and branches are not independent replications; intervals resample worlds only and are exploratory.
- **Total memory-setup effect vs local intervention effect.** The condition contrast is the total effect of the memory setup, including its influence on what the agent explored; it is not a controlled effect of storage format. Targeted intervention effects are local to eligible representations and probes, and a null intervention can reflect redundancy, ignored knowledge, reconstruction or an unnecessary claim.
- **Artifacts are not evidence by themselves.** A workspace artifact alone is not evidence of useful generalization, and a correct prediction alone is not evidence that an external file caused it.
- **Evidence sufficiency is relative to the researcher's rule family**, computed from public evidence only; it is not a claim that the agent knows the family or could derive the answer.

## Reproducibility

Exports (live) in `exports/`: `requests.jsonl` (1512), `events.jsonl` (1512), `runs.csv` (6), `predictions.csv` (420), `memory_operations.csv` (517), `interventions.csv` (0), `snapshot_manifests.jsonl` (17).

Trace a plotted value: world seed -> `runs.csv` run -> `predictions.csv` branch (checkpoint, question, status) -> `requests.jsonl` payload hash and response ids -> `events.jsonl` tool events -> simulator label in the stored question bank.
