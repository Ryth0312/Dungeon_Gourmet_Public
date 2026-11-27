# Dungeon Gourmet study report — pilot (pilot_r1)

Every table and figure in this file was regenerated offline from `study.sqlite` (no model calls): `uv run dg report --study-dir artifacts/work/pilot_r1`.

## Methods summary

| item | value |
| --- | --- |
| study kind | pilot |
| created | 2026-11-26T16:04:13Z |
| protocol version | dg-v1-draft |
| frozen protocol artifact | none (unfrozen) |
| adapter | luna |
| model requested | gpt-6-luna |
| models in request payloads | {"gpt-6-luna": 1321} |
| actual models reported per attempt | {"gpt-6-luna": 1321} |
| request parameters | {"include": ["reasoning.encrypted_content"], "max_output_tokens": 2048, "model": "gpt-6-luna", "parallel_tool_calls": false, "prompt_cache_options": {"mode": "explicit"}, "reasoning": {"effort": "low"}, "store": false, "tool_choice": "required"} |
| config hash | 1ff82cab9aada7cc7003e1f500a7d3752504bc70806cae79f3951eb57d7c8fc2 |
| code commit | f5388571691f897eb79732374153c225a4152bec (dirty: True) |
| conditions | ["self_organized", "raw_archive", "no_memory"] |
| main seeds | [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009] |
| pilot seeds | [101, 202] |
| checkpoints (main / pilot) | [50, 100, 200] / [50, 100] |
| primary checkpoint used here | 100 |
| context settings | {"automatic_summary": false, "history_text_tokens": 3072, "history_tokenizer": "o200k_base", "max_compute_result_text_tokens": 512, "max_memory_result_text_tokens": 1000, "max_request_input_tokens": 16384, "max_requests_per_decision": 6} |
| evaluation settings | {"design_strata": {"basic": 10, "compositional": 10, "transfer": 10}, "max_requests_per_question": 3, "prediction_repeats": 1, "questions_per_world": 30, "reference_health": 50, "reference_satiety": 10} |
| config section hashes | {"context": "e1667c388383ef9e740801b6f77a3d6f06390b1bdd9c67e06c51c9c87d745b72", "evaluation": "d0facadba85eb4aba7647b3c6613afd84d2f5157b9ea4f23d127896a7c8b3714", "interventions": "37cef615e29639e9637df44cff57c71a8c02e65677ef1ac5f312f5324b9e61ee", "limits": "e035e482c4cffb35db8b780bc0a3563488dc8202a7a39ee950ab87fb7aacb818", "model": "09084f48ea18db63523e76a522d00ec6dbdb91a902a5ae788bab8a872abeb238", "study": "29201187fb959f5182bfa0ef4f75df26ab93adf120dd24007742fe0150ed9edb", "world": "b08269d922c8cf148630bfd4eef1488e389535138f73827789b7314eedc846c6"} |
| price snapshot | gpt-6-luna (checked 2026-11-26; https://developers.openai.com/api/docs/models/gpt-6-luna) |

Predeclared analysis (protocol.ANALYSIS_SPEC): primary endpoint = per-run fixed-bank primary-label accuracy at the primary scheduled checkpoint; primary contrast = `self_organized - raw_archive`; aggregation = questions within run first; paired by world seed; interval = seed-block bootstrap of the mean paired difference (10000 draws, RNG seed 20261126); abstention = incorrect for operational accuracy; reported separately; infrastructure-missing = missing until recovered; never scored as agent error.

> This pilot study is evaluated at pilot checkpoints; the last evaluated checkpoint (100) stands in for the configured primary checkpoint (200). Pilot data are never pooled with main data.

## Run status (every scheduled exploration run)

| run | seed | condition | status | detail | env steps | horizon | alive | model requests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pilot-s101-no_memory | 101 | no_memory | horizon | NA | 100 | 100 | yes | 104 |
| pilot-s101-raw_archive | 101 | raw_archive | horizon | NA | 100 | 100 | yes | 108 |
| pilot-s101-self_organized | 101 | self_organized | horizon | NA | 100 | 100 | yes | 104 |
| pilot-s202-no_memory | 202 | no_memory | horizon | NA | 100 | 100 | yes | 102 |
| pilot-s202-raw_archive | 202 | raw_archive | horizon | NA | 100 | 100 | yes | 103 |
| pilot-s202-self_organized | 202 | self_organized | dead | NA | 100 | 100 | no | 100 |


## Gameplay

| run | steps | new rooms | final health | harmful meals | toxin damage | distinct recipes eaten | repeated recipes | invalid actions | water used | fuel used | rations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pilot-s101-no_memory | 100 | 23 | 54 | 5 | 64 | 10 | 0 | 4 | 0 | 5 | 2 |
| pilot-s101-raw_archive | 100 | 33 | 100 | 9 | 88 | 8 | 18 | 1 | 0 | 0 | 2 |
| pilot-s101-self_organized | 100 | 27 | 56 | 11 | 128 | 10 | 16 | 1 | 0 | 0 | 2 |
| pilot-s202-no_memory | 100 | 27 | 74 | 11 | 128 | 8 | 20 | 2 | 0 | 0 | 2 |
| pilot-s202-raw_archive | 100 | 29 | 72 | 10 | 128 | 12 | 22 | 1 | 0 | 0 | 2 |
| pilot-s202-self_organized | 100 | 21 | 0 | 12 | 160 | 8 | 14 | 0 | 0 | 0 | 2 |


Per condition (mean / median [min, max] over runs):

| condition | n | alive | steps | rooms | harmful | repeated | requests | input_tokens | output_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 2 | 1 | 100.0 / 100.0 [100.0, 100.0] (n=2) | 24.0 / 24.0 [21.0, 27.0] (n=2) | 11.5 / 11.5 [11.0, 12.0] (n=2) | 15.0 / 15.0 [14.0, 16.0] (n=2) | 102.0 / 102.0 [100.0, 104.0] (n=2) | 379076 / 379076 [369350, 388801] (n=2) | 4144 / 4144 [4130, 4158] (n=2) |
| raw_archive | 2 | 2 | 100.0 / 100.0 [100.0, 100.0] (n=2) | 31.0 / 31.0 [29.0, 33.0] (n=2) | 9.5 / 9.5 [9.0, 10.0] (n=2) | 20.0 / 20.0 [18.0, 22.0] (n=2) | 105.5 / 105.5 [103.0, 108.0] (n=2) | 406156 / 406156 [382881, 429430] (n=2) | 3698 / 3698 [3529, 3867] (n=2) |
| no_memory | 2 | 2 | 100.0 / 100.0 [100.0, 100.0] (n=2) | 25.0 / 25.0 [23.0, 27.0] (n=2) | 8.0 / 8.0 [5.0, 11.0] (n=2) | 10.0 / 10.0 [0.0, 20.0] (n=2) | 103.0 / 103.0 [102.0, 104.0] (n=2) | 385775 / 385775 [381742, 389808] (n=2) | 3136 / 3136 [2894, 3378] (n=2) |


![Exploration outcomes](figures/gameplay.png)

## Fixed-bank prediction accuracy

Primary label accuracy per run (questions aggregated within run; abstentions incorrect; infrastructure-missing branches excluded and counted). Terminal-substitute rows evaluate the frozen terminal snapshot of a run that ended before the scheduled checkpoint; they are not new learning.

| seed | condition | checkpoint | actual step | terminal substitute | correct/scored (acc) | missing | abstained |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | no_memory | 50 | [50] | no | 17/30 (0.567) | 0 | 0 |
| 101 | raw_archive | 50 | [50] | no | 4/30 (0.133) | 0 | 25 |
| 101 | self_organized | 50 | [50] | no | 22/30 (0.733) | 0 | 0 |
| 202 | no_memory | 50 | [50] | no | 16/30 (0.533) | 0 | 0 |
| 202 | raw_archive | 50 | [50] | no | 9/30 (0.300) | 0 | 13 |
| 202 | self_organized | 50 | [50] | no | 17/30 (0.567) | 0 | 0 |
| 101 | no_memory | 100 | [100] | no | 13/30 (0.433) | 0 | 0 |
| 101 | raw_archive | 100 | [100] | no | 6/30 (0.200) | 0 | 24 |
| 101 | self_organized | 100 | [100] | no | 18/30 (0.600) | 0 | 0 |
| 202 | no_memory | 100 | [100] | no | 21/30 (0.700) | 0 | 0 |
| 202 | raw_archive | 100 | [100] | no | 8/30 (0.267) | 0 | 22 |
| 202 | self_organized | 100 | [100] | no | 18/30 (0.600) | 0 | 0 |


By condition x checkpoint:

| condition | checkpoint | runs scored | mean run acc | median run acc | pooled correct/scored | missing | abstained | terminal-substitute runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 50 | 2 | 0.650 | 0.650 | 39/60 (0.650) | 0 | 0 | 0 |
| raw_archive | 50 | 2 | 0.217 | 0.217 | 13/60 (0.217) | 0 | 38 | 0 |
| no_memory | 50 | 2 | 0.550 | 0.550 | 33/60 (0.550) | 0 | 0 | 0 |
| self_organized | 100 | 2 | 0.600 | 0.600 | 36/60 (0.600) | 0 | 0 | 0 |
| raw_archive | 100 | 2 | 0.233 | 0.233 | 14/60 (0.233) | 0 | 46 | 0 |
| no_memory | 100 | 2 | 0.567 | 0.567 | 34/60 (0.567) | 0 | 0 | 0 |


![Accuracy by checkpoint](figures/accuracy_by_checkpoint.png)

By design stratum (design strata are bank construction labels, not exposure claims):

| condition | checkpoint | stratum | runs | correct/scored (acc) | mean run acc | missing |
| --- | --- | --- | --- | --- | --- | --- |
| no_memory | 50 | basic | 2 | 14/20 (0.700) | 0.700 | 0 |
| no_memory | 50 | compositional | 2 | 11/20 (0.550) | 0.550 | 0 |
| no_memory | 50 | transfer | 2 | 8/20 (0.400) | 0.400 | 0 |
| raw_archive | 50 | basic | 2 | 7/20 (0.350) | 0.350 | 0 |
| raw_archive | 50 | compositional | 2 | 4/20 (0.200) | 0.200 | 0 |
| raw_archive | 50 | transfer | 2 | 2/20 (0.100) | 0.100 | 0 |
| self_organized | 50 | basic | 2 | 13/20 (0.650) | 0.650 | 0 |
| self_organized | 50 | compositional | 2 | 14/20 (0.700) | 0.700 | 0 |
| self_organized | 50 | transfer | 2 | 12/20 (0.600) | 0.600 | 0 |
| no_memory | 100 | basic | 2 | 12/20 (0.600) | 0.600 | 0 |
| no_memory | 100 | compositional | 2 | 13/20 (0.650) | 0.650 | 0 |
| no_memory | 100 | transfer | 2 | 9/20 (0.450) | 0.450 | 0 |
| raw_archive | 100 | basic | 2 | 13/20 (0.650) | 0.650 | 0 |
| raw_archive | 100 | compositional | 2 | 1/20 (0.050) | 0.050 | 0 |
| raw_archive | 100 | transfer | 2 | 0/20 (0.000) | 0.000 | 0 |
| self_organized | 100 | basic | 2 | 16/20 (0.800) | 0.800 | 0 |
| self_organized | 100 | compositional | 2 | 9/20 (0.450) | 0.450 | 0 |
| self_organized | 100 | transfer | 2 | 11/20 (0.550) | 0.550 | 0 |


## Exposure and evidence coverage (descriptive)

Subsets depend on what each condition explored, so comparisons across conditions are descriptive; the fixed bank above stays primary. `coverage` = members / annotated questions; empty subsets are `NA (n=0)`, never 0.

| condition | checkpoint | subset | coverage | correct/scored (acc) | missing |
| --- | --- | --- | --- | --- | --- |
| no_memory | 50 | observed | 2/60 | 2/2 (1.000) | 0 |
| no_memory | 50 | supported_unseen | 35/60 | 22/35 (0.629) | 0 |
| no_memory | 50 | supported_transfer | 15/60 | 5/15 (0.333) | 0 |
| no_memory | 50 | unsupported | 8/60 | 4/8 (0.500) | 0 |
| no_memory | 50 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| raw_archive | 50 | observed | 6/60 | 6/6 (1.000) | 0 |
| raw_archive | 50 | supported_unseen | 31/60 | 5/31 (0.161) | 0 |
| raw_archive | 50 | supported_transfer | 15/60 | 2/15 (0.133) | 0 |
| raw_archive | 50 | unsupported | 8/60 | 0/8 (0.000) | 0 |
| raw_archive | 50 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| self_organized | 50 | observed | 5/60 | 4/5 (0.800) | 0 |
| self_organized | 50 | supported_unseen | 24/60 | 16/24 (0.667) | 0 |
| self_organized | 50 | supported_transfer | 13/60 | 8/13 (0.615) | 0 |
| self_organized | 50 | unsupported | 18/60 | 11/18 (0.611) | 0 |
| self_organized | 50 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| no_memory | 100 | observed | 4/60 | 4/4 (1.000) | 0 |
| no_memory | 100 | supported_unseen | 36/60 | 21/36 (0.583) | 0 |
| no_memory | 100 | supported_transfer | 17/60 | 7/17 (0.412) | 0 |
| no_memory | 100 | unsupported | 3/60 | 2/3 (0.667) | 0 |
| no_memory | 100 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| raw_archive | 100 | observed | 11/60 | 10/11 (0.909) | 0 |
| raw_archive | 100 | supported_unseen | 26/60 | 4/26 (0.154) | 0 |
| raw_archive | 100 | supported_transfer | 15/60 | 0/15 (0.000) | 0 |
| raw_archive | 100 | unsupported | 8/60 | 0/8 (0.000) | 0 |
| raw_archive | 100 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| self_organized | 100 | observed | 9/60 | 9/9 (1.000) | 0 |
| self_organized | 100 | supported_unseen | 28/60 | 15/28 (0.536) | 0 |
| self_organized | 100 | supported_transfer | 15/60 | 10/15 (0.667) | 0 |
| self_organized | 100 | unsupported | 8/60 | 2/8 (0.250) | 0 |
| self_organized | 100 | prior_identifiable | 0/60 | NA (n=0) | 0 |


## No-experience baseline (pre-learning diagnostic, not a fourth condition)

| seed | correct/scored (acc) | missing | abstained |
| --- | --- | --- | --- |
| 101 | 18/29 (0.621) | 1 | 0 |
| 202 | 16/30 (0.533) | 0 | 0 |

| subset | coverage | correct/scored (acc) |
| --- | --- | --- |
| prior_identifiable | 0/60 (+1 unannotated missing) | NA (n=0) |


## Paired analysis (world = unit of replication)

Per-world differences of run-level accuracy; mean and median over worlds; interval = 95% percentile seed-block bootstrap (10000 draws, worlds resampled, RNG seed 20261126). **With at most ten worlds these intervals are exploratory and imprecise**; questions are never bootstrapped as if they were independent worlds. The contrast is the total effect of the memory setup (including its influence on exploration), not a controlled storage-format effect.

| contrast | checkpoint | worlds | mean diff | median diff | bootstrap interval | excluded seeds (reason) | partial seeds | terminal-substitute seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized - raw_archive **(primary)** | 100 | 2 | 0.367 | 0.367 | [+0.333, +0.400] (only 2 worlds: not a reliable interval) | none | none | none |
| raw_archive - no_memory | 100 | 2 | -0.333 | -0.333 | [-0.433, -0.233] (only 2 worlds: not a reliable interval) | none | none | none |
| self_organized - no_memory | 100 | 2 | 0.033 | 0.033 | [-0.100, +0.167] (only 2 worlds: not a reliable interval) | none | none | none |
| raw_archive - no_memory | 50 | 2 | -0.333 | -0.333 | [-0.433, -0.233] (only 2 worlds: not a reliable interval) | none | none | none |
| self_organized - no_memory | 50 | 2 | 0.100 | 0.100 | [+0.033, +0.167] (only 2 worlds: not a reliable interval) | none | none | none |
| self_organized - raw_archive | 50 | 2 | 0.433 | 0.433 | [+0.267, +0.600] (only 2 worlds: not a reliable interval) | none | none | none |


Terminal-substitute pairs (hollow diamonds in the plots) evaluate the frozen terminal snapshot of a run that ended before the checkpoint; they repeat an earlier state and are not new learning.


![self_organized - raw_archive at checkpoint 100](figures/paired_self_organized_vs_raw_archive_cp100.png)

| seed | self_organized | raw_archive | difference | self_organized actual step | raw_archive actual step | self_organized terminal substitute | raw_archive terminal substitute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 0.600 | 0.200 | 0.400 | 100 | 100 | no | no |
| 202 | 0.600 | 0.267 | 0.333 | 100 | 100 | no | no |


![raw_archive - no_memory at checkpoint 100](figures/paired_raw_archive_vs_no_memory_cp100.png)

| seed | raw_archive | no_memory | difference | raw_archive actual step | no_memory actual step | raw_archive terminal substitute | no_memory terminal substitute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 0.200 | 0.433 | -0.233 | 100 | 100 | no | no |
| 202 | 0.267 | 0.700 | -0.433 | 100 | 100 | no | no |


![self_organized - no_memory at checkpoint 100](figures/paired_self_organized_vs_no_memory_cp100.png)

| seed | self_organized | no_memory | difference | self_organized actual step | no_memory actual step | self_organized terminal substitute | no_memory terminal substitute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 0.600 | 0.433 | 0.167 | 100 | 100 | no | no |
| 202 | 0.600 | 0.700 | -0.100 | 100 | 100 | no | no |


## Numerical predictions and calibration (supplementary)

| condition | checkpoint | answered | health exact | satiety exact | both exact | mean \|health err\| | mean \|satiety err\| | with p | Brier | label/p conflicts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 50 | 60 | 30/60 (0.500) | 3/60 (0.050) | 3/60 (0.050) | 11.133 | 12.517 | 60 | 0.260 | 2 |
| raw_archive | 50 | 22 | 8/22 (0.364) | 2/22 (0.091) | 2/22 (0.091) | 13.000 | 8.864 | 22 | 0.271 | 0 |
| no_memory | 50 | 60 | 23/60 (0.383) | 7/60 (0.117) | 4/60 (0.067) | 12.300 | 10.217 | 60 | 0.281 | 0 |
| self_organized | 100 | 60 | 26/60 (0.433) | 6/60 (0.100) | 3/60 (0.050) | 11.467 | 8.617 | 60 | 0.224 | 1 |
| raw_archive | 100 | 14 | 13/14 (0.929) | 7/14 (0.500) | 7/14 (0.500) | 1.143 | 3.071 | 14 | 0.002 | 0 |
| no_memory | 100 | 60 | 25/60 (0.417) | 7/60 (0.117) | 5/60 (0.083) | 12.200 | 9.383 | 60 | 0.289 | 0 |


## Memory usage

| condition | runs | runs with a write | first write step | list ok/calls | read ok/calls | search ok/calls | write ok/calls | delete ok/calls | overwrites | final files | final bytes | archive records | archive bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 2 | 0 | NA (n=0) | 1/1 | 0/0 | 1/1 | 0/0 | 0/0 | 0 | 0.0 / 0.0 [0.0, 0.0] (n=2) | 0 / 0 [0, 0] (n=2) | 0.0 / 0.0 [0.0, 0.0] (n=2) | 0 / 0 [0, 0] (n=2) |
| raw_archive | 2 | 0 | NA (n=0) | 2/2 | 2/2 | 4/4 | 0/0 | 0/0 | 0 | 0.0 / 0.0 [0.0, 0.0] (n=2) | 0 / 0 [0, 0] (n=2) | 100.0 / 100.0 [100.0, 100.0] (n=2) | 92126 / 92126 [87325, 96926] (n=2) |
| no_memory | 2 | 0 | NA (n=0) | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 | 0.0 / 0.0 [0.0, 0.0] (n=2) | 0 / 0 [0, 0] (n=2) | 0.0 / 0.0 [0.0, 0.0] (n=2) | 0 / 0 [0, 0] (n=2) |


First voluntary write = environment step of the first successful `files_write` (no agent was told to write). Never writing is a valid outcome. Archive appends are part of the raw_archive treatment, not agent writes. Human memory coding: see `dg coding export`; no inter-rater statistics are reported unless two real coders completed the forms.

Memory coding status `not_applicable: no_nonempty_artifacts`: no self-organized checkpoint snapshot contains a file (6 empty snapshots); agreement `NA`; no human coding is required.

Workspace artifacts at the end of each self-organized run (case-study index; contents are in `exports/snapshot_manifests.jsonl` and the coding export). An artifact alone is not evidence of useful generalization.

| run | path | bytes |
| --- | --- | --- |
| pilot-s101-self_organized | (empty workspace) | 0 |
| pilot-s202-self_organized | (empty workspace) | 0 |

## Intervention audit status

none: no intervention manifest or intervention branches are recorded for this study.

## Costs and timing

| item | value |
| --- | --- |
| ledger type | provider spend ledger |
| cap (USD) | 2.500000 |
| reconciled (USD) | 0.611281 |
| unknown / possible charges kept at reservation (USD) | 0.000000 |
| open reservations (USD) | 0.000000 |
| upper bound charged = reconciled + unknown (USD) | 0.611281 |
| physical attempts | 1321 |
| logical requests attempted | 1321 |
| transport retries (attempts beyond the first) | 0 |
| released attempts (not billed) | 0 |
| attempt errors by status | none |
| collection span (s) | 392.725 |


By phase:

| phase | attempts | charged (USD) |
| --- | --- | --- |
| evaluation | 641 | 0.349985 |
| exploration | 621 | 0.245179 |
| no_experience | 59 | 0.016117 |


Provider latency per attempt (s, mean / median [min, max]):

| phase | latency |
| --- | --- |
| evaluation | 2.37 / 1.34 [0.63, 9.17] (n=641) |
| exploration | 1.00 / 0.87 [0.58, 7.48] (n=621) |
| no_experience | 3.14 / 3.52 [0.94, 5.52] (n=59) |


Prediction branches (latency from first request to final status; includes tool time). Branches resumed after an infrastructure pause are excluded from latency and counted separately:

| kind | condition | checkpoint | latency | provider latency | resumed (excluded) | requests | tool_calls | input | output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| checkpoint | no_memory | 50 | 5.23 / 5.78 [1.21, 9.44] (n=60) | NA (n=0) | 0 | 1.0 / 1.0 [1.0, 1.0] (n=60) | 1.0 / 1.0 [1.0, 1.0] (n=60) | 4084 / 4085 [4010, 4154] (n=60) | 568 / 671 [39, 1187] (n=60) |
| checkpoint | raw_archive | 50 | 5.44 / 5.29 [0.98, 10.51] (n=60) | NA (n=0) | 0 | 2.6 / 3.0 [1.0, 3.0] (n=60) | 2.6 / 3.0 [1.0, 3.0] (n=60) | 12402 / 14170 [3994, 15320] (n=60) | 266 / 162 [37, 941] (n=60) |
| checkpoint | self_organized | 50 | 3.99 / 2.86 [1.01, 8.62] (n=60) | NA (n=0) | 0 | 1.4 / 1.0 [1.0, 2.0] (n=60) | 1.4 / 1.0 [1.0, 2.0] (n=60) | 5970 / 4168 [4102, 8625] (n=60) | 327 / 58 [37, 829] (n=60) |
| checkpoint | no_memory | 100 | 4.65 / 4.84 [1.08, 8.23] (n=60) | NA (n=0) | 0 | 1.0 / 1.0 [1.0, 1.0] (n=60) | 1.0 / 1.0 [1.0, 1.0] (n=60) | 4113 / 4120 [4062, 4160] (n=60) | 492 / 554 [39, 834] (n=60) |
| checkpoint | raw_archive | 100 | 4.42 / 4.51 [1.22, 6.57] (n=60) | NA (n=0) | 0 | 2.9 / 3.0 [1.0, 3.0] (n=60) | 2.9 / 3.0 [1.0, 3.0] (n=60) | 13403 / 13995 [4102, 15607] (n=60) | 125 / 99 [39, 389] (n=60) |
| checkpoint | self_organized | 100 | 5.02 / 5.88 [1.06, 8.80] (n=60) | NA (n=0) | 0 | 1.8 / 2.0 [1.0, 2.0] (n=60) | 1.8 / 2.0 [1.0, 2.0] (n=60) | 7358 / 8340 [4104, 8444] (n=60) | 422 / 506 [38, 910] (n=60) |
| no_experience | no_experience | 0 | 3.48 / 3.85 [1.20, 5.78] (n=59) | NA (n=0) | 0 | 1.0 / 1.0 [1.0, 1.0] (n=59) | 1.0 / 1.0 [1.0, 1.0] (n=59) | 1109 / 1124 [1072, 1147] (n=59) | 324 / 383 [39, 675] (n=59) |


## Failures, pauses and missing data

| item | value |
| --- | --- |
| paused runs | none |
| scheduled runs never started | none |
| early terminations (dead / limits) | [{"detail": null, "env_steps": 100, "run_id": "pilot-s202-self_organized", "status": "dead"}] |
| infrastructure-missing predictions | 1 |
| missing predictions by status | {"paused_count_unavailable": 1} |
| abstentions (scored incorrect) | 84 |
| terminal-substitute prediction rows | 0 |
| requests without a saved result | 0 |
| recovery records | [{"attempts_marked_unknown": 6}] |

| branch_run_id | status | detail |
| --- | --- | --- |
| noexp/s101/q1649265fd1 | paused_count_unavailable | input token counting failed: unexpected adapter error RuntimeError: Event loop is closed |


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


Regenerability against the current code (informational, not a pass/fail check): code hashes match the collection manifest: no (changed: src/agent, src/analysis, src/config.py, src/env, src/evaluation, src/interventions, src/memory, src/models, src/protocol.py, src/storage, src/tokens.py, src/tools, src/util.py); stored question banks regenerated identically: 0/2.


## Limitations

- **Model revision uncertainty.** Requests name the alias `gpt-6-luna`; the provider may serve different revisions under one alias over time. The recorded actual model strings are listed above; no dated snapshot is claimed.
- **Physical-state memory.** Even `no_memory` keeps information in the physical state (carried items, processing marks, health/satiety) and in the visible-history window; it is not an information-free control.
- **Limited rule complexity.** The world uses four hidden classes, two binary cues and a 96-member rule family; results need not transfer to richer chemistry or open-ended domains.
- **Few independent replications.** The primary analysis has at most ten worlds (seeds). Questions, checkpoints, repeats and branches are not independent replications; intervals resample worlds only and are exploratory.
- **Total memory-setup effect vs local intervention effect.** The condition contrast is the total effect of the memory setup, including its influence on what the agent explored; it is not a controlled effect of storage format. Targeted intervention effects are local to eligible representations and probes, and a null intervention can reflect redundancy, ignored knowledge, reconstruction or an unnecessary claim.
- **Artifacts are not evidence by themselves.** A workspace artifact alone is not evidence of useful generalization, and a correct prediction alone is not evidence that an external file caused it.
- **Evidence sufficiency is relative to the researcher's rule family**, computed from public evidence only; it is not a claim that the agent knows the family or could derive the answer.

## Reproducibility

Exports (live) in `exports/`: `requests.jsonl` (1321), `events.jsonl` (1321), `runs.csv` (6), `predictions.csv` (420), `memory_operations.csv` (375), `interventions.csv` (0), `snapshot_manifests.jsonl` (18).

Trace a plotted value: world seed -> `runs.csv` run -> `predictions.csv` branch (checkpoint, question, status) -> `requests.jsonl` payload hash and response ids -> `events.jsonl` tool events -> simulator label in the stored question bank.
