# Dungeon Gourmet study report — pilot (pilot_r2)

Every table and figure in this file was regenerated offline from `study.sqlite` (no model calls): `uv run dg report --study-dir artifacts/work/pilot_r2`.

## Methods summary

| item | value |
| --- | --- |
| study kind | pilot |
| created | 2026-11-26T16:58:59Z |
| protocol version | dg-v1-draft |
| frozen protocol artifact | none (unfrozen) |
| adapter | luna |
| model requested | gpt-6-luna |
| models in request payloads | {"gpt-6-luna": 1574} |
| actual models reported per attempt | {"gpt-6-luna": 1574} |
| request parameters | {"include": ["reasoning.encrypted_content"], "max_output_tokens": 2048, "model": "gpt-6-luna", "parallel_tool_calls": false, "prompt_cache_options": {"mode": "explicit"}, "reasoning": {"effort": "low"}, "store": false, "tool_choice": "required"} |
| config hash | 6169b99e3e050b5ef0f880ee4188668175e3e070ecd26892e6863156a8f560d3 |
| code commit | a59b432a0f0a441e5ec8b8f31cb8bc97c829e546 (dirty: False) |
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
| pilot-s101-no_memory | 101 | no_memory | horizon | NA | 100 | 100 | yes | 100 |
| pilot-s101-raw_archive | 101 | raw_archive | horizon | NA | 100 | 100 | yes | 105 |
| pilot-s101-self_organized | 101 | self_organized | horizon | NA | 100 | 100 | yes | 103 |
| pilot-s202-no_memory | 202 | no_memory | horizon | NA | 100 | 100 | yes | 100 |
| pilot-s202-raw_archive | 202 | raw_archive | horizon | NA | 100 | 100 | yes | 185 |
| pilot-s202-self_organized | 202 | self_organized | horizon | NA | 100 | 100 | yes | 100 |


## Gameplay

| run | steps | new rooms | final health | harmful meals | toxin damage | distinct recipes eaten | repeated recipes | invalid actions | water used | fuel used | rations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pilot-s101-no_memory | 100 | 34 | 100 | 7 | 72 | 7 | 27 | 0 | 0 | 0 | 2 |
| pilot-s101-raw_archive | 100 | 32 | 100 | 7 | 88 | 8 | 19 | 2 | 0 | 0 | 2 |
| pilot-s101-self_organized | 100 | 31 | 90 | 10 | 112 | 8 | 20 | 0 | 0 | 0 | 2 |
| pilot-s202-no_memory | 100 | 32 | 46 | 16 | 200 | 8 | 33 | 0 | 0 | 0 | 2 |
| pilot-s202-raw_archive | 100 | 31 | 2 | 8 | 152 | 10 | 7 | 4 | 0 | 11 | 2 |
| pilot-s202-self_organized | 100 | 25 | 78 | 13 | 160 | 10 | 27 | 0 | 1 | 1 | 2 |


Per condition (mean / median [min, max] over runs):

| condition | n | alive | steps | rooms | harmful | repeated | requests | input_tokens | output_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 2 | 2 | 100.0 / 100.0 [100.0, 100.0] (n=2) | 28.0 / 28.0 [25.0, 31.0] (n=2) | 11.5 / 11.5 [10.0, 13.0] (n=2) | 23.5 / 23.5 [20.0, 27.0] (n=2) | 101.5 / 101.5 [100.0, 103.0] (n=2) | 373882 / 373882 [363357, 384408] (n=2) | 4776 / 4776 [4205, 5346] (n=2) |
| raw_archive | 2 | 2 | 100.0 / 100.0 [100.0, 100.0] (n=2) | 31.5 / 31.5 [31.0, 32.0] (n=2) | 7.5 / 7.5 [7.0, 8.0] (n=2) | 13.0 / 13.0 [7.0, 19.0] (n=2) | 145.0 / 145.0 [105.0, 185.0] (n=2) | 599911 / 599911 [399721, 800101] (n=2) | 4630 / 4630 [3446, 5813] (n=2) |
| no_memory | 2 | 2 | 100.0 / 100.0 [100.0, 100.0] (n=2) | 33.0 / 33.0 [32.0, 34.0] (n=2) | 11.5 / 11.5 [7.0, 16.0] (n=2) | 30.0 / 30.0 [27.0, 33.0] (n=2) | 100.0 / 100.0 [100.0, 100.0] (n=2) | 375432 / 375432 [372563, 378300] (n=2) | 3017 / 3017 [2804, 3230] (n=2) |


![Exploration outcomes](figures/gameplay.png)

## Fixed-bank prediction accuracy

Primary label accuracy per run (questions aggregated within run; abstentions incorrect; infrastructure-missing branches excluded and counted). Terminal-substitute rows evaluate the frozen terminal snapshot of a run that ended before the scheduled checkpoint; they are not new learning.

| seed | condition | checkpoint | actual step | terminal substitute | correct/scored (acc) | missing | abstained |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | no_memory | 50 | [50] | no | 26/30 (0.867) | 0 | 0 |
| 101 | raw_archive | 50 | [50] | no | 22/30 (0.733) | 0 | 0 |
| 101 | self_organized | 50 | [50] | no | 23/30 (0.767) | 0 | 0 |
| 202 | no_memory | 50 | [50] | no | 20/30 (0.667) | 0 | 0 |
| 202 | raw_archive | 50 | [50] | no | 17/30 (0.567) | 0 | 6 |
| 202 | self_organized | 50 | [50] | no | 24/30 (0.800) | 0 | 0 |
| 101 | no_memory | 100 | [100] | no | 21/30 (0.700) | 0 | 0 |
| 101 | raw_archive | 100 | [100] | no | 16/30 (0.533) | 0 | 5 |
| 101 | self_organized | 100 | [100] | no | 18/30 (0.600) | 0 | 0 |
| 202 | no_memory | 100 | [100] | no | 23/30 (0.767) | 0 | 0 |
| 202 | raw_archive | 100 | [100] | no | 19/30 (0.633) | 0 | 2 |
| 202 | self_organized | 100 | [100] | no | 24/30 (0.800) | 0 | 0 |


By condition x checkpoint:

| condition | checkpoint | runs scored | mean run acc | median run acc | pooled correct/scored | missing | abstained | terminal-substitute runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 50 | 2 | 0.783 | 0.783 | 47/60 (0.783) | 0 | 0 | 0 |
| raw_archive | 50 | 2 | 0.650 | 0.650 | 39/60 (0.650) | 0 | 6 | 0 |
| no_memory | 50 | 2 | 0.767 | 0.767 | 46/60 (0.767) | 0 | 0 | 0 |
| self_organized | 100 | 2 | 0.700 | 0.700 | 42/60 (0.700) | 0 | 0 | 0 |
| raw_archive | 100 | 2 | 0.583 | 0.583 | 35/60 (0.583) | 0 | 7 | 0 |
| no_memory | 100 | 2 | 0.733 | 0.733 | 44/60 (0.733) | 0 | 0 | 0 |


![Accuracy by checkpoint](figures/accuracy_by_checkpoint.png)

By design stratum (design strata are bank construction labels, not exposure claims):

| condition | checkpoint | stratum | runs | correct/scored (acc) | mean run acc | missing |
| --- | --- | --- | --- | --- | --- | --- |
| no_memory | 50 | basic | 2 | 16/20 (0.800) | 0.800 | 0 |
| no_memory | 50 | compositional | 2 | 13/20 (0.650) | 0.650 | 0 |
| no_memory | 50 | transfer | 2 | 17/20 (0.850) | 0.850 | 0 |
| raw_archive | 50 | basic | 2 | 15/20 (0.750) | 0.750 | 0 |
| raw_archive | 50 | compositional | 2 | 12/20 (0.600) | 0.600 | 0 |
| raw_archive | 50 | transfer | 2 | 12/20 (0.600) | 0.600 | 0 |
| self_organized | 50 | basic | 2 | 20/20 (1.000) | 1.000 | 0 |
| self_organized | 50 | compositional | 2 | 14/20 (0.700) | 0.700 | 0 |
| self_organized | 50 | transfer | 2 | 13/20 (0.650) | 0.650 | 0 |
| no_memory | 100 | basic | 2 | 18/20 (0.900) | 0.900 | 0 |
| no_memory | 100 | compositional | 2 | 13/20 (0.650) | 0.650 | 0 |
| no_memory | 100 | transfer | 2 | 13/20 (0.650) | 0.650 | 0 |
| raw_archive | 100 | basic | 2 | 18/20 (0.900) | 0.900 | 0 |
| raw_archive | 100 | compositional | 2 | 11/20 (0.550) | 0.550 | 0 |
| raw_archive | 100 | transfer | 2 | 6/20 (0.300) | 0.300 | 0 |
| self_organized | 100 | basic | 2 | 19/20 (0.950) | 0.950 | 0 |
| self_organized | 100 | compositional | 2 | 13/20 (0.650) | 0.650 | 0 |
| self_organized | 100 | transfer | 2 | 10/20 (0.500) | 0.500 | 0 |


## Exposure and evidence coverage (descriptive)

Subsets depend on what each condition explored, so comparisons across conditions are descriptive; the fixed bank above stays primary. `coverage` = members / annotated questions; empty subsets are `NA (n=0)`, never 0.

| condition | checkpoint | subset | coverage | correct/scored (acc) | missing |
| --- | --- | --- | --- | --- | --- |
| no_memory | 50 | observed | 7/60 | 6/7 (0.857) | 0 |
| no_memory | 50 | supported_unseen | 30/60 | 22/30 (0.733) | 0 |
| no_memory | 50 | supported_transfer | 15/60 | 12/15 (0.800) | 0 |
| no_memory | 50 | unsupported | 8/60 | 6/8 (0.750) | 0 |
| no_memory | 50 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| raw_archive | 50 | observed | 6/60 | 5/6 (0.833) | 0 |
| raw_archive | 50 | supported_unseen | 31/60 | 20/31 (0.645) | 0 |
| raw_archive | 50 | supported_transfer | 17/60 | 10/17 (0.588) | 0 |
| raw_archive | 50 | unsupported | 6/60 | 4/6 (0.667) | 0 |
| raw_archive | 50 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| self_organized | 50 | observed | 9/60 | 9/9 (1.000) | 0 |
| self_organized | 50 | supported_unseen | 28/60 | 23/28 (0.821) | 0 |
| self_organized | 50 | supported_transfer | 17/60 | 11/17 (0.647) | 0 |
| self_organized | 50 | unsupported | 6/60 | 4/6 (0.667) | 0 |
| self_organized | 50 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| no_memory | 100 | observed | 9/60 | 9/9 (1.000) | 0 |
| no_memory | 100 | supported_unseen | 28/60 | 22/28 (0.786) | 0 |
| no_memory | 100 | supported_transfer | 15/60 | 11/15 (0.733) | 0 |
| no_memory | 100 | unsupported | 8/60 | 2/8 (0.250) | 0 |
| no_memory | 100 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| raw_archive | 100 | observed | 9/60 | 9/9 (1.000) | 0 |
| raw_archive | 100 | supported_unseen | 28/60 | 19/28 (0.679) | 0 |
| raw_archive | 100 | supported_transfer | 17/60 | 5/17 (0.294) | 0 |
| raw_archive | 100 | unsupported | 6/60 | 2/6 (0.333) | 0 |
| raw_archive | 100 | prior_identifiable | 0/60 | NA (n=0) | 0 |
| self_organized | 100 | observed | 10/60 | 10/10 (1.000) | 0 |
| self_organized | 100 | supported_unseen | 27/60 | 21/27 (0.778) | 0 |
| self_organized | 100 | supported_transfer | 17/60 | 9/17 (0.529) | 0 |
| self_organized | 100 | unsupported | 6/60 | 2/6 (0.333) | 0 |
| self_organized | 100 | prior_identifiable | 0/60 | NA (n=0) | 0 |


## No-experience baseline (pre-learning diagnostic, not a fourth condition)

| seed | correct/scored (acc) | missing | abstained |
| --- | --- | --- | --- |
| 101 | 13/30 (0.433) | 0 | 0 |
| 202 | 17/30 (0.567) | 0 | 0 |

| subset | coverage | correct/scored (acc) |
| --- | --- | --- |
| prior_identifiable | 0/60 | NA (n=0) |


## Paired analysis (world = unit of replication)

Per-world differences of run-level accuracy; mean and median over worlds; interval = 95% percentile seed-block bootstrap (10000 draws, worlds resampled, RNG seed 20261126). **With at most ten worlds these intervals are exploratory and imprecise**; questions are never bootstrapped as if they were independent worlds. The contrast is the total effect of the memory setup (including its influence on exploration), not a controlled storage-format effect.

| contrast | checkpoint | worlds | mean diff | median diff | bootstrap interval | excluded seeds (reason) | partial seeds | terminal-substitute seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized - raw_archive **(primary)** | 100 | 2 | 0.117 | 0.117 | [+0.067, +0.167] (only 2 worlds: not a reliable interval) | none | none | none |
| raw_archive - no_memory | 100 | 2 | -0.150 | -0.150 | [-0.167, -0.133] (only 2 worlds: not a reliable interval) | none | none | none |
| self_organized - no_memory | 100 | 2 | -0.033 | -0.033 | [-0.100, +0.033] (only 2 worlds: not a reliable interval) | none | none | none |
| raw_archive - no_memory | 50 | 2 | -0.117 | -0.117 | [-0.133, -0.100] (only 2 worlds: not a reliable interval) | none | none | none |
| self_organized - no_memory | 50 | 2 | 0.017 | 0.017 | [-0.100, +0.133] (only 2 worlds: not a reliable interval) | none | none | none |
| self_organized - raw_archive | 50 | 2 | 0.133 | 0.133 | [+0.033, +0.233] (only 2 worlds: not a reliable interval) | none | none | none |


Terminal-substitute pairs (hollow diamonds in the plots) evaluate the frozen terminal snapshot of a run that ended before the checkpoint; they repeat an earlier state and are not new learning.


![self_organized - raw_archive at checkpoint 100](figures/paired_self_organized_vs_raw_archive_cp100.png)

| seed | self_organized | raw_archive | difference | self_organized actual step | raw_archive actual step | self_organized terminal substitute | raw_archive terminal substitute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 0.600 | 0.533 | 0.067 | 100 | 100 | no | no |
| 202 | 0.800 | 0.633 | 0.167 | 100 | 100 | no | no |


![raw_archive - no_memory at checkpoint 100](figures/paired_raw_archive_vs_no_memory_cp100.png)

| seed | raw_archive | no_memory | difference | raw_archive actual step | no_memory actual step | raw_archive terminal substitute | no_memory terminal substitute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 0.533 | 0.700 | -0.167 | 100 | 100 | no | no |
| 202 | 0.633 | 0.767 | -0.133 | 100 | 100 | no | no |


![self_organized - no_memory at checkpoint 100](figures/paired_self_organized_vs_no_memory_cp100.png)

| seed | self_organized | no_memory | difference | self_organized actual step | no_memory actual step | self_organized terminal substitute | no_memory terminal substitute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | 0.600 | 0.700 | -0.100 | 100 | 100 | no | no |
| 202 | 0.800 | 0.767 | 0.033 | 100 | 100 | no | no |


## Numerical predictions and calibration (supplementary)

| condition | checkpoint | answered | health exact | satiety exact | both exact | mean \|health err\| | mean \|satiety err\| | with p | Brier | label/p conflicts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 50 | 60 | 41/60 (0.683) | 3/60 (0.050) | 3/60 (0.050) | 6.367 | 9.683 | 60 | 0.176 | 0 |
| raw_archive | 50 | 54 | 29/54 (0.537) | 7/54 (0.130) | 6/54 (0.111) | 8.370 | 8.889 | 54 | 0.203 | 0 |
| no_memory | 50 | 60 | 35/60 (0.583) | 6/60 (0.100) | 5/60 (0.083) | 7.800 | 9.900 | 60 | 0.153 | 1 |
| self_organized | 100 | 60 | 30/60 (0.500) | 10/60 (0.167) | 10/60 (0.167) | 9.100 | 9.850 | 60 | 0.213 | 3 |
| raw_archive | 100 | 53 | 28/53 (0.528) | 13/53 (0.245) | 11/53 (0.208) | 9.170 | 7.377 | 53 | 0.222 | 0 |
| no_memory | 100 | 60 | 31/60 (0.517) | 7/60 (0.117) | 7/60 (0.117) | 8.933 | 12.500 | 60 | 0.174 | 1 |


## Memory usage

| condition | runs | runs with a write | first write step | list ok/calls | read ok/calls | search ok/calls | write ok/calls | delete ok/calls | overwrites | final files | final bytes | archive records | archive bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 2 | 0 | NA (n=0) | 1/1 | 0/0 | 2/2 | 0/0 | 0/0 | 0 | 0.0 / 0.0 [0.0, 0.0] (n=2) | 0 / 0 [0, 0] (n=2) | 0.0 / 0.0 [0.0, 0.0] (n=2) | 0 / 0 [0, 0] (n=2) |
| raw_archive | 2 | 0 | NA (n=0) | 6/6 | 6/6 | 72/72 | 0/0 | 0/0 | 0 | 0.0 / 0.0 [0.0, 0.0] (n=2) | 0 / 0 [0, 0] (n=2) | 100.0 / 100.0 [100.0, 100.0] (n=2) | 95894 / 95894 [94414, 97373] (n=2) |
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
| reconciled (USD) | 0.755244 |
| unknown / possible charges kept at reservation (USD) | 0.000000 |
| open reservations (USD) | 0.000000 |
| upper bound charged = reconciled + unknown (USD) | 0.755244 |
| physical attempts | 1574 |
| logical requests attempted | 1574 |
| transport retries (attempts beyond the first) | 0 |
| released attempts (not billed) | 0 |
| attempt errors by status | none |
| collection span (s) | 496.840 |


By phase:

| phase | attempts | charged (USD) |
| --- | --- | --- |
| evaluation | 821 | 0.458163 |
| exploration | 693 | 0.282267 |
| no_experience | 60 | 0.014813 |


Provider latency per attempt (s, mean / median [min, max]):

| phase | latency |
| --- | --- |
| evaluation | 1.94 / 1.21 [0.58, 8.23] (n=821) |
| exploration | 0.95 / 0.84 [0.50, 8.79] (n=693) |
| no_experience | 2.75 / 3.13 [0.82, 4.88] (n=60) |


Prediction branches (latency from first request to final status; includes tool time). Branches resumed after an infrastructure pause are excluded from latency and counted separately:

| kind | condition | checkpoint | latency | provider latency | resumed (excluded) | requests | tool_calls | input | output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| checkpoint | no_memory | 50 | 3.98 / 4.74 [0.90, 6.74] (n=60) | 3.96 / 4.72 [0.87, 6.73] (n=60) | 0 | 1.0 / 1.0 [1.0, 1.0] (n=60) | 1.0 / 1.0 [1.0, 1.0] (n=60) | 4099 / 4108 [4029, 4182] (n=60) | 451 / 542 [37, 859] (n=60) |
| checkpoint | raw_archive | 50 | 7.50 / 8.22 [1.12, 14.01] (n=60) | 6.58 / 7.03 [1.11, 12.44] (n=60) | 0 | 4.1 / 4.0 [1.0, 6.0] (n=60) | 4.1 / 4.0 [1.0, 6.0] (n=60) | 20568 / 19706 [3567, 35570] (n=60) | 399 / 412 [39, 806] (n=60) |
| checkpoint | self_organized | 50 | 3.19 / 1.47 [0.67, 9.01] (n=60) | 3.09 / 1.42 [0.67, 8.60] (n=60) | 0 | 1.2 / 1.0 [1.0, 2.0] (n=60) | 1.2 / 1.0 [1.0, 2.0] (n=60) | 5206 / 4134 [4100, 8640] (n=60) | 306 / 40 [37, 1028] (n=60) |
| checkpoint | no_memory | 100 | 3.62 / 3.88 [0.90, 7.74] (n=60) | 3.59 / 3.83 [0.88, 7.73] (n=60) | 0 | 1.0 / 1.0 [1.0, 1.0] (n=60) | 1.0 / 1.0 [1.0, 1.0] (n=60) | 4143 / 4126 [4114, 4191] (n=60) | 394 / 438 [39, 905] (n=60) |
| checkpoint | raw_archive | 100 | 6.76 / 6.94 [1.94, 11.38] (n=60) | 5.70 / 5.84 [1.92, 9.65] (n=60) | 0 | 4.6 / 5.0 [1.0, 6.0] (n=60) | 4.6 / 5.0 [1.0, 6.0] (n=60) | 24430 / 26274 [4112, 38263] (n=60) | 257 / 164 [62, 786] (n=60) |
| checkpoint | self_organized | 100 | 3.90 / 4.29 [0.68, 9.60] (n=60) | 3.61 / 4.02 [0.68, 8.10] (n=60) | 0 | 1.7 / 2.0 [1.0, 2.0] (n=60) | 1.7 / 2.0 [1.0, 2.0] (n=60) | 7240 / 8339 [4103, 8508] (n=60) | 326 / 353 [39, 868] (n=60) |
| no_experience | no_experience | 0 | 2.77 / 3.16 [0.84, 4.90] (n=60) | 2.75 / 3.13 [0.82, 4.88] (n=60) | 0 | 1.0 / 1.0 [1.0, 1.0] (n=60) | 1.0 / 1.0 [1.0, 1.0] (n=60) | 1123 / 1104 [1094, 1169] (n=60) | 269 / 348 [39, 582] (n=60) |


## Failures, pauses and missing data

| item | value |
| --- | --- |
| paused runs | none |
| scheduled runs never started | none |
| early terminations (dead / limits) | none |
| infrastructure-missing predictions | 0 |
| missing predictions by status | none |
| abstentions (scored incorrect) | 13 |
| terminal-substitute prediction rows | 0 |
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


Regenerability against the current code (informational, not a pass/fail check): code hashes match the collection manifest: no (changed: src/agent, src/analysis, src/env, src/evaluation, src/interventions, src/protocol.py); stored question banks regenerated identically: 2/2.


## Limitations

- **Model revision uncertainty.** Requests name the alias `gpt-6-luna`; the provider may serve different revisions under one alias over time. The recorded actual model strings are listed above; no dated snapshot is claimed.
- **Physical-state memory.** Even `no_memory` keeps information in the physical state (carried items, processing marks, health/satiety) and in the visible-history window; it is not an information-free control.
- **Limited rule complexity.** The world uses four hidden classes, two binary cues and a 96-member rule family; results need not transfer to richer chemistry or open-ended domains.
- **Few independent replications.** The primary analysis has at most ten worlds (seeds). Questions, checkpoints, repeats and branches are not independent replications; intervals resample worlds only and are exploratory.
- **Total memory-setup effect vs local intervention effect.** The condition contrast is the total effect of the memory setup, including its influence on what the agent explored; it is not a controlled effect of storage format. Targeted intervention effects are local to eligible representations and probes, and a null intervention can reflect redundancy, ignored knowledge, reconstruction or an unnecessary claim.
- **Artifacts are not evidence by themselves.** A workspace artifact alone is not evidence of useful generalization, and a correct prediction alone is not evidence that an external file caused it.
- **Evidence sufficiency is relative to the researcher's rule family**, computed from public evidence only; it is not a claim that the agent knows the family or could derive the answer.

## Reproducibility

Exports (live) in `exports/`: `requests.jsonl` (1574), `events.jsonl` (1574), `runs.csv` (6), `predictions.csv` (420), `memory_operations.csv` (561), `interventions.csv` (0), `snapshot_manifests.jsonl` (18).

Trace a plotted value: world seed -> `runs.csv` run -> `predictions.csv` branch (checkpoint, question, status) -> `requests.jsonl` payload hash and response ids -> `events.jsonl` tool events -> simulator label in the stored question bank.
