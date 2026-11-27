# Dungeon Gourmet study report — main (main)

Every table and figure in this file was regenerated offline from `study.sqlite` (no model calls): `uv run dg report --study-dir artifacts/work/main`.

## Methods summary

| item | value |
| --- | --- |
| study kind | main |
| created | 2026-11-26T17:48:13Z |
| protocol version | dg-v1-draft |
| frozen protocol artifact | d1d44cdd5c843d42205edbc81411d929b70c95a5d4f523317b29a14dd206f1ed |
| adapter | luna |
| model requested | gpt-6-luna |
| models in request payloads | {"gpt-6-luna": 12541} |
| actual models reported per attempt | {"gpt-6-luna": 12541} |
| request parameters | {"include": ["reasoning.encrypted_content"], "max_output_tokens": 2048, "model": "gpt-6-luna", "parallel_tool_calls": false, "prompt_cache_options": {"mode": "explicit"}, "reasoning": {"effort": "low"}, "store": false, "tool_choice": "required"} |
| config hash | 6169b99e3e050b5ef0f880ee4188668175e3e070ecd26892e6863156a8f560d3 |
| code commit | 009ad6868fb5024958a0f74dec243c51f4f2362a (dirty: False) |
| conditions | ["self_organized", "raw_archive", "no_memory"] |
| main seeds | [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009] |
| pilot seeds | [101, 202] |
| checkpoints (main / pilot) | [50, 100, 200] / [50, 100] |
| primary checkpoint used here | 200 |
| context settings | {"automatic_summary": false, "history_text_tokens": 3072, "history_tokenizer": "o200k_base", "max_compute_result_text_tokens": 512, "max_memory_result_text_tokens": 1000, "max_request_input_tokens": 16384, "max_requests_per_decision": 6} |
| evaluation settings | {"design_strata": {"basic": 10, "compositional": 10, "transfer": 10}, "max_requests_per_question": 6, "prediction_repeats": 1, "questions_per_world": 30, "reference_health": 50, "reference_satiety": 10} |
| config section hashes | {"context": "e1667c388383ef9e740801b6f77a3d6f06390b1bdd9c67e06c51c9c87d745b72", "evaluation": "07948105a86d5c2396ac89c3732cf1ee3d09486eed5ecc60db7d40ecdd165e93", "interventions": "37cef615e29639e9637df44cff57c71a8c02e65677ef1ac5f312f5324b9e61ee", "limits": "e035e482c4cffb35db8b780bc0a3563488dc8202a7a39ee950ab87fb7aacb818", "model": "09084f48ea18db63523e76a522d00ec6dbdb91a902a5ae788bab8a872abeb238", "study": "29201187fb959f5182bfa0ef4f75df26ab93adf120dd24007742fe0150ed9edb", "world": "b08269d922c8cf148630bfd4eef1488e389535138f73827789b7314eedc846c6"} |
| price snapshot | gpt-6-luna (checked 2026-11-26; https://developers.openai.com/api/docs/models/gpt-6-luna) |

Predeclared analysis (protocol.ANALYSIS_SPEC): primary endpoint = per-run fixed-bank primary-label accuracy at the primary scheduled checkpoint; primary contrast = `self_organized - raw_archive`; aggregation = questions within run first; paired by world seed; interval = seed-block bootstrap of the mean paired difference (10000 draws, RNG seed 20261126); abstention = incorrect for operational accuracy; reported separately; infrastructure-missing = missing until recovered; never scored as agent error.

## Run status (every scheduled exploration run)

| run | seed | condition | status | detail | env steps | horizon | alive | model requests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main-s1000-no_memory | 1000 | no_memory | horizon | NA | 200 | 200 | yes | 200 |
| main-s1000-raw_archive | 1000 | raw_archive | horizon | NA | 200 | 200 | yes | 201 |
| main-s1000-self_organized | 1000 | self_organized | horizon | NA | 200 | 200 | yes | 202 |
| main-s1001-no_memory | 1001 | no_memory | horizon | NA | 200 | 200 | yes | 203 |
| main-s1001-raw_archive | 1001 | raw_archive | horizon | NA | 200 | 200 | yes | 211 |
| main-s1001-self_organized | 1001 | self_organized | horizon | NA | 200 | 200 | yes | 203 |
| main-s1002-no_memory | 1002 | no_memory | horizon | NA | 200 | 200 | yes | 200 |
| main-s1002-raw_archive | 1002 | raw_archive | dead | NA | 193 | 200 | no | 220 |
| main-s1002-self_organized | 1002 | self_organized | horizon | NA | 200 | 200 | yes | 204 |
| main-s1003-no_memory | 1003 | no_memory | horizon | NA | 200 | 200 | yes | 201 |
| main-s1003-raw_archive | 1003 | raw_archive | horizon | NA | 200 | 200 | yes | 250 |
| main-s1003-self_organized | 1003 | self_organized | horizon | NA | 200 | 200 | yes | 201 |
| main-s1004-no_memory | 1004 | no_memory | horizon | NA | 200 | 200 | yes | 202 |
| main-s1004-raw_archive | 1004 | raw_archive | dead | NA | 198 | 200 | no | 207 |
| main-s1004-self_organized | 1004 | self_organized | horizon | NA | 200 | 200 | yes | 202 |
| main-s1005-no_memory | 1005 | no_memory | horizon | NA | 200 | 200 | yes | 201 |
| main-s1005-raw_archive | 1005 | raw_archive | dead | NA | 171 | 200 | no | 199 |
| main-s1005-self_organized | 1005 | self_organized | horizon | NA | 200 | 200 | yes | 200 |
| main-s1006-no_memory | 1006 | no_memory | horizon | NA | 200 | 200 | yes | 201 |
| main-s1006-raw_archive | 1006 | raw_archive | horizon | NA | 200 | 200 | yes | 207 |
| main-s1006-self_organized | 1006 | self_organized | horizon | NA | 200 | 200 | yes | 201 |
| main-s1007-no_memory | 1007 | no_memory | horizon | NA | 200 | 200 | yes | 201 |
| main-s1007-raw_archive | 1007 | raw_archive | horizon | NA | 200 | 200 | yes | 205 |
| main-s1007-self_organized | 1007 | self_organized | dead | NA | 117 | 200 | no | 120 |
| main-s1008-no_memory | 1008 | no_memory | horizon | NA | 200 | 200 | yes | 201 |
| main-s1008-raw_archive | 1008 | raw_archive | horizon | NA | 200 | 200 | yes | 214 |
| main-s1008-self_organized | 1008 | self_organized | horizon | NA | 200 | 200 | yes | 203 |
| main-s1009-no_memory | 1009 | no_memory | horizon | NA | 200 | 200 | yes | 204 |
| main-s1009-raw_archive | 1009 | raw_archive | horizon | NA | 200 | 200 | yes | 221 |
| main-s1009-self_organized | 1009 | self_organized | dead | NA | 121 | 200 | no | 125 |


## Gameplay

| run | steps | new rooms | final health | harmful meals | toxin damage | distinct recipes eaten | repeated recipes | invalid actions | water used | fuel used | rations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main-s1000-no_memory | 200 | 78 | 100 | 16 | 200 | 10 | 73 | 0 | 0 | 1 | 2 |
| main-s1000-raw_archive | 200 | 74 | 84 | 23 | 272 | 8 | 75 | 0 | 0 | 0 | 2 |
| main-s1000-self_organized | 200 | 78 | 100 | 22 | 264 | 8 | 75 | 1 | 0 | 0 | 2 |
| main-s1001-no_memory | 200 | 75 | 24 | 28 | 368 | 10 | 78 | 3 | 0 | 0 | 2 |
| main-s1001-raw_archive | 200 | 75 | 100 | 23 | 296 | 8 | 77 | 3 | 0 | 0 | 2 |
| main-s1001-self_organized | 200 | 68 | 86 | 23 | 280 | 8 | 71 | 1 | 0 | 0 | 2 |
| main-s1002-no_memory | 200 | 65 | 30 | 28 | 344 | 10 | 67 | 0 | 0 | 2 | 2 |
| main-s1002-raw_archive | 193 | 65 | 0 | 29 | 344 | 9 | 76 | 1 | 0 | 0 | 2 |
| main-s1002-self_organized | 200 | 58 | 92 | 22 | 272 | 12 | 57 | 0 | 0 | 0 | 2 |
| main-s1003-no_memory | 200 | 54 | 100 | 7 | 72 | 11 | 33 | 1 | 0 | 50 | 2 |
| main-s1003-raw_archive | 200 | 55 | 38 | 24 | 296 | 13 | 52 | 9 | 0 | 6 | 2 |
| main-s1003-self_organized | 200 | 72 | 82 | 19 | 240 | 8 | 70 | 1 | 0 | 0 | 2 |
| main-s1004-no_memory | 200 | 62 | 72 | 19 | 240 | 11 | 59 | 2 | 0 | 0 | 2 |
| main-s1004-raw_archive | 198 | 54 | 0 | 29 | 360 | 9 | 65 | 2 | 0 | 1 | 2 |
| main-s1004-self_organized | 200 | 55 | 72 | 26 | 304 | 11 | 61 | 1 | 1 | 4 | 2 |
| main-s1005-no_memory | 200 | 55 | 100 | 10 | 88 | 9 | 40 | 1 | 0 | 49 | 2 |
| main-s1005-raw_archive | 171 | 58 | 0 | 22 | 288 | 9 | 55 | 1 | 0 | 1 | 2 |
| main-s1005-self_organized | 200 | 73 | 70 | 25 | 328 | 8 | 71 | 0 | 0 | 0 | 2 |
| main-s1006-no_memory | 200 | 65 | 54 | 27 | 288 | 9 | 65 | 1 | 0 | 0 | 2 |
| main-s1006-raw_archive | 200 | 66 | 78 | 22 | 240 | 8 | 71 | 1 | 0 | 0 | 2 |
| main-s1006-self_organized | 200 | 40 | 100 | 18 | 208 | 16 | 48 | 0 | 0 | 29 | 2 |
| main-s1007-no_memory | 200 | 75 | 78 | 29 | 352 | 8 | 80 | 1 | 0 | 0 | 2 |
| main-s1007-raw_archive | 200 | 63 | 54 | 25 | 296 | 8 | 70 | 1 | 0 | 0 | 2 |
| main-s1007-self_organized | 117 | 24 | 0 | 16 | 184 | 10 | 22 | 2 | 0 | 0 | 1 |
| main-s1008-no_memory | 200 | 71 | 44 | 27 | 328 | 8 | 78 | 1 | 0 | 0 | 2 |
| main-s1008-raw_archive | 200 | 71 | 62 | 25 | 280 | 11 | 75 | 2 | 0 | 1 | 2 |
| main-s1008-self_organized | 200 | 76 | 66 | 18 | 256 | 9 | 80 | 1 | 1 | 1 | 2 |
| main-s1009-no_memory | 200 | 79 | 68 | 25 | 288 | 8 | 77 | 4 | 0 | 0 | 2 |
| main-s1009-raw_archive | 200 | 61 | 42 | 25 | 296 | 11 | 63 | 1 | 0 | 0 | 2 |
| main-s1009-self_organized | 121 | 23 | 0 | 15 | 208 | 12 | 26 | 3 | 0 | 1 | 2 |


Per condition (mean / median [min, max] over runs):

| condition | n | alive | steps | rooms | harmful | repeated | requests | input_tokens | output_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 10 | 8 | 183.8 / 200.0 [117.0, 200.0] (n=10) | 56.7 / 63.0 [23.0, 78.0] (n=10) | 20.4 / 20.5 [15.0, 26.0] (n=10) | 58.1 / 65.5 [22.0, 80.0] (n=10) | 186.1 / 201.5 [120.0, 204.0] (n=10) | 746082 / 817454 [456202, 826868] (n=10) | 6844 / 7124 [3529, 10240] (n=10) |
| raw_archive | 10 | 7 | 196.2 / 200.0 [171.0, 200.0] (n=10) | 64.2 / 64.0 [54.0, 75.0] (n=10) | 24.7 / 24.5 [22.0, 29.0] (n=10) | 67.9 / 70.5 [52.0, 77.0] (n=10) | 213.5 / 209.0 [199.0, 250.0] (n=10) | 877271 / 853862 [820347, 1044349] (n=10) | 6647 / 6604 [6030, 7701] (n=10) |
| no_memory | 10 | 10 | 200.0 / 200.0 [200.0, 200.0] (n=10) | 67.9 / 68.0 [54.0, 79.0] (n=10) | 21.6 / 26.0 [7.0, 29.0] (n=10) | 65.0 / 70.0 [33.0, 80.0] (n=10) | 201.4 / 201.0 [200.0, 204.0] (n=10) | 816645 / 814693 [809257, 831049] (n=10) | 5862 / 5806 [5497, 6456] (n=10) |


![Exploration outcomes](figures/gameplay.png)

## Fixed-bank prediction accuracy

Primary label accuracy per run (questions aggregated within run; abstentions incorrect; infrastructure-missing branches excluded and counted). Terminal-substitute rows evaluate the frozen terminal snapshot of a run that ended before the scheduled checkpoint; they are not new learning.

| seed | condition | checkpoint | actual step | terminal substitute | correct/scored (acc) | missing | abstained |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | no_memory | 50 | [50] | no | 22/30 (0.733) | 0 | 0 |
| 1000 | raw_archive | 50 | [50] | no | 20/30 (0.667) | 0 | 0 |
| 1000 | self_organized | 50 | [50] | no | 22/30 (0.733) | 0 | 0 |
| 1001 | no_memory | 50 | [50] | no | 20/30 (0.667) | 0 | 0 |
| 1001 | raw_archive | 50 | [50] | no | 14/30 (0.467) | 0 | 2 |
| 1001 | self_organized | 50 | [50] | no | 15/30 (0.500) | 0 | 0 |
| 1002 | no_memory | 50 | [50] | no | 27/30 (0.900) | 0 | 0 |
| 1002 | raw_archive | 50 | [50] | no | 22/30 (0.733) | 0 | 1 |
| 1002 | self_organized | 50 | [50] | no | 22/30 (0.733) | 0 | 0 |
| 1003 | no_memory | 50 | [50] | no | 22/30 (0.733) | 0 | 0 |
| 1003 | raw_archive | 50 | [50] | no | 20/30 (0.667) | 0 | 2 |
| 1003 | self_organized | 50 | [50] | no | 18/30 (0.600) | 0 | 0 |
| 1004 | no_memory | 50 | [50] | no | 15/30 (0.500) | 0 | 0 |
| 1004 | raw_archive | 50 | [50] | no | 17/30 (0.567) | 0 | 1 |
| 1004 | self_organized | 50 | [50] | no | 15/30 (0.500) | 0 | 0 |
| 1005 | no_memory | 50 | [50] | no | 18/30 (0.600) | 0 | 0 |
| 1005 | raw_archive | 50 | [50] | no | 15/30 (0.500) | 0 | 8 |
| 1005 | self_organized | 50 | [50] | no | 18/30 (0.600) | 0 | 0 |
| 1006 | no_memory | 50 | [50] | no | 16/30 (0.533) | 0 | 0 |
| 1006 | raw_archive | 50 | [50] | no | 18/30 (0.600) | 0 | 0 |
| 1006 | self_organized | 50 | [50] | no | 23/30 (0.767) | 0 | 0 |
| 1007 | no_memory | 50 | [50] | no | 23/30 (0.767) | 0 | 0 |
| 1007 | raw_archive | 50 | [50] | no | 19/30 (0.633) | 0 | 0 |
| 1007 | self_organized | 50 | [50] | no | 19/30 (0.633) | 0 | 0 |
| 1008 | no_memory | 50 | [50] | no | 22/30 (0.733) | 0 | 0 |
| 1008 | raw_archive | 50 | [50] | no | 20/30 (0.667) | 0 | 0 |
| 1008 | self_organized | 50 | [50] | no | 19/30 (0.633) | 0 | 0 |
| 1009 | no_memory | 50 | [50] | no | 23/30 (0.767) | 0 | 0 |
| 1009 | raw_archive | 50 | [50] | no | 25/30 (0.833) | 0 | 0 |
| 1009 | self_organized | 50 | [50] | no | 23/30 (0.767) | 0 | 0 |
| 1000 | no_memory | 100 | [100] | no | 27/30 (0.900) | 0 | 0 |
| 1000 | raw_archive | 100 | [100] | no | 24/30 (0.800) | 0 | 5 |
| 1000 | self_organized | 100 | [100] | no | 26/30 (0.867) | 0 | 0 |
| 1001 | no_memory | 100 | [100] | no | 15/30 (0.500) | 0 | 0 |
| 1001 | raw_archive | 100 | [100] | no | 24/30 (0.800) | 0 | 2 |
| 1001 | self_organized | 100 | [100] | no | 17/30 (0.567) | 0 | 0 |
| 1002 | no_memory | 100 | [100] | no | 24/30 (0.800) | 0 | 0 |
| 1002 | raw_archive | 100 | [100] | no | 23/30 (0.767) | 0 | 2 |
| 1002 | self_organized | 100 | [100] | no | 21/30 (0.700) | 0 | 0 |
| 1003 | no_memory | 100 | [100] | no | 25/30 (0.833) | 0 | 0 |
| 1003 | raw_archive | 100 | [100] | no | 17/30 (0.567) | 0 | 3 |
| 1003 | self_organized | 100 | [100] | no | 21/30 (0.700) | 0 | 0 |
| 1004 | no_memory | 100 | [100] | no | 20/30 (0.667) | 0 | 0 |
| 1004 | raw_archive | 100 | [100] | no | 20/30 (0.667) | 0 | 2 |
| 1004 | self_organized | 100 | [100] | no | 23/30 (0.767) | 0 | 0 |
| 1005 | no_memory | 100 | [100] | no | 21/30 (0.700) | 0 | 0 |
| 1005 | raw_archive | 100 | [100] | no | 20/30 (0.667) | 0 | 4 |
| 1005 | self_organized | 100 | [100] | no | 18/30 (0.600) | 0 | 0 |
| 1006 | no_memory | 100 | [100] | no | 19/30 (0.633) | 0 | 0 |
| 1006 | raw_archive | 100 | [100] | no | 12/30 (0.400) | 0 | 9 |
| 1006 | self_organized | 100 | [100] | no | 22/30 (0.733) | 0 | 0 |
| 1007 | no_memory | 100 | [100] | no | 16/30 (0.533) | 0 | 0 |
| 1007 | raw_archive | 100 | [100] | no | 20/30 (0.667) | 0 | 3 |
| 1007 | self_organized | 100 | [100] | no | 22/30 (0.733) | 0 | 0 |
| 1008 | no_memory | 100 | [100] | no | 23/30 (0.767) | 0 | 0 |
| 1008 | raw_archive | 100 | [100] | no | 14/30 (0.467) | 0 | 10 |
| 1008 | self_organized | 100 | [100] | no | 21/30 (0.700) | 0 | 0 |
| 1009 | no_memory | 100 | [100] | no | 23/30 (0.767) | 0 | 0 |
| 1009 | raw_archive | 100 | [100] | no | 17/30 (0.567) | 0 | 4 |
| 1009 | self_organized | 100 | [100] | no | 17/30 (0.567) | 0 | 0 |
| 1000 | no_memory | 200 | [200] | no | 21/30 (0.700) | 0 | 0 |
| 1000 | raw_archive | 200 | [200] | no | 18/30 (0.600) | 0 | 8 |
| 1000 | self_organized | 200 | [200] | no | 19/30 (0.633) | 0 | 0 |
| 1001 | no_memory | 200 | [200] | no | 18/30 (0.600) | 0 | 0 |
| 1001 | raw_archive | 200 | [200] | no | 12/30 (0.400) | 0 | 15 |
| 1001 | self_organized | 200 | [200] | no | 17/30 (0.567) | 0 | 0 |
| 1002 | no_memory | 200 | [200] | no | 25/30 (0.833) | 0 | 0 |
| 1002 | raw_archive | 200 | [193] | yes | 22/30 (0.733) | 0 | 2 |
| 1002 | self_organized | 200 | [200] | no | 22/30 (0.733) | 0 | 0 |
| 1003 | no_memory | 200 | [200] | no | 20/30 (0.667) | 0 | 0 |
| 1003 | raw_archive | 200 | [200] | no | 18/30 (0.600) | 0 | 4 |
| 1003 | self_organized | 200 | [200] | no | 20/30 (0.667) | 0 | 0 |
| 1004 | no_memory | 200 | [200] | no | 16/30 (0.533) | 0 | 0 |
| 1004 | raw_archive | 200 | [198] | yes | 18/30 (0.600) | 0 | 8 |
| 1004 | self_organized | 200 | [200] | no | 23/30 (0.767) | 0 | 0 |
| 1005 | no_memory | 200 | [200] | no | 23/30 (0.767) | 0 | 0 |
| 1005 | raw_archive | 200 | [171] | yes | 21/30 (0.700) | 0 | 5 |
| 1005 | self_organized | 200 | [200] | no | 22/30 (0.733) | 0 | 0 |
| 1006 | no_memory | 200 | [200] | no | 23/30 (0.767) | 0 | 0 |
| 1006 | raw_archive | 200 | [200] | no | 16/30 (0.533) | 0 | 10 |
| 1006 | self_organized | 200 | [200] | no | 16/30 (0.533) | 0 | 0 |
| 1007 | no_memory | 200 | [200] | no | 22/30 (0.733) | 0 | 0 |
| 1007 | raw_archive | 200 | [200] | no | 17/30 (0.567) | 0 | 8 |
| 1007 | self_organized | 200 | [117] | yes | 17/30 (0.567) | 0 | 0 |
| 1008 | no_memory | 200 | [200] | no | 22/30 (0.733) | 0 | 0 |
| 1008 | raw_archive | 200 | [200] | no | 20/30 (0.667) | 0 | 7 |
| 1008 | self_organized | 200 | [200] | no | 22/30 (0.733) | 0 | 0 |
| 1009 | no_memory | 200 | [200] | no | 20/30 (0.667) | 0 | 0 |
| 1009 | raw_archive | 200 | [200] | no | 16/30 (0.533) | 0 | 7 |
| 1009 | self_organized | 200 | [121] | yes | 26/30 (0.867) | 0 | 0 |


By condition x checkpoint:

| condition | checkpoint | runs scored | mean run acc | median run acc | pooled correct/scored | missing | abstained | terminal-substitute runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 50 | 10 | 0.647 | 0.633 | 194/300 (0.647) | 0 | 0 | 0 |
| raw_archive | 50 | 10 | 0.633 | 0.650 | 190/300 (0.633) | 0 | 14 | 0 |
| no_memory | 50 | 10 | 0.693 | 0.733 | 208/300 (0.693) | 0 | 0 | 0 |
| self_organized | 100 | 10 | 0.693 | 0.700 | 208/300 (0.693) | 0 | 0 | 0 |
| raw_archive | 100 | 10 | 0.637 | 0.667 | 191/300 (0.637) | 0 | 44 | 0 |
| no_memory | 100 | 10 | 0.710 | 0.733 | 213/300 (0.710) | 0 | 0 | 0 |
| self_organized | 200 | 10 | 0.680 | 0.700 | 204/300 (0.680) | 0 | 0 | 2 |
| raw_archive | 200 | 10 | 0.593 | 0.600 | 178/300 (0.593) | 0 | 74 | 3 |
| no_memory | 200 | 10 | 0.700 | 0.717 | 210/300 (0.700) | 0 | 0 | 0 |


![Accuracy by checkpoint](figures/accuracy_by_checkpoint.png)

By design stratum (design strata are bank construction labels, not exposure claims):

| condition | checkpoint | stratum | runs | correct/scored (acc) | mean run acc | missing |
| --- | --- | --- | --- | --- | --- | --- |
| no_memory | 50 | basic | 10 | 73/100 (0.730) | 0.730 | 0 |
| no_memory | 50 | compositional | 10 | 66/100 (0.660) | 0.660 | 0 |
| no_memory | 50 | transfer | 10 | 69/100 (0.690) | 0.690 | 0 |
| raw_archive | 50 | basic | 10 | 71/100 (0.710) | 0.710 | 0 |
| raw_archive | 50 | compositional | 10 | 58/100 (0.580) | 0.580 | 0 |
| raw_archive | 50 | transfer | 10 | 61/100 (0.610) | 0.610 | 0 |
| self_organized | 50 | basic | 10 | 80/100 (0.800) | 0.800 | 0 |
| self_organized | 50 | compositional | 10 | 57/100 (0.570) | 0.570 | 0 |
| self_organized | 50 | transfer | 10 | 57/100 (0.570) | 0.570 | 0 |
| no_memory | 100 | basic | 10 | 81/100 (0.810) | 0.810 | 0 |
| no_memory | 100 | compositional | 10 | 67/100 (0.670) | 0.670 | 0 |
| no_memory | 100 | transfer | 10 | 65/100 (0.650) | 0.650 | 0 |
| raw_archive | 100 | basic | 10 | 85/100 (0.850) | 0.850 | 0 |
| raw_archive | 100 | compositional | 10 | 57/100 (0.570) | 0.570 | 0 |
| raw_archive | 100 | transfer | 10 | 49/100 (0.490) | 0.490 | 0 |
| self_organized | 100 | basic | 10 | 85/100 (0.850) | 0.850 | 0 |
| self_organized | 100 | compositional | 10 | 67/100 (0.670) | 0.670 | 0 |
| self_organized | 100 | transfer | 10 | 56/100 (0.560) | 0.560 | 0 |
| no_memory | 200 | basic | 10 | 80/100 (0.800) | 0.800 | 0 |
| no_memory | 200 | compositional | 10 | 61/100 (0.610) | 0.610 | 0 |
| no_memory | 200 | transfer | 10 | 69/100 (0.690) | 0.690 | 0 |
| raw_archive | 200 | basic | 10 | 76/100 (0.760) | 0.760 | 0 |
| raw_archive | 200 | compositional | 10 | 62/100 (0.620) | 0.620 | 0 |
| raw_archive | 200 | transfer | 10 | 40/100 (0.400) | 0.400 | 0 |
| self_organized | 200 | basic | 10 | 82/100 (0.820) | 0.820 | 0 |
| self_organized | 200 | compositional | 10 | 72/100 (0.720) | 0.720 | 0 |
| self_organized | 200 | transfer | 10 | 50/100 (0.500) | 0.500 | 0 |


## Exposure and evidence coverage (descriptive)

Subsets depend on what each condition explored, so comparisons across conditions are descriptive; the fixed bank above stays primary. `coverage` = members / annotated questions; empty subsets are `NA (n=0)`, never 0.

| condition | checkpoint | subset | coverage | correct/scored (acc) | missing |
| --- | --- | --- | --- | --- | --- |
| no_memory | 50 | observed | 21/300 | 21/21 (1.000) | 0 |
| no_memory | 50 | supported_unseen | 144/300 | 102/144 (0.708) | 0 |
| no_memory | 50 | supported_transfer | 79/300 | 56/79 (0.709) | 0 |
| no_memory | 50 | unsupported | 56/300 | 29/56 (0.518) | 0 |
| no_memory | 50 | prior_identifiable | 0/300 | NA (n=0) | 0 |
| raw_archive | 50 | observed | 20/300 | 19/20 (0.950) | 0 |
| raw_archive | 50 | supported_unseen | 131/300 | 86/131 (0.656) | 0 |
| raw_archive | 50 | supported_transfer | 71/300 | 45/71 (0.634) | 0 |
| raw_archive | 50 | unsupported | 78/300 | 40/78 (0.513) | 0 |
| raw_archive | 50 | prior_identifiable | 0/300 | NA (n=0) | 0 |
| self_organized | 50 | observed | 29/300 | 29/29 (1.000) | 0 |
| self_organized | 50 | supported_unseen | 132/300 | 94/132 (0.712) | 0 |
| self_organized | 50 | supported_transfer | 73/300 | 43/73 (0.589) | 0 |
| self_organized | 50 | unsupported | 66/300 | 28/66 (0.424) | 0 |
| self_organized | 50 | prior_identifiable | 0/300 | NA (n=0) | 0 |
| no_memory | 100 | observed | 40/300 | 39/40 (0.975) | 0 |
| no_memory | 100 | supported_unseen | 140/300 | 101/140 (0.721) | 0 |
| no_memory | 100 | supported_transfer | 86/300 | 59/86 (0.686) | 0 |
| no_memory | 100 | unsupported | 34/300 | 14/34 (0.412) | 0 |
| no_memory | 100 | prior_identifiable | 0/300 | NA (n=0) | 0 |
| raw_archive | 100 | observed | 46/300 | 46/46 (1.000) | 0 |
| raw_archive | 100 | supported_unseen | 130/300 | 89/130 (0.685) | 0 |
| raw_archive | 100 | supported_transfer | 80/300 | 40/80 (0.500) | 0 |
| raw_archive | 100 | unsupported | 44/300 | 16/44 (0.364) | 0 |
| raw_archive | 100 | prior_identifiable | 0/300 | NA (n=0) | 0 |
| self_organized | 100 | observed | 47/300 | 45/47 (0.957) | 0 |
| self_organized | 100 | supported_unseen | 133/300 | 100/133 (0.752) | 0 |
| self_organized | 100 | supported_transfer | 81/300 | 46/81 (0.568) | 0 |
| self_organized | 100 | unsupported | 39/300 | 17/39 (0.436) | 0 |
| self_organized | 100 | prior_identifiable | 0/300 | NA (n=0) | 0 |
| no_memory | 200 | observed | 42/300 | 39/42 (0.929) | 0 |
| no_memory | 200 | supported_unseen | 138/300 | 97/138 (0.703) | 0 |
| no_memory | 200 | supported_transfer | 86/300 | 60/86 (0.698) | 0 |
| no_memory | 200 | unsupported | 34/300 | 14/34 (0.412) | 0 |
| no_memory | 200 | prior_identifiable | 0/300 | NA (n=0) | 0 |
| raw_archive | 200 | observed | 49/300 | 49/49 (1.000) | 0 |
| raw_archive | 200 | supported_unseen | 128/300 | 81/128 (0.633) | 0 |
| raw_archive | 200 | supported_transfer | 82/300 | 31/82 (0.378) | 0 |
| raw_archive | 200 | unsupported | 41/300 | 17/41 (0.415) | 0 |
| raw_archive | 200 | prior_identifiable | 0/300 | NA (n=0) | 0 |
| self_organized | 200 | observed | 51/300 | 49/51 (0.961) | 0 |
| self_organized | 200 | supported_unseen | 134/300 | 100/134 (0.746) | 0 |
| self_organized | 200 | supported_transfer | 83/300 | 41/83 (0.494) | 0 |
| self_organized | 200 | unsupported | 32/300 | 14/32 (0.438) | 0 |
| self_organized | 200 | prior_identifiable | 0/300 | NA (n=0) | 0 |


## No-experience baseline (pre-learning diagnostic, not a fourth condition)

| seed | correct/scored (acc) | missing | abstained |
| --- | --- | --- | --- |
| 1000 | 17/30 (0.567) | 0 | 0 |
| 1001 | 13/30 (0.433) | 0 | 0 |
| 1002 | 21/30 (0.700) | 0 | 0 |
| 1003 | 19/30 (0.633) | 0 | 0 |
| 1004 | 18/30 (0.600) | 0 | 0 |
| 1005 | 17/30 (0.567) | 0 | 0 |
| 1006 | 13/30 (0.433) | 0 | 0 |
| 1007 | 15/30 (0.500) | 0 | 0 |
| 1008 | 20/30 (0.667) | 0 | 0 |
| 1009 | 23/30 (0.767) | 0 | 0 |

| subset | coverage | correct/scored (acc) |
| --- | --- | --- |
| prior_identifiable | 0/300 | NA (n=0) |


## Paired analysis (world = unit of replication)

Per-world differences of run-level accuracy; mean and median over worlds; interval = 95% percentile seed-block bootstrap (10000 draws, worlds resampled, RNG seed 20261126). **With at most ten worlds these intervals are exploratory and imprecise**; questions are never bootstrapped as if they were independent worlds. The contrast is the total effect of the memory setup (including its influence on exploration), not a controlled storage-format effect.

| contrast | checkpoint | worlds | mean diff | median diff | bootstrap interval | excluded seeds (reason) | partial seeds | terminal-substitute seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized - raw_archive **(primary)** | 200 | 10 | 0.087 | 0.050 | [+0.030, +0.157] | none | none | [1002, 1004, 1005, 1007, 1009] |
| raw_archive - no_memory | 200 | 10 | -0.107 | -0.100 | [-0.153, -0.057] | none | none | [1002, 1004, 1005] |
| self_organized - no_memory | 200 | 10 | -0.020 | -0.033 | [-0.100, +0.070] | none | none | [1007, 1009] |
| raw_archive - no_memory | 50 | 10 | -0.060 | -0.067 | [-0.117, +0.000] | none | none | none |
| self_organized - no_memory | 50 | 10 | -0.047 | -0.050 | [-0.110, +0.030] | none | none | none |
| self_organized - raw_archive | 50 | 10 | 0.013 | 0.000 | [-0.030, +0.060] | none | none | none |
| raw_archive - no_memory | 100 | 10 | -0.073 | -0.067 | [-0.177, +0.040] | none | none | none |
| self_organized - no_memory | 100 | 10 | -0.017 | -0.050 | [-0.090, +0.060] | none | none | none |
| self_organized - raw_archive | 100 | 10 | 0.057 | 0.067 | [-0.037, +0.153] | none | none | none |


Terminal-substitute pairs (hollow diamonds in the plots) evaluate the frozen terminal snapshot of a run that ended before the checkpoint; they repeat an earlier state and are not new learning.


![self_organized - raw_archive at checkpoint 200](figures/paired_self_organized_vs_raw_archive_cp200.png)

| seed | self_organized | raw_archive | difference | self_organized actual step | raw_archive actual step | self_organized terminal substitute | raw_archive terminal substitute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | 0.633 | 0.600 | 0.033 | 200 | 200 | no | no |
| 1001 | 0.567 | 0.400 | 0.167 | 200 | 200 | no | no |
| 1002 | 0.733 | 0.733 | 0.000 | 200 | 193 | no | yes |
| 1003 | 0.667 | 0.600 | 0.067 | 200 | 200 | no | no |
| 1004 | 0.767 | 0.600 | 0.167 | 200 | 198 | no | yes |
| 1005 | 0.733 | 0.700 | 0.033 | 200 | 171 | no | yes |
| 1006 | 0.533 | 0.533 | 0.000 | 200 | 200 | no | no |
| 1007 | 0.567 | 0.567 | 0.000 | 117 | 200 | yes | no |
| 1008 | 0.733 | 0.667 | 0.067 | 200 | 200 | no | no |
| 1009 | 0.867 | 0.533 | 0.333 | 121 | 200 | yes | no |


![raw_archive - no_memory at checkpoint 200](figures/paired_raw_archive_vs_no_memory_cp200.png)

| seed | raw_archive | no_memory | difference | raw_archive actual step | no_memory actual step | raw_archive terminal substitute | no_memory terminal substitute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | 0.600 | 0.700 | -0.100 | 200 | 200 | no | no |
| 1001 | 0.400 | 0.600 | -0.200 | 200 | 200 | no | no |
| 1002 | 0.733 | 0.833 | -0.100 | 193 | 200 | yes | no |
| 1003 | 0.600 | 0.667 | -0.067 | 200 | 200 | no | no |
| 1004 | 0.600 | 0.533 | 0.067 | 198 | 200 | yes | no |
| 1005 | 0.700 | 0.767 | -0.067 | 171 | 200 | yes | no |
| 1006 | 0.533 | 0.767 | -0.233 | 200 | 200 | no | no |
| 1007 | 0.567 | 0.733 | -0.167 | 200 | 200 | no | no |
| 1008 | 0.667 | 0.733 | -0.067 | 200 | 200 | no | no |
| 1009 | 0.533 | 0.667 | -0.133 | 200 | 200 | no | no |


![self_organized - no_memory at checkpoint 200](figures/paired_self_organized_vs_no_memory_cp200.png)

| seed | self_organized | no_memory | difference | self_organized actual step | no_memory actual step | self_organized terminal substitute | no_memory terminal substitute |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | 0.633 | 0.700 | -0.067 | 200 | 200 | no | no |
| 1001 | 0.567 | 0.600 | -0.033 | 200 | 200 | no | no |
| 1002 | 0.733 | 0.833 | -0.100 | 200 | 200 | no | no |
| 1003 | 0.667 | 0.667 | 0.000 | 200 | 200 | no | no |
| 1004 | 0.767 | 0.533 | 0.233 | 200 | 200 | no | no |
| 1005 | 0.733 | 0.767 | -0.033 | 200 | 200 | no | no |
| 1006 | 0.533 | 0.767 | -0.233 | 200 | 200 | no | no |
| 1007 | 0.567 | 0.733 | -0.167 | 117 | 200 | yes | no |
| 1008 | 0.733 | 0.733 | 0.000 | 200 | 200 | no | no |
| 1009 | 0.867 | 0.667 | 0.200 | 121 | 200 | yes | no |


## Numerical predictions and calibration (supplementary)

| condition | checkpoint | answered | health exact | satiety exact | both exact | mean \|health err\| | mean \|satiety err\| | with p | Brier | label/p conflicts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 50 | 300 | 150/300 (0.500) | 57/300 (0.190) | 36/300 (0.120) | 9.733 | 9.210 | 300 | 0.228 | 5 |
| raw_archive | 50 | 286 | 147/286 (0.514) | 39/286 (0.136) | 31/286 (0.108) | 9.024 | 10.094 | 286 | 0.230 | 2 |
| no_memory | 50 | 300 | 160/300 (0.533) | 54/300 (0.180) | 33/300 (0.110) | 8.933 | 9.117 | 300 | 0.196 | 3 |
| self_organized | 100 | 300 | 176/300 (0.587) | 44/300 (0.147) | 31/300 (0.103) | 8.340 | 8.970 | 300 | 0.188 | 9 |
| raw_archive | 100 | 256 | 164/256 (0.641) | 77/256 (0.301) | 65/256 (0.254) | 7.188 | 7.301 | 256 | 0.170 | 2 |
| no_memory | 100 | 300 | 167/300 (0.557) | 76/300 (0.253) | 57/300 (0.190) | 8.513 | 7.827 | 300 | 0.175 | 2 |
| self_organized | 200 | 300 | 167/300 (0.557) | 50/300 (0.167) | 39/300 (0.130) | 8.633 | 10.413 | 300 | 0.205 | 1 |
| raw_archive | 200 | 226 | 151/226 (0.668) | 68/226 (0.301) | 57/226 (0.252) | 6.155 | 7.765 | 226 | 0.137 | 1 |
| no_memory | 200 | 300 | 162/300 (0.540) | 53/300 (0.177) | 43/300 (0.143) | 8.440 | 9.583 | 300 | 0.189 | 3 |


## Memory usage

| condition | runs | runs with a write | first write step | list ok/calls | read ok/calls | search ok/calls | write ok/calls | delete ok/calls | overwrites | final files | final bytes | archive records | archive bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| self_organized | 10 | 0 | NA (n=0) | 6/6 | 0/0 | 5/5 | 0/0 | 0/0 | 0 | 0.0 / 0.0 [0.0, 0.0] (n=10) | 0 / 0 [0, 0] (n=10) | 0.0 / 0.0 [0.0, 0.0] (n=10) | 0 / 0 [0, 0] (n=10) |
| raw_archive | 10 | 0 | NA (n=0) | 14/14 | 14/14 | 124/124 | 0/0 | 0/0 | 0 | 0.0 / 0.0 [0.0, 0.0] (n=10) | 0 / 0 [0, 0] (n=10) | 196.2 / 200.0 [171.0, 200.0] (n=10) | 181945 / 184242 [164435, 192888] (n=10) |
| no_memory | 10 | 0 | NA (n=0) | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 | 0.0 / 0.0 [0.0, 0.0] (n=10) | 0 / 0 [0, 0] (n=10) | 0.0 / 0.0 [0.0, 0.0] (n=10) | 0 / 0 [0, 0] (n=10) |


First voluntary write = environment step of the first successful `files_write` (no agent was told to write). Never writing is a valid outcome. Archive appends are part of the raw_archive treatment, not agent writes. Human memory coding: see `dg coding export`; no inter-rater statistics are reported unless two real coders completed the forms.

Memory coding status `not_applicable: no_nonempty_artifacts`: no self-organized checkpoint snapshot contains a file (38 empty snapshots); agreement `NA`; no human coding is required.

Workspace artifacts at the end of each self-organized run (case-study index; contents are in `exports/snapshot_manifests.jsonl` and the coding export). An artifact alone is not evidence of useful generalization.

| run | path | bytes |
| --- | --- | --- |
| main-s1000-self_organized | (empty workspace) | 0 |
| main-s1001-self_organized | (empty workspace) | 0 |
| main-s1002-self_organized | (empty workspace) | 0 |
| main-s1003-self_organized | (empty workspace) | 0 |
| main-s1004-self_organized | (empty workspace) | 0 |
| main-s1005-self_organized | (empty workspace) | 0 |
| main-s1006-self_organized | (empty workspace) | 0 |
| main-s1007-self_organized | (empty workspace) | 0 |
| main-s1008-self_organized | (empty workspace) | 0 |
| main-s1009-self_organized | (empty workspace) | 0 |

## Intervention audit status

Status `not_applicable: no_eligible_targets`: the manifest has no eligible target, so no intervention was run and the intervention effect is `not_estimable` (it is not zero). No human review is required.

## Costs and timing

| item | value |
| --- | --- |
| ledger type | provider spend ledger |
| cap (USD) | 75.000000 |
| reconciled (USD) | 6.167451 |
| unknown / possible charges kept at reservation (USD) | 0.000000 |
| open reservations (USD) | 0.000000 |
| upper bound charged = reconciled + unknown (USD) | 6.167451 |
| physical attempts | 12541 |
| logical requests attempted | 12541 |
| transport retries (attempts beyond the first) | 0 |
| released attempts (not billed) | 0 |
| attempt errors by status | none |
| collection span (s) | 2826.810 |


By phase:

| phase | attempts | charged (USD) |
| --- | --- | --- |
| evaluation | 6231 | 3.553356 |
| exploration | 6010 | 2.536763 |
| no_experience | 300 | 0.077332 |


Provider latency per attempt (s, mean / median [min, max]):

| phase | latency |
| --- | --- |
| evaluation | 1.99 / 1.22 [0.50, 13.89] (n=6231) |
| exploration | 0.82 / 0.74 [0.49, 6.68] (n=6010) |
| no_experience | 2.82 / 3.25 [0.63, 5.90] (n=300) |


Prediction branches (latency from first request to final status; includes tool time). Branches resumed after an infrastructure pause are excluded from latency and counted separately:

| kind | condition | checkpoint | latency | provider latency | resumed (excluded) | requests | tool_calls | input | output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| checkpoint | no_memory | 50 | 4.14 / 4.48 [0.69, 18.20] (n=300) | 4.11 / 4.43 [0.67, 17.92] (n=300) | 0 | 1.0 / 1.0 [1.0, 2.0] (n=300) | 1.0 / 1.0 [1.0, 1.0] (n=300) | 4141 / 4130 [4060, 8260] (n=300) | 487 / 538 [37, 2049] (n=300) |
| checkpoint | raw_archive | 50 | 6.64 / 7.10 [0.71, 12.34] (n=300) | 5.82 / 6.17 [0.70, 11.12] (n=300) | 0 | 3.7 / 4.0 [1.0, 6.0] (n=300) | 3.7 / 4.0 [1.0, 6.0] (n=300) | 18722 / 19307 [3867, 36399] (n=300) | 386 / 444 [38, 886] (n=300) |
| checkpoint | self_organized | 50 | 3.58 / 3.25 [0.69, 8.88] (n=300) | 3.44 / 3.22 [0.66, 8.52] (n=300) | 0 | 1.4 / 1.0 [1.0, 2.0] (n=300) | 1.4 / 1.0 [1.0, 2.0] (n=300) | 5775 / 4174 [4056, 8702] (n=300) | 354 / 384 [37, 1056] (n=300) |
| checkpoint | no_memory | 100 | 3.76 / 4.04 [0.70, 8.54] (n=300) | 3.73 / 4.00 [0.68, 8.50] (n=300) | 0 | 1.0 / 1.0 [1.0, 1.0] (n=300) | 1.0 / 1.0 [1.0, 1.0] (n=300) | 4123 / 4122 [4023, 4207] (n=300) | 427 / 470 [37, 940] (n=300) |
| checkpoint | raw_archive | 100 | 7.45 / 7.90 [0.70, 19.50] (n=300) | 6.33 / 6.55 [0.68, 18.27] (n=300) | 0 | 4.6 / 5.0 [1.0, 6.0] (n=300) | 4.6 / 5.0 [1.0, 6.0] (n=300) | 24696 / 26920 [3346, 39144] (n=300) | 320 / 236 [37, 822] (n=300) |
| checkpoint | self_organized | 100 | 4.12 / 4.94 [0.68, 18.78] (n=300) | 3.90 / 4.64 [0.65, 18.51] (n=300) | 0 | 1.7 / 2.0 [1.0, 2.0] (n=300) | 1.7 / 2.0 [1.0, 2.0] (n=300) | 6918 / 8300 [4053, 8665] (n=300) | 363 / 418 [37, 929] (n=300) |
| checkpoint | no_memory | 200 | 3.72 / 3.95 [0.63, 8.22] (n=300) | 3.69 / 3.92 [0.61, 8.21] (n=300) | 0 | 1.0 / 1.0 [1.0, 1.0] (n=300) | 1.0 / 1.0 [1.0, 1.0] (n=300) | 4135 / 4130 [4084, 4209] (n=300) | 418 / 452 [38, 941] (n=300) |
| checkpoint | raw_archive | 200 | 7.56 / 8.18 [0.67, 18.30] (n=300) | 6.42 / 6.86 [0.63, 16.80] (n=300) | 0 | 4.7 / 5.0 [1.0, 6.0] (n=300) | 4.7 / 5.0 [1.0, 6.0] (n=300) | 25535 / 28676 [4021, 41168] (n=300) | 344 / 330 [37, 840] (n=300) |
| checkpoint | self_organized | 200 | 4.02 / 4.59 [0.67, 9.17] (n=300) | 3.78 / 4.27 [0.64, 8.79] (n=300) | 0 | 1.7 / 2.0 [1.0, 2.0] (n=300) | 1.7 / 2.0 [1.0, 2.0] (n=300) | 7135 / 8278 [4073, 9083] (n=300) | 353 / 415 [37, 1042] (n=300) |
| no_experience | no_experience | 0 | 2.85 / 3.28 [0.66, 5.95] (n=300) | 2.82 / 3.25 [0.63, 5.90] (n=300) | 0 | 1.0 / 1.0 [1.0, 1.0] (n=300) | 1.0 / 1.0 [1.0, 1.0] (n=300) | 1121 / 1106 [1092, 1168] (n=300) | 291 / 358 [38, 649] (n=300) |


## Failures, pauses and missing data

| item | value |
| --- | --- |
| paused runs | none |
| scheduled runs never started | none |
| early terminations (dead / limits) | [{"detail": null, "env_steps": 193, "run_id": "main-s1002-raw_archive", "status": "dead"}, {"detail": null, "env_steps": 198, "run_id": "main-s1004-raw_archive", "status": "dead"}, {"detail": null, "env_steps": 171, "run_id": "main-s1005-raw_archive", "status": "dead"}, {"detail": null, "env_steps": 117, "run_id": "main-s1007-self_organized", "status": "dead"}, {"detail": null, "env_steps": 121, "run_id": "main-s1009-self_organized", "status": "dead"}] |
| infrastructure-missing predictions | 0 |
| missing predictions by status | none |
| abstentions (scored incorrect) | 132 |
| terminal-substitute prediction rows | 150 |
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


Regenerability against the current code (informational, not a pass/fail check): code hashes match the collection manifest: yes; stored question banks regenerated identically: 10/10.


## Limitations

- **Model revision uncertainty.** Requests name the alias `gpt-6-luna`; the provider may serve different revisions under one alias over time. The recorded actual model strings are listed above; no dated snapshot is claimed.
- **Physical-state memory.** Even `no_memory` keeps information in the physical state (carried items, processing marks, health/satiety) and in the visible-history window; it is not an information-free control.
- **Limited rule complexity.** The world uses four hidden classes, two binary cues and a 96-member rule family; results need not transfer to richer chemistry or open-ended domains.
- **Few independent replications.** The primary analysis has at most ten worlds (seeds). Questions, checkpoints, repeats and branches are not independent replications; intervals resample worlds only and are exploratory.
- **Total memory-setup effect vs local intervention effect.** The condition contrast is the total effect of the memory setup, including its influence on what the agent explored; it is not a controlled effect of storage format. Targeted intervention effects are local to eligible representations and probes, and a null intervention can reflect redundancy, ignored knowledge, reconstruction or an unnecessary claim.
- **Artifacts are not evidence by themselves.** A workspace artifact alone is not evidence of useful generalization, and a correct prediction alone is not evidence that an external file caused it.
- **Evidence sufficiency is relative to the researcher's rule family**, computed from public evidence only; it is not a claim that the agent knows the family or could derive the answer.

## Reproducibility

Exports (live) in `exports/`: `requests.jsonl` (12541), `events.jsonl` (12540), `runs.csv` (30), `predictions.csv` (3000), `memory_operations.csv` (3825), `interventions.csv` (0), `snapshot_manifests.jsonl` (115).

Trace a plotted value: world seed -> `runs.csv` run -> `predictions.csv` branch (checkpoint, question, status) -> `requests.jsonl` payload hash and response ids -> `events.jsonl` tool events -> simulator label in the stored question bank.
