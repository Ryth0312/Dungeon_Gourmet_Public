# Pilot revision log

Every substantive change to data collection (what the agent sees, the environment, evaluation and budgets)
made between the first pilot run and the protocol freeze is recorded here with its reason. After pilot round 3,
the freeze commit `009ad68` changed only the analysis package (an audit check, explicit missing rows in the
expected prediction grid, excluded-seed bookkeeping in paired contrasts); collection code was unchanged. Changes are applied uniformly to all
conditions and are never chosen by looking at a memory-condition advantage.
Pilot data (`artifacts/pilot`) and main data (`artifacts/main`) are kept in
separate study directories.

| # | Date | Change | Reason | Evidence |
| --- | --- | --- | --- | --- |
| 1 | 2026-11-26 | `evaluation.max_requests_per_question` 3 -> 6 (all conditions); the question budget line now states that an unsubmitted question is recorded as unanswered. | Pilot r1 (`artifacts/pilot_r1`, live Luna): with 3 calls, 38/60 `raw_archive` questions at step 50 and 46/60 at step 100 (both pilot worlds pooled) ended without `submit_prediction`, every one after using all 3 calls (spent on `files_list`/`files_search`/`files_read`); 0 abstentions in the other conditions, whose stores were empty. *(Corrected 2026-11-26; see Corrections below.)* All 84 unanswered questions ended at the 3-call limit while still calling file tools, so the limit was binding; whether the limit rather than the agent's knowledge determined these outcomes was not tested. Applied uniformly; 6 equals the exploration decision allowance. | `artifacts/pilot_r1` prediction records |
| 2 | 2026-11-26 | One asyncio event loop per CLI command; the Luna adapter rebuilds its HTTP client if the running loop changes. | Pilot r1: one no-experience branch paused with `Event loop is closed` (connection pool reused across `asyncio.run` calls). Infrastructure defect, no change to experiment semantics. | run `noexp/s101/q1649265fd1` |
| 3 | 2026-11-26 | Question generator `dg-qbank-v2`: the transfer stratum takes 5 single-ingredient probes (a withheld variety alone; 3 harmful / 2 non-harmful) and 5 pair probes (2 / 3), keeping 5/5 overall. | Design defect found before freeze, independent of any model answer: the template-diversity rule picked 91 of 100 transfer questions across the 10 main worlds as pairs (22 of 27 templates are pairs), leaving almost no clean single-ingredient cue-inference probes. Basic and compositional strata unchanged. | `dg-qbank-v1` vs `v2` composition over main + pilot seeds |
| 4 | 2026-11-26 | `combine` is canonical: the public action lists the two ids sorted and the dish's components are ordered by item id. | Isolation review: the agent-chosen argument order was otherwise preserved in raw-archive records and dish observations, a one-bit agent-writable channel into the archive. Outcomes were already order-independent. | `tests/test_review_fixes.py::test_combine_argument_order_leaves_no_trace` |
| 5 | 2026-11-26 | An evaluation branch whose complete input exceeds the request cap ends with status `working_input_overflow` (scored as an abstention) instead of a plain `abstained`; every terminal status of an evaluation branch is final. | Review: overflow and call-budget exhaustion were indistinguishable, and token-limit endings stayed "missing" forever. | evaluation/runner.py `FINAL_EVAL_STATUSES` |
| 6 | 2026-11-26 | Operational hardening without changes to what the agent sees: exclusive study lock, protocol/code checks on reopen, frozen-bank verification in `dg evaluate`, provider `failed` responses retried as infrastructure, invalid-Unicode arguments rejected deterministically. | Adversarial review rounds 1-2 (`tests/test_review_fixes.py`). | commits on `feat/core-benchmark` |

## Corrections (post-main review, 2026-11-26)

These corrections change the wording of this log only; no protocol, code, configuration or data changed.

- **Revision #1 evidence.** The row previously said "49/60 `raw_archive` checkpoint questions at step 50"
  ended without a prediction. Recomputed from the round-1 database with the same status definition
  (`status = abstained`, i.e. the question's call limit was reached without `submit_prediction`), the counts
  are **38/60 at step 50** and **46/60 at step 100** (two worlds pooled; 84/120 overall), matching
  `docs/PILOT_REPORT.md`. No definition restricted to step 50 yields 49. The number 49/60 equals world 101
  pooled over both checkpoints (25 at step 50 + 24 at step 100 of its 60 questions), so the earlier text most
  likely mislabeled that count. The stored records are final (all 420 have a terminal status except one paused
  no-experience branch), so 38 and 46 are the final counts; how the 49 was originally tallied cannot be
  reconstructed beyond this match. Every one of the 84 abstentions used all 3 calls. The conclusion of
  revision #1 (raising the limit for every condition) is unchanged. Reproduce with `scripts/reproduce_paper.py` (`tab_pilots.tex`,
  `numbers.json` -> `pilots.pilot_r1.raw_abstained_by_seed_and_cp`).
