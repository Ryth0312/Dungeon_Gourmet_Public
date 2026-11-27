# Pilot report (live Luna)

Generated from the pilot study databases (`artifacts/pilot_r1`, `artifacts/pilot_r2`, `artifacts/pilot`)
with `dg report`; those directories are not tracked (they contain provider continuation material). Shareable
bundles of all three rounds are in `results/pilot_r1`, `results/pilot_r2` and `results/pilot_r3`
(`pilot_r3` = `artifacts/pilot`), and `scripts/reproduce_paper.py` recomputes the accuracy tables below from
them (`paper/generated/tab_pilots.tex`).
These are pilot measurements on pilot worlds 101 and 202 at 100 actions. They were used only for
interface, budget and cost checks, never pooled with main data, and never used to tune for a
memory-condition advantage. Round 3 (`artifacts/pilot`) ran on the final pre-freeze code and is the
pilot named in the frozen protocol.

## Pilot round 1

Protocol state: question budget 3 calls, bank v1 (superseded; PILOT_REVISIONS #1-#3). Adapter `luna`; actual model per attempt: `gpt-6-luna` x1321.

Attempts 1321 (retries 0), wall time 6.5 min, reconciled cost $0.6113, unknown $0.0000.

| run | status | steps | room | harmful meals | model calls | files written | reads / searches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pilot-s101-self_organized | horizon | 100 | 27 | 11 | 104 | 0 | 0 / 1 |
| pilot-s101-no_memory | horizon | 100 | 23 | 5 | 104 | 0 | 0 / 0 |
| pilot-s101-raw_archive | horizon | 100 | 33 | 9 | 108 | 0 | 2 / 2 |
| pilot-s202-no_memory | horizon | 100 | 27 | 11 | 102 | 0 | 0 / 0 |
| pilot-s202-raw_archive | horizon | 100 | 29 | 10 | 103 | 0 | 0 / 2 |
| pilot-s202-self_organized | dead | 100 | 21 | 12 | 100 | 0 | 0 / 0 |

Fixed-bank primary-label accuracy (30 questions per world; both pilot worlds pooled here only as
an overview; abstentions count incorrect):

| condition | checkpoint | correct / scored | abstained |
| --- | --- | --- | --- |
| no_experience | 0 | 34/59 | 0 |
| no_memory | 50 | 33/60 | 0 |
| no_memory | 100 | 34/60 | 0 |
| raw_archive | 50 | 13/60 | 38 |
| raw_archive | 100 | 14/60 | 46 |
| self_organized | 50 | 39/60 | 0 |
| self_organized | 100 | 36/60 | 0 |

## Pilot round 2

Protocol state: question budget 6 calls, bank v2, review round 1 fixes. Adapter `luna`; actual model per attempt: `gpt-6-luna` x1574.

Attempts 1574 (retries 0), wall time 8.3 min, reconciled cost $0.7552, unknown $0.0000.

| run | status | steps | room | harmful meals | model calls | files written | reads / searches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pilot-s101-raw_archive | horizon | 100 | 32 | 7 | 105 | 0 | 0 / 2 |
| pilot-s101-self_organized | horizon | 100 | 31 | 10 | 103 | 0 | 0 / 2 |
| pilot-s101-no_memory | horizon | 100 | 34 | 7 | 100 | 0 | 0 / 0 |
| pilot-s202-raw_archive | horizon | 100 | 31 | 8 | 185 | 0 | 6 / 70 |
| pilot-s202-self_organized | horizon | 100 | 25 | 13 | 100 | 0 | 0 / 0 |
| pilot-s202-no_memory | horizon | 100 | 32 | 16 | 100 | 0 | 0 / 0 |

Fixed-bank primary-label accuracy (30 questions per world; both pilot worlds pooled here only as
an overview; abstentions count incorrect):

| condition | checkpoint | correct / scored | abstained |
| --- | --- | --- | --- |
| no_experience | 0 | 30/60 | 0 |
| no_memory | 50 | 46/60 | 0 |
| no_memory | 100 | 44/60 | 0 |
| raw_archive | 50 | 39/60 | 6 |
| raw_archive | 100 | 35/60 | 7 |
| self_organized | 50 | 47/60 | 0 |
| self_organized | 100 | 42/60 | 0 |

## Pilot round 3

Protocol state: final pre-freeze code (review rounds 1-2, PILOT_REVISIONS #1-#6). Adapter `luna`; actual model per attempt: `gpt-6-luna` x1512.

Attempts 1512 (retries 0), wall time 7.0 min, reconciled cost $0.7407, unknown $0.0000.

| run | status | steps | room | harmful meals | model calls | files written | reads / searches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pilot-s101-no_memory | horizon | 100 | 33 | 7 | 101 | 0 | 0 / 0 |
| pilot-s101-raw_archive | horizon | 100 | 27 | 7 | 116 | 0 | 0 / 14 |
| pilot-s101-self_organized | horizon | 100 | 34 | 8 | 105 | 2 | 2 / 1 |
| pilot-s202-raw_archive | horizon | 100 | 35 | 10 | 101 | 0 | 0 / 0 |
| pilot-s202-self_organized | horizon | 100 | 39 | 7 | 109 | 4 | 3 / 0 |
| pilot-s202-no_memory | dead | 81 | 13 | 11 | 82 | 0 | 0 / 0 |

Fixed-bank primary-label accuracy (30 questions per world; both pilot worlds pooled here only as
an overview; abstentions count incorrect):

| condition | checkpoint | correct / scored | abstained |
| --- | --- | --- | --- |
| no_experience | 0 | 28/60 | 0 |
| no_memory | 50 | 40/60 | 0 |
| no_memory | 100 | 39/60 | 0 |
| raw_archive | 50 | 35/60 | 0 |
| raw_archive | 100 | 36/60 | 11 |
| self_organized | 50 | 46/60 | 0 |
| self_organized | 100 | 43/60 | 0 |

Total pilot spend across the three rounds: $2.1072 (cap per round $2.50; plan pilot cap $5), computed from the recorded generation usage and the configured price table; input-token counting calls are outside this ledger and the figure was not reconciled against the provider's billing page.

## Observations used for the freeze

- Luna (`reasoning_effort: low`) answered in about 1 s per call; complete inputs stayed below the
  16,384-token request cap (largest: 8,624 tokens, in round 2); no decision hit the 6-request allowance or a run-level limit.
- No retries, rate limits or unknown charges occurred; explicit cache mode reported zero cache reads/writes.
- Self-organized agents wrote no file in rounds 1-2 but did in round 3 (2 of 2 runs, 6 successful writes:
  free-text notes on ingredient cues, later revised to add observed outcomes and read back). Nothing was prompted. Pilot rounds differ in
  protocol state and reuse two worlds, so these counts are not an incidence estimate.
- With 3 calls per question most raw-archive questions went unanswered: 38/60 at step 50 and 46/60 at step 100
  in round 1, every one after all 3 calls (revision #1; the revision log's earlier "49/60 at step 50" was a
  mislabeled count, corrected there). With 6 calls, 13/120 (round 2) and 11/120 (round 3) raw-archive
  questions went unanswered, each after all 6 calls.
- `dg audit` passes every check on the round-2 data; `dg interventions export` proposed one
  (unaudited, partial-scope) target from the round-3 workspaces.
