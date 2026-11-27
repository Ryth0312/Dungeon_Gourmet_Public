# Example trace

`smoke_trace_self_organized.jsonl` is a small **synthetic** trace produced by the offline
mock adapter (`dg smoke`, seed 7). It is not a Luna result. It shows the request layout
(developer instructions, visible history, current observation with capability and budget
lines), the strict tool set, and the committed tool events. Researcher-only material is
excluded: encrypted reasoning, private outcomes, and hidden rules.

Regenerate full exports for any study with `uv run dg report --study-dir <dir>`. Exports are
written to `<dir>/exports/`.
