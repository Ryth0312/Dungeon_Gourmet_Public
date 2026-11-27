# Architecture and module contracts

## Layers

```
config.py, util.py, tokens.py           typed config, canonical hashing, RNG streams, text budget
env/      types rules recipes generator transition observation narration oracle baselines
memory/   base search workspace archive none        condition-enforcing virtual files
tools/    compute dispatch                          stateless expression interpreter, capability-checked dispatch
models/   base mock replay luna pricing             adapters (no tool/simulator side effects)
storage/  db (SQLite: blobs, runs, requests, attempts, ledger, tool events, runner snapshots, checkpoints)
agent/    prompts tool_schemas context runner       decision episodes and visible-history window
evaluation/ questions eligibility runner            fixed bank, version-space evidence, isolated probes
interventions/ manifests edits runner               auditable edits and independent branches
analysis/ metrics paired report                     offline scoring, bootstrap, report
cli.py                                              `dg` entry point
```

## Simulator (env/)

* `generate_world(seed, WorldConfig, protocol_version) -> WorldSpec`
  * 4 hidden classes x 3 varieties (2 exploration + 1 transfer-only), opaque
    variety ids `v01..v12` in shuffled order, fictional names independent of class.
  * Cue features `cell_pattern in {banded, speckled}` and
    `sap_appearance in {clear, milky}`; the four combinations map bijectively to
    the four classes per world. Nuisance features `color`, `outline`.
  * Roles: `protect_op in {soak, grind}` (activate is the other),
    `trigger_op in {roast, boil}` (detox is the other).
* `enumerate_rule_family() -> list[RuleConfig]` — the 96 candidates in a fixed order.
* `reset_world(world, cfg) -> EnvState`; `step(world, state, action, cfg) -> TransitionResult`.
* Item ids: room items `r<room><a|b|...>`, dishes `d<n>`, rations `ration-<k>`.
* Private: `ComponentState.status` (explicit state machine, `env/rules.py`),
  `Item.recipe` (canonical recipe AST), `PrivateOutcome`.
* Public: `PublicEvent`, `PublicObservation` (whitelist in `env/observation.py`),
  text via `env/narration.py` (`narrate_event`, `render_observation`).
* Recipes (`env/recipes.py`): dict AST `{"t":"ing","v"}`, `{"t":"proc","op","c"}`,
  `{"t":"comb","c":[a,b]}`; `signature(world.rules_hash(), recipe)`;
  `outcome(recipe, class_of, roles) -> FoodOutcome(nutrition, damage)`;
  `describe(recipe, name_of)`.

## Memory (memory/)

`MemoryBackend` (see `memory/base.py`). Implementations:

* `WorkspaceBackend(blobs, *, max_files, max_file_bytes, max_total_bytes, result_token_budget=1000,
  manifest=None, capability="read_write")` (or `WorkspaceBackend.from_limits(blobs, LimitsConfig)`) —
  self-organized files. Capability `read_only` is used during evaluation branches; use
  `with_capability()` rather than mutating the attribute.
* `ArchiveBackend(blobs, result_token_budget=1000, manifest=None)` — read-only step records under
  `steps/step_NNNN.txt`; the runner calls `append_record(step, text)` (not an agent tool) only for
  validated, committed environment actions.
* `NoMemoryBackend()` — every call returns the permission error.
* `memory/search.py` — deterministic lexical search shared by both.

Path rules: relative POSIX path, 1-128 chars from `[A-Za-z0-9._ /-]`, no empty
segment, no `.`/`..` segment, no leading `/`. Quotas from `LimitsConfig` apply to
`read_write` workspaces only.

## Tools (tools/)

* `compute.evaluate(expression, bindings_json, *, max_operations=10000, result_token_budget=512)
  -> PublicToolResult` — allowlisted AST interpreter; never `eval`/`exec`/`compile`.
* `dispatch.run_file_tool` / `dispatch.run_compute` route validated non-environment calls; the
  runner executes environment actions itself (they end a decision episode).

## Models (models/)

* `ModelRequest.payload()` is exactly what a live adapter sends (plus transport options).
* Every physical attempt calls `AttemptRecorder.begin_attempt` (reserves the
  worst-case cost, raises `SpendCapExceeded`) and `end_attempt` (reconcile).
* `MockAdapter(policy)` — deterministic offline responses; token usage from the
  local tokenizer; never touches the network.
* `ReplayAdapter(results)` — returns recorded `ModelResult`s and verifies payload hashes.
* `LunaAdapter(model_cfg, limits, api_key)` — official async OpenAI SDK, Responses API,
  `max_retries=0` in the SDK and audited bounded retries in the wrapper; request params must
  equal `models.params.build_request_params(model_cfg)` exactly (no silent override); base URL
  pinned to the official endpoint.

## Storage (storage/db.py)

Single SQLite database per study directory (WAL). Monetary amounts are integer
nano-USD. Each tool execution commits, in one transaction, the tool event, the
public result, new memory version, new environment state and a runner snapshot.

## Runner, evaluation and studies (agent/, evaluation/runner.py)

* `RunnerState` (agent/runner.py) is the complete resumable state of one branch: environment
  state, memory snapshot reference, committed visible history, current-decision base prefix and
  continuation items, counters and status. It is committed after every tool event.
* `AgentSession.start(ctx, state, kind=...)` creates a run and commits its initial snapshot;
  `AgentSession.resume(ctx, run_id)` reloads the latest snapshot; `run()` drives decisions.
* `branch_state(parent, run_id=..., phase=..., memory=..., question_text=...)` creates an
  independent branch from a clean decision boundary (evaluation, no-experience, interventions).
* `agent/study.py`: `open_study` (study directory, manifest, persisted ledger cap, adapter),
  `run_trajectories` (interleaved scheduling, resume).
* `evaluation/runner.py`: `evaluate_study` runs every available checkpoint x question as its own
  branch plus the no-experience check, and stores `prediction` records with annotations.
* `protocol.py`: `freeze_protocol`, `load_protocol`, `verify_protocol_against_code`.
* `agent/replay.py`: exact offline replay of recorded runs.
