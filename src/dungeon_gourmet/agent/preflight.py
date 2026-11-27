"""Bounded live preflight (plan 6.1, 11 M3).

Verifies, with real requests under the study ledger cap, that:

1. the configured model is reachable under its exact requested id (no fallback);
2. complete input counting works for an exploration payload with all tools;
3. a forced tool call can be continued *within one decision* by passing back
   the reasoning + function_call items and a function_call_output with
   ``store=false`` (provider continuation validity);
4. explicit cache mode with zero breakpoints reports no cache reads/writes;
5. a short real exploration and one isolated evaluation question run end to end.

The probe payloads in step 3 are preflight-only diagnostics (a forced
``tool_choice``), never used in the experiment.  Results are written to
``preflight.json`` in the study directory.
"""

from __future__ import annotations

import time
from typing import Any

from ..models.base import ModelError, ModelRequest
from ..models.luna import model_identity_matches
from ..models.params import build_request_params
from ..util import canonical_json, hash_obj
from . import tool_schemas as ts
from .context import build_base_items, function_output_item, replayable_items
from .runner import AgentSession, branch_state, initial_exploration_state
from .study import Study


def _probe_request(study: Study, logical_id: str, items: list[dict], tools: list[str],
                   tool_choice: Any = "required", run_id: str = "preflight-probe") -> ModelRequest:
    params = build_request_params(study.cfg.model)
    params = {**params, "tool_choice": tool_choice}
    return ModelRequest(
        logical_id=logical_id,
        run_id=run_id,
        phase="preflight",
        input_items=items,
        tools=ts.tool_list(tuple(tools)),
        params=params,
        model_config_hash=hash_obj(study.cfg.model.model_dump(mode="json")),
    )


async def run_preflight(study: Study, *, seed: int, exploration_steps: int = 4) -> dict[str, Any]:
    report: dict[str, Any] = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": {}}
    checks = report["checks"]
    db = study.db
    # Fresh ids per invocation: re-running preflight in the same directory never
    # collides with (or re-requests) an earlier invocation's saved responses.
    inv = 1 + sum(1 for r in db.list_runs("preflight") if r["run_id"].startswith("preflight-probe"))
    tag = f"i{inv}"
    report["invocation"] = inv
    probe_run = f"preflight-probe-{tag}"
    db.create_run(probe_run, kind="preflight", seed=seed, condition=None, config_hash=study.cfg.config_hash())

    # 1-2: counting on a full exploration payload
    world = study.world(seed)
    root = initial_exploration_state(run_id=f"preflight-{tag}-s{seed}-self_organized", condition="self_organized",
                                     world=world, cfg=study.cfg, horizon=exploration_steps, checkpoint_steps=[])
    sess = AgentSession(study.ctx(seed), root.model_copy(deep=True))
    sess._start_decision()
    req = sess.build_request(f"preflight-count-{tag}")
    try:
        n = await study.adapter.count_input_tokens(req)
        checks["input_count"] = {"ok": True, "input_tokens": n, "cap": study.cfg.context.max_request_input_tokens}
    except ModelError as exc:
        checks["input_count"] = {"ok": False, "error": str(exc)}
        report["ok"] = False
        return report

    # 3: forced compute call, then continuation within the same decision
    items = build_base_items(
        instructions="Preflight check. Use the compute tool when asked, then submit a prediction.",
        history=[],
        current_text="Compute 6*7 with the compute tool, then call submit_prediction with harmful=false, "
        "health_delta=0, satiety_delta=0 and p_harmful=null.",
    )
    r1_req = _probe_request(study, f"{probe_run}/r0", items, ["compute", "submit_prediction"], run_id=probe_run,
                            tool_choice={"type": "function", "name": "compute"})
    db.record_request(r1_req, decision_index=0, request_index=0)
    try:
        r1 = await study.adapter.generate(r1_req, study.recorder)
    except ModelError as exc:  # access/config/spend blocker: report it precisely instead of crashing
        checks["forced_tool_call"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        report["ok"] = False
        report["ledger"] = study.ledger_usd()
        (study.dir / "preflight.json").write_text(canonical_json(report), encoding="utf-8")
        return report
    db.complete_request(r1)
    call = next((c for c in r1.tool_calls if c.complete), None)
    checks["forced_tool_call"] = {
        "ok": r1.status == "completed" and call is not None and call.name == "compute",
        "status": r1.status,
        "actual_model": r1.actual_model,
        "output_item_types": [it.get("type") for it in r1.output_items],
        "has_encrypted_reasoning": any(it.get("type") == "reasoning" and it.get("encrypted_content")
                                       for it in r1.output_items),
        "usage": r1.usage.model_dump(mode="json"),
    }
    if call is not None:
        from ..tools.compute import evaluate

        res = evaluate((call.arguments or {}).get("expression", "6*7"), None)
        cont = items + replayable_items(r1.output_items, r1.status) + [function_output_item(call.call_id, res.text)]
        r2_req = _probe_request(study, f"{probe_run}/r1", cont, ["compute", "submit_prediction"], run_id=probe_run)
        db.record_request(r2_req, decision_index=0, request_index=1)
        try:
            r2 = await study.adapter.generate(r2_req, study.recorder)
            db.complete_request(r2)
            c2 = next((c for c in r2.tool_calls if c.complete), None)
            checks["continuation"] = {
                "ok": r2.status == "completed" and c2 is not None,
                "second_call": c2.name if c2 else None,
                "usage": r2.usage.model_dump(mode="json"),
            }
        except ModelError as exc:
            checks["continuation"] = {"ok": False, "error": str(exc)}
    usages = [checks["forced_tool_call"]["usage"]] + ([checks["continuation"]["usage"]] if "usage" in checks.get("continuation", {}) else [])
    checks["cache_mode"] = {
        "ok": all(u["cached_input_tokens"] == 0 and u["cache_write_tokens"] == 0 for u in usages),
        "cached_input_tokens": [u["cached_input_tokens"] for u in usages],
        "cache_write_tokens": [u["cache_write_tokens"] for u in usages],
    }
    checks["model_identity"] = {
        "requested": study.cfg.model.name,
        "actual": r1.actual_model,
        # exact alias or a dated snapshot of it; a different model sharing the prefix is not a match
        "ok": model_identity_matches(study.cfg.model.name, r1.actual_model),
    }

    # 5: short real exploration + one evaluation question
    real = AgentSession.start(study.ctx(seed), root.model_copy(deep=True), kind="preflight",
                              meta={"seed": seed, "condition": "self_organized", "horizon": exploration_steps})
    st = await real.run()
    checks["exploration"] = {
        # any explicit agent outcome is acceptable; only pauses/config errors fail the check
        "ok": st.status not in ("running", "paused_infrastructure", "config_error", "paused_spend_cap",
                                "paused_count_unavailable"),
        "status": st.status,
        "status_detail": st.status_detail,
        "env_steps": st.env_state.step,
        "model_requests": st.counters.model_requests,
        "tool_calls": st.counters.tool_calls,
        "invalid_env_actions": st.counters.invalid_env_actions,
        "input_tokens": st.counters.input_tokens,
        "output_tokens": st.counters.output_tokens,
    }
    from ..evaluation.questions import generate_question_bank

    bank = generate_question_bank(world, study.cfg.evaluation, study.cfg.world)
    q = bank.questions[0]
    if st.status in ("horizon", "dead"):
        eb = branch_state(st, run_id=f"preflight-{tag}-eval-s{seed}", phase="evaluation", cfg=study.cfg,
                          question_id=q.question_id, question_text=q.text)
        ev = AgentSession.start(study.ctx(seed), eb, kind="preflight", parent_run_id=st.run_id)
        est = await ev.run()
        checks["evaluation"] = {"ok": est.status in ("predicted", "abstained"), "status": est.status,
                                "prediction": est.prediction, "model_requests": est.counters.model_requests}
    report["ledger"] = study.ledger_usd()
    report["ok"] = all(v.get("ok", False) for v in checks.values())
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (study.dir / "preflight.json").write_text(canonical_json(report), encoding="utf-8")
    return report
