"""LunaAdapter against the real OpenAI SDK with an in-process mock transport.

The SDK's own request building, response parsing and error mapping run; only
the HTTP transport is replaced (``httpx2.MockTransport``), so no socket is
opened (the conftest guard would fail the test otherwise).
"""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from dungeon_gourmet.config import LimitsConfig, ModelConfig
from dungeon_gourmet.models.base import (
    AttemptOutcome,
    InputCountUnavailable,
    ModelConfigurationError,
    ModelInfrastructureError,
    ModelRequest,
    SpendCapExceeded,
)
from dungeon_gourmet.models.luna import LunaAdapter, model_identity_matches
from dungeon_gourmet.models.params import FORBIDDEN_PARAM_KEYS, build_request_params, count_params
from dungeon_gourmet.models.pricing import cost_nanousd, load_price

FAKE_KEY = "sk-test-FAKEKEY-0123456789abcdefSECRET"

TOOLS = [
    {
        "type": "function",
        "name": "inspect",
        "description": "Examine one accessible item.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {"item_id": {"type": "string"}},
            "required": ["item_id"],
            "additionalProperties": False,
        },
    }
]
INPUT = [
    {"role": "developer", "content": [{"type": "input_text", "text": "Explore this dungeon."}]},
    {"role": "user", "content": [{"type": "input_text", "text": "Step 0. Room 0. Alive."}]},
]


# --------------------------------------------------------------------------- fixtures


class Recorder:
    def __init__(self, log: list[str] | None = None, *, refuse: bool = False) -> None:
        self.log = log if log is not None else []
        self.refuse = refuse
        self.begun: list[str] = []
        self.ended: dict[str, AttemptOutcome] = {}

    def begin_attempt(self, request: ModelRequest, attempt_no: int) -> str:
        if self.refuse:
            raise SpendCapExceeded("cap")
        aid = f"{request.logical_id}#{attempt_no}"
        assert aid not in self.begun
        self.begun.append(aid)
        self.log.append(f"begin {attempt_no}")
        return aid

    def end_attempt(self, attempt_id: str, outcome: AttemptOutcome) -> None:
        assert attempt_id in self.begun and attempt_id not in self.ended, "attempt must be ended exactly once"
        self.ended[attempt_id] = outcome
        self.log.append(f"end {attempt_id.rsplit('#', 1)[1]}")

    def outcomes(self) -> list[AttemptOutcome]:
        return [self.ended[a] for a in self.begun]


class FakeServer:
    """Queue of canned replies; records every HTTP request it receives."""

    def __init__(self, replies: list[Callable[[httpx2.Request], httpx2.Response] | httpx2.Response], log: list[str] | None = None):
        self.replies = list(replies)
        self.requests: list[httpx2.Request] = []
        self.log = log if log is not None else []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        self.log.append("http")
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return reply(request) if callable(reply) else reply

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]


class Sleeps:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def response_json(
    *,
    status: str = "completed",
    model: str = "gpt-6-luna",
    arguments: str = '{"item_id":"r0a"}',
    call_status: str = "completed",
    incomplete_reason: str | None = None,
    text: str | None = "I will look closer.",
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output: list[dict[str, Any]] = [
        {"type": "reasoning", "id": "rs_abc", "summary": [], "encrypted_content": "gAAAA-opaque", "status": None},
    ]
    if text is not None:
        output.append(
            {
                "type": "message",
                "id": "msg_abc",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}],
            }
        )
    output.append(
        {"type": "function_call", "id": "fc_abc", "call_id": "call_abc", "name": "inspect", "arguments": arguments, "status": call_status}
    )
    return {
        "id": "resp_abc",
        "object": "response",
        "created_at": 1764115200,
        "status": status,
        "error": None,
        "incomplete_details": {"reason": incomplete_reason} if incomplete_reason else None,
        "model": model,
        "output": output,
        "parallel_tool_calls": False,
        "tool_choice": "required",
        "tools": TOOLS,
        "store": False,
        "temperature": None,
        "usage": usage
        if usage is not None
        else {
            "input_tokens": 812,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 157,
            "output_tokens_details": {"reasoning_tokens": 128},
            "total_tokens": 969,
        },
    }


def ok(body: dict[str, Any] | None = None, request_id: str = "req_123") -> httpx2.Response:
    return httpx2.Response(200, json=body or response_json(), headers={"x-request-id": request_id})


def error(status: int, message: str = "error", *, etype: str = "error", code: str | None = None, headers=None) -> httpx2.Response:
    return httpx2.Response(
        status,
        json={"error": {"message": message, "type": etype, "code": code, "param": None}},
        headers={"x-request-id": f"req_err_{status}", **(headers or {})},
    )


def make_adapter(server: FakeServer, *, attempts: int = 3, sleep: Sleeps | None = None, model_cfg: ModelConfig | None = None, **kw) -> LunaAdapter:
    return LunaAdapter(
        model_cfg or ModelConfig(),
        LimitsConfig(max_request_attempts=attempts),
        FAKE_KEY,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(server)),
        sleep=sleep or Sleeps(),
        rng=random.Random(0),
        **kw,
    )


def make_request(params: dict[str, Any] | None = None, input_items=None, logical_id: str = "run0/d0/c0") -> ModelRequest:
    return ModelRequest(
        logical_id=logical_id,
        run_id="run0",
        phase="exploration",
        input_items=input_items if input_items is not None else INPUT,
        tools=TOOLS,
        params=params if params is not None else build_request_params(ModelConfig()),
        model_config_hash="cfg",
    )


def run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------- payload


def test_sent_payload_is_exactly_the_request_payload() -> None:
    server = FakeServer([ok()])
    run(make_adapter(server).generate(make_request(), Recorder()))
    (req,) = server.requests
    assert req.method == "POST" and req.url.path == "/v1/responses" and req.url.host == "api.openai.com"
    body = json.loads(req.content)
    assert body == make_request().payload()
    assert body["store"] is False
    assert body["parallel_tool_calls"] is False
    assert body["tool_choice"] == "required"
    assert body["prompt_cache_options"] == {"mode": "explicit"}
    assert body["include"] == ["reasoning.encrypted_content"]
    assert body["reasoning"] == {"effort": "low"}
    assert body["max_output_tokens"] == 2048
    assert body["model"] == "gpt-6-luna"
    assert not (FORBIDDEN_PARAM_KEYS | {"stream"}) & set(body)
    assert req.headers["authorization"] == f"Bearer {FAKE_KEY}"


def test_environment_cannot_redirect_the_provider(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://proxy.invalid/v1")
    server = FakeServer([ok()])
    run(make_adapter(server).generate(make_request(), Recorder()))
    assert server.requests[0].url.host == "api.openai.com"


def test_same_decision_continuation_items_are_sent_verbatim() -> None:
    first = run(make_adapter(FakeServer([ok()])).generate(make_request(), Recorder()))
    continuation = INPUT + first.output_items + [
        {"type": "function_call_output", "call_id": "call_abc", "output": "You inspect Patha root [r0a]: cell pattern banded."}
    ]
    server = FakeServer([ok()])
    run(make_adapter(server).generate(make_request(input_items=continuation, logical_id="run0/d0/c1"), Recorder()))
    sent = server.bodies()[0]["input"]
    assert sent == continuation
    assert sent[2] == {"type": "reasoning", "id": "rs_abc", "summary": [], "encrypted_content": "gAAAA-opaque"}


# --------------------------------------------------------------------------- normalization


def test_normalizes_reasoning_message_function_call_and_usage() -> None:
    rec = Recorder()
    res = run(make_adapter(FakeServer([ok()])).generate(make_request(), rec))
    assert res.status == "completed" and res.adapter == "luna" and res.attempts == 1
    assert res.requested_model == "gpt-6-luna" and res.actual_model == "gpt-6-luna"
    assert res.response_id == "resp_abc" and res.provider_request_id == "req_123"
    assert [it["type"] for it in res.output_items] == ["reasoning", "message", "function_call"]
    assert "status" not in res.output_items[0]  # null fields dropped so items replay cleanly
    assert res.output_items[2] == {
        "type": "function_call", "id": "fc_abc", "call_id": "call_abc", "name": "inspect",
        "arguments": '{"item_id":"r0a"}', "status": "completed",
    }
    (cand,) = res.tool_calls
    assert cand.complete and cand.name == "inspect" and cand.call_id == "call_abc"
    assert cand.arguments == {"item_id": "r0a"} and cand.parse_error is None
    assert res.visible_text == "I will look closer."
    u = res.usage
    assert (u.input_tokens, u.cached_input_tokens, u.cache_write_tokens, u.output_tokens, u.reasoning_tokens, u.total_tokens) == (
        812, 0, 0, 157, 128, 969,
    )
    assert u.raw["output_tokens_details"] == {"reasoning_tokens": 128}
    assert res.raw_response["id"] == "resp_abc" and res.raw_response["output"][0]["encrypted_content"] == "gAAAA-opaque"
    (outcome,) = rec.outcomes()
    assert outcome.status == "ok" and outcome.charge == "usage" and outcome.usage == u
    assert outcome.provider_request_id == "req_123" and outcome.actual_model == "gpt-6-luna"
    # 812 input * 100 + 157 output * 500 nano-USD: reasoning is inside output, not added again.
    assert cost_nanousd(u, load_price("gpt-6-luna")) == 812 * 100 + 157 * 500


def test_cached_and_cache_write_tokens_are_normalized_and_missing_write_field_is_zero() -> None:
    usage = {
        "input_tokens": 1000,
        "input_tokens_details": {"cached_tokens": 300, "cache_write_tokens": 200},
        "output_tokens": 10,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 1010,
    }
    res = run(make_adapter(FakeServer([ok(response_json(usage=usage))])).generate(make_request(), Recorder()))
    assert (res.usage.cached_input_tokens, res.usage.cache_write_tokens, res.usage.uncached_input_tokens) == (300, 200, 500)
    usage2 = {**usage, "input_tokens_details": {"cached_tokens": 0}}
    res2 = run(make_adapter(FakeServer([ok(response_json(usage=usage2))])).generate(make_request(), Recorder()))
    assert res2.usage.cache_write_tokens == 0


def test_missing_usage_keeps_the_charge_unknown() -> None:
    body = response_json()
    body.pop("usage")
    rec = Recorder()
    run(make_adapter(FakeServer([ok(body)])).generate(make_request(), rec))
    (outcome,) = rec.outcomes()
    assert outcome.charge == "unknown"


def test_served_model_is_recorded_not_replaced() -> None:
    res = run(make_adapter(FakeServer([ok(response_json(model="gpt-6-luna-2099-01-01"))])).generate(make_request(), Recorder()))
    assert res.requested_model == "gpt-6-luna" and res.actual_model == "gpt-6-luna-2099-01-01"
    assert model_identity_matches("gpt-6-luna", "gpt-6-luna-2099-01-01")
    assert model_identity_matches("gpt-6-luna", "gpt-6-luna")
    assert not model_identity_matches("gpt-6-luna", "gpt-6-luna-mini")
    assert not model_identity_matches("gpt-6-luna", None)


def test_incomplete_response_with_truncated_arguments_is_returned_but_not_executable() -> None:
    body = response_json(status="incomplete", incomplete_reason="max_output_tokens", arguments='{"item_id": "r0', call_status="incomplete", text=None)
    rec = Recorder()
    res = run(make_adapter(FakeServer([ok(body)])).generate(make_request(), rec))
    assert res.status == "incomplete" and res.incomplete_reason == "max_output_tokens"
    (cand,) = res.tool_calls
    assert cand.complete is False and cand.arguments is None and cand.parse_error
    assert rec.outcomes()[0].charge == "usage"  # incompleteness still consumed usage


def test_completed_item_inside_an_incomplete_response_is_not_executable() -> None:
    body = response_json(status="incomplete", incomplete_reason="max_output_tokens")
    res = run(make_adapter(FakeServer([ok(body)])).generate(make_request(), Recorder()))
    (cand,) = res.tool_calls
    assert cand.arguments == {"item_id": "r0a"}
    assert cand.complete is False


# --------------------------------------------------------------------------- retries


def test_rate_limit_waits_at_least_retry_after_then_succeeds() -> None:
    log: list[str] = []
    server = FakeServer([error(429, "Rate limit reached", etype="rate_limit_error", code="rate_limit_exceeded", headers={"retry-after": "7"}), ok()], log)
    sleeps = Sleeps()
    rec = Recorder(log)
    res = run(make_adapter(server, sleep=sleeps).generate(make_request(), rec))
    assert res.attempts == 2 and len(server.requests) == 2
    first, second = rec.outcomes()
    assert (first.status, first.charge, first.http_status) == ("rate_limited", "none", 429)
    assert second.charge == "usage"
    assert len(sleeps.calls) == 1 and sleeps.calls[0] >= 7
    assert log == ["begin 1", "http", "end 1", "begin 2", "http", "end 2"]


def test_retry_after_ms_header_is_honoured() -> None:
    sleeps = Sleeps()
    server = FakeServer([error(429, etype="rate_limit_error", headers={"retry-after-ms": "12500"}), ok()])
    run(make_adapter(server, sleep=sleeps).generate(make_request(), Recorder()))
    assert sleeps.calls[0] >= 12.5


def test_server_errors_exhaust_three_attempts_with_unknown_charges() -> None:
    sleeps = Sleeps()
    rec = Recorder()
    server = FakeServer([error(500, "The server had an error")])
    with pytest.raises(ModelInfrastructureError, match="3 attempts"):
        run(make_adapter(server, sleep=sleeps).generate(make_request(), rec))
    assert len(server.requests) == 3
    outcomes = rec.outcomes()
    assert len(outcomes) == 3 and len(rec.ended) == 3
    assert all(o.charge == "unknown" and o.status == "server_error" and o.http_status == 500 for o in outcomes)
    assert len(sleeps.calls) == 2  # no pointless sleep after the final attempt
    assert sleeps.calls[1] > sleeps.calls[0] > 0  # exponential backoff


def test_overload_retry_after_is_honoured() -> None:
    sleeps = Sleeps()
    server = FakeServer([error(503, "overloaded", headers={"retry-after": "4"}), ok()])
    res = run(make_adapter(server, sleep=sleeps).generate(make_request(), Recorder()))
    assert res.attempts == 2 and sleeps.calls[0] >= 4


def test_connection_error_is_a_possible_charge_and_is_retried() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("connection reset", request=request)

    rec = Recorder()
    res = run(make_adapter(FakeServer([refuse, ok()])).generate(make_request(), rec))
    first, second = rec.outcomes()
    assert (first.status, first.charge) == ("connection_error", "unknown")
    assert second.status == "ok" and res.attempts == 2


def test_timeouts_exhaust_into_infrastructure_error() -> None:
    def slow(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("timed out", request=request)

    rec = Recorder()
    with pytest.raises(ModelInfrastructureError):
        run(make_adapter(FakeServer([slow])).generate(make_request(), rec))
    assert [(o.status, o.charge) for o in rec.outcomes()] == [("timeout", "unknown")] * 3


def test_excessive_retry_after_pauses_instead_of_sleeping() -> None:
    sleeps = Sleeps()
    rec = Recorder()
    server = FakeServer([error(429, etype="rate_limit_error", headers={"retry-after": "3600"}), ok()])
    with pytest.raises(ModelInfrastructureError, match="wait"):
        run(make_adapter(server, sleep=sleeps).generate(make_request(), rec))
    assert sleeps.calls == [] and len(rec.ended) == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_configuration_errors_stop_after_one_attempt(status: int) -> None:
    sleeps = Sleeps()
    rec = Recorder()
    server = FakeServer([error(status, "The model `gpt-6-luna` does not exist or you do not have access to it.")])
    with pytest.raises(ModelConfigurationError):
        run(make_adapter(server, sleep=sleeps).generate(make_request(), rec))
    assert len(server.requests) == 1 and sleeps.calls == []
    (outcome,) = rec.outcomes()
    assert (outcome.status, outcome.charge, outcome.http_status) == ("rejected", "none", status)
    assert server.bodies()[0]["model"] == "gpt-6-luna"


def test_insufficient_quota_is_a_billing_stop_not_a_retry() -> None:
    sleeps = Sleeps()
    rec = Recorder()
    server = FakeServer([error(429, "You exceeded your current quota.", etype="insufficient_quota", code="insufficient_quota"), ok()])
    with pytest.raises(ModelConfigurationError, match="quota"):
        run(make_adapter(server, sleep=sleeps).generate(make_request(), rec))
    assert len(server.requests) == 1 and sleeps.calls == []
    assert rec.outcomes()[0].charge == "none"


def test_spend_cap_refusal_sends_nothing() -> None:
    server = FakeServer([ok()])
    with pytest.raises(SpendCapExceeded):
        run(make_adapter(server).generate(make_request(), Recorder(refuse=True)))
    assert server.requests == []


def test_cancelled_attempt_is_still_ended_exactly_once() -> None:
    started = asyncio.Event()

    async def hang(request: httpx2.Request) -> httpx2.Response:
        started.set()
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")

    rec = Recorder()

    async def body() -> None:
        adapter = make_adapter(FakeServer([hang]))  # type: ignore[list-item]
        task = asyncio.create_task(adapter.generate(make_request(), rec))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(body())
    (outcome,) = rec.outcomes()
    assert outcome.charge == "unknown"


# --------------------------------------------------------------------------- model / config guards


@pytest.mark.parametrize(
    "change",
    [
        {"model": "gpt-6-luna-mini"},
        {"reasoning": {"effort": "high"}},
        {"max_output_tokens": 4096},
        {"temperature": 0},
        {"previous_response_id": "resp_old"},
        {"truncation": "auto"},
    ],
    ids=["model", "effort", "output-cap", "temperature", "previous-response", "truncation"],
)
def test_request_params_must_match_configuration(change: dict[str, Any]) -> None:
    server = FakeServer([ok()])
    rec = Recorder()
    params = {**build_request_params(ModelConfig()), **change}
    with pytest.raises(ModelConfigurationError) as info:
        run(make_adapter(server).generate(make_request(params=params), rec))
    if "model" in change:
        assert "silent model override" in str(info.value)
    assert server.requests == [] and rec.begun == []


def test_cache_breakpoint_markers_are_rejected() -> None:
    items = [{"role": "user", "content": [{"type": "input_text", "text": "x", "prompt_cache_breakpoint": {"ttl": "30m"}}]}]
    server = FakeServer([ok()])
    with pytest.raises(ModelConfigurationError, match="prompt_cache_breakpoint"):
        run(make_adapter(server).generate(make_request(input_items=items), Recorder()))
    assert server.requests == []


def test_constructor_refuses_wrong_provider_and_missing_key() -> None:
    with pytest.raises(ModelConfigurationError):
        LunaAdapter(ModelConfig(provider="mock"), LimitsConfig(), FAKE_KEY)
    with pytest.raises(ModelConfigurationError):
        LunaAdapter(ModelConfig(name=" "), LimitsConfig(), FAKE_KEY)
    with pytest.raises(ModelConfigurationError, match="OPENAI_API_KEY"):
        LunaAdapter(ModelConfig(), LimitsConfig(), "")


def test_api_key_never_appears_in_errors_outcomes_or_results() -> None:
    echo = f"Incorrect API key provided: {FAKE_KEY}. Bearer {FAKE_KEY}"
    rec = Recorder()
    adapter = make_adapter(FakeServer([error(401, echo, etype="invalid_request_error", code="invalid_api_key")]))
    with pytest.raises(ModelConfigurationError) as info:
        run(adapter.generate(make_request(), rec))
    assert FAKE_KEY not in str(info.value) and "FAKEKEY" not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__
    assert all(FAKE_KEY not in (o.error or "") for o in rec.outcomes())
    assert FAKE_KEY not in repr(adapter)

    rec2 = Recorder()
    with pytest.raises(ModelInfrastructureError) as info2:
        run(make_adapter(FakeServer([error(500, echo)])).generate(make_request(), rec2))
    assert "FAKEKEY" not in str(info2.value)
    assert all("FAKEKEY" not in (o.error or "") for o in rec2.outcomes())

    body = response_json(text=f"echo {FAKE_KEY}")
    res = run(make_adapter(FakeServer([ok(body)])).generate(make_request(), Recorder()))
    assert FAKE_KEY not in res.model_dump_json()

    with pytest.raises(InputCountUnavailable) as info3:
        run(make_adapter(FakeServer([error(401, echo)])).count_input_tokens(make_request()))
    assert "FAKEKEY" not in str(info3.value)


# --------------------------------------------------------------------------- input token counting


def test_input_token_count_request_shape() -> None:
    server = FakeServer([httpx2.Response(200, json={"object": "response.input_tokens", "input_tokens": 1234})])
    req = make_request()
    n = run(make_adapter(server).count_input_tokens(req))
    assert n == 1234
    (http,) = server.requests
    assert http.method == "POST" and http.url.path == "/v1/responses/input_tokens"
    body = json.loads(http.content)
    assert body == {**count_params(req.params), "input": req.input_items, "tools": req.tools}
    assert set(body) == {"model", "reasoning", "parallel_tool_calls", "tool_choice", "input", "tools"}
    assert body["model"] == "gpt-6-luna" and body["reasoning"] == {"effort": "low"}


def test_input_token_count_retries_transient_failures() -> None:
    sleeps = Sleeps()
    server = FakeServer([error(503, "busy"), httpx2.Response(200, json={"object": "response.input_tokens", "input_tokens": 9})])
    assert run(make_adapter(server, sleep=sleeps).count_input_tokens(make_request())) == 9
    assert len(server.requests) == 2 and len(sleeps.calls) == 1


@pytest.mark.parametrize(
    "replies,expected_requests",
    [
        ([error(500, "down")], 3),
        ([error(401, "bad key")], 1),
        ([httpx2.Response(200, json={"object": "response.input_tokens"})], 1),
    ],
    ids=["exhausted", "config", "malformed"],
)
def test_input_token_count_failures_are_reported(replies, expected_requests: int) -> None:
    server = FakeServer(replies)
    with pytest.raises(InputCountUnavailable):
        run(make_adapter(server).count_input_tokens(make_request()))
    assert len(server.requests) == expected_requests


def test_input_token_count_rejects_model_override_without_sending() -> None:
    server = FakeServer([httpx2.Response(200, json={"input_tokens": 1})])
    params = {**build_request_params(ModelConfig()), "model": "other-model"}
    with pytest.raises(ModelConfigurationError):
        run(make_adapter(server).count_input_tokens(make_request(params=params)))
    assert server.requests == []
