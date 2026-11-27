"""Live GPT-6 Luna adapter over the official async OpenAI SDK (plan section 6).

Research rules implemented here:

* **Fixed model, no fallback.**  The adapter is constructed for exactly
  ``model_cfg.name`` with provider ``openai`` and refuses any request whose
  params differ from ``build_request_params(model_cfg)``; in particular a
  request naming another model is rejected as a *silent model override*.  It
  never changes model, reasoning effort or output cap, and never retries a
  configuration error.
* **Payload is the request.**  Exactly ``ModelRequest.payload()`` is sent via
  ``client.responses.create``; there is no ``previous_response_id``,
  ``conversation``, automatic truncation or prompt-cache breakpoint.  The base
  URL is pinned to the official endpoint unless explicitly overridden, so an
  environment variable cannot silently redirect requests to another provider.
* **Audited bounded retries.**  SDK retries are disabled (``max_retries=0``).
  The wrapper makes at most ``limits.max_request_attempts`` physical attempts
  and reports every one to the ``AttemptRecorder``: ``begin_attempt`` before
  sending (spend reservation) and exactly one ``end_attempt`` afterwards.

  =====================  ==========  ===================================
  failure                charge      action
  =====================  ==========  ===================================
  429 rate limit         none        wait max(Retry-After, backoff), retry
  429 insufficient_quota none        ModelConfigurationError (billing)
  timeout / connection   unknown     exponential backoff + jitter, retry
  5xx                    unknown     backoff (honour Retry-After), retry
  400/401/403/404/422    none        ModelConfigurationError immediately
  =====================  ==========  ===================================

  Exhausted retries raise ``ModelInfrastructureError`` (pause the branch).  A
  remote generation is never claimed to be exactly-once; ``unknown`` keeps the
  reservation as a possible charge until reconciled.
* **Incomplete is a result, not an exception.**  An ``incomplete`` response is
  returned normally with its usage.  A function call is marked ``complete``
  only when both the item and the response are ``completed``; truncated or
  in-progress arguments are therefore never executable.
* **Secrets.**  The API key is never placed in a message, exception or
  result; provider error text is scrubbed of the key and of key-like tokens.
"""

from __future__ import annotations

import asyncio
import email.utils
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

import openai
from openai import AsyncOpenAI

from ..config import LimitsConfig, ModelConfig
from ..util import canonical_json
from .base import (
    AttemptOutcome,
    AttemptRecorder,
    InputCountUnavailable,
    ModelConfigurationError,
    ModelInfrastructureError,
    ModelRequest,
    ModelResult,
    ToolCallCandidate,
    Usage,
)
from .params import build_request_params, check_request_params, count_params, find_cache_breakpoints

OFFICIAL_BASE_URL = "https://api.openai.com/v1"
_KEYLIKE = re.compile(r"\b(sk-[A-Za-z0-9_\-*]{6,}|sess-[A-Za-z0-9_\-]{6,})")
_BEARER = re.compile(r"(?i)bearer\s+\S+")
_DATED_SNAPSHOT = re.compile(r"^-\d{4}-\d{2}-\d{2}$")

SleepFn = Callable[[float], Awaitable[Any]]


def model_identity_matches(requested: str, actual: str | None) -> bool:
    """True when ``actual`` is the requested alias or a dated snapshot of it.

    The adapter records both values and never rejects a response on this basis;
    preflight uses this to surface an unexpected served model.
    """
    if actual is None:
        return False
    if actual == requested:
        return True
    return actual.startswith(requested) and bool(_DATED_SNAPSHOT.match(actual[len(requested) :]))


@dataclass(frozen=True)
class _Failure:
    """Classification of one failed physical attempt."""

    status: Literal["rate_limited", "server_error", "connection_error", "timeout", "rejected"]
    charge: Literal["none", "unknown"]
    kind: Literal["retry", "config", "fatal_infra", "interrupt"]
    message: str
    http_status: int | None = None
    request_id: str | None = None
    retry_after_s: float | None = None


def _retry_after_seconds(headers: Any) -> float | None:
    """Minimum wait requested by the server (``retry-after-ms`` / ``retry-after``)."""
    if headers is None:
        return None
    try:
        ms = headers.get("retry-after-ms")
        if ms is not None:
            return max(0.0, float(ms) / 1000.0)
    except (TypeError, ValueError):
        pass
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    return max(0.0, when.timestamp() - time.time())


class LunaAdapter:
    """``ModelAdapter`` for the OpenAI Responses API (non-streaming)."""

    name = "luna"

    def __init__(
        self,
        model_cfg: ModelConfig,
        limits: LimitsConfig,
        api_key: str,
        *,
        http_client: Any = None,
        sleep: SleepFn = asyncio.sleep,
        rng: random.Random | None = None,
        base_url: str = OFFICIAL_BASE_URL,
        backoff_base_s: float = 1.0,
        backoff_cap_s: float = 30.0,
        max_retry_wait_s: float = 300.0,
    ) -> None:
        if model_cfg.provider != "openai":
            raise ModelConfigurationError(f"LunaAdapter requires provider 'openai', got {model_cfg.provider!r}")
        if not model_cfg.name or not model_cfg.name.strip():
            raise ModelConfigurationError("model name must be non-empty")
        if not isinstance(api_key, str) or not api_key.strip():
            raise ModelConfigurationError("OPENAI_API_KEY is missing or empty")
        if limits.max_request_attempts < 1:
            raise ModelConfigurationError("max_request_attempts must be >= 1")
        self.model_cfg = model_cfg
        self.limits = limits
        self.params = build_request_params(model_cfg)
        self._secrets: tuple[str, ...] = (api_key,)
        self._sleep = sleep
        self._rng = rng if rng is not None else random.Random()
        self._backoff_base_s = backoff_base_s
        self._backoff_cap_s = backoff_cap_s
        self._max_retry_wait_s = max_retry_wait_s
        self._base_url = base_url
        self._injected_http_client = http_client
        self._client_loop: Any = None
        self._client = self._make_client()

    def _make_client(self) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=self._secrets[0],
            base_url=self._base_url,
            max_retries=0,
            timeout=self.limits.request_timeout_seconds,
            http_client=self._injected_http_client,
        )

    def _client_for_loop(self) -> AsyncOpenAI:
        """Return a client bound to the running event loop.

        An async HTTP connection pool cannot be reused across event loops
        ("Event loop is closed").  When the adapter is used from a new loop the
        client is rebuilt; an injected test transport is reused as-is.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return self._client
        if self._client_loop is None:
            self._client_loop = loop
        elif self._client_loop is not loop and self._injected_http_client is None:
            self._client = self._make_client()
            self._client_loop = loop
        return self._client

    def __repr__(self) -> str:  # never include the key
        return f"LunaAdapter(model={self.model_cfg.name!r})"

    async def aclose(self) -> None:
        await self._client.close()

    # ------------------------------------------------------------------ helpers

    def _redact(self, text: str) -> str:
        for secret in self._secrets:
            if secret:
                text = text.replace(secret, "[REDACTED]")
        text = _BEARER.sub("Bearer [REDACTED]", text)
        return _KEYLIKE.sub("[REDACTED]", text)

    def _scrub(self, obj: Any) -> Any:
        """Remove any occurrence of the key from a JSON-like value (defensive)."""
        if not any(s and s in canonical_json(obj) for s in self._secrets):
            return obj
        if isinstance(obj, str):
            return self._redact(obj)
        if isinstance(obj, list):
            return [self._scrub(v) for v in obj]
        if isinstance(obj, dict):
            return {k: self._scrub(v) for k, v in obj.items()}
        return obj

    def _check_request(self, request: ModelRequest) -> None:
        params = request.params
        if request.phase == "preflight" and isinstance(params.get("tool_choice"), dict):
            # Preflight-only diagnostic: a forced function call to exercise
            # within-decision continuation.  Never used by experimental phases.
            params = {**params, "tool_choice": self.model_cfg.tool_choice}
        try:
            check_request_params(params, self.model_cfg)
        except ValueError as exc:
            raise ModelConfigurationError(str(exc)) from None
        markers = find_cache_breakpoints(request.input_items)
        if markers:
            raise ModelConfigurationError(
                f"cache_mode explicit_no_breakpoints forbids prompt_cache_breakpoint markers: {markers[:3]}"
            )

    def _backoff(self, attempt_no: int, retry_after_s: float | None) -> float:
        base = min(self._backoff_cap_s, self._backoff_base_s * (2 ** (attempt_no - 1)))
        delay = base + self._rng.uniform(0.0, 0.25 * base)
        return max(delay, retry_after_s or 0.0)

    def _classify(self, exc: BaseException) -> _Failure:
        if not isinstance(exc, Exception):  # CancelledError, KeyboardInterrupt, ...
            return _Failure("connection_error", "unknown", "interrupt", f"interrupted: {type(exc).__name__}")
        if isinstance(exc, openai.APITimeoutError):
            return _Failure("timeout", "unknown", "retry", "request timed out")
        if isinstance(exc, openai.APIConnectionError):
            return _Failure("connection_error", "unknown", "retry", f"connection error: {self._redact(str(exc))}")
        if isinstance(exc, openai.APIStatusError):
            status = exc.status_code
            rid = exc.request_id
            code = (exc.code or "") if isinstance(exc.code, str) else ""
            etype = (exc.type or "") if isinstance(getattr(exc, "type", None), str) else ""
            msg = self._redact(f"HTTP {status} ({etype or code or 'error'}): {exc.message}")
            retry_after = _retry_after_seconds(getattr(exc.response, "headers", None))
            if status == 429:
                if "insufficient_quota" in (code, etype):
                    return _Failure("rejected", "none", "config", "insufficient quota / billing: " + msg, status, rid)
                return _Failure("rate_limited", "none", "retry", msg, status, rid, retry_after)
            if status == 408:
                return _Failure("timeout", "none", "retry", msg, status, rid, retry_after)
            if status == 409:
                return _Failure("server_error", "none", "retry", msg, status, rid, retry_after)
            if status >= 500:
                return _Failure("server_error", "unknown", "retry", msg, status, rid, retry_after)
            return _Failure("rejected", "none", "config", msg, status, rid)
        if isinstance(exc, openai.APIResponseValidationError):
            return _Failure(
                "server_error", "unknown", "fatal_infra", "response failed SDK validation", exc.status_code
            )
        return _Failure(
            "connection_error",
            "unknown",
            "fatal_infra",
            f"unexpected adapter error {type(exc).__name__}: {self._redact(str(exc))}",
        )

    # ------------------------------------------------------------------ normalization

    @staticmethod
    def _normalize_usage(raw_usage: Any) -> tuple[Usage, bool]:
        """Provider usage -> ``Usage``; second value is False when usage is unusable."""
        if not isinstance(raw_usage, dict):
            return Usage(), False
        itd = raw_usage.get("input_tokens_details") or {}
        otd = raw_usage.get("output_tokens_details") or {}
        known = isinstance(raw_usage.get("input_tokens"), int) and isinstance(raw_usage.get("output_tokens"), int)
        inp = int(raw_usage.get("input_tokens") or 0)
        out = int(raw_usage.get("output_tokens") or 0)
        total = raw_usage.get("total_tokens")
        usage = Usage(
            input_tokens=inp,
            cached_input_tokens=int(itd.get("cached_tokens") or 0) if isinstance(itd, dict) else 0,
            cache_write_tokens=int(itd.get("cache_write_tokens") or 0) if isinstance(itd, dict) else 0,
            output_tokens=out,
            reasoning_tokens=int(otd.get("reasoning_tokens") or 0) if isinstance(otd, dict) else 0,
            total_tokens=int(total) if isinstance(total, int) else inp + out,
            raw=raw_usage,
        )
        return usage, known

    def _normalize(
        self, request: ModelRequest, response: Any, request_id: str | None, attempt_no: int, latency: float
    ) -> tuple[ModelResult, AttemptOutcome]:
        data = response.model_dump(mode="json", by_alias=True, exclude_unset=True)
        status_raw = data.get("status")
        status: Literal["completed", "incomplete", "failed"] = (
            status_raw if status_raw in ("completed", "incomplete", "failed") else "failed"
        )
        incomplete = data.get("incomplete_details")
        incomplete_reason = incomplete.get("reason") if isinstance(incomplete, dict) else None
        output_items = [
            it.model_dump(mode="json", by_alias=True, exclude_none=True, exclude_unset=True)
            for it in (response.output or [])
        ]
        output_items = self._scrub(output_items)
        tool_calls: list[ToolCallCandidate] = []
        texts: list[str] = []
        for item in output_items:
            kind = item.get("type")
            if kind == "function_call":
                call_id = item.get("call_id")
                name = item.get("name")
                args = item.get("arguments")
                complete = (
                    item.get("status") == "completed"
                    and status == "completed"
                    and isinstance(call_id, str)
                    and bool(call_id)
                    and isinstance(name, str)
                    and bool(name)
                    and isinstance(args, str)
                )
                tool_calls.append(
                    ToolCallCandidate.from_raw(
                        str(call_id or ""), str(name or ""), args if isinstance(args, str) else "", complete=complete
                    )
                )
            elif kind == "message":
                for part in item.get("content") or []:
                    if isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text"), str):
                        texts.append(part["text"])
        usage, usage_known = self._normalize_usage(data.get("usage"))
        actual_model = data.get("model") if isinstance(data.get("model"), str) else None
        response_id = data.get("id") if isinstance(data.get("id"), str) else None
        result = ModelResult(
            logical_id=request.logical_id,
            attempts=attempt_no,
            response_id=response_id,
            provider_request_id=request_id,
            requested_model=self.model_cfg.name,
            actual_model=actual_model,
            status=status,
            incomplete_reason=incomplete_reason,
            output_items=output_items,
            tool_calls=tool_calls,
            visible_text="".join(texts),
            usage=usage,
            latency_s=latency,
            adapter=self.name,
            raw_response=self._scrub(data),
        )
        outcome = AttemptOutcome(
            status="ok",
            charge="usage" if usage_known else "unknown",
            usage=usage if usage_known else None,
            http_status=200,
            provider_request_id=request_id,
            response_id=response_id,
            actual_model=actual_model,
            error=None if usage_known else "response carried no usable usage object",
            latency_s=latency,
        )
        return result, outcome

    # ------------------------------------------------------------------ public API

    async def generate(self, request: ModelRequest, recorder: AttemptRecorder) -> ModelResult:
        """One logical generation: up to ``max_request_attempts`` physical attempts."""
        self._check_request(request)
        payload = request.payload()
        max_attempts = self.limits.max_request_attempts
        last: _Failure | None = None
        for attempt_no in range(1, max_attempts + 1):
            attempt_id = recorder.begin_attempt(request, attempt_no)
            t0 = time.perf_counter()
            try:
                raw = await self._client_for_loop().responses.with_raw_response.create(**payload)
                request_id = raw.headers.get("x-request-id")
                response = raw.parse()
            except BaseException as exc:  # noqa: BLE001 - every attempt must be ended exactly once
                failure = self._classify(exc)
                recorder.end_attempt(
                    attempt_id,
                    AttemptOutcome(
                        status=failure.status,
                        charge=failure.charge,
                        http_status=failure.http_status,
                        provider_request_id=failure.request_id,
                        error=failure.message,
                        latency_s=time.perf_counter() - t0,
                    ),
                )
                if failure.kind == "interrupt":
                    raise
                if failure.kind == "config":
                    raise ModelConfigurationError(
                        f"{self.model_cfg.name}: {failure.message} (not retried; model unchanged)"
                    ) from None
                if failure.kind == "fatal_infra":
                    raise ModelInfrastructureError(f"{self.model_cfg.name}: {failure.message}") from None
                last = failure
                if attempt_no == max_attempts:
                    break
                wait = self._backoff(attempt_no, failure.retry_after_s)
                if wait > self._max_retry_wait_s:
                    raise ModelInfrastructureError(
                        f"{self.model_cfg.name}: server requested a {wait:.0f}s wait (> {self._max_retry_wait_s:.0f}s) "
                        f"after {attempt_no} attempt(s): {failure.message}"
                    ) from None
                await self._sleep(wait)
                continue
            latency = time.perf_counter() - t0
            try:
                result, outcome = self._normalize(request, response, request_id, attempt_no, latency)
            except Exception as exc:  # adapter defect: keep the possible charge, do not resample
                recorder.end_attempt(
                    attempt_id,
                    AttemptOutcome(
                        status="server_error",
                        charge="unknown",
                        http_status=200,
                        provider_request_id=request_id,
                        error=f"could not normalize response: {type(exc).__name__}",
                        latency_s=latency,
                    ),
                )
                raise ModelInfrastructureError(
                    f"{self.model_cfg.name}: could not normalize response ({type(exc).__name__})"
                ) from None
            if result.status == "failed":
                # A provider-side failure (HTTP 200 with status 'failed' or an unexpected
                # status) is infrastructure, not an agent decision: record its charge,
                # then retry or pause.  It never consumes the agent's decision allowance.
                recorder.end_attempt(attempt_id, outcome.model_copy(
                    update={"status": "server_error", "error": "provider returned a failed response"}))
                if attempt_no == max_attempts:
                    raise ModelInfrastructureError(
                        f"{self.model_cfg.name}: provider returned failed responses on {max_attempts} attempts"
                    )
                await self._sleep(min(self._backoff(attempt_no, None), self._max_retry_wait_s))
                continue
            recorder.end_attempt(attempt_id, outcome)
            return result
        assert last is not None
        raise ModelInfrastructureError(
            f"{self.model_cfg.name}: transport retries exhausted after {max_attempts} attempts; last: {last.message}"
        )

    async def count_input_tokens(self, request: ModelRequest) -> int:
        """Complete input tokens via ``POST /v1/responses/input_tokens``.

        Uses the same model, reasoning and tool settings, the complete input
        items (replayable continuation included) and tool schemas.  Any
        unverifiable count raises ``InputCountUnavailable``.
        """
        self._check_request(request)
        kwargs = {**count_params(request.params), "input": request.input_items, "tools": request.tools}
        max_attempts = self.limits.max_request_attempts
        last: _Failure | None = None
        for attempt_no in range(1, max_attempts + 1):
            try:
                counted = await self._client_for_loop().responses.input_tokens.count(**kwargs)
            except BaseException as exc:  # noqa: BLE001
                failure = self._classify(exc)
                if failure.kind == "interrupt":
                    raise
                if failure.kind != "retry":
                    raise InputCountUnavailable(f"input token counting failed: {failure.message}") from None
                last = failure
                if attempt_no == max_attempts:
                    break
                wait = self._backoff(attempt_no, failure.retry_after_s)
                if wait > self._max_retry_wait_s:
                    break
                await self._sleep(wait)
                continue
            tokens = getattr(counted, "input_tokens", None)
            if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0:
                raise InputCountUnavailable("input token counting returned no valid input_tokens value")
            return tokens
        raise InputCountUnavailable(
            f"input token counting failed after {max_attempts} attempts: {last.message if last else 'unknown'}"
        )
