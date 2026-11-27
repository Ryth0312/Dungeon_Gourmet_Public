"""Provider-independent model interface.

The adapter only obtains and normalizes a model response.  It never executes a
tool, touches the simulator, performs retrieval, or chooses a fallback model.
Every *physical* attempt is reported to an ``AttemptRecorder`` (the spend
ledger) before it is sent and after it ends, so retries and unknown charges are
never invisible.
"""

from __future__ import annotations

import json
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ..util import hash_obj

Phase = Literal[
    "exploration",
    "evaluation",
    "no_experience",
    "intervention_prediction",
    "intervention_action",
    "preflight",
]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Usage(_M):
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0  # already includes reasoning tokens
    reasoning_tokens: int = 0
    total_tokens: int = 0
    raw: dict[str, Any] = Field(default_factory=dict)

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_input_tokens - self.cache_write_tokens)


class ToolCallCandidate(_M):
    call_id: str
    name: str
    arguments_json: str
    arguments: dict[str, Any] | None = None  # None when JSON is malformed / not an object
    parse_error: str | None = None
    complete: bool = True  # False for a truncated / in-progress function_call item

    @classmethod
    def from_raw(cls, call_id: str, name: str, arguments_json: str, complete: bool = True) -> "ToolCallCandidate":
        try:
            parsed = json.loads(arguments_json)
            if not isinstance(parsed, dict):
                return cls(call_id=call_id, name=name, arguments_json=arguments_json,
                           parse_error="arguments are not a JSON object", complete=complete)
            try:  # lone surrogates are valid JSON escapes but cannot be stored as UTF-8
                json.dumps(parsed, ensure_ascii=False).encode("utf-8")
            except UnicodeEncodeError:
                return cls(call_id=call_id, name=name, arguments_json=arguments_json.encode(
                    "utf-8", "backslashreplace").decode("utf-8"),
                    parse_error="arguments contain invalid Unicode", complete=complete)
            return cls(call_id=call_id, name=name, arguments_json=arguments_json, arguments=parsed, complete=complete)
        except (json.JSONDecodeError, TypeError) as exc:
            return cls(call_id=call_id, name=name, arguments_json=arguments_json,
                       parse_error=f"malformed JSON: {exc.msg if hasattr(exc, 'msg') else exc}", complete=complete)


class ModelRequest(_M):
    logical_id: str
    run_id: str
    phase: Phase
    input_items: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    params: dict[str, Any]  # exact provider kwargs other than input/tools (model, reasoning, ...)
    model_config_hash: str

    def payload(self) -> dict[str, Any]:
        """The complete provider payload (what is actually sent)."""
        return {**self.params, "input": self.input_items, "tools": self.tools}

    def payload_hash(self) -> str:
        return hash_obj(self.payload())


class ModelResult(_M):
    logical_id: str
    attempts: int = 1
    response_id: str | None = None
    provider_request_id: str | None = None
    requested_model: str
    actual_model: str | None = None
    status: Literal["completed", "incomplete", "failed"] = "completed"
    incomplete_reason: str | None = None
    # Replayable output items exactly as returned (reasoning items included);
    # they may be passed back within the same decision episode only.
    output_items: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[ToolCallCandidate] = Field(default_factory=list)
    visible_text: str = ""
    usage: Usage = Field(default_factory=Usage)
    latency_s: float = 0.0
    adapter: str = ""
    raw_response: dict[str, Any] = Field(default_factory=dict)  # researcher-only


class AttemptOutcome(_M):
    """What happened to one physical attempt."""

    status: Literal["ok", "rate_limited", "server_error", "connection_error", "timeout", "rejected"]
    # ``charge``: "usage" -> reconcile from usage; "none" -> provider did not bill
    # (e.g. 429 / 4xx); "unknown" -> keep the reservation as a possible charge.
    charge: Literal["usage", "none", "unknown"]
    usage: Usage | None = None
    http_status: int | None = None
    provider_request_id: str | None = None
    response_id: str | None = None
    actual_model: str | None = None
    error: str | None = None
    latency_s: float = 0.0


class AttemptRecorder(Protocol):
    def begin_attempt(self, request: ModelRequest, attempt_no: int) -> str:
        """Reserve spend and record the attempt; returns attempt_id.

        Raises ``SpendCapExceeded`` if the reservation would exceed the cap.
        """

    def end_attempt(self, attempt_id: str, outcome: AttemptOutcome) -> None:
        """Reconcile the reservation with the outcome."""


class NullRecorder:
    """Recorder for unit tests that do not exercise the ledger."""

    def __init__(self) -> None:
        self.attempts: list[tuple[str, int, AttemptOutcome | None]] = []

    def begin_attempt(self, request: ModelRequest, attempt_no: int) -> str:
        aid = f"{request.logical_id}#a{attempt_no}"
        self.attempts.append((aid, attempt_no, None))
        return aid

    def end_attempt(self, attempt_id: str, outcome: AttemptOutcome) -> None:
        self.attempts = [(a, n, outcome if a == attempt_id else o) for a, n, o in self.attempts]


class ModelError(Exception):
    """Base class for adapter failures that produced no usable result."""


class ModelInfrastructureError(ModelError):
    """Transport retries exhausted (connection/429/5xx/timeout): pause the branch."""


class ModelConfigurationError(ModelError):
    """Authentication, permission, missing model, or bad request: stop; never switch models."""


class SpendCapExceeded(ModelError):
    """A reservation would exceed the configured dollar cap: pause collection."""


class InputCountUnavailable(ModelError):
    """Complete input counting could not be verified: pause as a configuration problem."""


class ModelAdapter(Protocol):
    name: str

    async def generate(self, request: ModelRequest, recorder: AttemptRecorder) -> ModelResult: ...

    async def count_input_tokens(self, request: ModelRequest) -> int:
        """Complete input tokens of the payload (tools + replayable items included)."""
        ...
