"""Deterministic offline model adapter (plan sections 3, 6.1 and 11 M3).

Research rules implemented here:

* **No network, ever.**  ``MockAdapter`` never constructs an HTTP client.  Its
  token usage comes from the pinned local tokenizer, and its ids are derived
  from the logical request id, so the same request always yields the same
  ``ModelResult``.
* **Same payload contract as the live adapter.**  The adapter receives the
  same ``ModelRequest`` (built with ``models.params.build_request_params``)
  and reports exactly one physical attempt to the ``AttemptRecorder`` (begin
  before generation, end after), so ledger and recovery code paths are
  exercised offline.
* **Provider-shaped output.**  Output items mimic the Responses API: an opaque
  reasoning item first (carrying fake ``encrypted_content`` so reasoning
  isolation can be tested), an optional assistant message, then
  ``function_call`` items.  A truncated call (``MockTurn.truncated_call``) has
  status ``incomplete`` and cut-off JSON, and its candidate is never
  executable.
* **Development policies are not models of Luna.**  ``HeuristicPolicy`` reads
  only the public request payload (input items and tool schemas).  Its output
  is a development artifact and must never be reported as a Luna result.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..env.types import OPERATIONS
from ..tokens import count_tokens
from ..util import canonical_json, sha256_hex, stable_int
from .base import (
    AttemptOutcome,
    AttemptRecorder,
    ModelConfigurationError,
    ModelRequest,
    ModelResult,
    ToolCallCandidate,
    Usage,
)
from .params import find_cache_breakpoints

#: Fixed number of synthetic reasoning tokens per mock response.
MOCK_REASONING_TOKENS = 8

ToolCallSpec = tuple[str, dict[str, Any] | str]


class ScriptExhausted(RuntimeError):
    """A ``ScriptedPolicy`` was asked for more turns than it was given."""


@dataclass(frozen=True)
class MockTurn:
    """One scripted model response.

    ``tool_calls`` holds ``(name, arguments)`` pairs; ``arguments`` is a dict
    (serialized canonically) or a raw string sent verbatim, which allows
    malformed-JSON fixtures.  ``truncated_call=True`` cuts the *last* call's
    JSON in half and marks it ``incomplete``; it implies an incomplete
    response (reason ``max_output_tokens`` unless given).
    """

    tool_calls: list[ToolCallSpec] = field(default_factory=list)
    text: str = ""
    status: Literal["completed", "incomplete", "failed"] = "completed"
    incomplete_reason: str | None = None
    truncated_call: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "tool_calls", list(self.tool_calls))
        if self.truncated_call:
            if not self.tool_calls:
                raise ValueError("truncated_call requires at least one tool call")
            if self.status == "completed":
                object.__setattr__(self, "status", "incomplete")
        if self.status == "incomplete" and self.incomplete_reason is None:
            object.__setattr__(self, "incomplete_reason", "max_output_tokens")
        if self.status != "incomplete" and self.incomplete_reason is not None:
            raise ValueError("incomplete_reason is only meaningful for an incomplete response")


MockPolicy = Callable[[ModelRequest], MockTurn]


def _args_json(arguments: dict[str, Any] | str) -> str:
    if isinstance(arguments, str):
        return arguments
    return canonical_json(arguments)


def _truncate_json(text: str) -> str:
    """Cut serialized arguments so they cannot parse as a complete object."""
    cut = text[: max(1, len(text) // 2)]
    try:
        json.loads(cut)
    except (json.JSONDecodeError, ValueError):
        return cut
    return cut + "{"  # pragma: no cover - only for pathological inputs


class MockAdapter:
    """Offline adapter that turns a policy's ``MockTurn`` into a ``ModelResult``."""

    def __init__(self, policy: MockPolicy, name: str = "mock", model_name: str | None = None) -> None:
        self.policy = policy
        self.name = name
        self.model_name = model_name

    def _check_model(self, request: ModelRequest) -> str:
        requested = request.params.get("model")
        if not isinstance(requested, str) or not requested:
            raise ModelConfigurationError("request params carry no model name")
        if self.model_name is not None and requested != self.model_name:
            raise ModelConfigurationError(
                f"silent model override rejected: request model {requested!r} != adapter model {self.model_name!r}"
            )
        markers = find_cache_breakpoints(request.input_items)
        if markers:
            raise ModelConfigurationError(f"prompt_cache_breakpoint markers are not allowed: {markers[:3]}")
        return requested

    async def count_input_tokens(self, request: ModelRequest) -> int:
        """Local count of the complete canonical payload (tools and items included)."""
        self._check_model(request)
        return count_tokens(canonical_json(request.payload()))

    async def generate(self, request: ModelRequest, recorder: AttemptRecorder) -> ModelResult:
        requested = self._check_model(request)
        attempt_id = recorder.begin_attempt(request, 1)
        try:  # every begun attempt is ended exactly once, even if the policy fails
            turn = self.policy(request)
            if not isinstance(turn, MockTurn):
                raise TypeError(f"mock policy returned {type(turn).__name__}, expected MockTurn")
            result = self._build_result(request, requested, turn)
        except BaseException as exc:
            recorder.end_attempt(
                attempt_id,
                AttemptOutcome(status="rejected", charge="none", error=f"mock generation failed: {type(exc).__name__}"),
            )
            raise
        recorder.end_attempt(
            attempt_id,
            AttemptOutcome(
                status="ok",
                charge="usage",
                usage=result.usage,
                provider_request_id=result.provider_request_id,
                response_id=result.response_id,
                actual_model=result.actual_model,
                latency_s=0.0,
            ),
        )
        return result

    def _build_result(self, request: ModelRequest, requested: str, turn: MockTurn) -> ModelResult:
        h = sha256_hex(f"mock|{request.logical_id}")[:20]
        output_items: list[dict[str, Any]] = [
            {"type": "reasoning", "id": f"rs_mock_{h}", "summary": [], "encrypted_content": f"mock-enc-{h}"}
        ]
        if turn.text:
            output_items.append(
                {
                    "type": "message",
                    "id": f"msg_mock_{h}",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": turn.text, "annotations": []}],
                }
            )
        candidates: list[ToolCallCandidate] = []
        out_tokens = MOCK_REASONING_TOKENS + (count_tokens(turn.text) if turn.text else 0)
        last = len(turn.tool_calls) - 1
        for i, (name, arguments) in enumerate(turn.tool_calls):
            args = _args_json(arguments)
            item_status = "completed"
            if turn.truncated_call and i == last:
                args = _truncate_json(args)
                item_status = "incomplete"
            call_id = f"call_mock_{h}_{i}"
            output_items.append(
                {
                    "type": "function_call",
                    "id": f"fc_mock_{h}_{i}",
                    "call_id": call_id,
                    "name": name,
                    "arguments": args,
                    "status": item_status,
                }
            )
            candidates.append(
                ToolCallCandidate.from_raw(
                    call_id, name, args, complete=(item_status == "completed" and turn.status == "completed")
                )
            )
            out_tokens += count_tokens(name) + count_tokens(args)
        max_out = request.params.get("max_output_tokens")
        if turn.status == "incomplete" and turn.incomplete_reason == "max_output_tokens" and isinstance(max_out, int):
            out_tokens = max_out  # a length stop consumes the whole output allowance
        input_tokens = count_tokens(canonical_json(request.payload()))
        reasoning = min(MOCK_REASONING_TOKENS, out_tokens)
        raw_usage = {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": out_tokens,
            "output_tokens_details": {"reasoning_tokens": reasoning},
            "total_tokens": input_tokens + out_tokens,
        }
        usage = Usage(
            input_tokens=input_tokens,
            output_tokens=out_tokens,
            reasoning_tokens=reasoning,
            total_tokens=input_tokens + out_tokens,
            raw=raw_usage,
        )
        response_id = f"resp_mock_{h}"
        raw_response = {
            "id": response_id,
            "object": "response",
            "model": requested,
            "status": turn.status,
            "incomplete_details": {"reason": turn.incomplete_reason} if turn.incomplete_reason else None,
            "output": output_items,
            "usage": raw_usage,
            "synthetic": True,
        }
        return ModelResult(
            logical_id=request.logical_id,
            attempts=1,
            response_id=response_id,
            provider_request_id=f"req_mock_{h}",
            requested_model=requested,
            actual_model=f"mock:{requested}",  # never reported as a real model identity
            status=turn.status,
            incomplete_reason=turn.incomplete_reason,
            output_items=output_items,
            tool_calls=candidates,
            visible_text=turn.text,
            usage=usage,
            latency_s=0.0,
            adapter=self.name,
            raw_response=raw_response,
        )


class ScriptedPolicy:
    """Return the given turns in order; raise ``ScriptExhausted`` afterwards."""

    def __init__(self, turns: Iterable[MockTurn]) -> None:
        self._turns = list(turns)
        self._next = 0
        self.requests: list[ModelRequest] = []

    @property
    def remaining(self) -> int:
        return len(self._turns) - self._next

    def __call__(self, request: ModelRequest) -> MockTurn:
        self.requests.append(request)
        if self._next >= len(self._turns):
            raise ScriptExhausted(f"script exhausted after {len(self._turns)} turns")
        turn = self._turns[self._next]
        self._next += 1
        return turn


# --------------------------------------------------------------------------- heuristic policy


_ITEM_LINE = re.compile(r"^- ([^\s:]+): (.*)$")
_STEP = re.compile(r"Step (\d+)\.")
_SATIETY = re.compile(r"satiety (\d+)/(\d+)")
_UNITS = re.compile(r"\((\d+) units?;")
_OPERATIONS_LINE = re.compile(r"^Operations: (.*?)\.?$")
_WORD = re.compile(r"[A-Za-z][A-Za-z-]{3,}")
_ERROR_MARKERS = ("error", "rejected", "denied", "not permitted", "not allowed", "invalid", "unavailable")
_ENV_TOOLS = ("inspect", "process", "combine", "consume", "move")


@dataclass(frozen=True)
class _ItemLine:
    item_id: str
    is_ration: bool
    units: int | None
    processed: bool
    description: str


@dataclass(frozen=True)
class _Observation:
    step: int
    satiety: int | None
    items: tuple[_ItemLine, ...]
    operations: tuple[str, ...]
    latest_event: str | None


@dataclass(frozen=True)
class _ChainCall:
    name: str
    arguments: dict[str, Any] | None
    output: str | None


def _message_text(item: dict[str, Any]) -> str | None:
    if "role" not in item:
        return None
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)]
        return "\n".join(parts)
    return None


def _tool_name(tool: dict[str, Any]) -> str | None:
    name = tool.get("name")
    if isinstance(name, str):
        return name
    fn = tool.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    return None


def _tool_properties(tool: dict[str, Any]) -> dict[str, Any] | None:
    params = tool.get("parameters")
    if params is None and isinstance(tool.get("function"), dict):
        params = tool["function"].get("parameters")
    if isinstance(params, dict) and isinstance(params.get("properties"), dict):
        return params["properties"]
    return None


def _parse_observation(text: str) -> _Observation | None:
    anchor = text.rfind("Accessible items")
    if anchor < 0:
        return None
    steps = _STEP.findall(text[:anchor])
    sat = _SATIETY.findall(text[:anchor])
    lines = text[anchor:].splitlines()
    items: list[_ItemLine] = []
    idx = 1
    # Item lines are the contiguous "- ..." block right under the header.
    while idx < len(lines) and lines[idx].startswith("- "):
        m = _ITEM_LINE.match(lines[idx])
        if m:  # "- none" has no colon and is skipped
            item_id, rest = m.group(1), m.group(2)
            units_m = _UNITS.search(rest)
            items.append(
                _ItemLine(
                    item_id=item_id,
                    is_ration="emergency ration" in rest,
                    units=int(units_m.group(1)) if units_m else None,
                    processed="[unprocessed]" not in rest,
                    description=rest,
                )
            )
        idx += 1
    operations: tuple[str, ...] = OPERATIONS
    latest: str | None = None
    for line in lines[idx:]:
        om = _OPERATIONS_LINE.match(line)
        if om:
            operations = tuple(o.strip() for o in om.group(1).split(",") if o.strip()) or OPERATIONS
        elif line.startswith("Latest event:"):
            latest = line[len("Latest event:") :].strip()
            break  # the observation's last line; capability/budget text follows
    return _Observation(
        step=int(steps[-1]) if steps else 0,
        satiety=int(sat[-1][0]) if sat else None,
        items=tuple(items),
        operations=operations,
        latest_event=latest,
    )


def _is_error(output: str | None) -> bool:
    if output is None:
        return False
    try:
        parsed = json.loads(output)
    except (json.JSONDecodeError, ValueError):
        parsed = None
    if isinstance(parsed, dict) and parsed.get("ok") is False:
        return True
    low = output.lower()
    return any(marker in low for marker in _ERROR_MARKERS)


def _rotate(seq: Sequence[Any], k: int) -> list[Any]:
    if not seq:
        return []
    k %= len(seq)
    return list(seq[k:]) + list(seq[:k])


class HeuristicPolicy:
    """Deterministic offline explorer for development runs (not a model of Luna).

    It reads only ``request.input_items`` and ``request.tools`` (the public
    payload).  For exploration it parses the latest observation in the last
    user message (``Step N.``, the ``- <id>: ...`` lines under ``Accessible
    items``) and cycles inspect -> process -> consume -> move by step number,
    carrying rations and up to four single-unit ingredients when moving.  It
    occasionally writes a file (when the payload states ``File access:
    read/write``) or searches (``File access: read-only``).  Every environment
    call already attempted in the current decision chain is skipped, so a
    rejected action leads to a different one.  When ``submit_prediction`` is
    offered it may search once, then submits a deterministic prediction.
    """

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    # -- payload reading -------------------------------------------------

    @staticmethod
    def _split(request: ModelRequest) -> tuple[list[str], list[_ChainCall]]:
        """User-message texts and the current decision's call chain."""
        items = request.input_items
        last_user = -1
        user_texts: list[str] = []
        for idx, it in enumerate(items):
            if it.get("role") == "user":
                text = _message_text(it)
                if text is not None:
                    user_texts.append(text)
                    last_user = idx
        outputs: dict[str, str] = {}
        calls: list[tuple[str, str, str]] = []
        for it in items[last_user + 1 :]:
            if it.get("type") == "function_call":
                calls.append((str(it.get("call_id")), str(it.get("name")), str(it.get("arguments", ""))))
            elif it.get("type") == "function_call_output":
                out = it.get("output")
                outputs[str(it.get("call_id"))] = out if isinstance(out, str) else canonical_json(out)
        chain = []
        for call_id, name, args in calls:
            parsed = ToolCallCandidate.from_raw(call_id, name, args).arguments
            chain.append(_ChainCall(name=name, arguments=parsed, output=outputs.get(call_id)))
        return user_texts, chain

    @staticmethod
    def _all_text(request: ModelRequest) -> str:
        texts = [_message_text(it) for it in request.input_items]
        return "\n".join(t for t in texts if t)

    @staticmethod
    def _conform(name: str, args: dict[str, Any], tools: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Fit arguments to the offered strict schema: drop unknown keys, null missing ones."""
        props = _tool_properties(tools.get(name, {}))
        if props is None:
            return dict(args)
        return {k: args.get(k) for k in props}

    # -- policy ----------------------------------------------------------

    def __call__(self, request: ModelRequest) -> MockTurn:
        tools = {n: t for t in request.tools if (n := _tool_name(t))}
        user_texts, chain = self._split(request)
        all_text = self._all_text(request)

        def call(name: str, args: dict[str, Any]) -> MockTurn:
            return MockTurn(tool_calls=[(name, self._conform(name, args, tools))])

        if "submit_prediction" in tools:
            return self._predict(user_texts[-1] if user_texts else "", chain, tools, all_text, call)

        obs = None
        for text in reversed(user_texts):
            obs = _parse_observation(text)
            if obs is not None:
                break
        if obs is None:
            if "move" in tools and not any(c.name == "move" for c in chain):
                return call("move", {"carry_item_ids": []})
            return MockTurn(text="No observation found.")

        memory_used = any(c.name.startswith("files_") for c in chain)
        if not memory_used and stable_int(self.seed, "memory", obs.step) % 4 == 0:
            if "File access: read/write" in all_text and "files_write" in tools:
                content = obs.latest_event or f"Step {obs.step}."
                return call("files_write", {"path": f"notes/step_{obs.step:04d}.txt", "content": content})
            if "File access: read-only" in all_text and "files_search" in tools:
                query = self._query(obs.latest_event or "", obs.step)
                return call("files_search", {"query": query, "limit": 5})

        attempted = {
            (c.name, canonical_json(c.arguments) if c.arguments is not None else None)
            for c in chain
            if c.name in _ENV_TOOLS
        }
        for name, args in self._env_candidates(obs):
            if name not in tools:
                continue
            conformed = self._conform(name, args, tools)
            if (name, canonical_json(conformed)) in attempted:
                continue
            return MockTurn(tool_calls=[(name, conformed)])
        return MockTurn(text="No untried action remains.")

    def _query(self, text: str, salt: Any) -> str:
        words = [w.lower() for w in _WORD.findall(text)]
        if not words:
            return "room"
        k = stable_int(self.seed, "query", salt) % len(words)
        return " ".join(_rotate(words, k)[:3])

    def _env_candidates(self, obs: _Observation) -> list[tuple[str, dict[str, Any]]]:
        ingredients = [it for it in obs.items if not it.is_ration]
        rations = [it for it in obs.items if it.is_ration]
        rot = stable_int(self.seed, "items", obs.step)
        ingredients_r = _rotate(ingredients, rot)
        singles = [it for it in ingredients_r if it.units == 1]
        ops = _rotate(list(obs.operations), stable_int(self.seed, "ops", obs.step))

        inspect = [("inspect", {"item_id": it.item_id}) for it in ingredients_r]
        process = [("process", {"item_id": it.item_id, "operation": op}) for it in ingredients_r for op in ops]
        consume: list[tuple[str, dict[str, Any]]] = []
        if len(singles) >= 2 and stable_int(self.seed, "combine", obs.step) % 3 == 0:
            consume.append(("combine", {"item_id_a": singles[0].item_id, "item_id_b": singles[1].item_id}))
        hungry = obs.satiety is not None and obs.satiety < 25
        processed = [it for it in ingredients_r if it.processed]
        raw = [it for it in ingredients_r if not it.processed]
        eat_order = (rations + processed + raw) if hungry else (processed + raw + rations)
        consume.extend(("consume", {"item_id": it.item_id}) for it in eat_order)
        carry_singles = [it.item_id for it in ingredients if it.units == 1][:4]
        ration_ids = [it.item_id for it in rations]
        move = [
            ("move", {"carry_item_ids": ration_ids + carry_singles}),
            ("move", {"carry_item_ids": ration_ids}),
            ("move", {"carry_item_ids": []}),
        ]
        phases = [inspect, process, consume, move]
        start = (obs.step + self.seed) % 4
        ordered: list[tuple[str, dict[str, Any]]] = []
        seen: set[str] = set()
        for phase in _rotate(phases, start):
            for name, args in phase:
                key = name + canonical_json(args)
                if key not in seen:
                    seen.add(key)
                    ordered.append((name, args))
        return ordered

    def _predict(
        self,
        question: str,
        chain: list[_ChainCall],
        tools: dict[str, dict[str, Any]],
        all_text: str,
        call: Callable[[str, dict[str, Any]], MockTurn],
    ) -> MockTurn:
        searched = any(c.name == "files_search" for c in chain)
        can_read = "File access: read" in all_text  # read-only or read/write
        if (
            not searched
            and can_read
            and "files_search" in tools
            and stable_int(self.seed, "q-search", question) % 2 == 0
        ):
            return call("files_search", {"query": self._query(question, question), "limit": 5})
        submits = [c for c in chain if c.name == "submit_prediction"]
        harmful = stable_int(self.seed, "q-label", question) % 2 == 1
        args: dict[str, Any] = {
            "harmful": harmful,
            "health_delta": -8 if harmful else 6,
            "satiety_delta": 5 + stable_int(self.seed, "q-satiety", question) % 20,
            "p_harmful": 0.7 if harmful else 0.3,
        }
        if submits and _is_error(submits[-1].output):
            args["p_harmful"] = None  # react to a rejected submission with a simpler answer
        return call("submit_prediction", args)
