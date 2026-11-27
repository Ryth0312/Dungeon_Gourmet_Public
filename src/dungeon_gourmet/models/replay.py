"""Replay of recorded model results (plan sections 6.2 and 11 M3).

Research rule: *exact replay means replaying recorded responses, not asking an
API to produce the same tokens again.*  ``ReplayAdapter`` returns a recorded
``ModelResult`` unchanged, but only when the request's logical id is known and
its complete payload hash equals the hash recorded with the original request.
Any divergence (different history window, tool schemas, model params or
continuation items) raises ``ReplayMismatch`` instead of silently returning a
response produced for a different input.  Replay makes no provider request, so
its single recorded attempt has charge ``"none"``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from .base import AttemptOutcome, AttemptRecorder, ModelConfigurationError, ModelRequest, ModelResult


class ReplayMismatch(ModelConfigurationError):
    """The request has no recording, or its payload differs from the recorded one."""


class ReplayAdapter:
    """Serve recorded results keyed by logical id, guarded by payload hash."""

    name = "replay"

    def __init__(
        self,
        recorded: Mapping[str, tuple[str, ModelResult]],
        input_counts: Mapping[str, tuple[str, int]] | None = None,
    ) -> None:
        self._recorded: dict[str, tuple[str, ModelResult]] = dict(recorded)
        # logical id -> (payload hash, complete input tokens counted at collection time)
        self._counts: dict[str, tuple[str, int]] = dict(input_counts or {})
        for logical_id, (_, result) in self._recorded.items():
            if result.logical_id != logical_id:
                raise ValueError(
                    f"recording keyed {logical_id!r} holds a result for logical id {result.logical_id!r}"
                )

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[ModelRequest, ModelResult]]) -> "ReplayAdapter":
        """Build from (original request, its result) pairs; duplicate ids are rejected."""
        recorded: dict[str, tuple[str, ModelResult]] = {}
        for request, result in pairs:
            if request.logical_id in recorded:
                raise ValueError(f"duplicate recording for logical id {request.logical_id!r}")
            recorded[request.logical_id] = (request.payload_hash(), result)
        return cls(recorded)

    def __len__(self) -> int:
        return len(self._recorded)

    def _lookup(self, request: ModelRequest) -> ModelResult:
        entry = self._recorded.get(request.logical_id)
        if entry is None:
            raise ReplayMismatch(f"no recorded result for logical id {request.logical_id!r}")
        recorded_hash, result = entry
        actual_hash = request.payload_hash()
        if actual_hash != recorded_hash:
            raise ReplayMismatch(
                f"payload hash mismatch for logical id {request.logical_id!r}: "
                f"recorded {recorded_hash[:16]}..., replayed request {actual_hash[:16]}..."
            )
        return result

    async def generate(self, request: ModelRequest, recorder: AttemptRecorder) -> ModelResult:
        result = self._lookup(request)  # mismatch raises before any attempt is recorded
        attempt_id = recorder.begin_attempt(request, 1)
        recorder.end_attempt(
            attempt_id,
            AttemptOutcome(
                status="ok",
                charge="none",
                usage=result.usage,
                provider_request_id=result.provider_request_id,
                response_id=result.response_id,
                actual_model=result.actual_model,
                latency_s=0.0,
            ),
        )
        return result

    async def count_input_tokens(self, request: ModelRequest) -> int:
        """The count recorded at collection time (hash-checked).

        A request that ended its branch on an input limit has a recorded count
        but no generated result; replaying it must reproduce that ending.
        """
        entry = self._counts.get(request.logical_id)
        if entry is not None:
            recorded_hash, n = entry
            if recorded_hash != request.payload_hash():
                raise ReplayMismatch(f"payload hash mismatch for counted request {request.logical_id!r}")
            return n
        return self._lookup(request).usage.input_tokens
