"""Provider request parameters shared by every adapter (plan sections 2 and 6.1).

Research rules implemented here:

* **One model configuration for all conditions.**  ``build_request_params`` is
  the single place where provider keyword arguments are derived from
  ``ModelConfig``.  Mock, replay and live adapters all receive the dict it
  returns inside ``ModelRequest.params``, so the payload that is hashed,
  recorded and (for Luna) sent is identical across adapters and conditions.
* **No unverified sampling controls.**  ``temperature``, ``top_p`` and ``seed``
  are never sent; their effect on determinism is not verified for Luna.
* **No provider-side state or context management.**  ``conversation``,
  ``previous_response_id``, ``background``, ``context_management`` and
  automatic truncation are never sent.  The only model input is the explicit
  ``input`` list built by the context manager under the assigned memory
  condition.
* **Explicit caching with zero breakpoints** (``cache_mode:
  explicit_no_breakpoints``): ``prompt_cache_options={"mode": "explicit"}``
  and no ``prompt_cache_breakpoint`` markers anywhere in the input, so the
  request neither reads nor writes the prompt cache.
* ``store=False`` plus ``include=["reasoning.encrypted_content"]`` so that
  reasoning items can be passed back *within* one decision episode.  Discarding
  them at the next environment-action boundary is the context manager's job;
  ``store=False`` alone is not an isolation guarantee.
"""

from __future__ import annotations

from typing import Any

from ..config import ModelConfig

#: Keys that must never appear in a provider payload built by this project.
FORBIDDEN_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "seed",
        "conversation",
        "previous_response_id",
        "truncation",
        "context_management",
        "background",
        "background_options",
        "prompt_cache_key",
        "prompt_cache_retention",
        "instructions",
        "prompt",
        "stream_options",
        "max_tool_calls",
        "service_tier",
        "metadata",
        "user",
        "safety_identifier",
    }
)

#: Keys of ``build_request_params`` that the input-token counting endpoint
#: (``POST /v1/responses/input_tokens``) accepts.  ``max_output_tokens``,
#: ``store``, ``include`` and ``prompt_cache_options`` do not change the input
#: token count and are not accepted by that endpoint.
COUNT_PARAM_KEYS: tuple[str, ...] = ("model", "reasoning", "parallel_tool_calls", "tool_choice")

#: The provider-side representation of ``cache_mode``.
CACHE_MODE_OPTIONS: dict[str, dict[str, str]] = {
    "explicit_no_breakpoints": {"mode": "explicit"},
}


def build_request_params(model_cfg: ModelConfig) -> dict[str, Any]:
    """Exact provider keyword arguments other than ``input`` and ``tools``.

    The returned dict is a fresh object; callers may store it in a
    ``ModelRequest`` without aliasing another request's params.
    """
    if not model_cfg.name or not model_cfg.name.strip():
        raise ValueError("model name must be non-empty")
    if model_cfg.parallel_tool_calls is not False:  # guarded by the config type as well
        raise ValueError("parallel_tool_calls must be False")
    if model_cfg.store is not False:
        raise ValueError("store must be False")
    if model_cfg.stream is not False:
        raise ValueError("stream must be False")
    try:
        cache_options = dict(CACHE_MODE_OPTIONS[model_cfg.cache_mode])
    except KeyError:  # pragma: no cover - guarded by the config Literal
        raise ValueError(f"unsupported cache_mode {model_cfg.cache_mode!r}") from None
    return {
        "model": model_cfg.name,
        "reasoning": {"effort": model_cfg.reasoning_effort},
        "max_output_tokens": model_cfg.max_output_tokens,
        "parallel_tool_calls": False,
        "tool_choice": model_cfg.tool_choice,
        "store": False,
        "prompt_cache_options": cache_options,
        "include": ["reasoning.encrypted_content"],
    }


def count_params(params: dict[str, Any]) -> dict[str, Any]:
    """The subset of ``params`` accepted by the input-token counting endpoint.

    Counting must use the same model, reasoning and tool settings as the
    generation request so the count covers the complete input (tools and
    replayable continuation items are passed separately as ``tools`` and
    ``input``).
    """
    return {k: params[k] for k in COUNT_PARAM_KEYS if k in params}


CACHE_BREAKPOINT_KEY = "prompt_cache_breakpoint"


def find_cache_breakpoints(obj: Any, _path: str = "input") -> list[str]:
    """Paths of every ``prompt_cache_breakpoint`` marker inside ``obj``.

    Under ``explicit_no_breakpoints`` the complete input must contain none;
    otherwise the request could write or read the prompt cache.
    """
    found: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            here = f"{_path}.{key}"
            if key == CACHE_BREAKPOINT_KEY:
                found.append(here)
            found.extend(find_cache_breakpoints(value, here))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            found.extend(find_cache_breakpoints(value, f"{_path}[{i}]"))
    return found


def check_request_params(params: dict[str, Any], model_cfg: ModelConfig) -> None:
    """Raise ``ValueError`` unless ``params`` is exactly the configured set.

    This rejects a silent model override first (with a specific message), then
    any other deviation: a changed reasoning effort or output cap, a forbidden
    key such as ``temperature``, or any unexpected extra key.
    """
    requested = params.get("model")
    if requested != model_cfg.name:
        raise ValueError(
            f"silent model override rejected: request model {requested!r} != configured {model_cfg.name!r}"
        )
    forbidden = sorted(FORBIDDEN_PARAM_KEYS & set(params))
    if forbidden:
        raise ValueError(f"forbidden provider parameters present: {forbidden}")
    expected = build_request_params(model_cfg)
    if params != expected:
        diff = sorted(k for k in set(params) | set(expected) if params.get(k) != expected.get(k))
        raise ValueError(f"request params differ from the configured model settings: {diff}")
