"""Visible-history window and request construction (plan 5.3, 6.2).

Three things are kept strictly apart:

1. ``visible_history`` — committed ``HistoryBlock`` records of past visible
   exchanges (a tool call with its result, plus any visible assistant text).
2. ``current_turn_items`` — provider continuation items (reasoning items,
   function calls, function outputs) for the *current* decision only.  They are
   discarded at every environment-action boundary.
3. Researcher logs (database) — never a model input source.

At a decision start the runner selects the longest *suffix* of complete
blocks whose canonical text fits ``history_text_tokens`` under the rule
``sum(block.tokens) + (n - 1) * SEP_TOKENS <= budget``.  A block is atomic, so
a call is never separated from its result.  No summary is ever generated.  The
base prefix (instructions, selected history, current observation, capability
and budget text) is frozen for the whole decision episode.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from ..tokens import count_tokens
from ..util import canonical_json, hash_obj
from . import prompts

SEP = "\n\n"
SEP_TOKENS = 1  # count_tokens("\n\n") under o200k_base; asserted in tests


class HistoryBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    block_id: str
    decision_index: int
    env_step: int  # environment step at which the exchange happened (before the action)
    tool_name: str
    text: str
    tokens: int
    public_event_id: str | None = None  # set for committed environment actions


def render_call(name: str, arguments_json: str | None, arguments: dict | None) -> str:
    """Canonical visible form of a tool call.

    Parsed arguments are re-serialized canonically; unparseable argument text
    is shown verbatim (it is the agent's own visible output).
    """
    if arguments is not None:
        args = canonical_json(arguments)
    else:
        args = arguments_json if arguments_json is not None else ""
    return f"> {name}({args})"


def make_block(
    *,
    block_id: str,
    decision_index: int,
    env_step: int,
    tool_name: str,
    call_text: str,
    result_text: str,
    visible_text: str = "",
    public_event_id: str | None = None,
) -> HistoryBlock:
    lines = [f"[step {env_step}]"]
    if visible_text.strip():
        lines.append("You wrote: " + visible_text.strip())
    lines.append(call_text)
    lines.append(result_text)
    text = "\n".join(lines)
    return HistoryBlock(
        block_id=block_id,
        decision_index=decision_index,
        env_step=env_step,
        tool_name=tool_name,
        text=text,
        tokens=count_tokens(text),
        public_event_id=public_event_id,
    )


def select_history(blocks: list[HistoryBlock], budget_tokens: int) -> list[HistoryBlock]:
    """Longest suffix of complete blocks within the history-text budget."""
    if budget_tokens <= 0:
        return []
    chosen: list[HistoryBlock] = []
    used = 0
    for b in reversed(blocks):
        cost = b.tokens + (SEP_TOKENS if chosen else 0)
        if used + cost > budget_tokens:
            break
        chosen.append(b)
        used += cost
    chosen.reverse()
    return chosen


def history_text(blocks: list[HistoryBlock]) -> str:
    return SEP.join(b.text for b in blocks)


def history_hash(blocks: list[HistoryBlock]) -> str:
    return hash_obj([b.block_id for b in blocks] + [b.text for b in blocks])


def _msg(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "content": [{"type": "input_text", "text": text}]}


def build_base_items(*, instructions: str, history: list[HistoryBlock], current_text: str) -> list[dict[str, Any]]:
    """The fixed base prefix of one decision episode."""
    items = [_msg("developer", instructions)]
    if history:
        items.append(_msg("user", prompts.HISTORY_HEADER + "\n\n" + history_text(history)))
    items.append(_msg("user", current_text))
    return items


def function_output_item(call_id: str, text: str) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": text}


def replayable_items(output_items: list[dict[str, Any]], status: str) -> list[dict[str, Any]]:
    """Provider output items that may be passed back within the same decision.

    Only items of a *completed* response are replayable; an incomplete
    response's items (possibly truncated reasoning or arguments) are dropped
    entirely, so a partial call can never be continued or executed.
    Assistant message items are kept (they are visible output) together with
    reasoning and function_call items, in their original order.
    """
    if status != "completed":
        return []
    keep = []
    for it in output_items:
        if it.get("type") in ("reasoning", "function_call", "message"):
            keep.append(it)
    return keep
