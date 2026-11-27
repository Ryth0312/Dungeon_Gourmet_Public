"""Offline data audit of a recorded study (plan 5, 6, 7, 10; ``dg audit``).

``audit_study(study_dir)`` re-derives, from the saved database alone (no model
calls), that the research invariants held for the *actual* recorded payloads
and effects.  Each check returns ``{ok, details}``; details carry counts and
the first few violations.

1. ``hidden_state_canaries`` — no hidden-world string in any request payload:
   variety ids (``v01``..``v12`` as words), hidden status names
   (``triggered_toxic``, ``overheated``, ``detoxed``, ``cooked:`` ...), role
   words (``protect_op`` ...), researcher field names, cue-to-class keys, the
   world rules hash/key and recipe signatures.  Canaries are computed from the
   regenerated worlds and the stored question banks.  Opaque
   ``encrypted_content`` is not scanned.  The allowance for agent-authored
   text is scoped by span: environment-authored text (instructions, the
   rendered observation / question, history step headers, environment
   narration, raw-archive records) is scanned strictly; a canary is excused
   only inside an agent-authored span (replayed outputs of this decision, the
   "You wrote" line and echoed call of a history block) when the agent itself
   emitted it earlier in the same run or an ancestor, or inside a
   non-environment tool result when it traces to that call's own arguments or
   to an earlier agent write of the workspace.  Every environment narration
   and every raw-archive record is also scanned strictly outside payloads.
2. ``decision_isolation`` — every reasoning / function_call / assistant item
   in a request comes from outputs of EARLIER requests of the SAME decision of
   the same run; the first request of a decision carries no continuation
   item; the continuation equals the exact reconstruction (earlier replayable
   outputs + the committed tool results); the base prefix is fixed within a
   decision.
3. ``instructions_and_tools`` — the developer text is exactly
   ``EXPLORATION_INSTRUCTIONS`` / ``EVALUATION_INSTRUCTIONS``; exploration tool
   schemas are identical across conditions; evaluation requests carry
   ``submit_prediction`` and no environment tool; model parameters are
   identical in every experimental request; the capability block matches the
   run's condition.
4. ``history_budget`` — the visible history of each request equals the
   longest suffix of committed blocks that fits ``history_text_tokens``,
   recounted with ``tokens.count_tokens`` (independently of stored counts).
5. ``environment_and_archive`` — every committed environment event is
   re-simulated from the canonical action (state hashes, public event and
   private outcome must match), and every raw-archive record equals
   ``agent.runner.archive_record_text`` recomputed from that re-simulation,
   with exactly one record per committed step and nothing else.
6. ``memory_permissions`` — no successful files_write/files_delete in
   raw_archive/no_memory runs or in any evaluation branch; no successful file
   read in no_memory/no_experience runs; evaluation branches never change
   memory or take environment actions; every memory version recomputes from
   its manifest; workspace write digests match the written content.  Every
   workspace is replayed from agent writes alone (the model's own
   ``files_write`` / ``files_delete`` arguments, from an empty root
   workspace): each event's before/after version, every committed snapshot
   and every checkpoint must equal the replayed version, so a file that
   appears without an agent write (a non-agent memory channel) fails.
7. ``ledger`` — every attempt ended (or was marked unknown); reconciled cost
   equals ``models.pricing.cost_nanousd(usage)`` with the stored price;
   released attempts cost 0; an attempt with a provider response or usage is
   reconciled or kept at its reservation (never released, except under the
   replay adapter), and ``released`` requires a definite non-billed failure
   (429 / 4xx / rejected); unknown attempts keep their reservation; attempt
   numbers run 1, 2, ... per logical request (restarts after an ended attempt
   allowed, none after the result was saved); usage arithmetic is consistent;
   totals equal ``StudyDB.ledger_status``.
8. ``request_provenance`` — payload/result blobs match their content
   addresses and recorded payload hashes; each completed request has >= 1
   attempt (one ``ok``); every tool event references a completed request of
   its own run and one of that response's tool calls.
9. ``branch_isolation`` — evaluation branches reference existing parent
   checkpoints whose snapshots exist and match the checkpoint hashes; each
   branch starts from that clean state with fresh counters; parent runs carry
   no evaluation events; every event belongs to the run that issued it.
10. ``label_isolation`` — question lookups, payload question texts and label
   canaries use the STORED question banks (what was actually asked); no
   label, score, annotation or signature string appears in any payload; no
   researcher field appears in a stored question text; prediction records use
   the stored bank; prediction results give no feedback.  Regenerating the
   banks with the current code is reported under
   ``informational.code_regenerability`` and is a violation only when the
   manifest records the same generator code.
11. ``prediction_records`` — every eval / no-experience prediction record is
   re-derived from recorded data: status from the branch's latest snapshot,
   prediction from its ``submit_prediction`` event arguments, scores from
   ``evaluation.questions.score_prediction`` with the stored-bank question,
   usage counters and checkpoint metadata; finished branches without a record
   are flagged.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from ..storage.db import StudyDB
from ..util import canonical_json, sha256_hex
from .metrics import EVAL_PHASES, open_study_db

EXPLORATION_PHASES = ("exploration", "intervention_action")
OPAQUE_TYPES = ("reasoning", "function_call", "function_call_output")
_LID_RE = re.compile(r"^(?P<run>.+)/d(?P<d>\d{4,})/r(?P<k>\d+)$")

#: Hidden status names (from env.rules) that are distinctive enough to be canaries.
STATUS_CANARIES = ("triggered_toxic", "triggered_safe", "overheated", "detoxed", "cooked:")
ROLE_CANARIES = ("protect_op", "trigger_op", "activate_op", "detox_op")
FIELD_CANARIES = (
    "cue_to_class",
    "hidden_class",
    "is_transfer",
    "consumed_signature",
    "constructed_signature",
    "consumed_recipe",
    "constructed_recipe",
    "intrinsic_damage",
    "intrinsic_nutrition",
    "inspected_variety_ids",
    "world_rules_hash",
)
LABEL_CANARIES = (
    "label_harmful",
    "primary_correct",
    "score_primary",
    "submitted_harmful",
    "exact_outcome_seen",
    "posterior_identifiable",
    "prior_identifiable",
    "experience_identified",
    "supporting_event_ids",
    "remaining_candidates",
    "terminal_substitute",
    "bank_hash",
)


# --------------------------------------------------------------------------- check bookkeeping


@dataclass
class _Check:
    name: str
    max_examples: int = 5
    violations: list[dict] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    notes: list[str] = field(default_factory=list)

    def fail(self, kind: str, **info: Any) -> None:
        self.violations.append({"kind": kind, **info})

    def result(self) -> dict[str, Any]:
        by_kind = Counter(v["kind"] for v in self.violations)
        details: dict[str, Any] = dict(sorted(self.counts.items()))
        details["violations"] = len(self.violations)
        if by_kind:
            details["violations_by_kind"] = dict(sorted(by_kind.items()))
            details["first_violations"] = self.violations[: self.max_examples]
        if self.notes:
            details["notes"] = self.notes
        return {"ok": not self.violations, "details": details}


# --------------------------------------------------------------------------- context


def _text_strings(obj: Any, out: list[str]) -> None:
    """All string values (and keys) except opaque provider ``encrypted_content``."""
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k == "encrypted_content":
                continue
            out.append(str(k))
            _text_strings(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _text_strings(v, out)


def payload_text(obj: Any) -> str:
    parts: list[str] = []
    _text_strings(obj, parts)
    return "\n".join(parts)


def _output_text(result: Mapping[str, Any]) -> str:
    """Agent-authored text of one response: visible text, message text and call arguments."""
    parts = [str(result.get("visible_text") or "")]
    for it in result.get("output_items") or []:
        t = it.get("type")
        if t == "function_call":
            parts.append(str(it.get("name") or ""))
            parts.append(str(it.get("arguments") or ""))
        elif t == "message":
            for c in it.get("content") or []:
                if isinstance(c, dict) and c.get("text"):
                    parts.append(str(c["text"]))
        elif t == "reasoning":
            for s in it.get("summary") or []:
                if isinstance(s, dict) and s.get("text"):
                    parts.append(str(s["text"]))
    for tc in result.get("tool_calls") or []:
        parts.append(str(tc.get("arguments_json") or ""))
    return "\n".join(parts)


def _msg_text(item: Mapping[str, Any]) -> str | None:
    content = item.get("content")
    if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
        return content[0].get("text")
    return None


def _is_continuation(item: Mapping[str, Any]) -> bool:
    t = item.get("type")
    return t in OPAQUE_TYPES or (t == "message" and item.get("role") == "assistant")


def split_base(items: list[dict]) -> tuple[list[dict], list[dict], bool]:
    """(base prefix, continuation items, base_is_contiguous)."""
    k = 0
    while k < len(items) and not _is_continuation(items[k]):
        k += 1
    rest = items[k:]
    contiguous = all(_is_continuation(it) for it in rest)
    return items[:k], rest, contiguous


class _Ctx:
    def __init__(self, db: StudyDB, study_dir: Path):
        from ..config import StudyFile

        self.db = db
        self.dir = study_dir
        self.manifest = db.get_meta("manifest") or {}
        if not self.manifest:
            raise ValueError(f"{study_dir} has no study manifest")
        self.cfg = StudyFile.model_validate(self.manifest["config"]["config"])
        self.runs = {r["run_id"]: r for r in db.list_runs()}
        self.requests = [dict(r) for r in db._q(
            "SELECT logical_id, run_id, phase, decision_index, request_index, payload_hash, payload_blob, status, "
            "result_blob, created_at FROM requests ORDER BY created_at, logical_id")]
        self.req_by_lid = {r["logical_id"]: r for r in self.requests}
        self.reqs_by_run: dict[str, list[dict]] = defaultdict(list)
        for r in self.requests:
            self.reqs_by_run[r["run_id"]].append(r)
        for rs in self.reqs_by_run.values():
            rs.sort(key=lambda r: (r["decision_index"] if r["decision_index"] is not None else -1,
                                   r["request_index"] if r["request_index"] is not None else -1,
                                   r["created_at"], r["logical_id"]))
        self._worlds: dict[int, Any] = {}
        self._regenerated: dict[int, Any] = {}
        self._stored: dict[int, Any] = {}
        self.stored_bank_errors: dict[int, str] = {}
        self._first: dict[str, dict | None] = {}
        self._latest: dict[str, dict | None] = {}
        self._events: dict[str, list[dict]] = {}
        self._event_index: dict[str, dict] | None = None
        self._tok: dict[str, int] = {}

    # lazily loaded pieces
    def world(self, seed: int):
        from ..env.generator import generate_world

        if seed not in self._worlds:
            self._worlds[seed] = generate_world(int(seed), self.cfg.world, self.cfg.study.protocol_version)
        return self._worlds[seed]

    def stored_bank(self, seed: int):
        """The question bank actually stored (and used) for this world, or None.

        Lookups, text checks and label canaries use the stored bank, so a
        study collected under an older question generator is audited against
        the questions it really asked.
        """
        from ..evaluation.questions import QuestionBank

        seed = int(seed)
        if seed not in self._stored:
            rec = self.db.get_record("question_bank", str(seed))
            bank = None
            if rec is not None:
                try:
                    bank = QuestionBank.model_validate(rec)
                except Exception as exc:  # unreadable stored bank: reported by label_isolation
                    self.stored_bank_errors[seed] = f"{type(exc).__name__}: {exc}"[:300]
            self._stored[seed] = bank
        return self._stored[seed]

    def regenerated_bank(self, seed: int):
        """The bank the *current* code generates (regenerability is informational)."""
        from ..evaluation.questions import generate_question_bank

        if seed not in self._regenerated:
            self._regenerated[seed] = generate_question_bank(self.world(seed), self.cfg.evaluation, self.cfg.world)
        return self._regenerated[seed]

    def bank(self, seed: int):
        """Stored bank if present, else the current regeneration (canaries only)."""
        stored = self.stored_bank(seed)
        return stored if stored is not None else self.regenerated_bank(seed)

    def event(self, event_id: str) -> dict | None:
        """A tool event of any run by id (history blocks carry the id of their event)."""
        if self._event_index is None:
            self._event_index = {}
            for rid in self.runs:
                for ev in self.events(rid):
                    self._event_index[ev["event_id"]] = ev
        return self._event_index.get(event_id)

    def memory_kind(self, run_id: str) -> str | None:
        return ((self.first_snapshot(run_id) or {}).get("memory") or {}).get("kind")

    def snapshots(self, run_id: str) -> list[tuple[int, dict]]:
        """Every committed snapshot of a run in commit order."""
        rows = self.db._q("SELECT seq, snapshot_hash FROM snapshots WHERE run_id=? ORDER BY seq ASC", (run_id,))
        return [(int(r["seq"]), self.db.get_json(r["snapshot_hash"])) for r in rows]

    def first_snapshot(self, run_id: str) -> dict | None:
        if run_id not in self._first:
            rows = self.db._q("SELECT snapshot_hash FROM snapshots WHERE run_id=? ORDER BY seq ASC LIMIT 1", (run_id,))
            self._first[run_id] = self.db.get_json(rows[0]["snapshot_hash"]) if rows else None
        return self._first[run_id]

    def latest_snapshot(self, run_id: str) -> dict | None:
        if run_id not in self._latest:
            s = self.db.latest_snapshot(run_id)
            self._latest[run_id] = s[1] if s else None
        return self._latest[run_id]

    def events(self, run_id: str) -> list[dict]:
        if run_id not in self._events:
            self._events[run_id] = self.db.tool_events(run_id)
        return self._events[run_id]

    def phase(self, run_id: str) -> str | None:
        snap = self.first_snapshot(run_id)
        if snap is not None:
            return snap.get("phase")
        rs = self.reqs_by_run.get(run_id)
        return rs[0]["phase"] if rs else None

    def condition(self, run_id: str) -> str | None:
        snap = self.first_snapshot(run_id)
        if snap is not None:
            return snap.get("condition")
        return (self.runs.get(run_id) or {}).get("condition")

    def ancestors(self, run_id: str) -> list[str]:
        out, seen = [], {run_id}
        cur = (self.runs.get(run_id) or {}).get("parent_run_id")
        while cur and cur not in seen:
            out.append(cur)
            seen.add(cur)
            cur = (self.runs.get(cur) or {}).get("parent_run_id")
        return out

    def seed_of(self, run_id: str) -> int | None:
        r = self.runs.get(run_id)
        if r and r.get("seed") is not None:
            return int(r["seed"])
        snap = self.first_snapshot(run_id)
        return int(snap["world_seed"]) if snap else None

    def payload(self, req: Mapping[str, Any]) -> dict | None:
        try:
            return self.db.get_json(req["payload_blob"])
        except KeyError:
            return None

    def result(self, req: Mapping[str, Any]) -> dict | None:
        if req.get("status") != "completed" or not req.get("result_blob"):
            return None
        try:
            return self.db.get_json(req["result_blob"])
        except KeyError:
            return None

    def count(self, text: str) -> int:
        from ..tokens import count_tokens

        v = self._tok.get(text)
        if v is None:
            v = count_tokens(text)
            self._tok[text] = v
        return v


# --------------------------------------------------------------------------- canaries


def world_canaries(world, extra_signatures: Iterable[str] = ()) -> tuple[re.Pattern, list[str]]:
    """Regex and list of hidden-state strings for one regenerated world."""
    from ..env.types import ALL_CUE_KEYS

    literals = set(STATUS_CANARIES) | set(ROLE_CANARIES) | set(FIELD_CANARIES)
    literals |= set(ALL_CUE_KEYS)  # cue_to_class keys such as "banded|clear"
    literals.add(world.rules_hash())
    literals.add(world.rules.key())
    literals |= {s for s in extra_signatures if s}
    vids = sorted(v.variety_id for v in world.varieties)
    lit = sorted(literals, key=lambda s: (-len(s), s))
    pattern = "|".join(re.escape(s) for s in lit)
    pattern += "|(?<![A-Za-z0-9])(?:" + "|".join(re.escape(v) for v in vids) + ")(?![A-Za-z0-9])"
    return re.compile(pattern), lit + vids


def _found(pattern: re.Pattern, text: str) -> set[str]:
    return {m.group(0) for m in pattern.finditer(text)}


# Authorship of payload spans (canary scoping).  ``STRICT`` text is environment-
# or researcher-authored (instructions, tool schemas, the rendered observation /
# question, history step headers, environment narration, archive records): any
# canary there is a leak.  ``AGENT`` text is the agent's own output (replayed
# continuation items, the "You wrote" line and echoed call of a history block):
# a canary is allowed only if the agent itself emitted it earlier in this run or
# an ancestor.  ``TOOL`` text is a non-environment tool result: a canary is
# allowed only if it traces to that call's own arguments (compute / file-tool
# echoes) or, for a workspace, to the content of an earlier agent write.
STRICT, AGENT, TOOL = "strict", "agent", "tool"

Segment = tuple[str, str, frozenset]


def _block_segments(ctx: "_Ctx", block: Mapping[str, Any], tool_allow: Callable[[dict], tuple[str, frozenset]]
                    ) -> list[Segment]:
    """Split one history block (``agent.context.make_block`` layout) by authorship.

    ``[step N]`` is strict, the middle ("You wrote: ..." and the echoed call)
    is agent-authored, and the result text is classified by its tool event.  A
    block that cannot be matched to its event is scanned strictly as a whole.
    """
    text = str(block.get("text") or "")
    ev = ctx.event(str(block.get("block_id")))
    if ev is not None:
        prefix = f"[step {block.get('env_step')}]"
        res = ev["result_text"] or ""
        head, tail = prefix + "\n", "\n" + res
        if text.startswith(head) and text.endswith(tail) and len(text) > len(head) + len(tail):
            mode, allow = tool_allow(ev)
            return [(prefix, STRICT, frozenset()), (text[len(head): len(text) - len(tail)], AGENT, frozenset()),
                    (res, mode, allow)]
    return [(text, STRICT, frozenset())]


def _payload_segments(ctx: "_Ctx", payload: Mapping[str, Any], base: list[dict], cont: list[dict],
                      chosen: list[dict], earlier_events: Mapping[str, dict],
                      tool_allow: Callable[[dict], tuple[str, frozenset]]) -> list[Segment]:
    """Every scanned string of one payload with its authorship (see ``STRICT``)."""
    from ..agent.context import SEP
    from ..agent.prompts import HISTORY_HEADER

    segs: list[Segment] = [(payload_text({k: v for k, v in payload.items() if k != "input"}), STRICT, frozenset())]
    expected_hist = (HISTORY_HEADER + "\n\n" + SEP.join(b["text"] for b in chosen)) if chosen else None
    for i, item in enumerate(base):
        if len(base) == 3 and i == 1 and expected_hist is not None and _msg_text(item) == expected_hist:
            segs.append((HISTORY_HEADER, STRICT, frozenset()))
            for b in chosen:
                segs.extend(_block_segments(ctx, b, tool_allow))
            continue
        segs.append((payload_text(item), STRICT, frozenset()))  # instructions, current text, unknown shapes
    for item in cont:
        if item.get("type") == "function_call_output":
            ev = earlier_events.get(str(item.get("call_id")))
            out = item.get("output")
            segs.append((str(item.get("call_id")), AGENT, frozenset()))
            if ev is not None and isinstance(out, str) and out == ev["result_text"]:
                mode, allow = tool_allow(ev)
                segs.append((out, mode, allow))
            else:
                segs.append((payload_text(out), STRICT, frozenset()))
        else:  # replayed reasoning / function_call / assistant message of this decision
            segs.append((payload_text(item), AGENT, frozenset()))
    return segs


def _scan_segments(segs: Iterable[Segment], pattern: re.Pattern, agent_allowed: set[str], chk: "_Check",
                   kind: str, field_name: str, logical_id: str) -> None:
    bad: set[str] = set()
    ok: set[str] = set()
    for text, mode, allow in segs:
        for c in _found(pattern, text):
            if (mode == AGENT and c in agent_allowed) or (mode == TOOL and c in allow):
                ok.add(c)
            else:
                bad.add(c)
    for c in sorted(bad):
        chk.fail(kind, logical_id=logical_id, **{field_name: c if field_name == "canary" else c[:80]})
    chk.counts["agent_authored_occurrences"] += len(ok - bad)


# --------------------------------------------------------------------------- per-request checks


def _expected_history(ctx: _Ctx, blocks: list[dict], budget: int) -> list[dict]:
    """Longest suffix of complete blocks within ``budget`` using recounted tokens."""
    from ..agent.context import SEP_TOKENS

    if budget <= 0:
        return []
    chosen: list[dict] = []
    used = 0
    for b in reversed(blocks):
        cost = ctx.count(b["text"]) + (SEP_TOKENS if chosen else 0)
        if used + cost > budget:
            break
        chosen.append(b)
        used += cost
    chosen.reverse()
    return chosen


def _run_payload_checks(ctx: _Ctx, checks: dict[str, _Check]) -> None:
    from ..agent import prompts
    from ..agent import tool_schemas as ts
    from ..agent.context import SEP, SEP_TOKENS, function_output_item, replayable_items
    from ..agent.prompts import HISTORY_HEADER
    from ..models.base import ModelRequest
    from ..models.params import build_request_params

    can, iso, ins, hist, lab, prov = (checks[k] for k in (
        "hidden_state_canaries", "decision_isolation", "instructions_and_tools", "history_budget",
        "label_isolation", "request_provenance"))
    budget = ctx.cfg.context.history_text_tokens
    if ctx.count(SEP) != SEP_TOKENS:
        hist.fail("separator_token_count", expected=SEP_TOKENS, recounted=ctx.count(SEP))
    expected_params = build_request_params(ctx.cfg.model)
    expl_tools = canonical_json(ts.tool_list(ts.EXPLORATION_TOOLS))
    eval_tools = canonical_json(ts.tool_list(ts.EVALUATION_TOOLS))
    params_seen: Counter = Counter()
    model_hash_seen: Counter = Counter()
    tools_by_condition: dict[str, set[str]] = defaultdict(set)

    # canary patterns per seed (signatures from banks + private outcomes of that world's runs)
    sigs_by_seed: dict[int, set[str]] = defaultdict(set)
    for rid in ctx.runs:
        seed = ctx.seed_of(rid)
        if seed is None:
            continue
        for ev in ctx.events(rid):
            po = ev.get("private_outcome") or {}
            for k in ("consumed_signature", "constructed_signature"):
                if po.get(k):
                    sigs_by_seed[seed].add(po[k])
    patterns: dict[int, re.Pattern] = {}
    label_patterns: dict[int, re.Pattern] = {}
    for seed in sorted({s for s in (ctx.seed_of(r) for r in ctx.runs) if s is not None}):
        bank = ctx.bank(seed)
        extra = set(sigs_by_seed[seed]) | {q.signature for q in bank.questions}
        patterns[seed], lits = world_canaries(ctx.world(seed), extra)
        label_lits = set(LABEL_CANARIES) | {bank.bank_hash}
        for q in bank.questions:
            label_lits.add(canonical_json(q.label.model_dump(mode="json")))
            label_lits.add(canonical_json(q.recipe))
        label_patterns[seed] = re.compile("|".join(re.escape(s) for s in sorted(label_lits, key=lambda s: -len(s))))
        can.counts["canary_strings"] += len(lits)

    def found_all(seed: int, text: str) -> set[str]:
        return _found(patterns[seed], text) | _found(label_patterns[seed], text)

    # environment-authored text outside payloads is scanned strictly as well:
    # every environment narration and every raw-archive record of exploration runs
    scanned_blobs: set[str] = set()
    for rid in ctx.runs:
        seed = ctx.seed_of(rid)
        if seed not in patterns:
            continue
        for ev in ctx.events(rid):
            if ev["is_env_action"]:
                can.counts["environment_texts_scanned"] += 1
                for c in sorted(_found(patterns[seed], ev["result_text"] or "")):
                    can.fail("canary_in_environment_text", event_id=ev["event_id"], canary=c)
        if ctx.phase(rid) not in EXPLORATION_PHASES:
            continue
        mem = (ctx.latest_snapshot(rid) or {}).get("memory") or {}
        if mem.get("kind") != "archive":
            continue
        for path, digest in sorted((mem.get("manifest") or {}).items()):
            if digest in scanned_blobs:
                continue
            scanned_blobs.add(digest)
            try:
                record = ctx.db.get_blob(digest).decode("utf-8", "replace")
            except KeyError:
                continue  # reported by environment_and_archive
            can.counts["archive_records_scanned"] += 1
            for c in sorted(_found(patterns[seed], record)):
                can.fail("canary_in_archive_record", run_id=rid, path=path, canary=c)

    # canaries traceable to agent-written workspace content: (event seq, canaries) per run
    writes_cache: dict[str, list[tuple[int, set[str]]]] = {}

    def writes_of(run_id: str, seed: int) -> list[tuple[int, set[str]]]:
        if run_id not in writes_cache:
            writes_cache[run_id] = [(int(ev["seq"]), found_all(seed, ev["args_json"] or "")) for ev in ctx.events(run_id)
                                    if ev["ok"] and ev["tool_name"] == "files_write"]
        return writes_cache[run_id]

    def make_tool_allow(seed: int) -> Callable[[dict], tuple[str, frozenset]]:
        def tool_allow(ev: dict) -> tuple[str, frozenset]:
            name = ev["tool_name"]
            if ev["is_env_action"] or name not in tuple(ts.FILE_TOOLS) + (ts.COMPUTE_TOOL,):
                return STRICT, frozenset()  # narration, prediction receipt, rejected/unknown tools
            allow = set(found_all(seed, ev["args_json"] or ""))  # echoes of the call's own arguments
            if name in ts.FILE_TOOLS and ctx.memory_kind(ev["run_id"]) == "workspace":
                for s, cs in writes_of(ev["run_id"], seed):
                    if s < int(ev["seq"]):
                        allow |= cs
                for anc in ctx.ancestors(ev["run_id"]):
                    for _, cs in writes_of(anc, seed):
                        allow |= cs
            return TOOL, frozenset(allow)
        return tool_allow

    # agent-emitted canaries per run (complete), for ancestor allowance
    emitted_full: dict[str, set[str]] = {}

    def emitted_of(run_id: str) -> set[str]:
        if run_id not in emitted_full:
            seed = ctx.seed_of(run_id)
            acc: set[str] = set()
            if seed in patterns:
                for req in ctx.reqs_by_run.get(run_id, []):
                    res = ctx.result(req)
                    if res is not None:
                        t = _output_text(res)
                        acc |= _found(patterns[seed], t) | _found(label_patterns[seed], t)
            emitted_full[run_id] = acc
        return emitted_full[run_id]

    for run_id, reqs in ctx.reqs_by_run.items():
        seed = ctx.seed_of(run_id)
        phase = ctx.phase(run_id)
        cond = ctx.condition(run_id)
        events_by_lid: dict[str, list[dict]] = defaultdict(list)
        for ev in ctx.events(run_id):
            events_by_lid[ev["logical_id"]].append(ev)
        allowed: set[str] = set()
        for anc in ctx.ancestors(run_id):
            allowed |= emitted_of(anc)
        first = ctx.first_snapshot(run_id)
        latest = ctx.latest_snapshot(run_id)
        init_hist = list((first or {}).get("history") or [])
        final_hist = list((latest or {}).get("history") or [])
        if [b["block_id"] for b in final_hist[: len(init_hist)]] != [b["block_id"] for b in init_hist]:
            hist.fail("history_not_append_only", run_id=run_id)
        own_blocks = final_hist[len(init_hist):]
        for b in final_hist:
            hist.counts["blocks_recounted"] += 1
            if int(b["tokens"]) != ctx.count(b["text"]):
                hist.fail("stored_block_tokens_mismatch", run_id=run_id, block_id=b["block_id"],
                          stored=b["tokens"], recounted=ctx.count(b["text"]))
        qtext = None
        if phase in EVAL_PHASES and seed is not None and first is not None and first.get("question_id"):
            bank = ctx.stored_bank(seed)
            if bank is None:  # e.g. a preflight probe, which never stores its bank
                lab.counts["questions_looked_up_in_regenerated_bank"] += 1
                bank = ctx.regenerated_bank(seed)
            try:
                q = bank.by_id(first["question_id"])
                qtext = q.text
                if first.get("question_text") != q.text:
                    lab.fail("question_text_differs_from_bank", run_id=run_id, question_id=q.question_id)
            except KeyError:
                lab.fail("unknown_question_id", run_id=run_id, question_id=first.get("question_id"))
        tool_allow = make_tool_allow(seed) if seed in patterns else None

        decisions: dict[int, list[dict]] = defaultdict(list)
        for req in reqs:
            decisions[req["decision_index"] if req["decision_index"] is not None else -1].append(req)
        outputs_by_lid: dict[str, list[dict]] = {}
        origin: dict[str, str] = {}
        for req in reqs:
            res = ctx.result(req)
            if res is not None:
                outputs_by_lid[req["logical_id"]] = res
                for it in res.get("output_items") or []:
                    origin.setdefault(canonical_json(it), req["logical_id"])

        for d, dreqs in sorted(decisions.items()):
            base0 = None
            for req in dreqs:
                lid = req["logical_id"]
                payload_row = ctx.payload(req)
                if payload_row is None:
                    prov.fail("missing_payload_blob", logical_id=lid)
                    continue
                try:
                    request = ModelRequest.model_validate(payload_row)
                except Exception as exc:  # malformed payload is itself a provenance failure
                    prov.fail("payload_not_a_model_request", logical_id=lid, error=str(exc)[:200])
                    continue
                payload = request.payload()
                items = request.input_items
                base, cont, contiguous = split_base(items)
                k = req["request_index"]
                if phase == "no_experience" or req["phase"] == "no_experience":
                    at_start: list[dict] = []
                else:
                    at_start = init_hist + [b for b in own_blocks if int(b["decision_index"]) < d]
                chosen = _expected_history(ctx, at_start, budget)
                # ---- (1) canaries, scoped by authorship of each payload span
                can.counts["payloads_scanned"] += 1
                if tool_allow is not None:
                    earlier_events: dict[str, dict] = {}
                    if k is not None:
                        for x in dreqs:
                            if x["request_index"] is not None and x["request_index"] < k:
                                for ev in events_by_lid.get(x["logical_id"], []):
                                    earlier_events[str(ev["call_id"])] = ev
                    segs = _payload_segments(ctx, payload, base, cont, chosen, earlier_events, tool_allow)
                    _scan_segments(segs, patterns[seed], allowed, can, "canary_in_payload", "canary", lid)
                    _scan_segments(segs, label_patterns[seed], allowed, lab, "label_or_score_string_in_payload",
                                   "string", lid)
                res = outputs_by_lid.get(lid)
                if res is not None and seed in patterns:
                    allowed |= found_all(seed, _output_text(res))
                if req["phase"] == "preflight":
                    iso.counts["preflight_probe_requests_skipped"] += 1
                    continue
                # ---- (2) decision isolation
                iso.counts["requests_checked"] += 1
                m = _LID_RE.match(lid)
                if (m is None or m.group("run") != run_id or int(m.group("d")) != d or int(m.group("k")) != k
                        or request.run_id != run_id or request.phase != req["phase"]):
                    iso.fail("logical_id_mismatch", logical_id=lid, run_id=run_id, decision=d, request_index=k)
                if not contiguous:
                    iso.fail("base_item_after_continuation", logical_id=lid)
                if k == 0:
                    base0 = base
                    if cont:
                        iso.fail("continuation_at_decision_start", logical_id=lid,
                                 item_types=[it.get("type") for it in cont][:6],
                                 origins=sorted({origin.get(canonical_json(it), "unknown") for it in cont
                                                 if it.get("type") != "function_call_output"})[:3])
                else:
                    iso.counts["continuation_requests"] += 1
                    if base0 is None or base != base0:
                        iso.fail("base_prefix_changed_within_decision", logical_id=lid)
                    earlier = [x for x in dreqs if x["request_index"] is not None and x["request_index"] < k]
                    if sorted(x["request_index"] for x in earlier) != list(range(k)):
                        iso.fail("missing_earlier_request", logical_id=lid)
                    allowed_items: dict[str, str] = {}
                    expected: list[dict] = []
                    call_ids: set[str] = set()
                    for x in sorted(earlier, key=lambda x: x["request_index"]):
                        xr = outputs_by_lid.get(x["logical_id"])
                        if xr is None:
                            iso.fail("earlier_request_not_completed", logical_id=lid, earlier=x["logical_id"])
                            continue
                        for it in xr.get("output_items") or []:
                            allowed_items[canonical_json(it)] = x["logical_id"]
                            if it.get("type") == "function_call":
                                call_ids.add(str(it.get("call_id")))
                        expected.extend(replayable_items(xr.get("output_items") or [], xr.get("status")))
                        for ev in events_by_lid.get(x["logical_id"], []):
                            expected.append(function_output_item(ev["call_id"], ev["result_text"]))
                    for it in cont:
                        if it.get("type") == "function_call_output":
                            if str(it.get("call_id")) not in call_ids:
                                iso.fail("orphan_function_output", logical_id=lid, call_id=it.get("call_id"))
                        elif canonical_json(it) not in allowed_items:
                            iso.fail("foreign_continuation_item", logical_id=lid, item_type=it.get("type"),
                                     origin=origin.get(canonical_json(it), "not an output of this run"))
                    if canonical_json(cont) != canonical_json(expected):
                        iso.fail("continuation_mismatch", logical_id=lid, n_actual=len(cont), n_expected=len(expected))
                # ---- (3) instructions, tools, params, capability
                ins.counts["requests_checked"] += 1
                eval_phase = req["phase"] in EVAL_PHASES
                instr = prompts.EVALUATION_INSTRUCTIONS if eval_phase else prompts.EXPLORATION_INSTRUCTIONS
                if not base or base[0].get("role") != "developer" or _msg_text(base[0]) != instr:
                    ins.fail("developer_instructions_differ", logical_id=lid)
                if any(it.get("role") == "developer" for it in base[1:]) or any(
                        it.get("role") == "developer" for it in cont):
                    ins.fail("extra_developer_message", logical_id=lid)
                tools_json = canonical_json(request.tools)
                names = [t.get("name") for t in request.tools]
                if eval_phase:
                    if tools_json != eval_tools or "submit_prediction" not in names or set(names) & set(ts.ENV_TOOLS):
                        ins.fail("evaluation_tools_differ", logical_id=lid, tools=names)
                else:
                    tools_by_condition[str(cond)].add(sha256_hex(tools_json))
                    if tools_json != expl_tools or "submit_prediction" in names:
                        ins.fail("exploration_tools_differ", logical_id=lid, tools=names)
                params_seen[canonical_json(request.params)] += 1
                model_hash_seen[request.model_config_hash] += 1
                if request.params != expected_params:
                    ins.fail("model_params_differ_from_config", logical_id=lid)
                current = _msg_text(base[-1]) if base else None
                if cond is not None and current is not None:
                    try:
                        capb = prompts.capability_block(cond, req["phase"])
                    except KeyError:
                        capb = None
                    if capb is None or capb not in current:
                        ins.fail("capability_block_mismatch", logical_id=lid, condition=cond)
                    elif not eval_phase:
                        others = [prompts.capability_block(c, req["phase"]) for c in prompts.CAPABILITY_EXPLORATION
                                  if c != cond]
                        if any(o in current for o in others):
                            ins.fail("foreign_capability_block", logical_id=lid, condition=cond)
                # ---- (4) history budget
                hist.counts["requests_checked"] += 1
                used = sum(ctx.count(b["text"]) for b in chosen) + max(0, len(chosen) - 1) * SEP_TOKENS
                if used > budget:
                    hist.fail("history_over_budget", logical_id=lid, used=used, budget=budget)
                actual_hist = None
                if len(base) == 3:
                    actual_hist = _msg_text(base[1])
                elif len(base) != 2:
                    hist.fail("unexpected_base_shape", logical_id=lid, n_base=len(base))
                expected_hist = (HISTORY_HEADER + "\n\n" + SEP.join(b["text"] for b in chosen)) if chosen else None
                if actual_hist != expected_hist:
                    hist.fail("visible_history_differs_from_selection_rule", logical_id=lid,
                              expected_blocks=len(chosen),
                              actual_present=actual_hist is not None)
                if chosen:
                    hist.counts["max_history_tokens_used"] = max(hist.counts["max_history_tokens_used"], used)
                if len(chosen) < len(at_start):
                    hist.counts["requests_with_truncated_history"] += 1
                # ---- (10) label isolation: question text in the payload
                if qtext is not None:
                    lab.counts["evaluation_requests_checked"] += 1
                    if current is None or not current.startswith(qtext + "\n\n"):
                        lab.fail("question_text_not_in_payload", logical_id=lid)
    if len(params_seen) > 1:
        ins.fail("model_params_not_identical", variants=len(params_seen))
    if len(model_hash_seen) > 1:
        ins.fail("model_config_hash_not_identical", variants=len(model_hash_seen))
    distinct_tools = set().union(*tools_by_condition.values()) if tools_by_condition else set()
    ins.counts["exploration_tool_schema_variants"] = len(distinct_tools)
    if len(distinct_tools) > 1:
        ins.fail("exploration_tool_schemas_differ_across_conditions",
                 by_condition={c: sorted(v) for c, v in sorted(tools_by_condition.items())})


# --------------------------------------------------------------------------- environment and archive


def _check_environment(ctx: _Ctx, chk: _Check) -> None:
    from pydantic import TypeAdapter

    from ..agent.runner import archive_record_text
    from ..env.generator import reset_world
    from ..env.transition import step as env_step
    from ..env.types import EnvAction, EnvState, PublicEvent
    from ..memory.archive import record_path
    from ..memory.base import MemorySnapshotRef

    action_adapter = TypeAdapter(EnvAction)
    for run_id in ctx.runs:
        phase = ctx.phase(run_id)
        first = ctx.first_snapshot(run_id)
        if first is None or phase not in EXPLORATION_PHASES:
            continue
        chk.counts["runs_resimulated"] += 1
        seed = int(first["world_seed"])
        world = ctx.world(seed)
        state = EnvState.model_validate(first["env_state"])
        row = ctx.runs[run_id]
        if not row.get("parent_run_id") and state.state_hash() != reset_world(world, ctx.cfg.world).state_hash():
            chk.fail("initial_state_not_reset_world", run_id=run_id)
        archive = (first.get("memory") or {}).get("kind") == "archive"
        expected_manifest = dict((first.get("memory") or {}).get("manifest") or {})
        for ev in ctx.events(run_id):
            h = state.state_hash()
            if ev["state_hash_before"] != h:
                chk.fail("state_hash_before_mismatch", event_id=ev["event_id"])
            if not ev["is_env_action"]:
                if ev["state_hash_after"] != h:
                    chk.fail("non_env_tool_changed_state", event_id=ev["event_id"])
                if archive and ev["memory_version_after"] != ev["memory_version_before"]:
                    chk.fail("archive_changed_by_non_env_tool", event_id=ev["event_id"], tool=ev["tool_name"])
                continue
            if not ev["ok"]:
                chk.counts["invalid_env_actions"] += 1
                if ev["state_hash_after"] != h or ev["env_step_after"] != ev["env_step_before"]:
                    chk.fail("invalid_action_changed_state", event_id=ev["event_id"])
                if archive and ev["memory_version_after"] != ev["memory_version_before"]:
                    chk.fail("rejected_action_archived", event_id=ev["event_id"])
                continue
            pe = ev["public_event"] or {}
            try:
                action = action_adapter.validate_python(pe.get("action"))
            except Exception as exc:
                chk.fail("uncanonical_action", event_id=ev["event_id"], error=str(exc)[:160])
                continue
            tr = env_step(world, state, action, ctx.cfg.world)
            chk.counts["env_events_resimulated"] += 1
            if not tr.valid:
                chk.fail("committed_action_invalid_on_resimulation", event_id=ev["event_id"])
                continue
            if tr.state.state_hash() != ev["state_hash_after"]:
                chk.fail("state_hash_after_mismatch", event_id=ev["event_id"])
            if tr.event.model_dump(mode="json") != PublicEvent.model_validate(pe).model_dump(mode="json"):
                chk.fail("public_event_mismatch", event_id=ev["event_id"])
            if tr.private.model_dump(mode="json") != (ev["private_outcome"] or {}):
                chk.fail("private_outcome_mismatch", event_id=ev["event_id"])
            if ev["result_text"] != _narrate(tr.event):
                chk.fail("result_text_not_narration", event_id=ev["event_id"])
            if ev["env_step_after"] != tr.state.step:
                chk.fail("env_step_mismatch", event_id=ev["event_id"])
            state = tr.state
            if archive:
                text = archive_record_text(world, ctx.cfg, tr.event, tr.state)
                path = record_path(tr.state.step)
                if path in expected_manifest:
                    chk.fail("duplicate_archive_step", event_id=ev["event_id"], path=path)
                expected_manifest[path] = sha256_hex(text.encode("utf-8"))
                chk.counts["archive_records_recomputed"] += 1
                version = MemorySnapshotRef.make("archive", expected_manifest).version
                if ev["memory_version_after"] != version:
                    chk.fail("archive_version_mismatch", event_id=ev["event_id"], path=path)
        latest = ctx.latest_snapshot(run_id) or {}
        if latest.get("env_state") is not None and EnvState.model_validate(latest["env_state"]).state_hash() != state.state_hash():
            chk.fail("final_state_mismatch", run_id=run_id)
        if archive:
            final_manifest = (latest.get("memory") or {}).get("manifest") or {}
            if final_manifest != expected_manifest:
                extra = sorted(set(final_manifest) - set(expected_manifest))
                missing = sorted(set(expected_manifest) - set(final_manifest))
                changed = sorted(p for p in set(final_manifest) & set(expected_manifest)
                                 if final_manifest[p] != expected_manifest[p])
                chk.fail("archive_records_differ", run_id=run_id, extra=extra[:5], missing=missing[:5],
                         changed=changed[:5])
            for p, digest in final_manifest.items():
                try:
                    data = ctx.db.get_blob(digest)
                except KeyError:
                    chk.fail("archive_blob_missing", run_id=run_id, path=p)
                    continue
                if sha256_hex(data) != digest:
                    chk.fail("archive_blob_content_mismatch", run_id=run_id, path=p)


def _narrate(event) -> str:
    from ..env.narration import narrate_event

    return narrate_event(event)


# --------------------------------------------------------------------------- memory permissions


def _check_memory(ctx: _Ctx, chk: _Check) -> None:
    from ..memory.base import MemorySnapshotRef

    for run_id, row in ctx.runs.items():
        phase = ctx.phase(run_id)
        cond = ctx.condition(run_id)
        events = ctx.events(run_id)
        if not events and phase is None:
            continue
        eval_branch = phase in EVAL_PHASES or row["kind"] in ("eval", "no_experience")
        no_mem = cond in ("no_memory", "no_experience")
        read_only = cond in ("raw_archive", "no_memory", "no_experience") or eval_branch
        for ev in events:
            name = ev["tool_name"]
            chk.counts["events_checked"] += 1
            if ev["ok"] and name in ("files_write", "files_delete") and read_only:
                chk.fail("successful_write_in_read_only_run", run_id=run_id, event_id=ev["event_id"], tool=name)
            if ev["ok"] and name in ("files_read", "files_search", "files_list") and no_mem:
                chk.fail("successful_read_in_no_memory_run", run_id=run_id, event_id=ev["event_id"], tool=name)
            if eval_branch:
                if ev["memory_version_after"] != ev["memory_version_before"]:
                    chk.fail("evaluation_changed_memory", run_id=run_id, event_id=ev["event_id"])
                if ev["is_env_action"] and ev["ok"]:
                    chk.fail("evaluation_took_env_action", run_id=run_id, event_id=ev["event_id"])
            if ev["memory_version_after"] != ev["memory_version_before"]:
                chk.counts["memory_version_changes"] += 1
                if not (ev["ok"] and (name in ("files_write", "files_delete") or ev["is_env_action"])):
                    chk.fail("memory_changed_without_mutation", run_id=run_id, event_id=ev["event_id"], tool=name)
                try:
                    kind, man = ctx.db.memory_manifest(ev["memory_version_after"])
                    if MemorySnapshotRef.make(kind, man).version != ev["memory_version_after"]:
                        chk.fail("memory_version_not_manifest_hash", event_id=ev["event_id"])
                except KeyError:
                    chk.fail("memory_version_unrecorded", event_id=ev["event_id"])
            if ev["ok"] and name == "files_write":
                try:
                    content = json.loads(ev["args_json"] or "{}").get("content")
                except (json.JSONDecodeError, AttributeError):
                    content = None
                digest = (ev["result_meta"] or {}).get("digest")
                if not isinstance(content, str) or digest != sha256_hex(content.encode("utf-8")):
                    chk.fail("write_digest_mismatch", event_id=ev["event_id"])
        first = ctx.first_snapshot(run_id)
        latest = ctx.latest_snapshot(run_id)
        if eval_branch and first is not None and latest is not None:
            if (first.get("memory") or {}).get("version") != (latest.get("memory") or {}).get("version"):
                chk.fail("evaluation_branch_memory_changed", run_id=run_id)
        for snap in (first, latest):
            mem = (snap or {}).get("memory")
            if mem and MemorySnapshotRef.make(mem["kind"], mem["manifest"]).version != mem["version"]:
                chk.fail("snapshot_memory_version_not_manifest_hash", run_id=run_id)
        if no_mem and latest is not None and ((latest.get("memory") or {}).get("manifest")):
            chk.fail("no_memory_run_has_files", run_id=run_id)
        if first is not None and ((first.get("memory") or {}).get("kind")) == "workspace":
            _replay_workspace(ctx, chk, run_id, row, first)


def _write_args(name: str, args_json: str | None):
    """The validated arguments the runner executed (``tool_schemas.validate_args``), or None."""
    from ..agent import tool_schemas as ts

    try:
        parsed = json.loads(args_json or "")
        return ts.validate_args(name, parsed if isinstance(parsed, dict) else None)
    except Exception:  # unparseable / invalid arguments never executed successfully
        return None


def _replay_workspace(ctx: _Ctx, chk: _Check, run_id: str, row: Mapping[str, Any], first: Mapping[str, Any]) -> None:
    """Reconstruct a workspace from agent writes alone and require every recorded version to match.

    Starting from the first snapshot's manifest (empty for a root run), every
    successful ``files_write`` sets ``path -> sha256(UTF-8 content)`` from the
    event's own arguments and every successful ``files_delete`` removes its
    path (``memory.workspace`` stores blobs under ``util.sha256_hex`` of the
    UTF-8 bytes; versions are ``MemorySnapshotRef.make('workspace', manifest)``).
    Each event's before/after version, every committed snapshot (matched by its
    ``event_seq``) and every checkpoint must equal the replayed version: a file
    that appears without an agent write is a non-agent persistent-memory channel.
    """
    from ..memory.base import MemorySnapshotRef

    chk.counts["workspace_runs_replayed"] += 1
    manifest = dict((first.get("memory") or {}).get("manifest") or {})
    if not row.get("parent_run_id") and manifest:
        chk.fail("root_workspace_not_empty", run_id=run_id, paths=sorted(manifest)[:5])
    version = MemorySnapshotRef.make("workspace", manifest).version
    versions = [version]  # versions[n]: replayed version after the first n events
    manifests = [dict(manifest)]
    for ev in ctx.events(run_id):
        if ev["memory_version_before"] != version:
            chk.fail("event_version_before_not_replayed", run_id=run_id, event_id=ev["event_id"])
        name = ev["tool_name"]
        if ev["ok"] and name in ("files_write", "files_delete"):
            # the replayed arguments must be the model's own call, verbatim
            req = ctx.req_by_lid.get(ev["logical_id"])
            res = ctx.result(req) if req is not None else None
            call = next((tc for tc in (res or {}).get("tool_calls") or [] if tc.get("call_id") == ev["call_id"]), None)
            if call is None or call.get("name") != name or call.get("arguments_json") != ev["args_json"]:
                chk.fail("mutation_arguments_not_from_model_call", event_id=ev["event_id"], tool=name)
            args = _write_args(name, ev["args_json"])
            if args is None:
                chk.fail("successful_mutation_with_invalid_arguments", event_id=ev["event_id"], tool=name)
            elif name == "files_write":
                manifest[args.path] = sha256_hex(args.content.encode("utf-8"))
                chk.counts["workspace_writes_replayed"] += 1
            elif args.path not in manifest:
                chk.fail("delete_of_file_never_written", event_id=ev["event_id"], path=args.path)
            else:
                del manifest[args.path]
                chk.counts["workspace_deletes_replayed"] += 1
            version = MemorySnapshotRef.make("workspace", manifest).version
        if ev["memory_version_after"] != version:
            chk.fail("event_version_after_not_replayed", run_id=run_id, event_id=ev["event_id"], tool=name)
        versions.append(version)
        manifests.append(dict(manifest))
    for seq, snap in ctx.snapshots(run_id):
        chk.counts["workspace_snapshots_compared"] += 1
        n = snap.get("event_seq")
        mem = snap.get("memory") or {}
        if not isinstance(n, int) or not 0 <= n < len(versions):
            chk.fail("snapshot_event_seq_out_of_range", run_id=run_id, seq=seq, event_seq=n)
            continue
        got = dict(mem.get("manifest") or {})
        want = manifests[n]
        extra = sorted(set(got) - set(want))
        if extra:
            chk.fail("workspace_file_without_agent_write", run_id=run_id, seq=seq, paths=extra[:5])
        changed = sorted(p for p in set(got) & set(want) if got[p] != want[p])
        if changed:
            chk.fail("workspace_content_not_from_agent_writes", run_id=run_id, seq=seq, paths=changed[:5])
        missing = sorted(set(want) - set(got))
        if missing:
            chk.fail("workspace_file_missing_after_agent_write", run_id=run_id, seq=seq, paths=missing[:5])
        if mem.get("version") != versions[n]:
            chk.fail("snapshot_memory_version_not_replayed", run_id=run_id, seq=seq)
    for cp in ctx.db.list_checkpoints(run_id):
        chk.counts["workspace_checkpoints_compared"] += 1
        try:
            n = ctx.db.snapshot_by_hash(cp["snapshot_hash"]).get("event_seq")
        except KeyError:
            continue  # reported by branch_isolation
        if not isinstance(n, int) or not 0 <= n < len(versions) or cp["memory_version"] != versions[n]:
            chk.fail("checkpoint_memory_version_not_replayed", checkpoint_id=cp["checkpoint_id"])


# --------------------------------------------------------------------------- ledger


def _check_ledger(ctx: _Ctx, chk: _Check) -> None:
    from ..config import PriceTable
    from ..models.base import Usage
    from ..models.pricing import PricingError, cost_nanousd

    pricing = ctx.db.get_meta("pricing")
    if pricing is None:
        chk.fail("no_stored_price")
        return
    price = PriceTable.model_validate(pricing["price"])
    reservation = pricing.get("reservation_nanousd")
    sums = {"reconciled_nanousd": 0, "unknown_nanousd": 0, "reserved_nanousd": 0, "attempts": 0}
    attempts = ctx.db.all_attempts()
    for a in attempts:
        sums["attempts"] += 1
        st = a["cost_status"]
        chk.counts[f"attempts_{st}"] += 1
        aid = a["attempt_id"]
        if reservation is not None and a["reserved_nanousd"] != reservation:
            chk.fail("reservation_differs_from_pricing", attempt_id=aid, reserved=a["reserved_nanousd"])
        if st == "reserved":
            sums["reserved_nanousd"] += int(a["reserved_nanousd"])
            chk.fail("attempt_not_ended", attempt_id=aid)
            continue
        if a["ended_at"] is None:
            chk.fail("attempt_without_end_time", attempt_id=aid)
        # A provider response (status ok) or a usage object means the attempt may
        # be billed: it must be reconciled from usage or kept at its reservation.
        # Only the replay adapter never bills (it re-reads recorded results).
        billed = a["status"] == "ok" or bool(a["usage"])
        if a["adapter"] != "replay":
            if billed and st not in ("reconciled", "unknown"):
                chk.fail("billed_attempt_not_charged", attempt_id=aid, status=a["status"], cost_status=st)
            elif st == "released" and not _definitely_unbilled(a):
                chk.fail("released_attempt_not_definitely_unbilled", attempt_id=aid, status=a["status"],
                         http_status=a["http_status"])
        if st == "reconciled":
            sums["reconciled_nanousd"] += int(a["cost_nanousd"] or 0)
            if not a["usage"]:
                chk.fail("reconciled_without_usage", attempt_id=aid)
                continue
            usage = Usage.model_validate(json.loads(a["usage"]))
            try:
                expected = cost_nanousd(usage, price)
            except PricingError as exc:
                chk.fail("usage_not_priceable", attempt_id=aid, error=str(exc)[:160])
                continue
            if a["cost_nanousd"] != expected:
                chk.fail("reconciled_cost_mismatch", attempt_id=aid, stored=a["cost_nanousd"], expected=expected)
            if usage.total_tokens and usage.total_tokens != usage.input_tokens + usage.output_tokens:
                chk.fail("usage_total_inconsistent", attempt_id=aid)
            if usage.cache_write_tokens:
                chk.counts["attempts_with_cache_writes"] += 1
        elif st == "unknown":
            sums["unknown_nanousd"] += int(a["cost_nanousd"] or 0)
            if a["cost_nanousd"] != a["reserved_nanousd"]:
                chk.fail("unknown_cost_not_reservation", attempt_id=aid)
        elif st == "released":
            if a["cost_nanousd"] not in (0, None):
                chk.fail("released_attempt_charged", attempt_id=aid, cost=a["cost_nanousd"])
        else:
            chk.fail("unknown_cost_status", attempt_id=aid, cost_status=st)
    _check_attempt_numbers(ctx, chk, attempts)
    status = ctx.db.ledger_status()
    for k, v in sums.items():
        if status.get(k) != v:
            chk.fail("ledger_total_mismatch", field=k, recomputed=v, ledger=status.get(k))
    chk.counts["reconciled_nanousd"] = sums["reconciled_nanousd"]
    chk.counts["unknown_nanousd"] = sums["unknown_nanousd"]
    row = ctx.db._q("SELECT history FROM ledger WHERE id=1")
    if row:
        caps = [int(h["cap"]) for h in json.loads(row[0]["history"])]
        if sums["reconciled_nanousd"] + sums["unknown_nanousd"] > max(caps):
            chk.fail("spend_exceeds_every_cap", charged=sums["reconciled_nanousd"] + sums["unknown_nanousd"],
                     max_cap=max(caps))


#: Attempt statuses after which the provider definitely did not bill: a 429 or
#: another 4xx answer (``models.luna`` classifies these as ``charge="none"``)
#: and the mock adapter's rejected policy call.
DEFINITE_UNBILLED_STATUSES = ("rate_limited", "rejected")


def _definitely_unbilled(a: Mapping[str, Any]) -> bool:
    if a["status"] == "ok" or a["usage"]:
        return False
    if a["status"] in DEFINITE_UNBILLED_STATUSES:
        return True
    http = a["http_status"]
    return a["status"] in ("timeout", "server_error") and http is not None and 400 <= int(http) < 500


def _check_attempt_numbers(ctx: _Ctx, chk: _Check, attempts: list[dict]) -> None:
    """Physical attempts of one logical request are numbered 1, 2, ... without gaps.

    A *restart* (a new run of ``generate`` at attempt 1, after a crash, an
    infrastructure pause or a configuration/spend-cap pause) is allowed only
    after the previous attempt ended; no attempt may start after the request's
    result was saved (the model is never asked again for a completed request).
    API requests are not exactly once: a restart after an ``ok`` attempt (a
    crash between the response and saving it) is counted, not hidden.
    """
    completed_at = {r["logical_id"]: r["completed_at"] for r in ctx.db._q(
        "SELECT logical_id, completed_at FROM requests WHERE status='completed'")}
    by_lid: dict[str, list[dict]] = defaultdict(list)
    for a in attempts:
        by_lid[a["logical_id"]].append(a)
    for lid, atts in by_lid.items():
        atts.sort(key=lambda a: (float(a["started_at"]), int(a["attempt_no"]), a["attempt_id"]))
        prev = None
        for a in atts:
            n = int(a["attempt_no"])
            if prev is None:
                if n != 1:
                    chk.fail("attempt_numbers_not_contiguous", logical_id=lid, attempt_no=n, expected=1)
            elif n == int(prev["attempt_no"]) + 1:
                pass
            elif n == 1:
                chk.counts["attempt_restarts"] += 1
                if prev["cost_status"] == "reserved" or prev["ended_at"] is None:
                    chk.fail("restart_while_attempt_open", logical_id=lid, attempt_id=a["attempt_id"])
                elif prev["status"] == "ok":
                    chk.counts["restarts_after_ok_attempt"] += 1
            else:
                chk.fail("attempt_numbers_not_contiguous", logical_id=lid, attempt_no=n,
                         expected=int(prev["attempt_no"]) + 1)
            done = completed_at.get(lid)
            if done is not None and float(a["started_at"]) > float(done):
                chk.fail("attempt_after_request_completed", logical_id=lid, attempt_id=a["attempt_id"])
            prev = a


# --------------------------------------------------------------------------- request provenance


def _check_provenance(ctx: _Ctx, chk: _Check) -> None:
    from ..models.base import ModelRequest, ModelResult

    attempts_by_lid: dict[str, list[dict]] = defaultdict(list)
    for a in ctx.db.all_attempts():
        attempts_by_lid[a["logical_id"]].append(a)
    tool_calls: dict[str, dict[str, str]] = {}
    for req in ctx.requests:
        lid = req["logical_id"]
        chk.counts["requests"] += 1
        for col in ("payload_blob", "result_blob"):
            digest = req.get(col)
            if not digest:
                continue
            try:
                data = ctx.db.get_blob(digest)
            except KeyError:
                chk.fail(f"{col}_missing", logical_id=lid)
                continue
            if sha256_hex(data) != digest:
                chk.fail(f"{col}_content_address_mismatch", logical_id=lid)
        payload = ctx.payload(req)
        if payload is not None:
            try:
                if ModelRequest.model_validate(payload).payload_hash() != req["payload_hash"]:
                    chk.fail("payload_hash_mismatch", logical_id=lid)
            except Exception as exc:
                chk.fail("payload_invalid", logical_id=lid, error=str(exc)[:160])
        atts = attempts_by_lid.get(lid, [])
        for a in atts:
            if a["payload_hash"] != req["payload_hash"]:
                chk.fail("attempt_payload_hash_mismatch", attempt_id=a["attempt_id"])
            if a["run_id"] != req["run_id"]:
                chk.fail("attempt_run_mismatch", attempt_id=a["attempt_id"])
        if req["status"] == "completed":
            chk.counts["completed_requests"] += 1
            if not atts:
                chk.fail("completed_request_without_attempt", logical_id=lid)
            elif not any(a["status"] == "ok" for a in atts):
                chk.fail("completed_request_without_ok_attempt", logical_id=lid)
            res = ctx.result(req)
            if res is None:
                chk.fail("completed_request_without_result", logical_id=lid)
                continue
            try:
                result = ModelResult.model_validate(res)
            except Exception as exc:
                chk.fail("result_invalid", logical_id=lid, error=str(exc)[:160])
                continue
            if result.logical_id != lid:
                chk.fail("result_logical_id_mismatch", logical_id=lid)
            tool_calls[lid] = {tc.call_id: tc.name for tc in result.tool_calls}
            ok_usage = [a["usage"] for a in atts if a["status"] == "ok" and a["usage"]]
            if ok_usage and json.loads(ok_usage[-1]) != result.usage.model_dump(mode="json"):
                chk.fail("result_usage_differs_from_attempt", logical_id=lid)
        else:
            chk.counts["incomplete_requests"] += 1
    known = set(ctx.req_by_lid)
    for lid in attempts_by_lid:
        if lid not in known:
            chk.fail("attempt_without_request", logical_id=lid)
    for run_id in ctx.runs:
        for ev in ctx.events(run_id):
            chk.counts["tool_events"] += 1
            req = ctx.req_by_lid.get(ev["logical_id"])
            if req is None or req["status"] != "completed":
                chk.fail("event_without_completed_request", event_id=ev["event_id"])
                continue
            if req["run_id"] != run_id:
                chk.fail("event_request_from_other_run", event_id=ev["event_id"], request_run=req["run_id"])
            calls = tool_calls.get(ev["logical_id"], {})
            if calls.get(ev["call_id"]) != ev["tool_name"]:
                chk.fail("event_not_a_response_tool_call", event_id=ev["event_id"])


# --------------------------------------------------------------------------- branch isolation


def _check_branches(ctx: _Ctx, chk: _Check) -> None:
    from ..agent.context import HistoryBlock, history_hash
    from ..env.types import EnvState

    snapshot_hashes: dict[str, set[str]] = defaultdict(set)
    for r in ctx.db._q("SELECT run_id, snapshot_hash FROM snapshots"):
        snapshot_hashes[r["run_id"]].add(r["snapshot_hash"])
    for run_id, row in ctx.runs.items():
        phase = ctx.phase(run_id)
        for ev in ctx.events(run_id):
            if not str(ev["logical_id"]).startswith(run_id + "/d"):
                chk.fail("event_logical_id_not_of_run", run_id=run_id, event_id=ev["event_id"])
            if phase in EXPLORATION_PHASES and ev["tool_name"] == "submit_prediction":
                chk.fail("prediction_event_in_exploration_run", run_id=run_id, event_id=ev["event_id"])
        if phase in EXPLORATION_PHASES:
            for req in ctx.reqs_by_run.get(run_id, []):
                if req["phase"] not in EXPLORATION_PHASES:
                    chk.fail("evaluation_request_in_exploration_run", run_id=run_id, logical_id=req["logical_id"])
        cp_id = row.get("parent_checkpoint_id")
        if not cp_id:
            if row["kind"] == "eval":
                chk.fail("eval_branch_without_checkpoint", run_id=run_id)
            continue
        chk.counts["branches_checked"] += 1
        parent = row.get("parent_run_id")
        cp = ctx.db.get_checkpoint(cp_id)
        if cp is None:
            chk.fail("parent_checkpoint_missing", run_id=run_id, checkpoint_id=cp_id)
            continue
        if cp["run_id"] != parent:
            chk.fail("checkpoint_of_other_run", run_id=run_id, checkpoint_id=cp_id)
        if cp["snapshot_hash"] not in snapshot_hashes.get(cp["run_id"], set()):
            chk.fail("checkpoint_snapshot_not_in_parent_snapshots", checkpoint_id=cp_id)
        try:
            psnap = ctx.db.snapshot_by_hash(cp["snapshot_hash"])
        except KeyError:
            chk.fail("checkpoint_snapshot_blob_missing", checkpoint_id=cp_id)
            continue
        hist = [HistoryBlock.model_validate(b) for b in psnap.get("history") or []]
        if EnvState.model_validate(psnap["env_state"]).state_hash() != cp["env_state_hash"]:
            chk.fail("checkpoint_env_hash_mismatch", checkpoint_id=cp_id)
        if history_hash(hist) != cp["history_hash"]:
            chk.fail("checkpoint_history_hash_mismatch", checkpoint_id=cp_id)
        if (psnap.get("memory") or {}).get("version") != cp["memory_version"]:
            chk.fail("checkpoint_memory_version_mismatch", checkpoint_id=cp_id)
        if psnap.get("turn_items") or psnap.get("pending_blocks"):
            chk.fail("checkpoint_not_clean_boundary", checkpoint_id=cp_id)
        first = ctx.first_snapshot(run_id)
        if first is None:
            chk.fail("branch_without_snapshot", run_id=run_id)
            continue
        if EnvState.model_validate(first["env_state"]).state_hash() != cp["env_state_hash"]:
            chk.fail("branch_env_differs_from_checkpoint", run_id=run_id)
        bhist = [HistoryBlock.model_validate(b) for b in first.get("history") or []]
        if history_hash(bhist) != cp["history_hash"]:
            chk.fail("branch_history_differs_from_checkpoint", run_id=run_id)
        if row["kind"] == "eval" and (first.get("memory") or {}).get("version") != cp["memory_version"]:
            chk.fail("branch_memory_differs_from_checkpoint", run_id=run_id)
        if (first.get("counters") or {}).get("model_requests", 0) != 0:
            chk.fail("branch_inherited_counters", run_id=run_id)
    for rec in ctx.db.list_records("prediction"):
        d = rec["data"]
        branch = ctx.runs.get(d.get("branch_run_id", rec["key"]))
        chk.counts["prediction_records"] += 1
        if branch is None:
            chk.fail("prediction_record_without_branch_run", key=rec["key"])
            continue
        if d.get("kind") == "checkpoint":
            if branch.get("parent_run_id") != d.get("parent_run_id") or branch.get("parent_checkpoint_id") != d.get("checkpoint_id"):
                chk.fail("prediction_record_parent_mismatch", key=rec["key"])


# --------------------------------------------------------------------------- label isolation (non-payload part)


#: Code whose change can alter generated worlds, question selection, texts or labels.
GENERATOR_CODE_KEYS = ("src/env", "src/evaluation", "src/config.py", "src/util.py")


def _check_labels(ctx: _Ctx, chk: _Check, info: dict[str, Any]) -> None:
    """Label isolation on the stored banks, plus regenerability against the current code.

    Strict (what was actually asked): every stored bank is readable, its
    question texts carry no researcher field, and every prediction record's
    ``bank_hash`` is the stored bank's.  Regenerability (the current code
    reproduces the stored bank: hash under the current generator version,
    identical regeneration, texts re-rendered from recipes, labels re-derived
    by the simulator) is reported in ``info['code_regenerability']``; it is a
    violation only when the manifest says the study was collected with the
    same generator code (``GENERATOR_CODE_KEYS``), where a difference can only
    mean a defect or tampering.
    """
    from ..agent.study import code_hashes
    from ..evaluation.questions import label_for, question_text

    current = code_hashes()
    recorded = ctx.manifest.get("code_hashes") or {}
    changed = sorted(k for k in set(current) | set(recorded) if current.get(k) != recorded.get(k))
    generator_same = bool(recorded) and all(current.get(k) == recorded.get(k) for k in GENERATOR_CODE_KEYS)
    regen: dict[str, Any] = {
        "informational": True,
        "code_hashes_match": not changed,
        "changed_code_hashes": changed,
        "generator_code_unchanged": generator_same,
        "banks_checked": 0,
        "banks_regenerated_identically": 0,
        "banks": {},
    }
    if not generator_same:
        regen["note"] = ("collected with different generator code: stored banks are authoritative for every check; "
                         "regeneration with the current code is informational only")
    bank_hashes_used: dict[int, set[str]] = defaultdict(set)
    for rec in ctx.db.list_records("prediction"):
        d = rec["data"] if isinstance(rec["data"], dict) else {}
        if d.get("seed") is not None and d.get("bank_hash"):
            bank_hashes_used[int(d["seed"])].add(str(d["bank_hash"]))
    for rec in ctx.db.list_records("question_bank"):
        seed = int(rec["key"])
        chk.counts["banks_checked"] += 1
        stored = ctx.stored_bank(seed)
        if stored is None:
            chk.fail("stored_bank_unreadable", seed=seed, error=ctx.stored_bank_errors.get(seed))
            continue
        world = ctx.world(seed)
        for q in stored.questions:
            for bad in (q.signature, q.stratum, world.rules_hash(), "label", "stratum"):
                if bad and re.search(r"(?<![A-Za-z0-9])" + re.escape(bad) + r"(?![A-Za-z0-9])", q.text):
                    chk.fail("researcher_field_in_question_text", question_id=q.question_id, string=bad[:40])
        for h in sorted(bank_hashes_used.get(seed, ())):
            if h != stored.bank_hash:
                chk.fail("prediction_bank_hash_differs_from_stored_bank", seed=seed, record_bank_hash=h[:16])
        # ---- regenerability against the current code
        n = len(stored.questions)
        try:
            fresh = ctx.regenerated_bank(seed)
            identical, regen_error = fresh.bank_hash == stored.bank_hash, None
        except Exception as exc:  # e.g. GeneratorDefect under changed code
            identical, regen_error = False, f"{type(exc).__name__}: {exc}"[:200]
        bad_text = [q.question_id for q in stored.questions
                    if question_text(world, q.recipe, ctx.cfg.evaluation, ctx.cfg.world) != q.text]
        bad_label = [q.question_id for q in stored.questions
                     if label_for(world, q.recipe, ctx.cfg.evaluation, ctx.cfg.world) != q.label]
        entry = {
            "hash_verifies_under_current_generator": stored.verify_hash(),
            "regenerated_identically": identical,
            "texts_rerendered_equal": f"{n - len(bad_text)}/{n}",
            "labels_rederived_equal": f"{n - len(bad_label)}/{n}",
        }
        if regen_error:
            entry["regeneration_error"] = regen_error
        regen["banks"][str(seed)] = entry
        regen["banks_checked"] += 1
        regen["banks_regenerated_identically"] += int(identical)
        if generator_same:
            if not (entry["hash_verifies_under_current_generator"] and identical):
                chk.fail("stored_bank_not_reproducible", seed=seed)
            for qid in bad_text:
                chk.fail("question_text_not_function_of_recipe", question_id=qid)
            for qid in bad_label:
                chk.fail("stored_label_not_simulator_label", question_id=qid)
    for run_id in ctx.runs:
        for ev in ctx.events(run_id):
            if ev["tool_name"] == "submit_prediction" and ev["ok"]:
                chk.counts["prediction_results"] += 1
                if ev["result_text"] != "Prediction recorded.":
                    chk.fail("prediction_result_gives_feedback", event_id=ev["event_id"])
    info["code_regenerability"] = regen


# --------------------------------------------------------------------------- prediction records


def _same(a: Any, b: Any) -> bool:
    """Equality of JSON-shaped values; numbers compare numerically (never bool vs number)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-12
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _branch_status(ctx: _Ctx, run_id: str) -> str | None:
    """A pause is recorded on the run row only; otherwise the latest snapshot's status."""
    from ..agent.runner import PAUSE_STATUSES

    row = ctx.runs.get(run_id) or {}
    if row.get("status") in PAUSE_STATUSES:
        return str(row["status"])
    latest = ctx.latest_snapshot(run_id)
    return str(latest.get("status")) if latest is not None else row.get("status")


def _check_predictions(ctx: _Ctx, chk: _Check) -> None:
    """Re-derive every prediction record of an eval / no-experience branch from recorded data.

    * status: the branch's latest snapshot (or the run row's pause status);
      ``final`` iff that status is a final evaluation status;
    * prediction: the arguments of the branch's single successful
      ``submit_prediction`` event (validated as the runner did), or none;
    * score fields: ``evaluation.questions.score_prediction`` with the question
      from the STORED bank; usage counters: the branch's final snapshot;
    * checkpoint metadata: the parent checkpoint row (actual step,
      terminal substitute, parent alive).
    Finished eval / no-experience branches without a record are flagged.
    """
    from ..evaluation.questions import score_prediction
    from ..evaluation.runner import FINAL_EVAL_STATUSES

    records = {rec["key"]: rec["data"] for rec in ctx.db.list_records("prediction")}
    for key, d in records.items():
        if not isinstance(d, dict):
            chk.fail("record_not_an_object", key=key)
            continue
        chk.counts["records_checked"] += 1
        branch_id = d.get("branch_run_id", key)
        if branch_id != key:
            chk.fail("record_key_differs_from_branch", key=key)
        row = ctx.runs.get(branch_id)
        if row is None:
            continue  # reported by branch_isolation (prediction_record_without_branch_run)
        first = ctx.first_snapshot(branch_id) or {}
        latest = ctx.latest_snapshot(branch_id) or {}
        status = _branch_status(ctx, branch_id)
        if d.get("status") != status:
            chk.fail("record_status_differs_from_branch", key=key, record=d.get("status"), branch=status)
        final = status in FINAL_EVAL_STATUSES
        if bool(d.get("final")) != final:
            chk.fail("record_final_flag_wrong", key=key, status=status, final=d.get("final"))
        qid = d.get("question_id") or first.get("question_id")
        if first.get("question_id") is not None and qid != first.get("question_id"):
            chk.fail("record_question_differs_from_branch", key=key)
        seed = d.get("seed") if d.get("seed") is not None else row.get("seed")
        if seed is not None and row.get("seed") is not None and int(seed) != int(row["seed"]):
            chk.fail("record_seed_differs_from_branch", key=key)
        if d.get("kind") == "checkpoint":
            cp = ctx.db.get_checkpoint(str(d.get("checkpoint_id") or ""))
            if cp is not None:
                bad = [k for k, v in (("actual_step", cp["actual_step"]), ("terminal_substitute", bool(cp["terminal"])),
                                      ("parent_alive", bool(cp["alive"]))) if k in d and not _same(d.get(k), v)]
                sched = d.get("scheduled_step")
                if cp["scheduled_step"] is not None and sched is not None and int(sched) != int(cp["scheduled_step"]):
                    bad.append("scheduled_step")
                if cp["terminal"] and sched is not None and not int(cp["actual_step"]) < int(sched):
                    bad.append("terminal_substitute_not_earlier")
                if bad:
                    chk.fail("record_checkpoint_metadata_wrong", key=key, fields=bad)
        if not final:
            chk.counts["non_final_records"] += 1
            continue
        chk.counts["final_records_rederived"] += 1
        submits = [ev for ev in ctx.events(branch_id) if ev["tool_name"] == "submit_prediction" and ev["ok"]]
        derived = None
        if status == "predicted":
            if len(submits) != 1:
                chk.fail("predicted_without_single_submission", key=key, submissions=len(submits))
            if submits:
                args = _write_args("submit_prediction", submits[-1]["args_json"])
                if args is None:
                    chk.fail("submission_arguments_invalid", key=key)
                else:
                    derived = args.model_dump(mode="json")
        elif submits:
            chk.fail("submission_without_predicted_status", key=key, status=status)
        if not _same(d.get("prediction"), derived):
            chk.fail("record_prediction_differs_from_submission", key=key)
        bank = ctx.stored_bank(int(seed)) if seed is not None else None
        if bank is None:
            chk.fail("no_stored_question_bank", key=key, seed=seed)
            continue
        try:
            q = bank.by_id(str(qid))
        except KeyError:
            chk.fail("record_question_not_in_stored_bank", key=key, question_id=qid)
            continue
        if d.get("stratum") is not None and d["stratum"] != q.stratum:
            chk.fail("record_stratum_differs_from_bank", key=key)
        score = score_prediction(q, derived if status == "predicted" else None)
        diffs = sorted(k for k, v in score.items() if k != "question_id" and not _same(d.get(f"score_{k}"), v))
        if diffs:
            chk.fail("record_score_differs_from_rederived", key=key, fields=diffs[:8])
        counters = latest.get("counters") or {}
        cdiff = [k for k in ("model_requests", "input_tokens", "output_tokens", "reasoning_tokens", "tool_errors",
                             "tool_calls") if k in d and not _same(d.get(k), counters.get(k))]
        if cdiff:
            chk.fail("record_counters_differ_from_branch", key=key, fields=cdiff)
    for run_id, row in ctx.runs.items():
        if row["kind"] not in ("eval", "no_experience"):
            continue
        chk.counts["branch_runs_checked"] += 1
        status = _branch_status(ctx, run_id)
        if status in FINAL_EVAL_STATUSES and run_id not in records:
            chk.fail("finished_branch_without_record", run_id=run_id, status=status)


# --------------------------------------------------------------------------- entry point


CHECK_NAMES = (
    "hidden_state_canaries",
    "decision_isolation",
    "instructions_and_tools",
    "history_budget",
    "environment_and_archive",
    "memory_permissions",
    "ledger",
    "request_provenance",
    "branch_isolation",
    "label_isolation",
    "prediction_records",
)


def audit_study(study_dir: str | Path, *, max_examples: int = 5) -> dict[str, Any]:
    """Run every check; ``ok`` is True only if all checks pass."""
    study_dir = Path(study_dir)
    db = open_study_db(study_dir)
    checks = {n: _Check(n, max_examples=max_examples) for n in CHECK_NAMES}
    informational: dict[str, Any] = {}
    try:
        ctx = _Ctx(db, study_dir)
        steps: list[tuple[tuple[str, ...], Callable[[], None]]] = [
            (("hidden_state_canaries", "decision_isolation", "instructions_and_tools", "history_budget",
              "label_isolation", "request_provenance"), lambda: _run_payload_checks(ctx, checks)),
            (("environment_and_archive",), lambda: _check_environment(ctx, checks["environment_and_archive"])),
            (("memory_permissions",), lambda: _check_memory(ctx, checks["memory_permissions"])),
            (("ledger",), lambda: _check_ledger(ctx, checks["ledger"])),
            (("request_provenance",), lambda: _check_provenance(ctx, checks["request_provenance"])),
            (("branch_isolation",), lambda: _check_branches(ctx, checks["branch_isolation"])),
            (("label_isolation",), lambda: _check_labels(ctx, checks["label_isolation"], informational)),
            (("prediction_records",), lambda: _check_predictions(ctx, checks["prediction_records"])),
        ]
        for names, fn in steps:
            try:
                fn()
            except Exception as exc:  # an audit that cannot run is a failed audit
                for n in names:
                    checks[n].fail("check_raised", error=f"{type(exc).__name__}: {exc}"[:300])
        synthetic = bool(ctx.manifest.get("synthetic", True))
    finally:
        db.close()
    results = {n: c.result() for n, c in checks.items()}
    return {
        "ok": all(r["ok"] for r in results.values()),
        "study_dir": str(study_dir),
        "synthetic": synthetic,
        "checks": results,
        "informational": informational,
    }
