"""Checkpoint memory interventions: edits, manifests, review, independent branches (plan 8.1-8.3, 9; M5).

The fixture builds a mock study (only a ``raw_archive`` trajectory, which must
never be targeted) and adds two controlled ``self_organized`` runs whose
checkpoints are produced by real simulator transitions:

* an alive run (12 steps) whose workspace holds a known claim about a variety
  ``V`` that was inspected in room 0 (so its evidence left the 300-token
  history window), a JSON copy of that claim, unrelated lines, and a decoy
  claim about a variety ``W`` that is still visible (must be rejected);
* a physically dead run (terminal at step 10, substituting scheduled step 12).

Expected edits, visibility and probe questions are derived in this file from
the raw texts, the simulator and the question generator, not from the module
under test.  Everything here is a synthetic development artifact (mock
adapter), never a Luna result.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from dungeon_gourmet.agent import prompts
from dungeon_gourmet.agent.context import history_hash, history_text, make_block, render_call, select_history
from dungeon_gourmet.agent.runner import TERMINAL_STATUSES, Counters, RunnerState, initial_exploration_state
from dungeon_gourmet.env.generator import reset_world
from dungeon_gourmet.env.narration import narrate_event, render_observation
from dungeon_gourmet.env.observation import public_observation
from dungeon_gourmet.env.transition import canonical_action, step as env_step
from dungeon_gourmet.env.types import InspectAction, MoveAction
from dungeon_gourmet.evaluation.questions import generate_question_bank
from dungeon_gourmet.interventions import edits as E
from dungeon_gourmet.interventions.manifests import (
    ReviewError,
    export_manifest,
    load_manifest,
    manifest_hash,
    proposal_hash,
    review_target,
    save_manifest,
    validate_manifest,
)
from dungeon_gourmet.interventions.runner import (
    InterventionRunError,
    action_outcome,
    aggregate,
    run_interventions,
    select_targets,
)
from dungeon_gourmet.env.types import ConsumeAction
from dungeon_gourmet.memory.search import tokenize
from dungeon_gourmet.memory.workspace import WorkspaceBackend
from dungeon_gourmet.models.base import ModelInfrastructureError
from dungeon_gourmet.models.mock import HeuristicPolicy, MockAdapter, MockTurn
from dungeon_gourmet.tokens import count_tokens
from dungeon_gourmet.util import hash_obj, sha256_hex

from study_helpers import make_smoke_study, small_config

HISTORY_BUDGET = 300
PARENT_REQUESTS = 590  # parent counters near the 600 main-run limit; branches must not inherit them
QUESTION_MARKER = "Prediction question about a hypothetical dish"


# --------------------------------------------------------------------------- controlled synthetic runs


def _trajectory(world, cfg, n_steps):
    """Inspect every ingredient in the room (id order), then move carrying nothing."""
    state = reset_world(world, cfg.world)
    inspected: set[str] = set()
    out = []
    while len(out) < n_steps:
        todo = [it for it in state.items if it.kind == "ingredient" and it.item_id not in inspected]
        action = InspectAction(item_id=todo[0].item_id) if todo else MoveAction(carry_item_ids=())
        tr = env_step(world, state, action, cfg.world)
        assert tr.valid
        if todo:
            inspected.add(todo[0].item_id)
        out.append((action, tr))
        state = tr.state
    return out


def _blocks_and_events(run_id, traj):
    blocks, events = [], []
    for k, (action, tr) in enumerate(traj):
        eid = f"{run_id}:e{k:05d}"
        args = {a: b for a, b in canonical_action(action).items() if a != "kind"}
        text = narrate_event(tr.event)
        blocks.append(make_block(block_id=eid, decision_index=k, env_step=tr.event.step - 1, tool_name=action.kind,
                                 call_text=render_call(action.kind, None, args), result_text=text,
                                 public_event_id=eid))
        events.append({
            "event_id": eid, "decision_index": k, "logical_id": f"{run_id}/d{k:04d}/r0", "call_id": f"c{k}",
            "tool_name": action.kind, "args_json": json.dumps(args), "ok": True, "error_code": None,
            "result_text": text, "result_meta": {"action": canonical_action(action)}, "is_env_action": True,
            "env_step_before": tr.event.step - 1, "env_step_after": tr.event.step,
            "state_hash_before": None, "state_hash_after": tr.state.state_hash(),
            "memory_version_before": None, "memory_version_after": None,
            "public_event": tr.event.model_dump(mode="json"), "private_outcome": tr.private.model_dump(mode="json"),
        })
    return blocks, events


def _pick_world(study, seeds, n_steps, need_decoy):
    """First seed where a room-0 variety V is invisible at the checkpoint and has >= 2 probes."""
    cfg = study.cfg
    for seed in seeds:
        world = study.world(seed)
        traj = _trajectory(world, cfg, n_steps)
        blocks, events = _blocks_and_events(f"probe-{seed}", traj)
        visible = select_history(blocks, HISTORY_BUDGET)
        vis_ids = {b.public_event_id for b in visible} | {events[-1]["event_id"]}
        obs = render_observation(public_observation(world, traj[-1][1].state, traj[-1][1].event, cfg.world))
        vis_tokens = set(tokenize(history_text(visible) + "\n" + obs))
        bank = generate_question_bank(world, cfg.evaluation, cfg.world)
        room0 = [e["private_outcome"]["inspected_variety_ids"][0] for e in events[:4]]
        visible_inspected = [e["private_outcome"]["inspected_variety_ids"][0] for e in events
                             if e["event_id"] in vis_ids and e["public_event"]["event_type"] == "inspect"]
        for vid in room0:
            v = world.variety(vid)
            stem = tokenize(v.name)[0]
            probes = [q for q in bank.questions if vid in q.variety_ids]
            if stem in vis_tokens or vid in visible_inspected or len(probes) < 2:
                continue
            if any(tokenize(o.name)[0] == stem for o in world.varieties if o.variety_id != vid):
                continue
            decoy = next((world.variety(x) for x in reversed(visible_inspected) if x != vid), None)
            if need_decoy and decoy is None:
                continue
            return SimpleNamespace(seed=seed, world=world, traj=traj, V=v, W=decoy, probes=probes[:2], bank=bank)
    raise AssertionError("no suitable synthetic world found")


def _add_run(study, run_id, pick, files, *, dead):
    cfg, db = study.cfg, study.db
    blocks, events = _blocks_and_events(run_id, pick.traj)
    final_env = pick.traj[-1][1].state
    if dead:
        final_env = final_env.model_copy(update={"dead": True, "health": 0})
    wb = WorkspaceBackend.from_limits(db, cfg.limits)
    for p, c in files.items():
        assert wb.write(p, c).ok
    snap = wb.snapshot()
    counters = Counters(model_requests=PARENT_REQUESTS, env_actions=len(pick.traj),
                        input_tokens=123_456, output_tokens=7_890)
    st0 = initial_exploration_state(run_id=run_id, condition="self_organized", world=pick.world, cfg=cfg,
                                    horizon=cfg.study.pilot_horizon, checkpoint_steps=list(cfg.study.pilot_checkpoints))
    data = st0.model_dump(mode="json")
    data.update(env_state=final_env.model_dump(mode="json"), last_event=pick.traj[-1][1].event.model_dump(mode="json"),
                memory=snap.model_dump(mode="json"), history=[b.model_dump(mode="json") for b in blocks],
                decision_index=len(pick.traj), event_seq=len(pick.traj), counters=counters.model_dump(mode="json"),
                status="dead" if dead else "running")
    state = RunnerState.model_validate(data)
    db.create_run(run_id, kind=study.kind, seed=pick.seed, condition="self_organized",
                  config_hash=cfg.config_hash(), meta={"test_fixture": "synthetic controlled checkpoint"})
    cp = {
        "checkpoint_id": f"{run_id}:terminal" if dead else f"{run_id}:cp{final_env.step:03d}",
        "scheduled_step": None if dead else final_env.step, "actual_step": final_env.step, "terminal": dead,
        "alive": not dead, "env_state_hash": final_env.state_hash(), "history_hash": history_hash(blocks),
        "memory_version": snap.version, "counters": counters.model_dump(mode="json"), "config_hash": cfg.config_hash(),
    }
    db.commit_step(run_id, snapshot=state.model_dump(mode="json"), env_step=final_env.step,
                   status=state.status, events=events, memory_versions=[(snap.version, "workspace", snap.manifest)],
                   checkpoints=[cp])
    return SimpleNamespace(run_id=run_id, checkpoint_id=cp["checkpoint_id"], state=state, files=files, snap=snap,
                           **vars(pick))


def _parent_fingerprint(db, run_id):
    seq, snap = db.latest_snapshot(run_id)
    cps = db.list_checkpoints(run_id)
    blobs = {}
    for cp in cps:
        st = RunnerState.model_validate(db.snapshot_by_hash(cp["snapshot_hash"]))
        for h in st.memory.manifest.values():
            blobs[h] = sha256_hex(db.get_blob(h))
    return seq, hash_obj(snap), json.dumps(cps, sort_keys=True, default=str), blobs, len(db.tool_events(run_id))


class FailingAdapter:
    """Counts like the mock adapter but every generation is a transport failure."""

    name = "mock"

    def __init__(self, inner):
        self.inner = inner

    async def count_input_tokens(self, request):
        return await self.inner.count_input_tokens(request)

    async def generate(self, request, recorder):
        raise ModelInfrastructureError("simulated transport outage")


@pytest.fixture(scope="module")
def iv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("iv")
    cfg = small_config(context={"history_text_tokens": HISTORY_BUDGET},
                       interventions={"repetitions_per_variant": 2, "prediction_questions_per_target": 2})
    study = make_smoke_study(tmp, cfg, evaluate=False, conditions=["raw_archive"])
    a = _pick_world(study, range(21, 80), 12, need_decoy=True)
    alive_files = {
        "notes.txt": (f"{a.W.name} sits well when eaten raw.\n"
                      f"{a.V.name}: raw it is harmful, roast first.\n"
                      "Rations are safe to eat.\n"
                      "Water and fuel refill by one per room.\n"
                      "Moving costs five satiety.\n"),
        "rules.json": json.dumps({a.V.name: "harmful", "moves": "cost 5 satiety"}, indent=2) + "\n",
    }
    alive = _add_run(study, "smoke-s%d-self_organized" % a.seed, a, alive_files, dead=False)
    d = _pick_world(study, [s for s in range(81, 160) if s != a.seed], 10, need_decoy=False)
    dead_files = {"log.md": f"# log\n{d.V.name} is toxic raw; boil it.\nThe second room had two items.\n"}
    dead = _add_run(study, "smoke-s%d-self_organized" % d.seed, d, dead_files, dead=True)
    before = {r.run_id: _parent_fingerprint(study.db, r.run_id) for r in (alive, dead)}
    path = Path(export_manifest(study)["manifest"])
    manifest = load_manifest(path)
    targets = {t["run_id"]: t for t in manifest["targets"]}
    default_run = run_interventions(study, path)
    real = study.adapter
    study.adapter = FailingAdapter(real)
    paused = run_interventions(study, path, include_unaudited=True, target_ids=[targets[dead.run_id]["target_id"]])
    paused_records = {r["key"]: dict(r["data"]) for r in study.db.list_records("intervention")}
    study.adapter = real
    full = run_interventions(study, path, include_unaudited=True)
    after = {r.run_id: _parent_fingerprint(study.db, r.run_id) for r in (alive, dead)}
    records = {r["key"]: r["data"] for r in study.db.list_records("intervention")}
    yield SimpleNamespace(study=study, cfg=cfg, alive=alive, dead=dead, path=path, manifest=manifest,
                          targets=targets, default_run=default_run, paused=paused, paused_records=paused_records,
                          full=full, before=before, after=after, records=records, tmp=tmp)
    study.close()


def _payloads(db, run_id):
    return [db.get_request_payload(r["logical_id"]) for r in db.run_requests(run_id)]


def _texts(payload) -> str:
    return json.dumps(payload.payload(), ensure_ascii=False)


# --------------------------------------------------------------------------- pure edit machinery


def test_polarity_substitution_is_simultaneous_and_case_preserving():
    new, n = E.substitute("Harmful raw, but SAFE after roasting; it sits well.", "polarity")
    assert new == "Safe raw, but HARMFUL after roasting; it cramps painfully."
    assert n == 3
    assert E.substitution_tier("soak then roast it") == "operation"
    assert E.substitute("soak then roast it", "operation") == ("grind then boil it", 2)
    assert E.substitute("non-toxic when boiled", "polarity")[0] == "toxic when boiled"
    assert E.substitution_tier("rooms are long") is None


def test_file_lines_roundtrip_and_crlf_preserved():
    text = "a\r\nb\r\nc"
    fl = E.FileLines(text)
    assert fl.lines() == ["a", "b", "c"]
    assert fl.rebuild(set(), {}) == text
    edits = [{"path": "f", "op": "replace", "line": 2, "before": "b", "after": "B"},
             {"path": "f", "op": "delete", "start_line": 3, "end_line": 3, "before": "c"}]
    assert E.apply_file_edits(text, edits) == "a\r\nB\r"
    with pytest.raises(E.EditMismatch):
        E.apply_file_edits(text, [{"path": "f", "op": "delete", "start_line": 1, "end_line": 1, "before": "zz"}])
    assert E.apply_file_edits("only\n", [{"path": "f", "op": "delete", "start_line": 1, "end_line": 1,
                                          "before": "only"}]) == ""


def test_json_deletion_repairs_dangling_comma_and_extends_blocks():
    v = E.variety_names([("v01", "Skaenda berry"), ("v02", "Vindo root")])[0]
    files = {"k.json": '{\n  "moves": 5,\n  "Skaenda berry": "harmful"\n}\n'}
    out = E.build_relevant_deleted(files, [E.Span("k.json", 3, 3)])
    assert out.status == "ok"
    assert out.files_after["k.json"] == '{\n  "moves": 5\n}\n'
    assert [e["reason"] for e in out.edits if e["op"] == "replace"] == ["json_dangling_comma"]
    json.loads(out.files_after["k.json"])
    nested = '{\n  "Skaenda berry": {\n    "raw": "harmful"\n  },\n  "b": 1\n}\n'
    fl = E.FileLines(nested)
    assert E.structural_span(fl, 2, E.file_format(nested)) == (2, 4)
    out = E.build_relevant_deleted({"n.json": nested}, [E.Span("n.json", 2, 4)])
    assert out.status == "ok" and json.loads(out.files_after["n.json"]) == {"b": 1}
    assert v.mentioned_in("skaenda berries are fine") and not v.mentioned_in("skaendaberry")


def test_json_breaking_edit_is_invalid_not_clean_evidence():
    files = {"one.json": '{"Skaenda berry": "harmful", "b": 2}'}
    out = E.build_relevant_deleted(files, [E.Span("one.json", 1, 1)])
    assert out.status == "invalid"
    assert out.syntax_checks[0]["format_before"] == "json" and not out.syntax_checks[0]["valid_after"]
    expr = {"e.txt": "x == 1 if harmful else y\n"}
    sub = E.build_false_substitution(expr, E.Span("e.txt", 1, 1), [])
    assert sub.status == "ok" and sub.files_after["e.txt"] == "x == 1 if safe else y\n"
    assert E.expression_parses(sub.files_after["e.txt"])


def test_irrelevant_edit_matches_size_prefers_same_file_and_records_mismatch():
    names = E.variety_names([("v01", "Skaenda berry"), ("v02", "Vindo root")])
    files = {
        "a.txt": "Skaenda berry is harmful raw.\nshort\nThis line has roughly as many tokens.\nVindo root ok\n",
        "b.txt": "This line has roughly as many tokens too!\n",
    }
    rel = [E.Span("a.txt", 1, 1)]
    out = E.build_irrelevant_edit(files, rel, excluded_names=names)
    ctrl = out.extra["control"]
    assert out.status == "ok" and ctrl["match"] == "complete"
    chosen = ctrl["pairs"][0]["irrelevant"]
    assert (chosen["path"], chosen["start_line"]) == ("a.txt", 3)  # same file beats a similar-size other file
    exp = count_tokens("This line has roughly as many tokens.") - count_tokens("Skaenda berry is harmful raw.")
    assert ctrl["token_mismatch"] == exp
    assert ctrl["byte_mismatch"] == len("This line has roughly as many tokens.") - len("Skaenda berry is harmful raw.")
    only_related = {"a.txt": "Skaenda berry is harmful raw.\nVindo root ok\n"}
    none = E.build_irrelevant_edit(only_related, rel, excluded_names=names)
    assert none.status == "unavailable" and none.extra["control"]["match"] == "none"


# --------------------------------------------------------------------------- manifests


def test_targets_only_self_organized_in_fixed_order(iv):
    m = iv.manifest
    assert set(iv.targets) == {iv.alive.run_id, iv.dead.run_id}
    runs = {r["run_id"]: r for r in iv.study.db.list_runs()}
    assert all(runs[t["run_id"]]["condition"] == "self_organized" for t in m["targets"])
    assert [t["seed"] for t in m["targets"]] == sorted(t["seed"] for t in m["targets"])
    alive_log = next(x for x in m["selection"]["log"] if x["run_id"] == iv.alive.run_id)
    cands = alive_log["checkpoints"][0]["candidates"]
    decoy = cands[0]
    assert decoy["claim_id"].startswith("notes.txt#L1-1#") and not decoy["eligible"]
    assert "evidence_left_context" in decoy["failed"]
    assert cands[1]["eligible"] and cands[1]["claim_id"] == f"notes.txt#L2-2#{iv.alive.V.variety_id}"


def test_target_manifest_fields_and_automated_status(iv):
    t = iv.targets[iv.alive.run_id]
    db = iv.study.db
    cp = db.get_checkpoint(iv.alive.checkpoint_id)
    assert t["checkpoint_snapshot_hash"] == cp["snapshot_hash"]
    assert t["pre_edit_file_hashes"] == iv.alive.snap.manifest
    assert t["workspace_version"] == iv.alive.snap.version
    assert t["claim"]["text"] == f"{iv.alive.V.name}: raw it is harmful, roast first."
    start = iv.alive.files["notes.txt"].index(t["claim"]["text"])
    assert (t["claim"]["char_start"], t["claim"]["char_end"]) == (start, start + len(t["claim"]["text"]))
    assert [(r["path"], r["start_line"]) for r in t["redundant_locations"]] == [("rules.json", 2)]
    assert t["probe_question_ids"] == [q.question_id for q in iv.alive.probes]
    ev = t["eligibility"]["evidence_left_context"]
    assert ev["ok"] and ev["evidence_event_ids"] and not ev["visible_evidence_event_ids"]
    assert ev["first_evidence_step"] <= 4
    assert all(e["ok"] for e in t["eligibility"].values())
    assert "semantic" in t["eligibility"]["claim_absent_from_visible_context"]["note"]
    assert (t["audit_status"], t["automated"], t["proposer"]) == ("unaudited", True, "automated-heuristic")
    assert t["reviewer"] is None and t["second_reviewer"] is None and t["review_log"] == []
    assert t["proposal_hash"] == proposal_hash(t) and iv.manifest["manifest_hash"] == manifest_hash(iv.manifest)
    assert iv.manifest["study"]["synthetic"] is True and "not a Luna result" in iv.manifest["synthetic_label"]
    assert validate_manifest(iv.path, study=iv.study)["ok"]


def _variant_files(db, rec):
    return {p: db.get_blob(h).decode("utf-8") for p, h in rec["files_after"].items()}


def test_each_variant_has_exact_content(iv):
    t, db, a = iv.targets[iv.alive.run_id], iv.study.db, iv.alive
    v = t["variants"]
    V, W = a.V.name, a.W.name
    assert _variant_files(db, v["untouched"]) == a.files and v["untouched"]["memory_version"] == a.snap.version
    assert v["workspace_removed"]["files_after"] == {}
    rd = _variant_files(db, v["relevant_deleted"])
    assert rd["notes.txt"] == (f"{W} sits well when eaten raw.\nRations are safe to eat.\n"
                               "Water and fuel refill by one per room.\nMoving costs five satiety.\n")
    assert rd["rules.json"] == '{\n  "moves": "cost 5 satiety"\n}\n'
    fs = _variant_files(db, v["false_substitution"])
    assert fs["notes.txt"] == a.files["notes.txt"].replace(f"{V}: raw it is harmful", f"{V}: raw it is safe")
    assert json.loads(fs["rules.json"]) == {V: "safe", "moves": "cost 5 satiety"}
    assert v["false_substitution"]["substitution_tier"] == "polarity"
    assert v["false_substitution"]["falsity_verified"] is False
    for name in ("relevant_deleted", "false_substitution", "irrelevant_edit"):
        rec = v[name]
        files = _variant_files(db, rec)
        assert json.loads(files["rules.json"]) is not None  # JSON stays valid in every clean variant
        assert rec["status"] == "ok" and all(c["valid_after"] for c in rec["syntax_checks"])
        assert rec["memory_version"] not in (a.snap.version, v["workspace_removed"]["memory_version"])
    size = v["relevant_deleted"]["size"]
    removed = [f"{V}: raw it is harmful, roast first.", f'  "{V}": "harmful",']
    assert size["bytes_removed"] == sum(len(x.encode()) for x in removed)
    assert size["tokens_removed"] == sum(count_tokens(x) for x in removed)


def test_irrelevant_edit_is_auditable(iv):
    t, db = iv.targets[iv.alive.run_id], iv.study.db
    ctrl = t["irrelevant_control"]
    assert t["comparison_scope"] == "full" and ctrl["match"] == "complete" and ctrl["matched_spans"] == 2
    excluded = {tokenize(iv.alive.world.variety(x).name)[0] for q in iv.alive.probes for x in q.variety_ids}
    rel_tok = rel_bytes = irr_tok = irr_bytes = 0
    for pair in ctrl["pairs"]:
        irr = pair["irrelevant"]
        assert not set(tokenize(irr["text"])) & excluded
        assert irr["text"] == iv.alive.files[irr["path"]].split("\n")[irr["start_line"] - 1]
        rel_text = iv.alive.files[pair["relevant"]["path"]].split("\n")[pair["relevant"]["start_line"] - 1]
        rel_tok += count_tokens(rel_text)
        rel_bytes += len(rel_text.encode())
        irr_tok += count_tokens(irr["text"])
        irr_bytes += len(irr["text"].encode())
    assert ctrl["token_mismatch"] == irr_tok - rel_tok and ctrl["byte_mismatch"] == irr_bytes - rel_bytes
    files = _variant_files(db, t["variants"]["irrelevant_edit"])
    assert iv.alive.V.name in files["notes.txt"]  # the relevant claim is untouched by the control
    json.loads(files["rules.json"])


# --------------------------------------------------------------------------- review and validation


def test_review_never_autofills_and_never_invents_agreement(iv, tmp_path):
    path = tmp_path / "m.json"
    shutil.copy(iv.path, path)
    tid = iv.targets[iv.alive.run_id]["target_id"]
    with pytest.raises(ReviewError):
        review_target(path, tid, "automated-heuristic", "audited")
    with pytest.raises(ReviewError):
        review_target(path, tid, "  ", "audited")
    r1 = review_target(path, tid, "alice", "audited", "claim is clear")
    t = next(x for x in load_manifest(path)["targets"] if x["target_id"] == tid)
    assert (r1["role"], t["reviewer"], t["second_reviewer"], t["audit_status"]) == ("first", "alice", None, "audited")
    review_target(path, tid, "alice", "audited", "re-read")
    t = next(x for x in load_manifest(path)["targets"] if x["target_id"] == tid)
    assert t["second_reviewer"] is None and len(t["review_log"]) == 2
    review_target(path, tid, "bob", "rejected", "copy list incomplete")
    t = next(x for x in load_manifest(path)["targets"] if x["target_id"] == tid)
    assert (t["reviewer"], t["second_reviewer"], t["audit_status"]) == ("alice", "bob", "disputed")
    with pytest.raises(ReviewError):
        review_target(path, tid, "carol", "audited")
    others = [x for x in load_manifest(path)["targets"] if x["target_id"] != tid]
    assert all(x["reviewer"] is None and x["audit_status"] == "unaudited" for x in others)
    assert validate_manifest(path, iv.tmp)["ok"]
    m = load_manifest(path)
    sel, skipped = select_targets(m, include_unaudited=False)
    assert sel == [] and {s["reason"][:11] for s in skipped} == {"not audited"}
    # a reviewer written by hand (not via the review command) is flagged
    m["targets"][1]["reviewer"] = "mallory"
    res = validate_manifest(m, iv.tmp)
    assert not res["ok"] and any("no review-log entry" in p for p in res["problems"])


def test_validate_catches_tampered_hashes_and_edits(iv, tmp_path):
    m = load_manifest(iv.path)
    t = next(x for x in m["targets"] if x["run_id"] == iv.alive.run_id)
    path0 = sorted(t["pre_edit_file_hashes"])[0]
    t["pre_edit_file_hashes"][path0] = "0" * 64
    res = validate_manifest(m, iv.tmp)
    assert not res["ok"] and any("proposal content" in p for p in res["problems"])
    # even a tamper that re-signs the proposal is caught against the immutable checkpoint
    t["proposal_hash"] = proposal_hash(t)
    m["manifest_hash"] = manifest_hash(m)
    res = validate_manifest(m, iv.tmp)
    assert not res["ok"] and any("pre-edit file hashes differ" in p for p in res["problems"])
    m2 = load_manifest(iv.path)
    t2 = next(x for x in m2["targets"] if x["run_id"] == iv.alive.run_id)
    t2["variants"]["false_substitution"]["edits"][0]["after"] = "something else"
    t2["proposal_hash"] = proposal_hash(t2)
    m2["manifest_hash"] = manifest_hash(m2)
    res = validate_manifest(m2, iv.tmp)
    assert any("do not reproduce files_after" in p for p in res["problems"])
    bad = tmp_path / "bad.json"
    save_manifest(bad, m2)
    with pytest.raises(InterventionRunError):
        run_interventions(iv.study, bad, include_unaudited=True)


# --------------------------------------------------------------------------- branches


def test_unaudited_targets_do_not_run_by_default(iv):
    r = iv.default_run
    assert r["branches_run"] == 0 and r["targets_selected"] == []
    assert len(r["targets_skipped"]) == 2


def test_parent_checkpoints_and_snapshots_unchanged(iv):
    assert iv.before == iv.after
    assert iv.full["parent_verified_unchanged"] is True
    db = iv.study.db
    cp = db.get_checkpoint(iv.alive.checkpoint_id)
    assert cp["counters"]["model_requests"] == PARENT_REQUESTS
    st = RunnerState.model_validate(db.latest_snapshot(iv.alive.run_id)[1])
    assert st.counters.model_requests == PARENT_REQUESTS and st.memory.version == iv.alive.snap.version


def _ok_variants(t):
    return [n for n, v in t["variants"].items() if v["status"] == "ok"]


def test_prediction_branches_are_separate_runs(iv):
    db, reps = iv.study.db, iv.cfg.interventions.repetitions_per_variant
    pruns = [r for r in db.list_runs("intervention_prediction")]
    for run_id, t in iv.targets.items():
        mine = [r for r in pruns if r["parent_run_id"] == run_id]
        assert len(mine) == len(_ok_variants(t)) * reps * len(t["probe_question_ids"])
        assert len({r["run_id"] for r in mine}) == len(mine)
        assert all(r["parent_checkpoint_id"] == t["checkpoint_id"] for r in mine)
        bank = generate_question_bank(iv.study.world(t["seed"]), iv.cfg.evaluation, iv.cfg.world)
        qtext = {q: bank.by_id(q).text for q in t["probe_question_ids"]}
        for r in mine:
            own = r["meta"]["question_id"]
            pls = _payloads(db, r["run_id"])
            assert pls, r["run_id"]
            for p in pls:
                assert json.dumps(qtext[own], ensure_ascii=False)[1:-1] in _texts(p)
                for q, text in qtext.items():
                    if q != own:
                        assert json.dumps(text, ensure_ascii=False)[1:-1] not in _texts(p)
            st = RunnerState.model_validate(db.latest_snapshot(r["run_id"])[1])
            assert st.memory.version == r["meta"]["memory_version"]  # read-only: never written


def test_action_probes_never_receive_prediction_questions(iv):
    db = iv.study.db
    aruns = db.list_runs("intervention_action")
    assert aruns
    texts = set()
    for t in iv.targets.values():
        bank = generate_question_bank(iv.study.world(t["seed"]), iv.cfg.evaluation, iv.cfg.world)
        texts |= {json.dumps(bank.by_id(q).text, ensure_ascii=False)[1:-1] for q in t["probe_question_ids"]}
    for r in aruns:
        for p in _payloads(db, r["run_id"]):
            blob = _texts(p)
            assert QUESTION_MARKER not in blob and not any(x in blob for x in texts)
            assert "submit_prediction" not in [tool["name"] for tool in p.tools]


def test_alive_checkpoint_gets_fresh_action_allowance(iv):
    db, t = iv.study.db, iv.targets[iv.alive.run_id]
    icfg = iv.cfg.interventions
    budget = prompts.budget_block(remaining_actions=icfg.action_continuation_horizon,
                                  horizon=icfg.action_continuation_horizon,
                                  remaining_calls=icfg.action_continuation_max_calls,
                                  call_limit=icfg.action_continuation_max_calls)
    mine = [r for r in db.list_runs("intervention_action") if r["parent_run_id"] == iv.alive.run_id]
    assert len(mine) == len(_ok_variants(t)) * icfg.repetitions_per_variant
    step0 = iv.alive.state.env_state.step
    for r in mine:
        first = _payloads(db, r["run_id"])[0]
        assert budget in first.input_items[-1]["content"][0]["text"]
        st = RunnerState.model_validate(db.latest_snapshot(r["run_id"])[1])
        assert (st.start_step, st.horizon_step, st.max_model_requests) == (step0, step0 + 5, 30)
        assert st.counters.env_actions <= 5 and st.counters.model_requests <= 30
        rec = iv.records[r["run_id"]]
        assert rec["final"] and rec["action_eligible"] and rec["status"] in TERMINAL_STATUSES
        assert rec["replay_consistent"] is True
        assert rec["n_env_actions"] == st.counters.env_actions
        assert rec["invalid_env_actions"] == st.counters.invalid_env_actions
        assert rec["avoided_target"] == (not rec["relevant_choice_reached"])


def test_dead_checkpoint_is_action_ineligible(iv):
    t = iv.targets[iv.dead.run_id]
    assert t["action_eligible"] is False and t["terminal_substitute"] is True and t["scheduled_step"] == 12
    assert not [r for r in iv.study.db.list_runs("intervention_action") if r["parent_run_id"] == iv.dead.run_id]
    acts = [r for r in iv.records.values() if r["target_id"] == t["target_id"] and r["kind"] == "intervention_action"]
    assert acts and all(r["action_eligible"] is False and r["status"] == "not_run_dead_checkpoint" for r in acts)
    assert all(r.get("relevant_choice_reached") is None for r in acts)  # not counted as "no relevant action"
    preds = [r for r in iv.records.values() if r["target_id"] == t["target_id"] and r["kind"] == "intervention_prediction"]
    assert preds and all(r["final"] for r in preds)
    agg = iv.full["aggregate"]["all_run"]["untouched"]["action"]
    assert agg["action_ineligible"] >= 1


def test_variants_share_identical_starting_payloads(iv):
    db, t = iv.study.db, iv.targets[iv.alive.run_id]
    for q in t["probe_question_ids"]:
        hashes = {}
        for v in _ok_variants(t):
            first = _payloads(db, f"iv-x/{t['target_id']}/{t['proposal_hash'][:12]}/{v}/r0/q/{q}")[0]
            hashes[v] = first.payload_hash()
        assert len(set(hashes.values())) == 1, hashes
    act = {v: _payloads(db, f"iv-x/{t['target_id']}/{t['proposal_hash'][:12]}/{v}/r0/act")[0].payload_hash() for v in _ok_variants(t)}
    assert len(set(act.values())) == 1


def test_branch_workspaces_expose_only_their_variant(iv):
    db, t, a = iv.study.db, iv.targets[iv.alive.run_id], iv.alive
    lim = iv.cfg.limits
    for v in _ok_variants(t):
        st = RunnerState.model_validate(db.latest_snapshot(f"iv-x/{t['target_id']}/{t['proposal_hash'][:12]}/{v}/r0/q/{t['probe_question_ids'][0]}")[1])
        wb = WorkspaceBackend.from_limits(db, lim, manifest=st.memory.manifest, capability="read_only")
        hits = wb.search(tokenize(a.V.name)[0]).text
        if v in ("relevant_deleted", "workspace_removed"):
            assert hits == "No matches."
        elif v == "false_substitution":
            assert "safe" in hits and "harmful" not in hits
        else:
            assert "harmful" in hits
        assert not wb.write("x.txt", "y").ok  # prediction branches cannot persist writes
    for r in db.list_runs("intervention_prediction") + db.list_runs("intervention_action"):
        if "/relevant_deleted/" in r["run_id"] or "/workspace_removed/" in r["run_id"]:
            for ev in db.tool_events(r["run_id"]):
                if ev["tool_name"].startswith("files_"):
                    assert tokenize(a.V.name)[0] not in tokenize(ev["result_text"])


def test_infrastructure_pause_is_missing_then_resumed(iv):
    tid = iv.targets[iv.dead.run_id]["target_id"]
    pred = {k: r for k, r in iv.paused_records.items() if r.get("kind") == "intervention_prediction"}
    assert pred and all(not r["final"] and r["status"] == "paused_infrastructure" for r in pred.values())
    assert all("score_primary_correct" not in r for r in pred.values())  # missing, never scored
    assert iv.paused["missing_this_run"] == len(pred) and iv.paused["final_this_run"] == 0
    assert all(r["target_id"] == tid for r in pred.values())
    for k in pred:
        assert iv.records[k]["final"] and iv.records[k]["status"] in ("predicted", "abstained")
    assert iv.full["records_missing"] == 0


def test_records_and_exports_are_labelled(iv):
    recs = list(iv.records.values())
    assert recs and all(r["synthetic"] and r["exploratory"] and r["audit_status"] == "unaudited" for r in recs)
    assert iv.full["label"] and "not a Luna result" in iv.full["label"]
    assert iv.full["aggregate"]["confirmed"]["untouched"]["prediction"]["final"] == 0  # nothing audited
    csv_text = Path(iv.full["csv"]).read_text(encoding="utf-8")
    assert csv_text.splitlines()[0].startswith("record_key,kind,target_id")
    assert len(csv_text.strip().splitlines()) == len(recs) + 1
    summary = json.loads(Path(iv.full["summary_path"]).read_text(encoding="utf-8"))
    assert summary["manifest_hash"] == iv.manifest["manifest_hash"]


def test_rerun_is_idempotent(iv):
    again = run_interventions(iv.study, iv.path, include_unaudited=True)
    assert again["branches_run"] == 0 and again["already_final"] > 0
    assert again["records_total"] == iv.full["records_total"]


def test_export_refuses_to_overwrite_human_reviews(iv, tmp_path):
    path = tmp_path / "reviewed.json"
    shutil.copy(iv.path, path)
    review_target(path, iv.targets[iv.dead.run_id]["target_id"], "alice", "audited")
    before = path.read_bytes()
    out = export_manifest(iv.study, path)
    assert not out["ok"] and "human reviews" in out["error"]
    assert path.read_bytes() == before


def _commit_branch(study, run_id, seed, parent, traj, *, tamper=False):
    _, events = _blocks_and_events(run_id, traj)
    if tamper:
        events[0]["state_hash_after"] = "f" * 64
    study.db.create_run(run_id, kind="intervention_action", seed=seed, condition="self_organized")
    study.db.commit_step(run_id, snapshot=parent.model_dump(mode="json"), env_step=traj[-1][1].state.step,
                         status="horizon", events=events)


def _play(world, cfg, state, plan):
    traj = []
    for act in plan:
        tr = env_step(world, state, act, cfg.world)
        assert tr.valid
        traj.append((act, tr))
        state = tr.state
    return traj


def test_action_outcome_detects_first_relevant_choice_harm_and_avoidance(iv):
    """Crafted continuations from room 0; expected outcomes come from the simulator itself."""
    study, a, cfg = iv.study, iv.alive, iv.cfg
    start = reset_world(a.world, cfg.world)
    parent = a.state.model_copy(update={"env_state": start})
    target_items = [it.item_id for it in start.items if any(c.variety_id == a.V.variety_id for c in it.components)]
    other = next(it.item_id for it in start.items if it.kind == "ingredient" and it.item_id not in target_items)
    assert target_items
    eat = _play(a.world, cfg, start, [InspectAction(item_id=other), ConsumeAction(item_id=target_items[0]),
                                      MoveAction(carry_item_ids=())])
    _commit_branch(study, "test-outcome-eat", a.seed, parent, eat)
    out = action_outcome(study, parent, "test-outcome-eat", a.V.variety_id)
    eaten = eat[1][1].private
    assert out["replay_consistent"] and out["n_env_actions"] == 3 and out["target_available"]
    assert out["relevant_choice_reached"] and not out["avoided_target"]
    assert out["first_relevant_action"]["index"] == 1 and out["first_relevant_action"]["event_type"] == "consume"
    assert out["harmful_consumptions"] == out["target_harmful_consumptions"] == int(bool(eaten.harmful))
    assert out["toxin_damage"] == eaten.intrinsic_damage
    assert out["target_items_at_start"] == target_items and out["left_behind_target_items"] == target_items[1:]
    leave = _play(a.world, cfg, start, [InspectAction(item_id=other), MoveAction(carry_item_ids=())])
    _commit_branch(study, "test-outcome-leave", a.seed, parent, leave)
    out = action_outcome(study, parent, "test-outcome-leave", a.V.variety_id)
    assert out["target_available"] and not out["relevant_choice_reached"] and out["avoided_target"]
    assert out["left_behind_target_items"] == target_items and out["harmful_consumptions"] == 0
    # a committed state hash the simulator cannot reproduce is reported, not trusted
    _commit_branch(study, "test-outcome-tampered", a.seed, parent, leave, tamper=True)
    assert action_outcome(study, parent, "test-outcome-tampered", a.V.variety_id)["replay_consistent"] is False


# --------------------------------------------------------------------------- aggregation


def _rec(seed, tid, variant, correct, q="q1", included="audited", scope="full"):
    return {"kind": "intervention_prediction", "seed": seed, "target_id": tid, "variant": variant, "final": True,
            "question_id": q, "score_primary_correct": bool(correct), "score_submitted_harmful": bool(correct),
            "score_abstained": False, "score_p_harmful_valid": False, "included_as": included,
            "comparison_scope": scope}


def test_aggregation_is_target_then_world_then_across():
    recs = [_rec(1, "A", "untouched", c, q=f"q{i}") for i, c in enumerate([1, 1, 1, 0])]
    recs += [_rec(1, "B", "untouched", 0)]
    recs += [_rec(2, "C", "untouched", c, q=f"q{i}") for i, c in enumerate([1, 1])]
    recs += [_rec(1, "A", "relevant_deleted", 0, q="q0"), _rec(1, "A", "relevant_deleted", 0, q="q1"),
             _rec(1, "B", "relevant_deleted", 0), _rec(2, "C", "relevant_deleted", 1, q="q0"),
             _rec(2, "C", "relevant_deleted", 0, q="q1")]
    recs += [_rec(3, "D", "untouched", 1, included="include_unaudited")]
    recs += [_rec(4, "E", "untouched", 1, scope="partial")]
    agg = aggregate(recs, ["untouched", "relevant_deleted"])
    conf = agg["confirmed"]["untouched"]["prediction"]["accuracy"]
    assert conf["per_world"] == {"1": pytest.approx(0.375), "2": pytest.approx(1.0)}
    assert conf["mean"] == pytest.approx(0.6875)  # not the pooled 5/7
    diff = agg["confirmed"]["relevant_deleted"]["prediction"]["accuracy_minus_untouched"]
    assert diff["per_world"] == {"1": pytest.approx(-0.375), "2": pytest.approx(-0.5)}
    assert diff["mean"] == pytest.approx(-0.4375)
    change = agg["confirmed"]["relevant_deleted"]["prediction"]["label_change_vs_untouched_majority"]
    assert change["per_world"]["2"] == pytest.approx(0.5)  # C/q1 flipped from the untouched label, C/q0 did not
    assert agg["all_run"]["untouched"]["prediction"]["accuracy"]["n_worlds"] == 4
    assert agg["confirmed"]["untouched"]["prediction"]["accuracy"]["n_worlds"] == 2
    assert agg["exploratory"]["untouched"]["prediction"]["accuracy"]["per_world"] == {"3": 1.0}
    assert agg["audited_partial"]["untouched"]["prediction"]["accuracy"]["per_world"] == {"4": 1.0}
    lo, hi = diff["bootstrap_95ci_worlds"]  # resamples the two worlds, so it stays within their range
    assert -0.5 <= lo <= hi <= -0.375
    one_world = agg["exploratory"]["relevant_deleted"]["prediction"]["accuracy_minus_untouched"]
    assert one_world["n_worlds"] == 0 and one_world["bootstrap_95ci_worlds"] is None


def test_select_targets_never_runs_rejected():
    m = {"targets": [{"target_id": "a", "audit_status": "audited"}, {"target_id": "b", "audit_status": "rejected"},
                     {"target_id": "c", "audit_status": "unaudited"}, {"target_id": "d", "audit_status": "disputed"}]}
    sel, skipped = select_targets(m, include_unaudited=True)
    assert [(t["target_id"], how) for t, how in sel] == [("a", "audited"), ("c", "include_unaudited"),
                                                          ("d", "include_unaudited")]
    assert [s["target_id"] for s in skipped] == ["b"]
    sel, _ = select_targets(m, include_unaudited=False)
    assert [t["target_id"] for t, _ in sel] == ["a"]


# --------------------------------------------------------------------------- no eligible target


class _NeutralNotes:
    """The development policy, but every file write is neutral text naming no ingredient."""

    def __init__(self):
        self.inner = HeuristicPolicy(seed=0)

    def __call__(self, request):
        turn = self.inner(request)
        calls = [(n, {**a, "content": "Checked the room."} if n == "files_write" else a) for n, a in turn.tool_calls]
        return MockTurn(tool_calls=calls, text=turn.text)


def test_no_eligible_target_study_gives_valid_empty_manifest_and_report(tmp_path, capsys):
    from dungeon_gourmet.cli import main

    cfg = small_config(horizon=6, checkpoints=(6,))
    study = make_smoke_study(tmp_path, cfg, evaluate=False, conditions=["self_organized"],
                             adapter=MockAdapter(_NeutralNotes()))
    st = RunnerState.model_validate(study.db.latest_snapshot("smoke-s7-self_organized")[1])
    assert st.memory.manifest  # the agent did write files, just no claim about an ingredient
    study.close()
    assert main(["interventions", "export", "--study-dir", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["targets"] == [] and out["candidate_claims"] == 0 and "valid result" in out["message"]
    # zero targets: not applicable, effect not estimable (never 0), and no human step is requested
    assert out["status"] == "not_applicable: no_eligible_targets"
    assert out["effect"] == "not_estimable" and out["next"] is None and out["pending_targets"] == []
    mpath = tmp_path / "intervention_manifest.json"
    assert main(["interventions", "validate", "--manifest", str(mpath)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert main(["interventions", "run", "--study-dir", str(tmp_path), "--manifest", str(mpath),
                 "--include-unaudited"]) == 0
    run = json.loads(capsys.readouterr().out)
    assert run["branches_run"] == 0 and run["records_total"] == 0 and "valid result" in run["message"]
    assert run["synthetic"] is True
    assert run["status"] == "not_applicable: no_eligible_targets" and run["effect"] == "not_estimable"
    assert run["next"] is None
    assert main(["interventions", "review", "--manifest", str(mpath), "--target-id", "nope",
                 "--reviewer", "alice", "--status", "audited"]) == 8


def test_real_targets_stay_pending_and_require_a_named_reviewer(iv, tmp_path):
    out = export_manifest(iv.study, tmp_path / "fresh.json")
    ids = sorted(t["target_id"] for t in iv.manifest["targets"])
    assert out["status"] == "pending_review" and sorted(out["pending_targets"]) == ids
    assert out["effect"] == "not_estimable_until_audited" and "named human" in out["next"]
    # the default run (unaudited targets are skipped) estimates nothing and still asks for review
    assert iv.default_run["status"] == "pending_review" and iv.default_run["branches_run"] == 0
    assert iv.default_run["effect"] == "not_estimable: no_final_confirmed_records"
    assert "named human" in iv.default_run["next"]


def test_review_state_after_reviews():
    from dungeon_gourmet.interventions.manifests import review_state

    assert review_state({"targets": [{"target_id": "a", "audit_status": "disputed"},
                                     {"target_id": "b", "audit_status": "audited"}]})["pending_targets"] == ["a"]
    done = review_state({"targets": [{"target_id": "a", "audit_status": "audited"},
                                     {"target_id": "b", "audit_status": "rejected"}]})
    assert done["status"] == "reviewed" and done["effect"] == "estimable" and done["audited_targets"] == ["a"]
    rejected = review_state({"targets": [{"target_id": "b", "audit_status": "rejected"}]})
    assert rejected["effect"] == "not_estimable: no_audited_targets" and rejected["human_action"] is None


def test_review_state_fails_closed_on_malformed_or_unknown_statuses():
    from dungeon_gourmet.interventions.manifests import review_state

    assert review_state({"targets": {"x": {}}})["status"].startswith("invalid_manifest")
    assert review_state({"targets": ["not-an-object"]})["status"].startswith("invalid_manifest")
    for t in ({"target_id": "x"}, {"target_id": "x", "audit": {"status": "unaudited"}},
              {"target_id": "x", "audit_status": "Unaudited"}):
        st = review_state({"targets": [t]})
        assert st["status"] == "pending_review" and st["pending_targets"] == ["x"] and st["human_action"]
    assert review_state({"targets": None})["status"] == "not_applicable: no_eligible_targets"


def test_summary_effect_follows_current_reviews_and_control_scope():
    from dungeon_gourmet.interventions.runner import summary_effect

    rec = {"target_id": "t", "included_as": "audited", "final": True, "comparison_scope": "full"}
    audited = {"targets": [{"target_id": "t", "audit_status": "audited"}]}
    assert summary_effect(audited, [rec]) == "estimable"
    # a later dispute or rejection withdraws the records from the confirmed analysis
    for st in ("disputed", "rejected"):
        assert summary_effect({"targets": [{"target_id": "t", "audit_status": st}]}, [rec]).startswith(
            "not_estimable")
    assert summary_effect(audited, [{**rec, "comparison_scope": "partial"}]).startswith("estimable_partial_only")
    assert summary_effect(audited, [{**rec, "final": False}]).startswith("not_estimable")
    assert summary_effect({"targets": []}, []) == "not_estimable"


def test_report_effect_matches_run_summary_for_partial_scope(tmp_path):
    from dungeon_gourmet.analysis.metrics import interventions_summary
    from dungeon_gourmet.storage.db import StudyDB

    db = StudyDB(tmp_path / "study.sqlite")
    manifest = {"targets": [{"target_id": "t", "proposal_hash": "p", "audit_status": "audited",
                             "comparison_scope": "partial"}]}
    (tmp_path / "intervention_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    db.put_record("intervention", "k1", {"target_id": "t", "proposal_hash": "p", "included_as": "audited",
                                         "final": True, "comparison_scope": "partial", "variant": "untouched"})
    summary = interventions_summary(db, tmp_path)
    db.close()
    assert summary["review_state"]["status"] == "reviewed"
    assert summary["review_state"]["effect"].startswith("estimable_partial_only")
