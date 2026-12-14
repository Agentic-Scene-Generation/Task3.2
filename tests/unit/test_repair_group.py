"""Adversarial group evidence and actual SDK tool re-execution on synthetic rooms."""

import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scenesmith.scene_expert.slow_memory import repair_group as group
from scenesmith.scene_expert.slow_memory import repair_index as idx
from scenesmith.scene_expert.slow_memory.repair_edits import _digest, journal_edits
from scenesmith.scene_expert.slow_memory.repair_event import recover_turns
from scenesmith.scene_expert.slow_memory.repair_group_audit import audit_history


def _archive(root, mode="valid"):
    calls = [
        dict(
            id=str(i),
            function=dict(
                name=group.MOVE, arguments=json.dumps(dict(object_id=str(i)))
            ),
        )
        for i in range(3)
    ]
    raw = [dict(type="function_call", call_id=a["id"], **a["function"]) for a in calls]
    results = [
        dict(tool_call_id=a["id"], output=dict(success=a["id"] != "1"))
        for a in reversed(calls)
    ]
    if mode == "remove":
        raw.pop()
    if mode == "swap":
        raw.reverse()
    if mode == "duplicate":
        results[1] = results[0]
    if mode == "mixed":
        raw[1]["name"] = calls[1]["function"]["name"] = "get_scene"
    trace = dict(
        tool_calls=calls, raw_responses=[dict(output=raw)], tool_results=results
    )
    p = root / "scene_0/scene_expert/audit/llm_payloads/trace.json"
    p.parent.mkdir(parents=True)
    p.write_text(
        json.dumps(
            dict(
                stage="furniture",
                agent_role="designer",
                event="request_design_change",
                agent_trace=trace,
            )
        )
    )
    ref = dict(
        path=p.relative_to(root).as_posix(),
        sha=hashlib.sha256(p.read_bytes()).hexdigest(),
    )
    m = root / "history.json"
    m.write_text(json.dumps(dict(rows=[ref, ref] if mode == "repeat" else [ref])))
    if mode == "tamper":
        p.write_text("{}")
    return audit_history(root, m, hashlib.sha256(m.read_bytes()).hexdigest())


@pytest.mark.parametrize("mode", ["swap", "duplicate", "remove", "tamper", "repeat"])
def test_history_rejects_corruption(tmp_path, mode):
    with pytest.raises(ValueError):
        _archive(tmp_path, mode)


@pytest.mark.parametrize("mode", ["valid", "mixed"])
def test_history_keeps_failure_and_has_no_decision(tmp_path, mode):
    r = _archive(tmp_path, mode)
    (row,) = r["rows"]
    assert r["missing_decision_id"] == 1 and not r["training_authorized"]
    assert row["native_replay"] == "ineligible"
    if mode == "valid":
        assert row["status"] == [True, False, True] and "tool_failure" in row["reasons"]
    else:
        assert row["kind"] == "mixed" and row["status"] == [True, True]


def observed_reply(scene, cfg, directory, arguments):
    """Run the native tool through the real journal, then reconstruct its cuts."""
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools
    from scenesmith.scene_expert.routing_dispatch import REPAIR_OBSERVER
    from scenesmith.scene_expert.slow_memory.repair_boundaries import _Observation

    p = Path(scene.scene_dir)
    first = idx.snapshot(scene, p)
    obs = _Observation(
        SimpleNamespace(scene=scene),
        directory,
        dict(target=dict(case_id="fixture"), repair_observation=dict(semantics={})),
    )
    obs.requests.append("rid")
    tool = FurnitureTools(scene=scene, asset_manager=None, cfg=cfg).tools[group.MOVE]
    agent = SimpleNamespace(tools=[tool], clone=SimpleNamespace)
    token = REPAIR_OBSERVER.set(obs)
    edits, actions, results = [], [], {}
    try:
        wrapped = journal_edits(agent, scene, directory, "did").tools[0]
        for i, args in enumerate(arguments):
            cid = f"step_{i}"
            action = dict(
                name=group.MOVE, id=cid, arguments=args, model_selected_coordinates=True
            )
            actions.append(action)
            ctx = SimpleNamespace(context=None, tool_call_id=cid)
            out = asyncio.run(wrapped.on_invoke_tool(ctx, json.dumps(args)))
            assert json.loads(out)["success"], out
            results["did", cid] = out
            row = json.loads((directory / f"did.{_digest(cid)}.edit.json").read_bytes())
            edits.append(dict(action=action, status="verified_edit", witness=row))
    finally:
        REPAIR_OBSERVER.reset(token)
    last = idx.snapshot(scene, p)
    call = dict(
        decision_id="did",
        request_id="rid",
        request_sha256="a" * 64,
        response_sha256="b" * 64,
        actions=actions,
    )
    cuts = [
        dict(ordinal=0, completed=[], overlap=False, patch=idx.delta(first, first)),
        dict(
            ordinal=1,
            completed=obs.done,
            overlap=obs.overlap,
            patch=idx.delta(first, last),
        ),
    ]
    (turn,) = recover_turns(first, last, cuts, [call], edits)
    if len(arguments) > 1:
        for broken in [
            dict(overlap=True),
            dict(completed=obs.done[::-1]),
            dict(completed=obs.done[:-1]),
        ]:
            with pytest.raises(ValueError):
                recover_turns(
                    first, last, [cuts[0], dict(cuts[1], **broken)], [call], edits
                )
    return dict(
        room=p,
        decision_id="did",
        calls=[call],
        results=results,
        edits=edits,
        completed=turn["completed"],
        overlap=turn["overlap"],
        frames=dict(
            before=dict(first, room_id=scene.room_id, room_type=scene.room_type),
            runner=last,
            adopted=dict(last, rollbacks=0),
            returned=last,
        ),
        hashes={
            k: _digest(v["state"])
            for k, v in (
                ("before", first),
                ("runner", last),
                ("adopted", last),
                ("returned", last),
            )
        },
    )


def test_native_ordered_reply_and_isolated_control(tmp_path):
    pytest.importorskip("pydrake")
    from tests.unit.test_furniture_relation_repair import _object, _scene
    from hydra import compose, initialize_config_dir
    from scenesmith.scene_expert.slow_memory.repair_fork import replay_move, restore

    with initialize_config_dir(
        version_base=None,
        config_dir=str(Path(__file__).resolve().parents[2] / "configurations"),
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    (tmp_path / "room.sdf").write_text("<sdf/>")
    items = []
    for n in range(2):
        obj = _object(f"stool_{n}", "stool", (float(n), 0.0, 0.0), (0.4, 0.4, 0.55))
        obj.bbox_min[2] = 0.0
        obj.bbox_max[2] = 0.55
        obj.geometry_path = tmp_path / f"{n}.obj"
        obj.geometry_path.write_text(f"# fixture {n}")
        items.append(obj)
    scene = _scene(tmp_path, *items, text="two stools")
    for wall in scene.room_geometry.walls:
        scene.objects[wall.object_id] = wall
    args = [
        dict(object_id="stool_0", x=-0.75, y=0.0, yaw=12.0),
        dict(object_id="stool_1", x=0.3, y=0.5, yaw=0.0),
        dict(object_id="stool_0", x=-0.9, y=0.1, yaw=None),
    ]
    event = observed_reply(scene, cfg, tmp_path / "group", args)
    single = observed_reply(restore(event), cfg, tmp_path / "single", args[:1])
    assert asyncio.run(replay_move(single, cfg))

    def run(e):
        return asyncio.run(
            group.replay_reply_group(
                e, e["calls"][0]["actions"], e["edits"], furniture_cfg=cfg
            )
        )

    report = run(event)
    assert [x["call_id"] for x in report["steps"]] == event["completed"]
    assert report["steps"][0]["frame_sha256"] == _digest(single["frames"]["runner"])
    assert report["steps"][-1]["frame_sha256"] == _digest(event["frames"]["runner"])
    assert not report["bank_write"] and not report["training_authorized"]
    pair = ("stool_0", "door_0")
    assert group.supported_group(event, pair)
    assert not group.supported_group(single, pair)
    for mode in (
        "drop",
        "order",
        "duplicate",
        "mixed",
        "failed",
        "feedback",
        "overlap",
        "ordinal",
        "swap_frame",
        "other_request",
        "asset",
        "wrong_args",
    ):
        e = deepcopy(event)
        row = e["edits"][0]["witness"]
        actions = e["calls"][0]["actions"]
        if mode == "drop":
            e["edits"].pop()
        if mode == "order":
            e["edits"].reverse()
        if mode == "duplicate":
            actions[1]["id"] = actions[0]["id"]
        if mode == "mixed":
            actions[1]["name"] = "get_scene"
        if mode == "overlap":
            e["overlap"] = True
        if mode == "ordinal":
            row["step"]["ordinal"] = 1
        if mode == "other_request":
            row["step"]["request_id"] = "foreign"
        if mode == "swap_frame":
            row["step"]["patch"] = e["edits"][1]["witness"]["step"]["patch"]
        if mode == "asset":
            e["frames"]["before"]["assets"]["0.obj"] = "9" * 64
        if mode == "wrong_args":
            row["arguments"]["x"] = actions[0]["arguments"]["x"] = -1.2
        if mode in ("failed", "feedback"):
            result = json.loads(row["output"])
            result["message"] = "false receipt"
            result["success"] = mode != "failed"
            row["output"] = e["results"]["did", "step_0"] = json.dumps(result)
        # A self-consistent but fictitious journal must still fail native replay.
        if mode in ("feedback", "wrong_args"):
            row["step"]["result_sha256"] = _digest(json.loads(row["output"]))
            row["step"]["input_sha256"] = _digest(
                [row["call_id"], group.MOVE, row["arguments"]]
            )
            assert group.supported_group(e, pair)
        with pytest.raises(ValueError):
            run(e)
    later = deepcopy(event)
    later["frames"]["final"] = deepcopy(event["frames"]["runner"])
    later["subsequent"] = ["final"]
    later["frames"]["final"]["state"]["objects"]["stool_1"]["scale_factor"] = 1.2
    assert not group.supported_group(later, pair)
    (tmp_path / "0.obj").write_text("# different bytes under one ID")
    with pytest.raises(ValueError, match="changed scene or asset"):
        run(event)


def check_native_credit(original, cfg, labels, cid, pair):
    """Reuse the four-wall native failure-to-pass fixture with a dependent two-step reply."""
    from scenesmith.scene_expert.slow_memory import repair_credit as cr
    from scenesmith.scene_expert.slow_memory.repair_fork import restore

    final = original["edits"][0]["action"]["arguments"]
    ev = observed_reply(
        restore(original),
        cfg,
        original["room"] / "steps",
        [dict(final, x=0.15, y=0.1), final],
    )
    ev.update({key: original[key] for key in ("source", "spec", "pairs", "event_id")})
    row = dict(
        event_id=ev["event_id"],
        constraint_id=cid,
        pair=pair,
        keep_no_edit=True,
        matched_budget=True,
        keep_start=ev["hashes"]["before"],
        measurements=labels,
    )
    cache = {}
    natural = cr._measure(ev, row, cid, cache)
    assert natural["status"] == "retained_tool_change"
    development = dict(ev, source="development")
    assert cr._measure(development, row, cid) == natural
    assert natural["measurer"] == cr.MEASURER
    with pytest.raises(ValueError, match="bound instance"):
        cr._measure(dict(development, pairs={}), row, cid)
    report = asyncio.run(
        group.replay_reply_group(
            ev, ev["calls"][0]["actions"], ev["edits"], furniture_cfg=cfg
        )
    )
    assert len(report["steps"]) == 2
    assert (
        cr._measure(dict(ev, later_rollback=True), row, cid, cache)["status"]
        == "not_retained"
    )
    assert (
        cr._prior_veto(dict(ev, prior=["adopted"]), cid, cache)
        == "restored_prior_success"
    )
    reverted = dict(
        ev,
        frames=dict(ev["frames"], final=ev["frames"]["before"]),
        hashes=dict(ev["hashes"], final=ev["hashes"]["before"]),
        subsequent=["final"],
    )
    readings = dict(labels, final=dict(labels["before"], phase="final"))
    assert (
        cr._measure(reverted, dict(row, measurements=readings), cid, cache)["status"]
        == "not_retained"
    )
    controller = dict(
        ev,
        frames=dict(ev["frames"], runner=ev["frames"]["before"]),
        hashes=dict(ev["hashes"], runner=ev["hashes"]["before"]),
    )
    readings = dict(labels, runner=dict(labels["before"], phase="runner"))
    assert (
        cr._measure(controller, dict(row, measurements=readings), cid, cache)["status"]
        == "controller_only"
    )


def test_export_keeps_two_calls_as_one_reviewed_reply(tmp_path, monkeypatch):
    from tests.unit.test_reviewed_reply import _row
    from scenesmith.scene_expert.slow_memory import (
        reply_export as ex,
        repair_event,
        reviewed_reply,
    )

    def pin(name, obj):
        path = tmp_path / name
        path.write_text(json.dumps(obj))
        return dict(path=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    calls = [
        dict(
            id=k,
            type="function",
            function=dict(
                name=group.MOVE, arguments=json.dumps(dict(object_id=k, x=i, y=1))
            ),
        )
        for i, k in enumerate(["a", "b"])
    ]
    wire = dict(
        request_id="r",
        request_sha256="a" * 64,
        response_sha256="a" * 64,
        prompt=[],
        tools=[],
        images=[],
        chat_template_kwargs={},
        assistant=dict(role="assistant", tool_calls=calls),
    )
    reply = _row()
    action = reply.action.model_copy(
        update=dict(
            prefix_sha256=_digest([[], {}]),
            tools_sha256=_digest([]),
            images_sha256=_digest([]),
        )
    )
    monkeypatch.setattr(
        reviewed_reply,
        "approved_reply",
        lambda root, ref, purpose: reply.model_copy(
            update=dict(action=action, constraint_id=ref["cid"])
        ),
    )
    monkeypatch.setattr(repair_event, "read_event", lambda *args: dict(calls=[wire]))
    plan = pin(
        "scope",
        dict(
            schema="sceneexpert.reply_export_scope.v1",
            reviewer="fixture",
            approved=True,
            purpose="slow",
            base_sha256="a" * 64,
            processor_sha256="a" * 64,
            policy_sha256="a" * 64,
            bank_sha256="a" * 64,
            uses=[dict(cid="near"), dict(cid="next")],
            reserved=pin(
                "reserved", dict(families=[], geometry=[], prompts=[], rows=[])
            ),
        ),
    )
    result = ex.export_reviewed_replies(tmp_path, plan)
    (row,) = result["replies"]
    assert row["call"]["assistant"]["tool_calls"] == calls
    assert not result["outcomes"][1]["accepted"] and not result["training_authorized"]
