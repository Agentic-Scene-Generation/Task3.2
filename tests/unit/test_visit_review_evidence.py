"""Exercise the blind delivery and secondary edit counts through the native exporter."""
import json
from types import SimpleNamespace

import pytest

from scenesmith.scene_expert.slow_memory.readonly_edit_audit import _paired_returns, audit, audit_outcome
from scenesmith.scene_expert.slow_memory.success_trajectory import export
from tests.unit.test_success_trajectory import prepare_visits, save


@pytest.mark.parametrize("condition", [
    "complete", "json_only", "missing_returned_side", "missing_final_blend",
    "changed_top", "unbound_review", "other_manifest", "other_stage_blend", "confirmed_failure",
])
def test_dual_state_views_control_export(tmp_path, monkeypatch, condition):
    state = "fail" if condition == "confirmed_failure" else "pass"
    plan, review = prepare_visits(tmp_path, monkeypatch, [state], with_views=condition != "json_only")
    attempt = review["attempts"]["0"]
    measurement = json.loads((tmp_path / attempt["measurement"]["path"]).read_bytes())
    returned = tmp_path / measurement["returned"]["artifact"]["path"]
    final = tmp_path / measurement["final"]["artifact"]["path"]
    if condition == "json_only":
        assert not list(tmp_path.rglob("*.png")) and not list(tmp_path.rglob("*.blend"))
    if condition in {"missing_returned_side", "confirmed_failure"}:
        (returned.parent.parent / "critic_final_views/01_side.png").unlink()
    if condition == "missing_final_blend":
        final.with_name("house.blend").unlink()
    if condition == "changed_top":
        (final.parent.parent / "critic_final_views/00_top.png").write_bytes(b"changed")
    if condition == "other_stage_blend":
        blend = final.with_name("house.blend")
        blend.unlink()
        try:
            blend.symlink_to(returned.with_name("scene.blend"))
        except OSError as exc:
            pytest.skip(f"this filesystem cannot create a checkpoint symlink: {exc}")
    if condition in {"unbound_review", "other_manifest", "other_stage_blend"}:
        item = measurement["final"]["checks"]["payload"]
        raw = json.loads((tmp_path / item["evidence"]["path"]).read_bytes())
        if condition == "unbound_review":
            del raw["render_manifest_sha256"]
        else:
            other = measurement["returned"]["checks"]["guard"]["evidence"]
            raw["render_manifest_sha256"] = json.loads((tmp_path / other["path"]).read_bytes())["render_manifest_sha256"]
        item["evidence"] = save(tmp_path, "final-review.json", raw)
        attempt["measurement"] = save(tmp_path, "measurement.json", measurement)

    result = export(tmp_path, plan, review)
    row, = result["ledger"]
    expected = {"complete": "success", "confirmed_failure": "failure"}.get(condition, "unknown")
    assert (row["reach"], row["delivery"]) == ("yes", expected)
    assert row["sft_eligible"] == (expected == "success")
    assert len(result["trajectories"]) == result["eligible_families"] == int(expected == "success")
    assert sum(sum(x.values()) for x in result["cross_table"].values()) == 1


@pytest.mark.parametrize(("mode", "primary", "audited"), [
    ("query", "unknown", "no_edit"), ("query_move", "verified_edit", "verified_edit"),
    ("missing_return", "unknown", "unknown"), ("changed_snapshot", "unknown", "unknown"),
    ("other_tool", "unknown", "unknown"),
])
def test_secondary_readonly_audit(tmp_path, monkeypatch, mode, primary, audited):
    from agents import Agent, function_tool
    from pydrake.math import RigidTransform
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools
    from scenesmith.scene_expert.slow_memory.repair_edits import journal_edits

    async def fixture(run, case, decision):
        chair = SimpleNamespace(object_id="chair", description="chair", transform=RigidTransform(),
                                scale_factor=1.0, bbox_min=None, bbox_max=None)
        room = SimpleNamespace(objects={"chair": chair})
        read = SceneTools(room, cfg=None).tools["get_current_scene_state"]

        @function_tool
        def move_furniture_tool(object_id: str, x: float, y: float) -> str:
            """Move the fixture object's native rigid transform."""
            room.objects[object_id].transform = RigidTransform([x, y, 0.0])
            return json.dumps(dict(success=True, object_id=object_id))

        agent = journal_edits(Agent(name="designer", tools=[read, move_furniture_tool]), room,
                              run / "application_dispatch" / case, decision)

        async def invoke(tool, cid, args):
            args = json.dumps(args)
            action = dict(id=cid, type="function", function=dict(name=tool.name, arguments=args))
            value = await tool.on_invoke_tool(SimpleNamespace(tool_call_id=cid), args)
            return action, value

        action, out = await invoke(agent.tools[0], "read-1", {})
        pairs = [(action, None if mode == "missing_return" else out)]
        if mode == "query_move":
            pairs.append(await invoke(agent.tools[1], "move-1", dict(object_id="chair", x=1.0, y=0.0)))
        elif mode == "changed_snapshot":
            chair.transform = RigidTransform([0.5, 0.0, 0.0])
            pairs.append(await invoke(agent.tools[0], "read-2", {}))
        elif mode == "other_tool":
            pairs.append((dict(id="another", type="function", function=dict(name="other", arguments="{}")), out))
        return pairs

    plan, review = prepare_visits(tmp_path, monkeypatch, ["pass"], edit_fixture=fixture)
    result = audit(tmp_path, plan, review)
    row, = result["rows"]
    assert (row["primary"], row["audited"]) == (primary, audited)
    assert result["eligible_trajectories"] == result["assigned_train"] == result["eligible_families"] == 1
    assert result["primary_counts"][primary] == result["audited_counts"][audited] == 1
    assert result["verified_edit_families"] == int(primary == "verified_edit")


@pytest.mark.parametrize(("continuation", "expected"), [
    ("current", "no_edit"), ("inherited_only", "unknown"), ("foreign_decision", "unknown"),
    ("different_call", "unknown"), ("missing_object_pose", "unknown"),
])
def test_wire_only_read_requires_its_own_reply(tmp_path, continuation, expected):
    issued = dict(id="q1", type="function", function=dict(name="get_current_scene_state", arguments="{}"))
    assistant = dict(role="assistant", tool_calls=[issued])
    reply = dict(role="tool", tool_call_id="q1", content=json.dumps(dict(success=True, furniture_count=0, objects=[])))
    # The same ID already had a valid response before the current decision began.
    prefix = [dict(role="user", content="previous"), assistant, reply, dict(role="user", content="now")]
    issuing = dict(decision_id="current", prompt=prefix, assistant=assistant,
                   actions=[dict(id="q1", name="get_current_scene_state", arguments={})])
    calls = [issuing]
    if continuation != "inherited_only":
        observed_assistant = dict(assistant, tool_calls=[dict(issued, id="other")]) if continuation == "different_call" else assistant
        observed_reply = dict(reply)
        if continuation == "missing_object_pose":
            observed_reply["content"] = json.dumps(dict(success=True, furniture_count=1, objects=[dict(object_id="chair")]))
        calls.append(dict(decision_id="other" if continuation == "foreign_decision" else "current",
                          prompt=prefix + [observed_assistant, observed_reply],
                          assistant=dict(role="assistant", content="Done"), actions=[]))
    # A serving inventory can enumerate requests independently of conversational order.
    calls.reverse()
    results = _paired_returns(calls, tmp_path, "case")
    assert audit_outcome(calls, results, tmp_path, "case", {}, "unknown") == expected
