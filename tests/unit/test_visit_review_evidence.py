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
    "rerender_replaced_file", "legacy_state_only", "blend_absent_at_seal",
])
def test_dual_state_views_control_export(tmp_path, monkeypatch, condition):
    state = "fail" if condition == "confirmed_failure" else "pass"
    plan, review = prepare_visits(tmp_path, monkeypatch, [state], with_views=condition != "json_only")
    attempt = review["attempts"]["0"]
    measurement = json.loads((tmp_path / attempt["measurement"]["path"]).read_bytes())
    returned = tmp_path / measurement["returned"]["artifact"]["path"]
    final = tmp_path / measurement["final"]["artifact"]["path"]
    if condition in {"legacy_state_only", "blend_absent_at_seal"}:
        receipt = tmp_path / "0/worker_states/returned.json"
        seal = json.loads(receipt.read_bytes())
        seal.pop("blend")
        if condition == "legacy_state_only":
            seal.pop("schema")
        else:
            seal.update(blend=None, blend_issue="missing at publication")
        save(tmp_path, receipt.relative_to(tmp_path).as_posix(), seal)
    if condition == "rerender_replaced_file":
        import hashlib
        blend = returned.with_name("scene.blend")
        blend.write_bytes(b"later wall stage geometry")
        manifest = returned.parent.parent / "critic_final_views/render_manifest.json"
        contents = json.loads(manifest.read_bytes())
        contents["input_sha256"] = hashlib.sha256(blend.read_bytes()).hexdigest()
        ref = save(tmp_path, manifest.relative_to(tmp_path).as_posix(), contents)
        item = measurement["returned"]["checks"]["guard"]
        raw = json.loads((tmp_path / item["evidence"]["path"]).read_bytes())
        raw["render_manifest_sha256"] = ref["sha256"]
        item["evidence"] = save(tmp_path, "read-again.json", raw)
        attempt["measurement"] = save(tmp_path, "measurement.json", measurement)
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
    ("other_tool", "unknown", "unknown"), ("move", "verified_edit", "verified_edit"),
    ("old_query_missing", "unknown", "unknown"), ("old_query_collision", "unknown", "no_edit"),
    ("old_move_collision", "verified_edit", "verified_edit"), ("old_move_missing", "unknown", "unknown"),
    ("conflict", "unknown", None), ("duplicate", "unknown", None),
    ("echo_conflict", "unknown", None), ("echo_changed", "unknown", None),
    ("echo_wrong_index", "unknown", None), ("echo_bool_index", "unknown", None),
    ("echo_ok", "verified_edit", "verified_edit"), ("echo_http", "verified_edit", "verified_edit"),
    ("same_message_duplicate", "unknown", None),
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

        if mode.startswith("echo_") or mode == "same_message_duplicate":
            action, out = await invoke(agent.tools[1], "move-1", dict(object_id="chair", x=1.0, y=0.0))
            if mode == "same_message_duplicate":
                return [(action, out), (action, out)]
            action["index"] = 0
            return [(action, None if mode == "echo_http" else out)]
        if mode in {"move", "old_move_collision", "old_move_missing", "conflict", "duplicate"}:
            action, out = await invoke(agent.tools[1], "move-1", dict(object_id="chair", x=1.0, y=0.0))
            return [(action, None if mode == "old_move_missing" else out)]
        action, out = await invoke(agent.tools[0], "read-1", {})
        pairs = [(action, None if mode in {"missing_return", "old_query_missing"} else out)]
        if mode == "query_move":
            pairs.append(await invoke(agent.tools[1], "move-1", dict(object_id="chair", x=1.0, y=0.0)))
        elif mode == "changed_snapshot":
            chair.transform = RigidTransform([0.5, 0.0, 0.0])
            pairs.append(await invoke(agent.tools[0], "read-2", {}))
        elif mode == "other_tool":
            pairs.append((dict(id="another", type="function", function=dict(name="other", arguments="{}")), out))
        return pairs

    def sdk_echo(prompt, message):
        from copy import deepcopy

        echo = deepcopy(message)
        call, = echo["tool_calls"]
        call.pop("index")
        if mode == "echo_changed":
            call["function"]["arguments"] = '{"object_id":"chair","x":9,"y":0}'
        if mode in {"echo_wrong_index", "echo_bool_index"}:
            call["index"] = 1 if mode == "echo_wrong_index" else False
        content = json.dumps(dict(success=True, object_id="chair"))
        if mode == "echo_conflict":
            content = '{"success":false}'
        reply = dict(role="tool", tool_call_id=call["id"], content=content)
        return [(prompt, message), (prompt + [echo, reply], dict(role="assistant", content="Done"))]

    wire_case = "history" if mode.startswith("old_") else mode
    if mode.startswith("echo_"):
        wire_case = sdk_echo
    plan, review = prepare_visits(tmp_path, monkeypatch, ["pass"], edit_fixture=fixture, wire_case=wire_case)
    ledger, = export(tmp_path, plan, review)["ledger"]
    assert (ledger["reach"], ledger["delivery"], ledger["edit_outcome"]) == ("yes", "success", primary)
    accepted = int(primary == "verified_edit")
    unknown = 2 if mode in {"duplicate", "same_message_duplicate"} else int(
        audited is None or mode == "old_move_missing"
    )
    assert ledger["tool_returns"] == dict(accepted=accepted, rejected=0, unknown=unknown)
    result = audit(tmp_path, plan, review)
    assert result["assigned_train"] == 1
    if audited is None:
        assert ledger["integrity_errors"] and not ledger["sft_eligible"]
        assert result["eligible_families"] == result["eligible_trajectories"] == 0
        assert result["rows"] == []
        return
    assert not ledger["integrity_errors"] and ledger["sft_eligible"]
    row, = result["rows"]
    assert (row["primary"], row["audited"]) == (primary, audited)
    assert result["eligible_trajectories"] == result["assigned_train"] == result["eligible_families"] == 1
    assert result["primary_counts"][primary] == result["audited_counts"][audited] == 1
    assert result["verified_edit_families"] == int(primary == "verified_edit")


def test_native_writer_reservation_and_exclusive_seal(tmp_path, monkeypatch):
    from scenesmith.scene_expert.slow_memory.visit_receipts import reserve_native_checkpoint, seal_native_state

    run = tmp_path / "run"
    run.mkdir()
    launch = dict(native_scene="s", job_uid="j", worker_uid="w", assignment_id="a", attempt_id="t", plan_sha256="p")
    save(run, "policy_run_receipt.json", launch)
    monkeypatch.setenv("SCENEEXPERT_NATURAL_VISIT_ROOT", str(run))
    state = run / "s/room/scene_states/scene_after_furniture/scene_state.json"
    reserve_native_checkpoint("returned", state)
    with pytest.raises(FileExistsError):
        reserve_native_checkpoint("returned", state)
    state.write_bytes(b"rejected")
    reserve_native_checkpoint("returned", state, rejected_attempt=1)
    assert (state.parent.with_name("scene_after_furniture.rejected_1") / state.parent.name / state.name).read_bytes() == b"rejected"
    state.write_bytes(b"{}")
    seal_native_state("returned", state)
    seal = run / "worker_states/returned.json"
    original = seal.read_bytes()
    assert json.loads(original)["blend"] is None and json.loads(original)["blend_issue"]
    state.with_name("scene.blend").write_bytes(b"late")
    with pytest.raises(FileExistsError):
        seal_native_state("returned", state)
    with pytest.raises(FileExistsError):
        reserve_native_checkpoint("returned", state, rejected_attempt=2)
    assert seal.read_bytes() == original and state.read_bytes() == b"{}"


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
