"""The exporter starts at allocation; synthetic receipts exercise successes and exclusions."""

import asyncio
import hashlib
import json

import httpx
import pytest

from tests.unit.test_native_completion import _final_view_fixture

from scenesmith.scene_expert.natural_visit import launch_receipt
from scenesmith.scene_expert.group_census import row_sha256
from scenesmith.scene_expert.policy_pair import AssignedCase
from scenesmith.scene_expert.slow_memory.visit_receipts import SUFFIX, seal_native_state

from scenesmith.scene_expert.routing_dispatch import (
    capture_files,
    async_dispatch_hooks,
    routed_invocation,
)
from scenesmith.scene_expert.slow_memory.repair_policy import SCHEMA
from scenesmith.scene_expert.slow_memory.success_trajectory import export, partition


def save(root, name, value):
    p = root / name
    p.parent.mkdir(exist_ok=True, parents=True)
    content = json.dumps(value).encode()
    p.write_bytes(content)
    return {"path": name, "sha256": hashlib.sha256(content).hexdigest()}


def prepare_visits(tmp_path, monkeypatch, states, final_layout=None, edit_fixture=None, with_views=True, wire_case=None):
    policy = dict(
        schema=SCHEMA,
        condition="base",
        base_model="q",
        base_sha256="a" * 64,
        processor_sha256="b" * 64,
        fast_sha256="c" * 64,
    )
    pref = save(tmp_path, "policy.json", policy)
    plan = dict(assignments=[], behavior_policy=pref)
    review = dict(attempts={})
    for i, state in enumerate(states):
        case = str(i)
        assignment = dict(
            case_id=case,
            assignment_id=case,
            namespace="fixture",
            task_id=case,
            attempt_id="run" + case,
            family="family",
            parent_sha256="d" * 64,
            raw_row_sha256="e" * 64,
            prompt_sha256="f" * 64,
            split="train",
            provenance="natural",
            policy_sha256=pref["sha256"],
            launch_plan_sha256="1" * 64,
            checks={"returned": ["guard"], "final": ["payload"]},
            assessor_sha256="2" * 64,
        )
        if final_layout is not None:
            assignment.update(geometry_source="fresh_text", parent_sha256=None)
        plan["assignments"].append(assignment)
        run = tmp_path / case
        run.mkdir()
        native_case = AssignedCase(i, "fixture")
        launch = launch_receipt(
            dict(assignment, policy_content_sha256=row_sha256(policy)),
            assignment["launch_plan_sha256"],
            assignment,
            native_case,
            run,
            policy,
            dict(job_uid="job" + case, worker_uid="worker" + case),
            {"records": {}},
        )
        scene = run / launch["native_scene"]
        monkeypatch.setenv("SCENEEXPERT_NATURAL_VISIT_ROOT", str(run))
        launchref = save(tmp_path, case + "/policy_run_receipt.json", launch)
        monkeypatch.setenv("SCENEEXPERT_ROUTING_CAPTURE_ROOT", str(run))
        hooks = async_dispatch_hooks()

        async def capture():
            with routed_invocation(
                scene,
                stage="furniture",
                role="designer",
                event="request_design_change",
            ) as decision:
                message = {"role": "assistant", "content": "Done"}
                if edit_fixture:
                    pairs = await edit_fixture(run, case, decision)
                    if isinstance(pairs, tuple):
                        pairs = [pairs]
                    message.update(content=None, tool_calls=[action for action, _ in pairs])
                    results = [dict(tool_call_id=action["id"], output=output)
                               for action, output in pairs if output is not None]
                    save(scene, f"scene_expert/audit/llm_payloads/{decision}.json", dict(
                        decision_id=decision, stage="furniture", agent_role="designer", event="request_design_change",
                        agent_trace=dict(tool_results=results)))
                prompt = [{"role": "user", "content": "repair"}]
                turns = [(prompt, message)]
                if callable(wire_case):
                    turns = wire_case(prompt, message)
                if wire_case == "history":
                    issued = message["tool_calls"][0]
                    prior = dict(role="tool", tool_call_id=issued["id"], content='{"success": true, "previous": true}')
                    turns = [([dict(role="assistant", tool_calls=[issued]), prior, *prompt], message)]
                if wire_case in {"conflict", "duplicate"}:
                    issued = message["tool_calls"][0]
                    reply = dict(role="tool", tool_call_id=issued["id"], content='{"success": false}')
                    following = message if wire_case == "duplicate" else dict(role="assistant", content="Done")
                    turns.append((prompt + [message, reply], following))
                for index, (messages, answer) in enumerate(turns):
                    request = httpx.Request("POST", "https://fixture.invalid/v1/chat/completions",
                                            json={"model": "q", "messages": messages})
                    await hooks["request"][0](request)
                    response = httpx.Response(200, request=request, json={
                        "model": "q", "id": f"response{case}_{index}",
                        "choices": [dict(message=answer, finish_reason="tool_calls" if answer.get("tool_calls") else "stop")],
                    })
                    await hooks["response"][0](response)

        asyncio.run(capture())
        directory = run / "application_dispatch" / case
        requests = []
        for req in sorted(directory.glob("*.dispatch.json")):
            dispatch = json.loads(req.read_bytes())
            rsp = directory / (dispatch["request_id"] + ".response.json")
            requests.append(dict(
                request_id=dispatch["request_id"], request_sha256=dispatch["request_sha256"],
                response_sha256=json.loads(rsp.read_bytes())["response_body"]["sha256"],
                http_status=200, served_model="q", base_sha256=policy["base_sha256"],
                adapter_sha256=None, adapter_scale=0,
                dispatch_sha256=hashlib.sha256(req.read_bytes()).hexdigest(),
                http_receipt_sha256=hashlib.sha256(rsp.read_bytes()).hexdigest(),
            ))
        server = dict(
            assignment_id=case,
            complete=True,
            source="natural_worker",
            case_id=case,
            job_uid=launch["job_uid"],
            worker_uid=launch["worker_uid"],
            plan_sha256=launch["plan_sha256"],
            attempt_id=assignment["attempt_id"],
            policy_sha256=pref["sha256"],
            processor_sha256=policy["processor_sha256"],
            retrieved_splits=[],
            fast_snapshot_before=policy["fast_sha256"],
            fast_snapshot_after=policy["fast_sha256"],
            requests=requests,
        )
        measurement = {
            k: assignment[k]
            for k in (
                "assignment_id",
                "attempt_id",
                "raw_row_sha256",
                "assessor_sha256",
            )
        }
        for stage, key in (("returned", "guard"), ("final", "payload")):
            path = scene / SUFFIX[stage]
            artifact = save(
                tmp_path,
                path.relative_to(tmp_path).as_posix(),
                {"layout": final_layout} if stage == "final" and final_layout else {"native": stage, "room": case},
            )
            view_binding = {}
            if with_views:
                blend = path.with_name("house.blend" if stage == "final" else "scene.blend")
                _, manifest, _, _ = _final_view_fixture(scene, 1536, blend.relative_to(scene).as_posix())
                view_binding["render_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
            seal_native_state(stage, path)
            measurement[stage] = dict(
                artifact=artifact,
                checks={
                    key: dict(
                        state_sha256=artifact["sha256"],
                        outcome=state if stage == "final" else "pass",
                        evidence=save(
                            tmp_path,
                            f"{case}/{stage}-raw.json",
                            dict(
                                artifact=artifact,
                                stage=stage,
                                **view_binding,
                                checks={key: state if stage == "final" else "pass"},
                            ),
                        ),
                    )
                },
            )
        save(
            run,
            "policy_exit.json",
            dict(
                launch,
                process_exit_code=0,
                application_artifact_sha256={case: capture_files(run, case, scene)},
            ),
        )
        review["attempts"][case] = dict(
            attempt_id=assignment["attempt_id"],
            launch=launchref,
            measurement=save(tmp_path, case + "/measurement.json", measurement),
            worker_inventory=save(tmp_path, case + "/worker.json", server),
        )
    return plan, review


@pytest.mark.parametrize(
    "states,accepted",
    [
        (["fail"] * 4, 0),
        (["unknown"] * 4, 0),
        (["pass", "fail"], 1),
        (["pass", "pass"], 2),
        (["pass", "fail", "unknown"], 1),
    ],
)
def test_all_assignments(tmp_path, monkeypatch, states, accepted):
    plan, review = prepare_visits(tmp_path, monkeypatch, states)
    result = export(tmp_path, plan, review)
    assert len(result["ledger"]) == len(states)
    assert len(result["trajectories"]) == accepted
    assert result["eligible_edit_counts"] == dict(no_edit=accepted, verified_edit=0, unknown=0)
    assert result["verified_edit_families"] == 0
    assert all(
        r["reach"] == "yes" and r["complete_responses"] == 1 for r in result["ledger"]
    )
    assert sum(sum(v.values()) for v in result["cross_table"].values()) == len(states)
    assert result["eligible_families"] == int(accepted > 0)
    if states == ["pass", "fail", "unknown"]:
        row = review["attempts"]["0"]
        saved = dict(row)
        row["attempt_id"] += "-retry"
        retry = export(tmp_path, plan, review)["ledger"][0]
        assert retry["integrity_errors"] and not retry["sft_eligible"]
        row.update(saved)
        row.pop("launch")
        unstarted = export(tmp_path, plan, review)["ledger"][0]
        assert (unstarted["reach"], unstarted["delivery"]) == ("unknown", "unknown")
        row.update(saved)
        run = tmp_path / "0"
        (run / "worker_states/final.json").unlink()
        missing = export(tmp_path, plan, review)["ledger"][0]
        assert (missing["reach"], missing["delivery"]) == ("yes", "unknown")
        row.pop("worker_inventory")
        interrupted = export(tmp_path, plan, review)["ledger"][0]
        assert interrupted["reach"] == "yes" and not interrupted["sft_eligible"]
        row.update(saved)
    if len(states) == 2:
        one, two = list(review["attempts"].values())
        before = json.loads((tmp_path / two["measurement"]["path"]).read_bytes())
        foreign = json.loads((tmp_path / one["measurement"]["path"]).read_bytes())
        for stage in ("returned", "final"):
            two["measurement"] = save(
                tmp_path, "mixed.json", dict(before, **{stage: foreign[stage]})
            )
            swapped = export(tmp_path, plan, review)
            assert (
                swapped["ledger"][1]["integrity_errors"]
                and swapped["ledger"][1]["delivery"] == "unknown"
            )
            assert all(t["assignment_id"] != "1" for t in swapped["trajectories"])
        two["measurement"] = save(tmp_path, "restored.json", before)
    if accepted and len(states) != 3:
        plan["assignments"][0]["provenance"] = "fixed_response_replay"
        assert len(export(tmp_path, plan, review)["trajectories"]) == accepted - 1


def test_cross_fold_and_duplicate_rejected():
    row = dict(
        assignment_id="a",
        namespace="fixture",
        task_id="1",
        split="train",
        family="f",
        parent_sha256="p",
        raw_row_sha256="r",
        prompt_sha256="q",
    )
    with pytest.raises(ValueError, match="cross-fold"):
        partition([row, dict(row, assignment_id="b", split="validation")])
    with pytest.raises(ValueError, match="duplicate"):
        partition([row, row])

def check_protected_original(tmp_path, monkeypatch, layout, protected, *, overlap=True):
    """A matching delivered shell quarantines training while preserving measured H and S."""
    plan, review = prepare_visits(tmp_path, monkeypatch, ["pass"], final_layout=layout)
    assignment, = plan["assignments"]
    before = export(tmp_path, plan, review)
    assert len(before["trajectories"]) == 1
    assignment["protected_geometry_sha256"] = sorted(protected)
    after = export(tmp_path, plan, review)
    row, = after["ledger"]
    assert (row["reach"], row["delivery"]) == ("yes", "success")
    assert bool(row["integrity_errors"]) == overlap
    assert row["sft_eligible"] == (not overlap)
    assert len(after["trajectories"]) == int(not overlap)


def test_protected_shell_keeps_delivery_and_reach(tmp_path, monkeypatch):
    from scenesmith.scene_expert.geometry_lineage import geometry_digest
    walls = [dict(start_point=a, end_point=b, openings=[]) for a, b in
             [((0, 0), (0, 3)), ((0, 3), (2, 3)), ((2, 3), (0, 0))]]
    layout = dict(placed_rooms=[dict(walls=walls)], wall_height=3)
    check_protected_original(tmp_path, monkeypatch, layout, {geometry_digest({"layout": layout})})


@pytest.mark.parametrize("mode,expected", [
    ("rejected", "no_edit"), ("accepted_noop", "no_edit"), ("rescaled", "verified_edit"),
    ("missing_witness", "unknown"), ("unrelated_change", "unknown"),
])
def test_edits_require_bound_tool_return_and_object_change(tmp_path, monkeypatch, mode, expected):
    from types import SimpleNamespace

    from agents import Agent, function_tool
    from pydrake.math import RigidTransform
    from scenesmith.scene_expert.slow_memory.repair_edits import journal_edits

    async def fixture(run, case, decision):
        chair = SimpleNamespace(object_id="chair", transform=RigidTransform(), scale_factor=1.0)
        table = SimpleNamespace(object_id="table", transform=RigidTransform(), scale_factor=1.0)

        @function_tool
        def rescale_furniture_tool(object_id: str, scale_factor: float) -> str:
            """CPU fixture for an observed edit with no translation."""
            if mode == "rescaled":
                chair.scale_factor *= scale_factor
            if mode == "unrelated_change":
                table.scale_factor *= scale_factor
            return json.dumps(dict(object_id=object_id, success=mode != "rejected"))

        args = json.dumps(dict(object_id="chair", scale_factor=2.0))
        action = dict(id="call1", type="function", function=dict(name=rescale_furniture_tool.name, arguments=args))
        agent = Agent(name="designer", tools=[rescale_furniture_tool])
        scene = SimpleNamespace(objects={"chair": chair, "table": table})
        if mode != "missing_witness":
            agent = journal_edits(agent, scene, run / "application_dispatch" / case, decision)
        output = await agent.tools[0].on_invoke_tool(SimpleNamespace(tool_call_id="call1"), args)
        return action, output

    plan, review = prepare_visits(tmp_path, monkeypatch, ["pass"], edit_fixture=fixture)
    result = export(tmp_path, plan, review)
    row, = result["ledger"]
    assert (row["reach"], row["delivery"], row["sft_eligible"]) == ("yes", "success", True)
    assert row["edit_outcome"] == expected and result["eligible_edit_counts"][expected] == 1
    assert result["verified_edit_families"] == int(expected == "verified_edit")
    assert result["eligible_families"] == 1 and row["coordinate_moves"] == 0
