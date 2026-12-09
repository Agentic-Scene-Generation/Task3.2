"""The exporter starts at allocation; synthetic receipts exercise successes and exclusions."""

import asyncio
import hashlib
import json

import httpx
import pytest

from scenesmith.scene_expert.routing_dispatch import (
    CAPTURE_SCHEMA,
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


@pytest.mark.parametrize(
    "states,accepted",
    [
        (["fail"] * 4, 0),
        (["unknown"] * 4, 0),
        (["pass", "fail"], 1),
        (["pass", "pass"], 2),
    ],
)
def test_all_assignments(tmp_path, monkeypatch, states, accepted):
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
        plan["assignments"].append(assignment)
        run = tmp_path / case
        run.mkdir()
        launch = dict(
            repair_policy=policy,
            arm="base",
            job_uid="job" + case,
            worker_uid="worker" + case,
            plan_sha256=assignment["launch_plan_sha256"],
            dispatch_capture=dict(
                schema_version=CAPTURE_SCHEMA, cases_by_scene={"scene_000": case}
            ),
        )
        launchref = save(tmp_path, case + "/policy_run_receipt.json", launch)
        monkeypatch.setenv("SCENEEXPERT_ROUTING_CAPTURE_ROOT", str(run))
        hooks = async_dispatch_hooks()

        async def capture():
            with routed_invocation(
                run / "scene_000",
                stage="furniture",
                role="designer",
                event="request_design_change",
            ):
                request = httpx.Request(
                    "POST",
                    "https://fixture.invalid/v1/chat/completions",
                    json={
                        "model": "q",
                        "messages": [{"role": "user", "content": "repair"}],
                    },
                )
                await hooks["request"][0](request)
                response = httpx.Response(
                    200,
                    request=request,
                    json={
                        "model": "q",
                        "id": "response" + case,
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": "Done"},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                )
                await hooks["response"][0](response)

        asyncio.run(capture())
        directory = run / "application_dispatch" / case
        req = next(directory.glob("*.dispatch.json"))
        rsp = next(directory.glob("*.response.json"))
        dispatch = json.loads(req.read_bytes())
        server = dict(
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
            requests=[
                dict(
                    request_id=dispatch["request_id"],
                    request_sha256=dispatch["request_sha256"],
                    http_status=200,
                    served_model="q",
                    base_sha256=policy["base_sha256"],
                    adapter_sha256=None,
                    adapter_scale=0,
                    dispatch_sha256=hashlib.sha256(req.read_bytes()).hexdigest(),
                    http_receipt_sha256=hashlib.sha256(rsp.read_bytes()).hexdigest(),
                )
            ],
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
            artifact = save(tmp_path, case + "/" + stage + ".json", {"native": stage})
            measurement[stage] = dict(
                artifact=artifact,
                checks={
                    key: dict(
                        state_sha256=artifact["sha256"],
                        outcome=state if stage == "final" else "pass",
                        evidence=artifact,
                    )
                },
            )
        review["attempts"][case] = dict(
            attempt_id=assignment["attempt_id"],
            launch=launchref,
            measurement=save(tmp_path, case + "/measurement.json", measurement),
            worker_inventory=save(tmp_path, case + "/worker.json", server),
        )
    result = export(tmp_path, plan, review)
    assert len(result["ledger"]) == len(states)
    assert len(result["trajectories"]) == accepted
    if accepted:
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
