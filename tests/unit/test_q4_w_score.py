"""Negative controls on signed scope, model identity and score visibility."""

import json

import pytest
from scenesmith.scene_expert.qwen4 import w_score as w


def test_dedicated_authority() -> None:
    env = dict(
        KIND="w_score",
        RUN_ID="test",
        PI_ENTRY_SHA="a" * 64,
        PI_SOURCE_SHA="b" * 64,
        PI_PLAN_SHA="c" * 64,
        PI_ALLOCATION_SHA="d" * 64,
        JOB_UID="job",
        WORKER_UID="worker",
    )
    plan = dict(
        kind="w_score",
        run_id="test",
        applicant="Worker",
        purpose=w.SCOPE,
        source_sha256=env["PI_SOURCE_SHA"],
        entry_sha256=env["PI_ENTRY_SHA"],
        projection=w.PERMUTATION,
        bias_ids=list(w.D),
        profile=w.q.profile(),
    )
    approval = dict(
        approved=True,
        reviewer="PI",
        purpose=w.SCOPE,
        training=False,
        plan_sha256=env["PI_PLAN_SHA"],
        allocation_sha256=env["PI_ALLOCATION_SHA"],
        passed_370=True,
        passed_history=True,
        start=10,
        expires=100,
    )
    allocation = dict(
        job_uid="job",
        worker_uid="worker",
        run_id="test",
        plan_sha256=env["PI_PLAN_SHA"],
        gpu_count=1,
        replicas=1,
        restarts=0,
        hard_limit_sec=3600,
    )
    w.admit(plan, approval, allocation, env, 11)
    for obj, key, bad in [
        (env, "KIND", "b_y"),
        (allocation, "worker_uid", "other"),
        (approval, "training", True),
        (approval, "passed_history", False),
        (plan, "bias_ids", []),
        (allocation, "restarts", 1),
        (approval, "expires", 11),
        (plan, "purpose", "fixture"),
        (approval, "approved", False),
    ]:
        prev = obj[key]
        obj[key] = bad
        with pytest.raises(ValueError):
            w.admit(plan, approval, allocation, env, 11)
        obj[key] = prev


def test_received_text_is_not_a_token_or_execution_receipt() -> None:
    raw = dict(
        id="x",
        model=w.q.ALIAS,
        choices=[
            dict(
                message=dict(
                    content=None,
                    reasoning_content="sensitive",
                    tool_calls=[
                        dict(function=dict(name="move_furniture_tool", arguments="{}"))
                    ],
                ),
                finish_reason="tool_calls",
                logprobs=dict(content=[dict(token="move", logprob=-1)]),
            )
        ],
    )
    info = w.observe(json.dumps(raw).encode())
    assert info["raw_ids"] == 0 and info["positions"] == 1
    assert info["native_effect"] is info["score_domain"] is None
    assert "sensitive" not in json.dumps(info)
    raw["model"] = "other"
    with pytest.raises(ValueError):
        w.observe(json.dumps(raw).encode())
