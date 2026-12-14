"""Synthetic joint handshake for disconnected CPU checks. No scene data, training or API."""

from __future__ import annotations
from io import BytesIO
from pathlib import Path
import json
import time

from . import joint as j
from .responses_wire import digest, sha, require

TEMPLATE = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"


def fixture() -> tuple:
    from PIL import Image

    out = BytesIO()
    Image.new("RGB", (128, 128), "green").save(out, "PNG")
    data = out.getvalue()
    media = {"media/chip.png": data}
    tool = dict(
        type="function",
        name="move_furniture_tool",
        description="Move existing furniture in meters, yaw in degrees.",
        parameters=dict(
            type="object",
            properties=dict(
                object_id={"type": "string"},
                x={"type": "number"},
                y={"type": "number"},
                yaw={"type": ["number", "null"]},
            ),
            required=["object_id", "x", "y", "yaw"],
            additionalProperties=False,
        ),
    )
    params = dict(object_id="mock_09", x=1.25, y=-0.5, yaw=None)
    order = dict(
        name=tool["name"],
        call_id="call_1",
        arguments=json.dumps(params),
        normalized=params,
    )
    base = digest("parent")
    decision = dict(
        event_id="event",
        namespace="synthetic",
        case_id="example",
        family="synthetic_source",
        split="TRAIN",
        aliases=["sibling"],
        row_sha256=digest("row"),
        prompt_sha256=digest("prompt"),
        parent_geometry=base,
        geometry_lineage=[base],
        stage="furniture",
        role="designer",
        visible_prefix=[
            dict(
                role="user",
                content=[
                    dict(text="Format check for mock_09."),
                    dict(media="media/chip.png"),
                ],
            )
        ],
        ordered_media=[
            dict(
                path="media/chip.png",
                size=len(data),
                sha256=sha(data),
                mime="image/png",
            )
        ],
        tools=[tool],
        ordered_calls=[order],
        memory_exposure=[],
        actor="synthetic",
        policy_digest=digest("mock"),
    )
    evidence = dict(
        event_id="event",
        call_returns=[dict(call_id="call_1", result_sha256=digest("result"))],
        pre=base,
        runner=digest("runner"),
        adopted=digest("adopted"),
        subsequent=[],
        delivered=digest("delivered"),
        rollback=False,
        native_checks=[digest("check")],
        blind_review=[digest("r1"), digest("r2")],
        credit="net_repair",
        failures=[],
        usage={},
        tool_schema_sha256=j.ordered_digest([tool]),
    )
    skill = dict(
        memory_id="sample",
        version=digest("v1"),
        prior_version=digest("v0"),
        stage="furniture",
        relation="in_front_of",
        role_selectors=["subject", "anchor"],
        preconditions=["misaligned_front"],
        steps=["advance_recenter"],
        abstain=["front_unknown"],
        protections=["inside", "door", "collision", "group", "support", "passage"],
        evidence_refs=[digest("synthetic")],
    )
    tables = dict(decisions=[decision], evidence=[evidence], skills=[skill])
    grant = j.Authorization(
        ref="synthetic-only",
        purpose="fixture",
        expires=int(time.time()) + 300,
        round="fixture",
        bundle_id="mock",
        content_sha256=digest(j.inventory(j.content(tables, media))),
        source_sha256=digest("synthetic"),
        bank_parent=skill["prior_version"],
        bank_version=skill["version"],
        returned_model="simulated",
        allowed=dict.fromkeys(j.USES, False),
        exclusions=["excluded"],
        student_policy=digest("no-student"),
        template_hash=TEMPLATE,
    )
    return tables, media, grant


def handshake(dest: Path, processor_path: Path | None = None) -> dict:
    """Materialize export and receive samples; leave real replay marked unknown."""
    tables, media, grant = fixture()
    root = j.export(dest / "B", tables, media, grant)
    lookup = lambda r, b: grant
    _, skills, views = j.read_bundle(root, lookup)
    require(len(views) == len(skills) == 1, "fixture mismatch")

    def inspect(kind: str, item) -> dict:
        base = dict(
            student_policy=grant.student_policy,
            template_hash=grant.template_hash,
            visible_equivalent=True,
        )
        if kind == "memory_id":
            rebound = j.rebind(item, ("movable", "fixture"))
            return dict(
                **base,
                observed_prefix_hash=digest(rebound),
                expected_prefix_hash=digest(rebound),
                replay_status="matched",
            )
        return dict(
            **base,
            observed_prefix_hash=j.prefix_digest(item["call"]),
            replay_status="not_run",
            decoded_calls_sha256="",
            token_boundary_verified=False,
        )

    counts = j.receive(root, lookup, dest / "A", inspect, set())
    row = dict(
        round=grant.round,
        source_memory_id="sample",
        qwen_event_id="mock_return",
        receiving_family="synthetic_receiver",
        arm="M",
        actual_exposure=False,
        action_changed=False,
        retained=False,
        protections={"test": True},
        cost=0.0,
        evidence_ref=digest("simulated"),
        scope="joint_TRAIN",
        actor="qwen_joint_rollout",
    )
    (dest / "A" / "feedback.jsonl").write_bytes(j.encode([row]))
    result = dict(
        fixture=True,
        trained=False,
        live_attempted=0,
        real_rows=0,
        receive=counts,
        feedback=j.feedback([row, row], grant, {"sample"}, set()),
    )
    if processor_path is not None:
        from scripts.train_sceneexpert_dpo import _load_processor

        require(
            sha((processor_path / "chat_template.jinja").read_bytes()) == TEMPLATE,
            "template changed",
        )
        processor = _load_processor(
            {"model": {"multimodal": True, "trust_remote_code": False}},
            str(processor_path),
        )
        result["off"] = j.projection_check(
            processor, views[0], {"enable_thinking": False}
        )
        try:
            result["on"] = j.projection_check(
                processor, views[0], {"enable_thinking": True}
            )
        except ValueError as e:
            if "processor token boundary differs" not in str(e):
                raise
            result["on"] = "rejected_token_boundary"
    return result
