"""No service, dataset, renderer, or learning. Sealed positive and adversarial controls."""

import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from scenesmith.scene_expert import routing_dispatch as routing
from scenesmith.scene_expert.slow_memory import repair_boundaries as observation
from scenesmith.scene_expert.slow_memory import repair_policy
from scenesmith.scene_expert.slow_memory.repair_edits import journal_edits
from scenesmith.scene_expert.slow_memory.repair_event import (
    read_event,
    sdk_groups,
    delivery_audit,
)
from scenesmith.scene_expert.slow_memory.repair_credit import inspect, PHASES
from scenesmith.scene_expert.slow_memory.visit_receipts import (
    identity,
    seal_native_state,
    SUFFIX,
)

TAG = "a" * 64
ROLE = dict(stage="furniture", role="designer", event="request_design_change")
SPEC = dict(
    schema=observation.SCHEMA,
    constraints={"c": "furniture"},
    protections=["access"],
    template_sha256=TAG,
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, row: dict) -> str:
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(row))
    return sha(path)


@dataclass
class Tool:
    name: str
    on_invoke_tool: object


class Scene:
    def __init__(self, root: Path):
        self.room_type = self.room_id = "room"
        self.scene_dir = root
        for name in ("cart", "desk"):
            (root / name).write_bytes(name.encode())
        self.x = 0.0
        matrix = SimpleNamespace(
            tolist=lambda: [[1, 0, 0, self.x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        )
        self.objects = {
            "cart": SimpleNamespace(
                object_id="cart",
                scale_factor=1,
                transform=SimpleNamespace(GetAsMatrix4=lambda: matrix),
            )
        }

    def to_state_dict(self) -> dict:
        return dict(
            room_geometry=None,
            objects={
                k: dict(
                    object_id=k,
                    object_type="furniture",
                    geometry_path=k,
                    scale_factor=1,
                    transform=dict(
                        translation=[self.x if k == "cart" else 4, 0, 0],
                        rotation_wxyz=[1, 0, 0, 0],
                    ),
                    x=self.x if k == "cart" else 4,
                )
                for k in ("cart", "desk")
            },
        )


def fixture(root: Path, monkeypatch, mode: str, semantic=None) -> tuple:
    plan = dict(
        assignment_id="test",
        attempt_id=mode,
        behavior_policy=dict(sha256=TAG),
        repair_observation=SPEC,
    )
    policy = dict(
        schema=repair_policy.SCHEMA,
        base_model="q",
        condition="base",
        fast_sha256=TAG,
        processor_sha256=TAG,
        base_sha256=TAG,
    )
    launch = dict(
        **plan,
        plan_sha256=save(root / "visit_plan.json", plan),
        native_scene="scene_000",
        arm="base",
        job_uid="j",
        worker_uid="w",
        source="engineering_control",
        target=dict(case_id="control", prompt_sha256=SPEC.get("prompt_sha256")),
        dispatch_capture=dict(
            schema_version=routing.CAPTURE_SCHEMA,
            cases_by_scene={"scene_000": "control"},
        ),
        repair_policy=policy,
    )
    save(root / "policy_run_receipt.json", launch)
    save(root / "bank_admission.json", dict(records={}))
    for key in ("NATURAL_VISIT", "ROUTING_CAPTURE"):
        monkeypatch.setenv("SCENEEXPERT_" + key + "_ROOT", str(root))
    scene = root / "scene_000"
    room = scene / "room"
    room.mkdir(parents=True)
    app = root / "application_dispatch/control"
    s = Scene(room)
    if semantic:
        observation.seal_contract(*semantic)
        state = s.to_state_dict

        def with_contract():
            frame = state()
            frame["metadata"] = {"scenebenchmark_intent_contract": semantic[1]}
            return frame

        s.to_state_dict = with_contract
    agent = SimpleNamespace(scene=s)

    def revert():
        s.x = 0.0

    def finish():
        if mode == "rollback":
            agent._restore_furniture_scene_state()
        elif mode == "controller":
            s.x = 2.0
        return "done"

    async def edit(ctx, args):
        s.x = json.loads(args)["x"]
        return json.dumps(dict(success=True, object_id="cart"))

    async def request():
        with routing.routed_invocation(scene, **ROLE) as decision:
            hooks = routing.async_dispatch_hooks()
            fn = dict(
                name="move_furniture_tool",
                arguments=json.dumps(dict(object_id="cart", x=1.12345, y=0.0)),
            )
            calls = [
                dict(
                    id="q1",
                    type="function",
                    function=dict(name="query", arguments="{}"),
                ),
                dict(id="m1", type="function", function=fn),
            ]
            assistant = dict(role="assistant", tool_calls=calls, content=None)
            req = httpx.Request(
                "POST",
                "https://fixture.invalid/v1/chat/completions",
                json=dict(
                    model="q",
                    messages=[
                        dict(role="system", content="policy"),
                        dict(role="user", content="change"),
                    ],
                    tools=[
                        dict(type="function", function=dict(name=x["function"]["name"]))
                        for x in calls
                    ],
                ),
            )
            await hooks["request"][0](req)
            await hooks["response"][0](
                httpx.Response(
                    200,
                    request=req,
                    json=dict(
                        id="response",
                        model="q",
                        choices=[dict(finish_reason="tool_calls", message=assistant)],
                    ),
                )
            )
            tool = journal_edits(
                SimpleNamespace(tools=[Tool(fn["name"], edit)], clone=SimpleNamespace),
                s,
                app,
                decision,
            ).tools[0]
            if semantic:

                async def query(ctx, args):
                    return "{}"

                read = journal_edits(
                    SimpleNamespace(
                        tools=[Tool("query", query)], clone=SimpleNamespace
                    ),
                    s,
                    app,
                    decision,
                ).tools[0]
                await read.on_invoke_tool(SimpleNamespace(tool_call_id="q1"), "{}")
            reply = await tool.on_invoke_tool(
                SimpleNamespace(tool_call_id="m1"), fn["arguments"]
            )
        trace = dict(
            tool_calls=calls,
            raw_responses=[
                dict(
                    output=[
                        dict(call_id=c["id"], type="function_call", **c["function"])
                        for c in calls
                    ]
                )
            ],
            tool_results=[
                dict(tool_call_id="q1", output="{}"),
                dict(tool_call_id="m1", output=reply),
            ],
        )
        save(
            scene / "scene_expert/audit/llm_payloads" / f"test_{decision}.json",
            dict(
                stage="furniture",
                agent_role="designer",
                event=ROLE["event"],
                agent_trace=trace,
                decision_id=decision,
            ),
        )
        return decision, agent._end_furniture_design_transaction()

    agent._request_design_change_impl = request
    agent._restore_furniture_scene_state = revert
    agent._end_furniture_design_transaction = finish
    observation.install(agent)
    decision, out = asyncio.run(agent._request_design_change_impl())
    assert out == "done"
    if mode == "lost":
        s.x = 0.0
    path = room / SUFFIX["returned"]
    save(path, s.to_state_dict())
    seal_native_state("returned", path)
    (p,) = app.glob("*.dispatch.json")
    d = json.loads(p.read_bytes())
    r = app / (d["request_id"] + ".response.json")
    receipt = json.loads(r.read_bytes())
    worker = dict(
        request_id=d["request_id"],
        request_sha256=d["request_sha256"],
        dispatch_sha256=sha(p),
        http_receipt_sha256=sha(r),
        response_sha256=receipt["response_body"]["sha256"],
        http_status=200,
        served_model="q",
        base_sha256=TAG,
        adapter_sha256=None,
        adapter_scale=0,
    )
    save(
        root / "worker_inventory.json",
        dict(
            **identity(launch),
            source="engineering_worker",
            case_id="control",
            complete=True,
            requests=[worker],
            policy_sha256=TAG,
            processor_sha256=TAG,
            fast_snapshot_before=TAG,
            fast_snapshot_after=TAG,
        ),
    )
    pin = save(
        root / "policy_exit.json",
        dict(
            **launch,
            process_exit_code=0,
            case_artifact_sha256=dict(control={}),
            application_artifact_sha256=dict(
                control=routing.capture_files(root, "control", scene)
            ),
        ),
    )
    return root, pin, decision


def review_for(event: dict, mode: str) -> dict:
    observations = {}
    for phase in PHASES:
        k = "before" if phase == "keep" else phase
        x = event["frames"][k]["state"]["objects"]["cart"]["x"]
        label = "pass" if x >= (2 if mode == "controller" else 1) else "fail"
        constraint = dict(
            constraint_id="c",
            source="explicit_prompt",
            stage="furniture",
            relation="near",
        )
        check = dict(
            check_id="test",
            primary_object="cart",
            related_objects=["desk"],
            label=label,
            scoring_tier="core",
            evidence=dict(intent_constraint=constraint),
        )
        report = dict(
            case_pack=dict(intent_contract=dict(constraints=[constraint])),
            results=[check],
        )
        observations[phase] = dict(
            phase=phase,
            state_sha256=event["hashes"][k],
            report=report,
            independent_label=label,
            protections=dict(
                access="fail" if mode == "damage" and phase == "returned" else "pass"
            ),
        )
    return dict(
        c=dict(
            event_id=event["event_id"],
            keep_start=event["hashes"]["before"],
            constraint_id="c",
            pair=["cart", "desk"],
            keep_no_edit=True,
            matched_budget=True,
            measurements=observations,
        )
    )


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("model", "retained_tool_change"),
        ("controller", "controller_only"),
        ("rollback", "not_retained"),
        ("lost", "not_retained"),
        ("damage", "protection_failed"),
    ],
)
def test_observed_decision(tmp_path, monkeypatch, mode, expected):
    args = fixture(tmp_path, monkeypatch, mode)
    event = read_event(*args)
    review = tmp_path / "review.json"
    row = review_for(event, mode)
    result = inspect(*args, review, save(review, row))
    assert result["tool_groups"] == [["q1", "m1"]]
    assert not result["bank_write"] and not result["training_authorized"]
    assert result["status"] == "reviewed", result
    credit = result["relations"]["c"]
    assert credit["status"] == expected
    assert credit["total_delta"] == credit["tool_delta"] + credit["controller_delta"]
    if mode == "controller":
        assert credit["controller_delta"] == 1 and credit["tool_delta"] == 0
    row["c"]["measurements"]["adopted"]["state_sha256"] = TAG
    assert inspect(*args, review, save(review, row))["status"] == "missing_evidence"


@pytest.mark.parametrize(
    "pattern",
    [
        "repair_wire/*/*.response.json",
        "repair_boundaries/*/*.runner.json",
        "worker_inventory.json",
        "scene_000/room/cart",
        "**/scene_state.json",
    ],
)
def test_missing_evidence(tmp_path, monkeypatch, pattern):
    args = fixture(tmp_path, monkeypatch, "model")
    (p,) = tmp_path.glob(pattern)
    p.rename(p.with_suffix(".removed"))
    r = inspect(*args)
    assert r["status"] == "missing_evidence" and "hashes" not in r


def test_disabled_and_ambiguous(tmp_path, monkeypatch):
    monkeypatch.setenv("SCENEEXPERT_NATURAL_VISIT_ROOT", str(tmp_path))
    save(tmp_path / "policy_run_receipt.json", {})
    agent = SimpleNamespace()
    observation.install(agent)
    assert not vars(agent)
    with pytest.raises(ValueError):
        sdk_groups(
            dict(
                raw_responses=[dict(output=[])],
                tool_calls=[],
                tool_results=[dict(tool_call_id="x")],
            )
        )
    r = dict(memory_type="success", memory_id="x", content_hash=TAG)
    bank = dict(records=dict(success=dict(x=dict(content_hash=TAG))))
    block = dict(text="hint", decisions=[dict(**r, decision="delivered")])
    msg = [dict(role="user", content="old hint"), dict(role="user", content="new")]
    assert not delivery_audit(bank, [r], block, msg, [dict(**r, text="hint")])[
        "delivered"
    ]
    msg[-1]["content"] = "new hint"
    assert not delivery_audit(bank, [], block, msg)["delivered"]
    assert not delivery_audit(bank, [r], block, msg)["delivered"]
    accepted = [dict(**r, text="hint")]
    assert not delivery_audit(bank, [r], block, msg, accepted)["delivered"]
    msg[0]["content"] = "old"
    assert delivery_audit(bank, [r], block, msg, accepted)["delivered"] == [
        ("success", "x", TAG)
    ]
    assert not delivery_audit(bank, [r], block, msg, [dict(**r, text="unrelated")])[
        "delivered"
    ]
    msg[-1]["content"] = "hint hint"
    assert not delivery_audit(bank, [r], block, msg, accepted)["delivered"]


def test_witness_and_conflicting_measurement(tmp_path, monkeypatch):
    from scenesmith.scene_expert.slow_memory.repair_credit import _measure

    event = read_event(*fixture(tmp_path, monkeypatch, "model"))
    review = review_for(event, "model")["c"]
    event["edits"][0]["witness"]["after"]["pose"][0][3] += 0.1
    assert _measure(event, review, "c")["status"] == "unresolved_group"
    results = review["measurements"]["runner"]["report"]["results"]
    results.append(dict(results[0], check_id="opposite", label="fail"))
    with pytest.raises((KeyError, ValueError)):
        _measure(event, review, "c")


def test_native_fork(tmp_path):
    pytest.importorskip("pydrake")
    from hydra import initialize_config_dir, compose
    from tests.unit.test_furniture_relation_repair import (
        _scene,
        _object,
        _attach_intent_contract,
        CriticConfig,
    )
    from scenesmith.scene_expert.slow_memory.repair_fork import propose, restore
    from scenesmith.scene_expert.slow_memory.repair_edits import _digest

    with initialize_config_dir(
        version_base=None, config_dir=str(Path.cwd() / "configurations")
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    a = _object("armchair_0", "armchair", (-1.6012, 0.0, 0.0), (0.7, 0.7, 0.9))
    b = _object("plant_0", "plant", (1.4, 0.0, 0.0), (0.6, 0.6, 0.9))
    for obj in (a, b):
        obj.bbox_min[2] = 0.0
        obj.bbox_max[2] = 0.9
    scene = _scene(tmp_path, a, b, text="an armchair near a plant")
    for wall in scene.room_geometry.walls:
        scene.objects[wall.object_id] = wall
    _attach_intent_contract(
        scene,
        [
            dict(
                relation="near",
                subjects=dict(category="armchair", count=1),
                targets=dict(category="plant", count=1),
                source="explicit_prompt",
                evidence_span=scene.text_description,
            )
        ],
    )
    scene.metadata["scenebenchmark_intent_contract"] = (
        scene.scenebenchmark_intent_contract
    )
    (tmp_path / "room.sdf").write_text("<sdf/>")
    state = scene.to_state_dict()
    frame = dict(
        state=state,
        assets=observation.asset_hashes(tmp_path, state),
        room_id=scene.room_id,
        room_type=scene.room_type,
    )
    event = dict(
        event_id=TAG,
        room=tmp_path,
        frames=dict(before=frame),
        hashes=dict(before=_digest(state)),
    )
    fork = restore(event)
    assert len(fork.room_geometry.walls) == 4 and fork.objects[a.object_id] is not a
    result = asyncio.run(
        propose(
            event, cfg, CriticConfig(enabled=True, metrics=("functional_dependency",))
        )
    )
    assert result["status"] == "tool_reproduced", result.get(
        "receipt", result["status"]
    )
    assert result["independent_verdict"] is None and not result["training_authorized"]
    assert _digest(scene.to_state_dict()) == event["hashes"]["before"]
    assert (
        result["keep"]["objects"]["armchair_0"]["transform"]["translation"][0]
        == -1.6012
    )
    (tmp_path / "room.sdf").write_text("<sdf>changed</sdf>")
    with pytest.raises(ValueError, match="asset"):
        restore(event)
