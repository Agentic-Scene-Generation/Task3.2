"""CPU wiring. Genuine registry and SDK, synthetic world, images and response."""

import json
import os
from pathlib import Path

import pytest

from scenesmith.scene_expert.slow_memory.opsd import schema as s, sources as src
from scenesmith.scene_expert.slow_memory.opsd.intake import prepare_designer
from tests.unit.test_opsd import h, change

pytestmark = pytest.mark.skipif(
    not os.getenv("A_OPSD_FIXTURE"), reason="private PI history and SDK"
)


def fixture():
    def assignment(case, role):
        pin, family = src.CANDIDATES[case]
        task = s.Task(
            namespace=src.NAMESPACE,
            case=case,
            raw_row=pin,
            family=family,
            component=h("component" + case),
            parent="fresh_" + case,
            shell=h("shell" + case),
        )
        return s.Assignment(task=task, role=role, split="train", decisions=())

    root = Path.cwd()
    roster = (assignment("108", "D"), assignment("105", "C"))
    shells, _, _ = src.exclusions(root)
    audit = src.Audit(
        version="opsd.source.v1",
        assignments=tuple(r.pin for r in roster),
        protected_components=(h("held"),),
        protected_shells=tuple(sorted(shells)),
        component_review=h("synthetic"),
        public_roles_verified=True,
        fresh_geometry=True,
        prior_ineligible=(),
        graph=tuple(
            src.Ancestor(artifact=r.task.shell, provider="q8", parents=())
            for r in roster
        ),
    )
    return roster, audit, {a.task.shell for a in roster}


def test_role_and_lineage():
    (a, b), audit, roots = fixture()

    def run(one=a, two=b, review=audit):
        change(review, assignments=(one.pin, two.pin)).intake(
            Path.cwd(), (one, two), roots
        )

    run()
    for bad in (
        dict(namespace="sceneeval500"),
        dict(family=b.task.family),
        dict(component=b.task.component),
        dict(raw_row=h("wrong")),
        dict(parent="3045"),
        dict(parent="old_09337"),
        dict(parent="house_4605"),
        dict(shell=audit.protected_shells[0]),
        dict(case="137"),
    ):
        with pytest.raises(ValueError):
            run(change(a, task=change(a.task, **bad)))
    for review in (
        change(audit, protected_shells=(*audit.protected_shells[1:], h("swap"))),
        change(
            audit, graph=(change(audit.graph[0], provider="astra"), *audit.graph[1:])
        ),
        change(audit, graph=audit.graph[:1]),
    ):
        with pytest.raises(ValueError):
            run(review=review)
    for role in ("R", "R2"):
        with pytest.raises(ValueError):
            run(change(a, role=role, decisions=("d",)))
    pin, family = src.CANDIDATES["146"]
    spare = change(a, task=change(a.task, case="146", raw_row=pin, family=family))
    with pytest.raises(ValueError):
        run(spare)
    run(spare, review=change(audit, prior_ineligible=(a.task.raw_row,)))


def test_original_to_action(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import httpx
    from agents import RunConfig, ModelSettings
    from scenesmith.agent_utils.base_stateful_agent import _invoke_routed_agent
    from scenesmith.agent_utils.intra_turn_image_filter import IntraTurnImageFilter
    from scenesmith.utils.openai import ReasoningPersistenceAsyncOpenAIClient
    from scenesmith.scene_expert import routing_dispatch as rd
    from scenesmith.scene_expert.slow_memory import repair_policy as policy

    from agents.models.openai_provider import OpenAIProvider
    from openai import AsyncOpenAI
    from hydra import compose, initialize_config_dir
    from PIL import Image
    from scenesmith.scene_expert.qwen4 import observation as v, contract
    from scenesmith.prompts.registry import PromptRegistry, PromptManager
    from scenesmith.furniture_agents.stateful_furniture_agent import (
        StatefulFurnitureAgent,
    )
    from tests.unit.test_astra_cycle_replay import _room

    roster, audit, roots = fixture()
    row = src.source(Path.cwd(), src.NAMESPACE, "108", roster[0].task.raw_row)
    with initialize_config_dir(
        version_base=None, config_dir=str(Path("configurations").resolve())
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    cfg.openai.model = contract.ALIAS
    owner = object.__new__(StatefulFurnitureAgent)
    owner.scene = _room(tmp_path / "room", 0.0)
    owner.scene.text_description = row["Description"]
    owner.cfg = cfg
    owner.prompt_registry = PromptRegistry(
        PromptManager(Path("scenesmith/prompts/data"))
    )
    owner.blender_server = owner.asset_manager = owner.context_image_path = None
    directory = tmp_path / "views"
    directory.mkdir()
    for i, name in enumerate(v.VIEWS):
        Image.new("RGB", (1536, 1536), (30 + i, 50, 80)).save(directory / f"{name}.png")
    owner.rendering_manager = SimpleNamespace(
        render_scene=lambda *args, **kwargs: directory
    )
    designer, instruction = prepare_designer(
        Path.cwd(), roster, roster[0], audit, audit.pin, roots, owner
    )
    with pytest.raises(ValueError):
        prepare_designer(Path.cwd(), roster, roster[1], audit, audit.pin, roots, owner)
    ALIAS = contract.ALIAS
    designer.model_settings = ModelSettings(
        extra_body=contract.chat_template_kwargs_from_effort("low", ALIAS)
    )
    case = "control"
    assigned = dict(
        schema=policy.SCHEMA,
        condition="base",
        base_model=ALIAS,
        base_sha256="a" * 64,
        processor_sha256="b" * 64,
        fast_sha256="c" * 64,
    )
    launch = dict(
        schema_version="scenersi.qwen4.inference.v1",
        plan_sha256="a" * 64,
        arm="base",
        job_uid="offline",
        worker_uid="offline",
        endpoint="http://offline.invalid/v1",
        repair_policy=assigned,
        q4_visit={},
        dispatch_capture=dict(
            schema_version=rd.CAPTURE_SCHEMA, cases_by_scene={"scene_000": case}
        ),
        target=dict(case_id=case),
    )
    for key in ("SCENEEXPERT_ROUTING_CAPTURE_ROOT", "SCENEEXPERT_NATURAL_VISIT_ROOT"):
        monkeypatch.setenv(key, str(tmp_path))
    (tmp_path / "policy_run_receipt.json").write_text(json.dumps(launch))
    router = SimpleNamespace(
        agent_type=SimpleNamespace(value="furniture"),
        logger=SimpleNamespace(output_dir=tmp_path / "scene_000"),
    )
    router.scene = owner.scene
    packets = []
    raw_packets = []
    actions = []
    args = dict(object_id="s", x=0.2, y=1.2, yaw=0.0)

    async def capture(ctx, arguments):
        actions.append(json.loads(arguments))
        return "offline capture only"

    move = next(t for t in designer.tools if t.name == "move_furniture_tool")
    monkeypatch.setattr(move, "on_invoke_tool", capture)

    async def respond(request):
        i = len(packets)
        assert i < 3
        packet = json.loads(request.content)
        packets.append(packet)
        raw_packets.append(request.content)
        assert len(packet["tools"]) == 13 and row["Description"] in json.dumps(
            packet["messages"], ensure_ascii=False
        ).replace("\\n", "\n").replace('\\"', '"')
        msg = dict(role="assistant", content="Done.")
        if i < 2:
            name, params = (("observe_scene", {}), ("move_furniture_tool", args))[i]
            msg.update(
                content=None,
                tool_calls=[
                    dict(
                        type="function",
                        id=f"c{i}",
                        function=dict(name=name, arguments=json.dumps(params)),
                    )
                ],
            )
        return httpx.Response(
            200,
            json=dict(
                id=f"m{i}",
                object="chat.completion",
                created=1,
                model=contract.ALIAS,
                choices=[
                    dict(
                        index=0,
                        message=msg,
                        finish_reason="tool_calls" if i < 2 else "stop",
                    )
                ],
            ),
        )

    async def invoke():
        async with AsyncOpenAI(
            api_key="offline",
            base_url="http://offline.invalid/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(
                transport=httpx.MockTransport(respond),
                trust_env=False,
                event_hooks=rd.async_dispatch_hooks(),
            ),
        ) as client:
            config = RunConfig(
                model_provider=OpenAIProvider(
                    openai_client=ReasoningPersistenceAsyncOpenAIClient(client=client),
                    use_responses=False,
                ),
                tracing_disabled=True,
                call_model_input_filter=IntraTurnImageFilter(cfg=cfg),
            )
            await _invoke_routed_agent(
                router,
                role="designer",
                event="request_initial_design",
                run_config=config,
                starting_agent=designer,
                input=instruction,
                max_turns=3,
            )

    token = v.CAPTURE.set(v.render_urls)
    before = v.version(owner.scene)
    try:
        asyncio.run(invoke())
    finally:
        v.CAPTURE.reset(token)
    assert len(packets) == 3 and actions == [args] and before == v.version(owner.scene)
    msgs = json.dumps(packets[1]["messages"])
    top, side = v.render_urls(directory)
    assert msgs.index(top) < msgs.index(side)
    # Reconstruct the canonical action fragment for an offline gate check only.
    # No native token identities are inferred from SDK JSON.
    from .test_opsd_gate import processor
    from scenesmith.scene_expert.slow_memory.opsd.intake import capture_offline

    observation = s.Observation(
        visible_ids=tuple(str(i) for i in owner.scene.objects),
        observed_version=1,
        current_version=1,
    )

    def capture_row(obs):
        return capture_offline(
            Path.cwd(),
            roster,
            roster[0],
            audit,
            audit.pin,
            roots,
            raw_packets[1],
            json.dumps(actions[0]).encode(),
            obs,
            processor(),
        )

    sample = capture_row(observation)
    with pytest.raises(ValueError):
        capture_row(change(observation, current_version=2))
    with pytest.raises(ValueError):
        s.Sample.model_validate_json(sample.wire())
    steps = sample.steps
    assert steps[0].prefix == s.digest(raw_packets[1])
    check_fields = {st.field for st in steps if st.active}
    assert check_fields == {"verb", "object_id", "x", "y", "yaw"}
    if out := os.getenv("SCENERSI_Q4_TEST_EVIDENCE"):
        (Path(out) / "intake.json").write_text(
            json.dumps(
                dict(
                    task=roster[0].task.raw_row,
                    tools=len(designer.tools),
                    fields=sorted(check_fields),
                    images=2,
                    actions=len(actions),
                    request=sample.request,
                    action_sample=sample.pin,
                    action=s.digest(json.dumps(actions).encode()),
                    synthetic=True,
                    executed=False,
                    training_rows=0,
                )
            )
        )
