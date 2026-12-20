"""Frozen D-only SceneSmith site. No scheduler, retries, fallback model or writes to memory."""

from __future__ import annotations

import math
import re
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Literal

import numpy as np

from scenesmith.scene_expert import natural_visit
from scenesmith.scene_expert.memory import experience_v2 as api
from scenesmith.scene_expert.policy_pair import AssignedCase
from scenesmith.scene_expert.qwen4 import (
    contract,
    designer_intent,
    designer_session,
    visit,
)
from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e
from scenesmith.scene_expert.slow_memory.opsd import fast_v2 as f
from scenesmith.scene_expert.slow_memory.opsd.schema import (
    Hash,
    Key,
    Nat,
    check,
    digest,
)


class Duty(f.F1):
    """A separate PI-reviewed constraint, never derived from a near predicate."""

    spans: tuple[str, ...]
    roles: tuple[str, ...]
    frame: Hash
    boundary: Hash
    remaining: tuple[str, ...]
    candidates: tuple[Hash, ...]
    rule: api.Applicability
    tolerance: Hash
    generator: Hash
    initial: Hash
    required_asset: Key

    def validate_for(self, description: str, visible: tuple[str, ...]) -> None:
        check(
            self.spans
            and all(s.strip() and s in description for s in self.spans)
            and self.roles
            and self.remaining
            and all(s.strip() for s in self.roles + self.remaining)
            and self.frame
            and self.boundary == self.rule.boundary_sha
            and self.required_asset in visible
            and len(self.candidates) >= 2
            and f.unique(self.candidates),
            "unbound obligation",
        )


class SiteBase(f.F1):
    """The outer input pin commits to this record before a model sees any request."""

    purpose: Literal["D_candidate_only"]
    assignment: Hash
    case: Key
    index: Nat
    origin: Hash
    admission: dict
    endpoint: str
    service_port: int
    instructions: str
    prompt: str
    visible: tuple[Key, ...]
    assets: dict[Key, dict]
    room: dict
    room_matrices: dict[str, list[float]] | None = None
    config: dict
    preview: dict | None = None

    def valid_ports(self) -> bool:
        """Require independent, unprivileged, loopback-only service and gateway ports."""
        match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/v1", self.endpoint)
        return (
            match is not None
            and 1024 <= int(match[1]) <= 65535
            and 1024 <= self.service_port <= 65535
            and self.service_port != int(match[1])
        )


class Site(SiteBase):
    duty: Duty


class OriginSite(SiteBase):
    duty: dict


def poses(raw: bytes) -> dict[str, f.Measured]:
    """Reconstruct all native 6-DOF poses independently of calls and tool outputs."""
    from pydrake.all import RigidTransform, RollPitchYaw

    snap = f.Snapshot.decode(raw)
    check(f.unique(snap.ids), "duplicate instance")
    table = {}
    for obj in snap.objects:
        matrix = np.asarray(obj.matrix, dtype=np.float64).reshape(4, 4)
        check(np.array_equal(matrix[3], [0.0, 0.0, 0.0, 1.0]), "homogeneous transform")
        rot = matrix[:3, :3]
        check(
            np.linalg.det(rot) > 0
            and np.allclose(
                rot.T @ rot, np.eye(3), rtol=0, atol=32 * np.finfo(float).eps
            ),
            "invalid rotation",
        )
        rpy = RollPitchYaw(RigidTransform(matrix).rotation())
        roll, pitch, yaw = map(
            math.degrees, (rpy.roll_angle(), rpy.pitch_angle(), rpy.yaw_angle())
        )
        table[obj.identity] = f.Measured(
            asset_id=obj.asset,
            x=float(matrix[0, 3]),
            y=float(matrix[1, 3]),
            z=float(matrix[2, 3]),
            roll=roll,
            pitch=pitch,
            yaw=yaw,
        )
    return table


def validate_site(plan: e.ColdPlan, description: str, data: bytes) -> Site:
    """Check the already-approved allocation again before constructing any runtime."""
    check(
        plan.inputs == digest(data)
        and plan.assignment.role == "D"
        and plan.channel == "base",
        "foreign inputs",
    )
    payload = f._read_json(data)
    raw = payload["visit"].encode()
    origin = plan.schema_id == "scenersi.f2.cold.3"
    check(
        set(payload)
        == (
            {
                "site",
                "visit",
                "policy",
                "geometry",
                "roster",
                "menus",
                "origin_review",
                "seed",
            }
            if origin
            else {"site", "visit", "policy"}
        )
        and digest(raw) == plan.visit,
        "visit bytes",
    )
    spec = f._read_json(raw)
    policy = payload["policy"]
    visit.validate_binding(spec, policy)
    site = (OriginSite if origin else Site).model_validate_json(
        e._wire(payload["site"])
    )
    target = spec["target"]
    task = plan.assignment.task
    check(
        site.assignment == plan.assignment.pin == spec["assignment_id"]
        and spec["attempt_id"] == plan.job.run
        and spec["arm_order"] == ["base"]
        and site.purpose == spec["f2_use"]
        and spec["training_authorized"] is False
        and spec["purpose"] == "natural_first_visit"
        and spec["fast_condition"] == "cold_empty"
        and not spec.get("prior_assignment")
        and site.case == task.case == target["case_id"]
        and target["raw_row_sha256"] == task.raw_row
        and target["namespace"] == task.namespace
        and target["family"] == task.family
        and target["geometry_source"] == "fresh_text"
        and site.origin
        == digest(description.encode())
        == plan.prompt
        == target["prompt_sha256"]
        and site.room["text_description"] == description
        and description in site.prompt
        and natural_visit.row_sha256(policy)
        == plan.policy
        == spec["policy_content_sha256"]
        and not policy.get("adapter_model")
        and not policy.get("adapter_sha256")
        and not policy.get("adapter_scale")
        and site.admission == {"records": {"success": [], "failure": []}}
        and site.valid_ports()
        and site.visible
        and not set(site.visible).intersection({"wall", "floor"})
        and f.unique(site.visible)
        and set(site.visible) == set(site.assets)
        and all(row["object_id"] == k for k, row in site.assets.items()),
        "foreign or impure D site",
    )
    if not origin:
        site.duty.validate_for(description, site.visible)
    return site


def catalog(objects: list[Any], visible: tuple[str, ...]) -> Callable[[Any], str]:
    """One-to-one mapping of resolved geometry paths to visible native asset IDs."""
    check(
        len(objects) == len(visible)
        and f.unique(visible)
        and {str(o.object_id) for o in objects} == set(visible),
        "hidden asset",
    )

    def key(o: Any) -> Path:
        check(o.geometry_path is not None, "missing geometry")
        path = Path(o.geometry_path).resolve(strict=True)
        check(path.is_file(), "invalid geometry")
        return path

    paths = MappingProxyType({key(obj): str(obj.object_id) for obj in objects})
    check(len(paths) == len(visible), "ambiguous asset")

    def resolve(obj: Any) -> str:
        # Structural geometry belongs to the frozen shell, not the furniture catalog.
        if getattr(obj.object_type, "value", None) in ("wall", "floor"):
            return obj.object_type.value
        path = key(obj)
        check(path in paths, "hidden asset")
        source = next(a for a in objects if str(a.object_id) == paths[path])
        check(
            all(
                tuple(getattr(source, k)) == tuple(getattr(obj, k))
                for k in ("bbox_min", "bbox_max")
            )
            and source.sdf_path == obj.sdf_path
            and source.scale_factor == obj.scale_factor,
            "instance/catalog mismatch",
        )
        return paths[path]

    return resolve


def asset_rows(assets: list[Any]) -> tuple[dict, ...]:
    """Rebuild exactly the public list DTO from native assets, without calling a tool."""
    from dataclasses import asdict

    from scenesmith.agent_utils.response_datatypes import AssetInfo

    return tuple(asdict(AssetInfo.from_scene_object(obj)) for obj in assets)


class Provider:
    """Live dependencies stay inside the assigned room. Reader inputs never include proposals."""

    poses = staticmethod(poses)

    def __init__(
        self,
        plan: e.ColdPlan,
        site: Site,
        scene: Any,
        tools: list,
        assets: list,
        readers: dict,
        *,
        transport: Any = None,
        close: Callable | None = None,
    ):
        check(
            transport is None or type(transport).__name__ == "MockTransport",
            "unexpected transport",
        )
        self.plan, self.site, self.scene = plan, site, scene
        self.case = AssignedCase(site.index, scene.text_description)
        self.admission = site.admission
        self.endpoint = site.endpoint
        self.tools = tuple(tools)
        self._transport = transport
        self.close = close or (lambda: None)
        names = tuple(t.name for t in tools)
        check(
            f.unique(names)
            and {f.ADD, "observe_scene", "list_available_assets"} <= set(names)
            and (
                (isinstance(site, OriginSite) and not readers)
                or (set(readers) == set(plan.readers) and len(readers) == 2)
            )
            and digest(scene.text_description.encode()) == plan.prompt,
            "site bindings",
        )
        self.readers = MappingProxyType(dict(readers))
        self.required_asset = (
            site.duty["required_asset"]
            if isinstance(site, OriginSite)
            else site.duty.required_asset
        )
        self.inventory = asset_rows(assets)
        check(
            tuple(row["id"] for row in self.inventory) == site.visible, "catalog order"
        )
        self.asset = catalog(assets, site.visible)
        self.start = e.Snapshot.read(scene, 0, self.asset)
        if isinstance(site, Site):
            check(self.start.pin == site.duty.initial, "foreign initial scene")
        intent = designer_intent.freeze_sdk_turn(
            designer_session.initial_messages(
                site.instructions, [{"role": "user", "content": site.prompt}]
            ),
            tools,
        )
        check(
            intent.messages_sha256 == plan.rendered
            and intent.tools_sha256 == plan.tools,
            "unfrozen designer",
        )
        self.opened = False
        self.delivered = False

    @asynccontextmanager
    async def designer(
        self, description: str, hooks: dict
    ) -> AsyncIterator[tuple[Any, dict]]:
        """Use the given HTTP hooks on the sole SDK client, with transport retries disabled."""
        import httpx
        from agents import Agent, ModelSettings, OpenAIChatCompletionsModel, RunConfig
        from openai import AsyncOpenAI

        check(
            not self.opened
            and description == self.case.prompt
            and e.Snapshot.read(self.scene, 0, self.asset) == self.start,
            "designer drift",
        )
        if getattr(getattr(self, "plan", None), "kind", None) == "f1_d_recover":
            from control.d_resume import ReplayTransport
            check(isinstance(self._transport, ReplayTransport) and hooks.get("response"),
                  "missing recovery transport or native receipt")
            hooks = {**hooks, "response": [*hooks["response"], self._transport.gate.confirm]}
        self.opened = True
        async with httpx.AsyncClient(
            event_hooks=hooks, trust_env=False, transport=self._transport
        ) as http:
            client = AsyncOpenAI(
                base_url=self.endpoint,
                api_key="local-only",
                http_client=http,
                max_retries=0,
            )
            model = OpenAIChatCompletionsModel(contract.ALIAS, client)
            config = RunConfig(
                model=contract.ALIAS,
                model_provider=SimpleNamespace(get_model=lambda n: model),
                tracing_disabled=True,
            )
            settings = ModelSettings(
                extra_body=designer_intent.chat_template_kwargs_from_effort(
                    designer_intent.effort("furniture", "designer"), contract.ALIAS
                )
            )
            agent = Agent(
                name="Designer",
                instructions=self.site.instructions,
                model=contract.ALIAS,
                tools=list(self.tools),
                model_settings=settings,
            )
            yield (
                config,
                {
                    "starting_agent": agent,
                    "input": self.site.prompt,
                    "max_turns": self.plan.budget.calls,
                },
            )

    def observe(
        self, snap: f.Snapshot, live: dict, index: int, *, request: bytes, listed: bool
    ) -> f.Observation:
        """Bind only current public evidence, never apply a pre-action plan to a changed room."""
        p, d = self.plan, self.site.duty
        check(
            snap.state == live["scene_sha256"]
            and tuple(v["view"] for v in live["views"]) == e.vision.VIEWS,
            "foreign views",
        )
        reg = f.Registry(
            protocol=f.VERSION,
            version=snap.version,
            status="success",
            available_assets=self.site.visible if listed else (),
        )
        images = tuple(v["sha256"] for v in live["views"])
        pin = f.view_pin(snap.ids, snap.state, snap.version, reg.pin, images, snap.pin)
        initial = snap.pin == getattr(self, "decision_start", d.initial)
        w = api.WitnessPlan.from_verified(
            list(d.candidates) if initial else [],
            generator_sha=d.generator,
            tolerance_sha=d.tolerance,
            obligation_sha=d.pin,
        )
        views = tuple(
            api.View(
                view=name, image_sha=img, state_sha=pin, scene_version=snap.version
            )
            for name, img in zip(("top", "side"), images, strict=True)
        )
        pre = api.Pre(
            schema=f.VERSION,
            role="furniture.designer",
            stage="furniture",
            phase="request_initial_design",
            prompt_sha=p.prompt,
            tools_sha=p.tools,
            template_sha=contract.TEMPLATE_SHA,
            policy_sha=p.policy,
            observation_sha=snap.state,
            history_sha=digest(request),
            images=images,
            scene_version=snap.version,
            assets_sha=reg.pin,
            instances_sha=pin,
            candidates_sha=digest(b""),
            budget_sha=p.budget.pin,
            opportunity=index,
            obligation_sha=d.pin,
            witnesses_sha=digest(w.encode()),
            kind=d.rule.kind,
            duty_sha=d.pin,
            context=api.PublicContext(
                views=views, applicability=d.rule if initial else None
            ),
        )
        return f.Observation(
            pre=pre,
            geometry=snap.pin,
            instances=snap.ids,
            current=snap.version,
            pending=initial,
            required_observation=not listed,
            program_equivalent=False,
            witnesses=w,
            registry=reg,
        )

    async def deliver(self, transition: Callable) -> None:
        """All mutations through the terminal Designer callback are journalled by ColdCapture."""
        check(self.opened and not self.delivered, "unbound delivery")
        self.delivered = True
        # The driver has already observed every wrapped tool. A changed live scene
        # without an event must fail, including during handoff.
        transition.__self__.snapshot()


def room_frame(scene: Any) -> dict:
    """Keep the binary64 rigid matrices as well as SceneSmith's quaternion serialization."""
    return {
        "room": scene.to_state_dict(),
        "matrices": {
            str(o.object_id): o.transform.GetAsMatrix4().reshape(-1).tolist()
            for o in scene.objects.values()
        },
    }


def restore_room(room: dict, root: Path, matrices: dict | None = None) -> Any:
    """Restore the original matrix without a quaternion round trip when an exact frame is present."""
    from pydrake.all import RigidTransform

    from scenesmith.agent_utils.room import RoomScene

    scene = RoomScene(room_geometry=None, scene_dir=root)
    scene.restore_from_state_dict(room)
    if matrices is not None:
        check(set(matrices) == set(scene.objects), "incomplete native matrices")
        for name, values in matrices.items():
            matrix = np.asarray(values, dtype=float).reshape(4, 4)
            check(
                np.isfinite(matrix).all()
                and np.array_equal(matrix[3], [0.0, 0.0, 0.0, 1.0]),
                "invalid native matrix",
            )
            scene.objects[name].transform = RigidTransform(matrix)
        check(
            e._wire(room_frame(scene)) == e._wire({"room": room, "matrices": matrices}),
            "matrix/RoomScene mismatch",
        )
    return scene


def restore(site: Site, root: Path) -> tuple[Any, list]:
    """Recreate detached native objects, never open a previous session or a memory store."""
    from scenesmith.agent_utils.room import SceneObject

    scene = restore_room(site.room, root, site.room_matrices)
    assets = [
        SceneObject.from_dict(site.assets[k], scene_dir=root) for k in site.visible
    ]
    check(
        scene.room_geometry is not None
        and len(scene.objects) == len(site.room["objects"])
        and set(scene.objects) == set(site.room["objects"]),
        "invalid room",
    )
    resolve = catalog(assets, site.visible)
    check(
        isinstance(site, OriginSite)
        or e.Snapshot.read(scene, 0, resolve).pin == site.duty.initial,
        "initial state drift",
    )
    return scene, assets


def _reader(root: Path, pin: str, site: Site) -> Callable:
    """Only exact reader modules from the independently signed, read-only release."""
    path = root / "control" / "readers" / (pin + ".py")
    return prepared_reader(root / "private", site, pin, e._pinned(path, pin))


def prepared_reader(assets: Path, site: Site, pin: str, source: bytes) -> Callable:
    """Load exact prepare-generated bytes or an authenticated release reader."""
    from types import ModuleType

    check(digest(source) == pin, "changed reader")
    module = ModuleType("reader_" + pin)
    exec(compile(source, pin + ".py", "exec"), module.__dict__)  # noqa: S102

    facts = module.SPEC
    duty = site.duty
    check(
        digest(e._wire(facts)) == duty.generator
        and facts["initial"] == duty.initial
        and tuple(sorted(facts["options"])) == duty.candidates
        and facts["obligation"]
        == duty.model_dump(
            mode="json", exclude={"initial", "generator", "tolerance", "candidates"}
        )
        and digest(e._wire(facts["geometry"]["limits"])) == duty.tolerance,
        "reader bound to different obligation",
    )
    for name, expected in facts["assets"].items():
        file = assets / name
        check(
            file.is_relative_to(assets)
            and file.resolve() == file
            and file.is_file()
            and digest(file.read_bytes()) == expected,
            "changed reader asset",
        )

    if hasattr(module, "MEASURED"):
        from control import d_geometry

        pins = dict(facts["assets"])
        measured, record = d_geometry.measure(
            assets,
            site.model_dump(mode="json"),
            pins,
            facts["geometry"]["limits"]["uncertainty_m"],
        )
        check(
            pins == facts["assets"]
            and record == facts["measured"]
            and measured == facts["boxes"],
            "rebuilt mesh drift",
        )
        module.MEASURED = measured

    def read(raw: bytes, phase: str) -> f.Reading | None:
        result = module.read(raw, phase)
        if result is None:
            return None
        return f.Reading(reader=pin, **result)

    if hasattr(module, "dispositions"):
        read.dispositions = module.dispositions
    return read


def load_readers(root: Path, site: Site, pins: tuple[str, ...]) -> dict:
    """Recheck both content pins, frozen duty and referenced files before service startup."""
    check(len(pins) == 2 and f.unique(pins), "reader pair")
    return {k: _reader(root, k, site) for k in pins}


def open_visit(private: Path, description: str, data: bytes, *, recover: bool = False) -> Provider:
    """Load a previously verified, claimed allocation from the D-only release tree."""
    import os
    import time

    root = private.parents[3]
    ctrl = root / "control"
    check(
        root == Path.cwd().resolve() == Path(os.environ["RELEASE_TREE"])
        and private.resolve() == private,
        "foreign root",
    )
    plan_type, grant_type = (
        (e.RecoveryPlan, e.RecoveryGrant) if recover else (e.ColdPlan, e.ColdGrant)
    )
    plan = plan_type.decode(e._pinned(ctrl / "PLAN.json", os.environ["PI_PLAN_SHA"]))
    grant = grant_type.decode(
        e._pinned(ctrl / "APPROVAL.json", os.environ["PI_APPROVAL_SHA"])
    )
    allocation = e.Allocation.decode(
        e._pinned(ctrl / "ALLOCATION.json", os.environ["PI_ALLOCATION_SHA"])
    )
    grant.verify((root.parent / "pi_f2_ed25519.pub").read_bytes())
    job = e.Job(
        run=private.parent.name,
        job=os.environ["ACP_JOB_UID"],
        worker=os.environ["ACP_WORKER_UID"],
    )
    e.cold_gate(plan, grant, allocation, job, time.time_ns())
    check(
        private == root / "outputs" / "scenersi" / job.run / "private"
        and (root.parent / "opsd_ledger" / "cold" / job.run / "intent").read_bytes()
        == plan.pin.encode()
        and Path(__file__).resolve() == ctrl / "d_provider.py"
        and not any(private.iterdir()),
        "missing or consumed claim",
    )
    e._pinned(ctrl / "d_provider.py", plan.provider)
    site = validate_site(plan, description, data)
    scene, assets = restore(site, root / "private")
    readers = (
        {} if isinstance(site, OriginSite) else load_readers(root, site, plan.readers)
    )
    from omegaconf import OmegaConf

    from scenesmith.furniture_agents.stateful_furniture_agent import (
        StatefulFurnitureAgent,
    )
    from scenesmith.utils.logging import ConsoleLogger

    actor = StatefulFurnitureAgent(
        cfg=OmegaConf.create(site.config), logger=ConsoleLogger(private / "native")
    )
    try:
        actor.scene = scene
        actor._configure_furniture_safety_for_scene(description)
        actor._synchronize_task_required_counts()
        manager = actor.asset_manager
        check(not manager.list_available_assets(), "residual catalog")
        for obj in assets:
            manager.registry.register(obj)
        tools = actor._create_designer_tools()
        return Provider(
            plan,
            site,
            scene,
            tools,
            manager.list_available_assets(),
            readers,
            close=actor.cleanup,
        )
    except BaseException:
        actor.cleanup()
        raise
