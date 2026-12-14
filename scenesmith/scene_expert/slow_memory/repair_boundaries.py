"""Optional native repair observation. No model, memory or transaction decisions."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from . import repair_index as idx
from functools import wraps
from pathlib import Path
from typing import Any

from scenesmith.scene_expert.routing_dispatch import REPAIR_OBSERVER
from .repair_policy import target
from .visit_receipts import identity

LOG = logging.getLogger(__name__)
SCHEMA = "sceneexpert.repair_boundaries.v1"


def check_spec(spec: dict) -> None:
    """A separate plan must name every measured predicate before seeing the run."""
    if (
        not isinstance(spec, dict)
        or set(spec)
        - ({"semantics", "prompt_sha256"} if "semantics" in spec else set())
        != {"schema", "constraints", "protections", "template_sha256"}
        or spec["schema"] != SCHEMA
        or not re.fullmatch("[a-f0-9]{64}", spec["template_sha256"])
        or not isinstance(spec["constraints"], dict)
        or not spec["constraints"]
        or not set(spec["constraints"].values()) <= {"furniture", "opening"}
        or not isinstance(spec["protections"], list)
        or not spec["protections"]
        or len(set(spec["protections"])) != len(spec["protections"])
        or not all(
            isinstance(k, str) and k.strip()
            for k in [*spec["constraints"], *spec["protections"]]
        )
    ):
        raise ValueError("invalid repair observation contract")

    if "semantics" in spec:
        idx.validate_semantics(spec)


def seal_contract(prompt: str, contract: dict) -> None:
    """Record the first compiler result, including misses, before stage actions."""
    try:
        root = Path(os.environ["SCENEEXPERT_NATURAL_VISIT_ROOT"])
        launch = json.loads((root / "policy_run_receipt.json").read_bytes())
        spec = launch.get("repair_observation", {})
        if "semantics" not in spec:
            return
        idx.validate_semantics(spec, prompt)
        if any("grounding" in rule for rule in spec["semantics"].values()):
            idx.preflight_semantics(spec, prompt)
        path = (
            root / "repair_boundaries" / launch["target"]["case_id"] / "semantics.json"
        )
        idx.record(
            path,
            dict(
                **identity(launch),
                contract=contract,
                contract_sha256=idx._digest(contract),
                bindings=idx.bind(spec, contract),
                observed_ns=time.time_ns(),
            ),
        )
    except Exception as exc:
        LOG.warning("Semantic observation unavailable (%s)", type(exc).__name__)


def asset_hashes(room: Path, state: dict) -> dict:
    """Bind native mesh/SDF references without copying assets or changing coordinates."""
    paths = {
        item.get(field)
        for item in [state["room_geometry"] or {}, *state["objects"].values()]
        for field in ("geometry_path", "sdf_path")
        if item.get(field)
    }
    hashes = {}
    for name in sorted(paths):
        with (room / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


class _Observation:
    def __init__(self, agent: Any, run: Path, launch: dict):
        self.agent = agent
        self.run = run
        self.launch = launch
        self.scope = None
        self.requests = []
        self.steps = []
        self.rollbacks = 0
        self.invalid = False
        self.spec = launch["repair_observation"]
        self.indexed = "semantics" in self.spec
        self.directory = run / "repair_boundaries" / launch["target"]["case_id"]
        self.previous = None
        self.active = set()
        self.done = []
        self.overlap = False
        self.initial = False

    def tool(self, cid: str, begin: bool) -> None:
        """Only use a cut after all prior parallel tool results have returned."""
        if begin:
            if self.active:
                self.overlap = True
            self.active.add(cid)
        else:
            self.active.discard(cid)
            self.done.append(cid)

    def observe(self, name: str, frame: dict, **fields: Any) -> None:
        idx.record(
            self.directory / (name + ".json"),
            dict(
                **identity(self.launch),
                **self.scope,
                **fields,
                observed_ns=time.time_ns(),
                visible=idx.candidates(self.spec, frame["state"]),
            ),
        )

    def cut(self, name: str, frame: dict) -> None:
        patch = idx.delta(self.previous, frame)
        self.observe(
            self.scope["decision_id"] + "." + name + ".cut",
            frame,
            ordinal=len(self.requests),
            patch=patch,
            completed=self.done,
            overlap=self.overlap or bool(self.active),
        )
        self.previous = frame
        self.done = []
        self.overlap = False

    def request(self, row: dict, body: bytes = b"") -> None:
        if (
            self.invalid
            or not self.scope
            or row.get("decision_id") != self.scope["decision_id"]
        ):
            return
        try:
            rid = row["request_id"]
            if self.indexed:
                scene = self.agent.scene
                frame = idx.snapshot(scene, Path(scene.scene_dir))
                if not self.initial:
                    self.cut(rid, frame)
                raw = getattr(scene, "scene_expert_accepted_memory_bundle", None)
                from .repair_event import text_parts

                messages = json.loads(body)["messages"]
                parts = text_parts(messages)
                new = (
                    text_parts(messages[-1:])
                    if messages and messages[-1]["role"] == "user"
                    else []
                )
                seen = []
                if raw:
                    from scenesmith.scene_expert.schemas import MemoryInjectionBundle

                    for item in MemoryInjectionBundle.model_validate(
                        raw
                    ).accepted_items:
                        seen.append(
                            dict(
                                memory_type=item.source.memory_type,
                                memory_id=item.source.memory_id,
                                content_hash=item.source.content_hash,
                                text_sha256=idx._digest(item.text),
                                copies=sum(t.count(item.text) for t in parts),
                                current_copies=sum(t.count(item.text) for t in new),
                            )
                        )
                self.observe(
                    rid + ".exposure",
                    frame,
                    request_id=rid,
                    request_sha256=row["request_sha256"],
                    items=seen,
                )
            self.requests.append(rid)
        except Exception as exc:
            self.invalid = True
            LOG.warning("Incomplete request observation (%s)", type(exc).__name__)

    def boundary(self, phase: str, scope: dict) -> None:
        """Keep failures local. A missing part can never form a positive record."""
        if (
            self.initial
            and scope.get("role") == "designer"
            and scope.get("event") == "request_initial_design"
        ):
            try:
                self.scope = scope.copy()
                scene = self.agent.scene
                self.observe(
                    scope["decision_id"] + "." + phase + ".initial",
                    idx.snapshot(scene, Path(scene.scene_dir)),
                    phase=phase,
                )
            except Exception as exc:
                self.invalid = True
                LOG.warning("Incomplete initial observation (%s)", type(exc).__name__)
            return
        if self.invalid or not target(
            scope.get("stage"), scope.get("role"), scope.get("event")
        ):
            return
        try:
            if self.scope is None:
                self.scope = scope.copy()
            case = self.launch["target"]["case_id"]
            if (
                case != scope["case_id"]
                or scope != self.scope
                or self.steps + [phase]
                != ["before", "runner", "adopted"][: len(self.steps) + 1]
            ):
                raise ValueError("ambiguous repair scope")
            scene = self.agent.scene
            room = Path(scene.scene_dir).resolve()
            relative = room.relative_to(
                (self.run / self.launch["native_scene"]).resolve()
            )
            state = scene.to_state_dict()
            record = dict(
                schema=SCHEMA,
                **identity(self.launch),
                **scope,
                phase=phase,
                room=relative.as_posix(),
                room_id=scene.room_id,
                room_type=scene.room_type,
                state=state,
                assets=asset_hashes(room, state),
                requests=self.requests,
                rollbacks=self.rollbacks,
            )
            if self.indexed:
                frame = json.loads(
                    json.dumps(
                        dict(state=state, assets=record["assets"]), allow_nan=False
                    )
                )
                record.update(
                    visible=idx.candidates(self.spec, state), observed_ns=time.time_ns()
                )
                if phase == "before":
                    self.previous = frame
                if phase == "runner":
                    self.cut("end", frame)
            if phase == "before":
                ctx = getattr(self.agent, "_slow_memory_decision_contexts", {}).get(
                    (scope["role"], scope["event"]), {}
                )
                record["delivery"] = ctx.get("memory_delivery")
                raw = getattr(scene, "scene_expert_accepted_memory_bundle", None)
                if raw:
                    from scenesmith.scene_expert.schemas import MemoryInjectionBundle

                    bundle = MemoryInjectionBundle.model_validate(raw)
                    record["accepted"] = [
                        dict(
                            memory_type=item.source.memory_type,
                            memory_id=item.source.memory_id,
                            content_hash=item.source.content_hash,
                            text=item.text,
                        )
                        for item in bundle.accepted_items
                        if bundle.stage == scope["stage"]
                    ]
            data = json.dumps(record, ensure_ascii=False, allow_nan=False).encode()
            path = (
                self.run
                / "repair_boundaries"
                / case
                / f"{scope['decision_id']}.{phase}.json"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
            self.steps.append(phase)
        except Exception as exc:
            self.invalid = True
            LOG.warning(
                "Incomplete repair observation at %s (%s)", phase, type(exc).__name__
            )


def install(agent: Any) -> None:
    """Wrap a single furniture instance only for a signed, observation-enabled visit."""
    root = os.getenv("SCENEEXPERT_NATURAL_VISIT_ROOT")
    if not root:
        return
    try:
        run = Path(root).resolve()
        launch = json.loads((run / "policy_run_receipt.json").read_bytes())
        if "repair_observation" not in launch or getattr(
            agent, "_repair_observed", False
        ):
            return
        check_spec(launch["repair_observation"])
        if run != Path(os.environ["SCENEEXPERT_ROUTING_CAPTURE_ROOT"]).resolve():
            raise ValueError("mismatched visit roots")
        request = agent._request_design_change_impl
        finish = agent._end_furniture_design_transaction
        restore = agent._restore_furniture_scene_state
    except Exception as exc:
        LOG.warning("Repair observation unavailable (%s)", type(exc).__name__)
        return

    @wraps(request)
    async def invoke(*args: Any, **kwargs: Any) -> Any:
        observer = _Observation(agent, run, launch)
        token = REPAIR_OBSERVER.set(observer)
        try:
            return await request(*args, **kwargs)
        finally:
            REPAIR_OBSERVER.reset(token)

    @wraps(restore)
    def revert(*args: Any, **kwargs: Any) -> Any:
        result = restore(*args, **kwargs)
        active = REPAIR_OBSERVER.get()
        if active is not None and active.agent is agent:
            active.rollbacks += 1
        return result

    @wraps(finish)
    def end(*args: Any, **kwargs: Any) -> Any:
        result = finish(*args, **kwargs)
        active = REPAIR_OBSERVER.get()
        if active is not None and active.agent is agent and active.scope:
            active.boundary("adopted", active.scope)
        return result

    if "semantics" in launch["repair_observation"] and hasattr(
        agent, "_request_initial_design_impl"
    ):
        initial = agent._request_initial_design_impl

        @wraps(initial)
        async def observe_initial(*args: Any, **kwargs: Any) -> Any:
            observer = _Observation(agent, run, launch)
            observer.initial = True
            token = REPAIR_OBSERVER.set(observer)
            try:
                return await initial(*args, **kwargs)
            finally:
                REPAIR_OBSERVER.reset(token)

        agent._request_initial_design_impl = observe_initial
    agent._request_design_change_impl = invoke
    agent._restore_furniture_scene_state = revert
    agent._end_furniture_design_transaction = end
    agent._repair_observed = True
