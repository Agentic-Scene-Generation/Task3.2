"""Optional native repair observation. No model, memory or transaction decisions."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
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
        or set(spec) != {"schema", "constraints", "protections", "template_sha256"}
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

    def request(self, row: dict) -> None:
        if self.scope and row.get("decision_id") == self.scope["decision_id"]:
            self.requests.append(row["request_id"])

    def boundary(self, phase: str, scope: dict) -> None:
        """Keep failures local. A missing part can never form a positive record."""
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

    agent._request_design_change_impl = invoke
    agent._restore_furniture_scene_state = revert
    agent._end_furniture_design_transaction = end
    agent._repair_observed = True
