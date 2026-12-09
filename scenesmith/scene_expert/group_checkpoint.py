"""Capture an applicable live decision after its SDK request and before native tools."""

import os
from pathlib import Path
from uuid import uuid4

POST_INITIAL = "post_initial_design_safety.v1"
REPAIR_PROMPT = ("Inspect this completed furniture layout against the original requirements. "
                 "Use the available repair options and preserve the existing valid layout.")

from scenesmith.scene_expert.group_capture import save_endpoint
from scenesmith.scene_expert.slow_memory.paired import (
    copy_scene_tree,
    digest,
    write_json,
)


def capture(
    root, directory, owner, event, request, args, kwargs, turns, max_turns, spec, *, protocol="first_mutation", budget=None
):
    from scenesmith.scene_expert.slow_memory.decision_pair import workflow_owner
    from scenesmith.scene_expert.slow_memory.paired_runtime import (
        json_value,
        native_runtime_snapshot,
    )
    from scenesmith.scenebenchmark_critic.adapter import room_scene_to_case_pack
    from scenesmith.scenebenchmark_critic.intent_contract import bound_ids

    if protocol == "first_mutation":
        case = room_scene_to_case_pack(owner.scene, stage="furniture", metrics=[])
        if len(bound_ids(spec["constraint"]["targets"], case["scene_geometry"]["objects"])) != 1:
            return False
    inputs = kwargs.get("input", args[1] if len(args) > 1 else None)
    system = kwargs.get("system_instructions", args[0] if args else None)
    if not isinstance(inputs, list) or not request or turns >= max_turns:
        return False
    directory.mkdir()
    scene_dir = Path(owner.scene.scene_dir).resolve()
    scene_root = scene_dir.parent if scene_dir.name.startswith("room_") else scene_dir
    snap = native_runtime_snapshot(owner, inputs, scene_dir, scene_root)
    snap.update(
        system=json_value(system),
        group_designer_event=event,
        decision_boundary=protocol,
        prefix_model_turns=turns,
        remaining_max_turns=max_turns - turns,
        workflow_todos=json_value(workflow_owner(owner.designer.tools)._designer_todos),
    )
    snap["files"] = copy_scene_tree(scene_root, directory / "input_scene")
    save_endpoint(root, directory, "pre", owner)
    write_json(directory / "snapshot.json", snap)
    write_json(directory / "A/first_request.json", request)
    write_json(
        directory / "decision_boundary.json",
        dict(
            wire_request_sha256=digest(request),
            sdk_input_sha256=digest(snap["input"]),
            event=event,
            protocol=protocol,
            decision_budget_sha256=digest(budget),
            prefix_model_turns=turns,
        ),
    )
    return True


async def capture_post_initial(owner) -> None:
    """Seal the first safety-returned layout and the SDK-prepared change request before dispatch."""
    from agents import Runner
    from scenesmith.scene_expert.group_capture import reference
    from scenesmith.scene_expert.group_scene import scene_transport
    from scenesmith.scene_expert.group_trial import decision_budget
    from scenesmith.scene_expert.slow_memory.paired import read_json
    from scenesmith.scene_expert.slow_memory.paired_wire import capture_wire

    out = Path(os.environ["SCENEEXPERT_GROUP_OUTPUT"]).resolve()
    root = Path(os.environ["PROJECT_ROOT"]).resolve()
    plan = read_json(out / "plan.json")
    if plan.get("checkpoint_protocol") != POST_INITIAL or plan["kind"] != "checkpoint":
        return
    dest = out / "decision_checkpoint"
    if dest.is_dir():
        return
    if reference(root, out / "plan.json")["sha256"] != read_json(out / "launch.json")["plan_sha256"]:
        raise ValueError("post-initial checkpoint plan changed")
    budget = decision_budget(plan)
    temporary = out / ("checkpoint_preparing_" + uuid4().hex)
    event = "request_design_change"
    instruction = owner._prepare_design_change_instruction(REPAIR_PROMPT)
    turns = owner.cfg.agents.designer_agent.max_turns

    class Captured(BaseException):
        pass

    class Boundary:
        def prepare(self, args, kwargs):
            self.args, self.kwargs = args, kwargs

        def observe_request(self, body):
            # The transport receives the complete serialized request next.
            return None

        def reply(self, body):
            if not capture(root, temporary, owner, event, body, self.args, self.kwargs,
                           0, turns, plan["spec"], protocol=POST_INITIAL, budget=budget):
                raise ValueError("incomplete post-initial repair input")
            raise Captured()

        async def observe_response(self, *args):
            raise ValueError("capture-only repair unexpectedly produced a response")

        def fail(self, *args):
            raise ValueError("streamed capture-only repair unsupported")

    hook = Boundary()
    try:
        with scene_transport(hook), capture_wire(temporary, observer=hook):
            async with owner._reasoning_persistence_context_for_session(owner.designer_session):
                await Runner.run(starting_agent=owner.designer, input=instruction,
                                 session=owner.designer_session, max_turns=turns,
                                 run_config=owner._create_run_config(role="designer", event=event))
    except Captured:
        temporary.rename(dest)
        return
    raise ValueError("SDK did not prepare a repair request")
