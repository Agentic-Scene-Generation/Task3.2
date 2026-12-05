"""Capture an applicable live decision after its SDK request and before native tools."""

from pathlib import Path

from scenesmith.scene_expert.group_capture import save_endpoint
from scenesmith.scene_expert.slow_memory.paired import (
    copy_scene_tree,
    digest,
    write_json,
)


def capture(
    root, directory, owner, event, request, args, kwargs, turns, max_turns, spec
):
    from scenesmith.scene_expert.slow_memory.decision_pair import workflow_owner
    from scenesmith.scene_expert.slow_memory.paired_runtime import (
        json_value,
        native_runtime_snapshot,
    )
    from scenesmith.scenebenchmark_critic.adapter import room_scene_to_case_pack
    from scenesmith.scenebenchmark_critic.intent_contract import bound_ids

    case = room_scene_to_case_pack(owner.scene, stage="furniture", metrics=[])
    if (
        len(bound_ids(spec["constraint"]["targets"], case["scene_geometry"]["objects"]))
        != 1
    ):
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
        decision_boundary="first_mutation",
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
            prefix_model_turns=turns,
        ),
    )
    return True
