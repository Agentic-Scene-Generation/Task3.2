"""Capture an applicable live decision after its SDK request and before native tools."""

import os
import sqlite3
from contextlib import closing
from copy import copy
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4

from scenesmith.scene_expert.slow_memory.candidate_pool import POST_INITIAL, REPAIR_EVENT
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
    endpoints = save_endpoint(root, directory, "pre", owner)
    if protocol == POST_INITIAL and endpoints:
        from scenesmith.scene_expert.slow_memory.paired import read_json
        from scenesmith.scene_expert.slow_memory.paired_restoration import physics_witness
        snap["source_physics"] = physics_witness(snap["state"], read_json(directory / "pre_report.json"),
                                                 read_json(directory / "pre_proof.json"))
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
    from agents import Runner, SQLiteSession
    from scenesmith.scene_expert.joint_decision import designer_tools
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
    event = REPAIR_EVENT
    # Clone the designer without rebuilding its other tool owners, TODOs or caches.
    live = owner
    owner = copy(live)
    initial_tools = list(live.designer.tools)
    if {"inspect_joint_repair", "choose_joint_repair"} & {t.name for t in initial_tools}:
        raise ValueError("joint repair tools already present before the common checkpoint")
    if "joint_action_policy" in plan:
        extras = designer_tools(live.furniture_tools, repair_capture=True)
        if len(extras) != 2:
            raise ValueError("repair request has no assigned joint policy")
        native = set(live.furniture_tools.tools)
        insert = max(i for i, tool in enumerate(initial_tools) if tool.name in native) + 1
        owner.designer = live.designer.clone(tools=initial_tools[:insert] + list(extras.values()) + initial_tools[insert:])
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
    session = live.designer_session
    inner = getattr(session, "wrapped_session", session)
    history = await inner.get_items() if inner is not None else []
    with TemporaryDirectory(prefix="rsi_repair_session_") as work:
        private = None
        if inner is not None:
            db = Path(work) / "designer.db"
            path = inner.db_path
            if path and str(path) != ":memory:":
                _backup_database(Path(path), db)
            cloned = SQLiteSession(inner.session_id, db_path=db)
            if not path or str(path) == ":memory:":
                await cloned.add_items(history)
            private = cloned
            if inner is not session:
                from scenesmith.agent_utils.turn_trimming_session import TurnTrimmingSession
                cache = Path(path).parent / f"{inner.session_id}_summaries.db"
                if cache.is_file():
                    _backup_database(cache, db.parent / cache.name)
                private = TurnTrimmingSession(cloned, live.cfg)
        owner.designer_session = private
        try:
            with scene_transport(hook), capture_wire(temporary, observer=hook):
                async with owner._reasoning_persistence_context_for_session(private):
                    await Runner.run(starting_agent=owner.designer, input=instruction,
                                     session=private, max_turns=turns,
                                     run_config=owner._create_run_config(role="designer", event=event))
        except Captured:
            after = await inner.get_items() if inner is not None else []
            if digest(history) != digest(after):
                raise ValueError("source designer session changed during checkpoint capture")
            from scenesmith.scene_expert.slow_memory.paired import read_json
            record = read_json(temporary / "decision_boundary.json")
            record.update(initial_phase="initial_design", initial_tools=[t.name for t in initial_tools],
                          repair_tools=[t.name for t in owner.designer.tools], source_history_sha256=digest(after))
            write_json(temporary / "decision_boundary.json", record)
            temporary.rename(dest)
            return
        finally:
            if inner is not None:
                cloned.close()
    raise ValueError("SDK did not prepare a repair request")


def _backup_database(source: Path, dest: Path) -> None:
    """Include committed WAL entries without ever writing to the live database."""
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as reader:
        with closing(sqlite3.connect(dest)) as writer:
            reader.backup(writer)
