"""Opt-in evidence capture around a native furniture Designer SDK invocation."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

from scenesmith.scene_expert.slow_memory.paired import digest, write_json
from scenesmith.scenebenchmark_critic.core.surround import RULE


def reference(root: Path, path: Path) -> dict:
    return {
        "path": path.resolve().relative_to(root).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def save_endpoint(root: Path, directory: Path, side: str, owner) -> dict:
    from scenesmith.scene_expert.slow_memory.paired_runtime import json_value
    from scenesmith.scene_expert.slow_memory.paired_scoring import score_raw_candidate

    raw = json_value(owner.scene.to_state_dict())
    report, proof = score_raw_candidate(owner.scene, owner.cfg)
    if digest(raw) != proof["raw_state_sha256"]:
        raise ValueError("group window crossed a native state change")
    refs = {}
    for name, data in (("state", raw), ("report", report), ("proof", proof)):
        path = directory / f"{side}_{name}.json"
        write_json(path, data)
        refs[name] = reference(root, path)
    return refs


async def capture_designer(invoke, owner, *, role: str, event: str, **kwargs):
    """Capture real requests, model outputs, mutations and both native states."""
    from scenesmith.agent_utils.stage_working_memory import _extract_agent_result_trace
    from scenesmith.scene_expert.slow_memory.paired_wire import capture_wire

    root = Path(os.environ["PROJECT_ROOT"]).resolve()
    output = Path(os.environ["SCENEEXPERT_GROUP_OUTPUT"]).resolve()
    config = json.loads((output / "plan.json").read_bytes())
    launch = json.loads((output / "launch.json").read_bytes())
    if reference(root, output / "plan.json")["sha256"] != launch["plan_sha256"]:
        raise ValueError("group capture plan differs from Worker launch")
    directory = output / "windows" / uuid4().hex
    directory.mkdir(parents=True)
    before = save_endpoint(root, directory, "before", owner)
    started = monotonic()

    class Requests:
        count = 0

        last = None
        turns = 0
        disabled = False

        def fail(self, reason):
            raise ValueError(
                "group capture requires unstreamed native evidence: " + str(reason)
            )

        async def observe_response(self, response, args, model_kwargs):
            from scenesmith.scene_expert.slow_memory.decision_scope import DESIGN_TOOLS
            from scenesmith.scene_expert.group_checkpoint import capture

            dest = output / "decision_checkpoint"
            if (
                config.get("capture_checkpoint")
                and config.get("checkpoint_protocol", "first_mutation") == "first_mutation"
                and not dest.exists()
                and any(
                    item.type == "function_call" and item.name in DESIGN_TOOLS
                    for item in response.output
                )
            ):
                capture(
                    root,
                    dest,
                    owner,
                    event,
                    self.last,
                    args,
                    model_kwargs,
                    self.turns,
                    kwargs["max_turns"],
                    config["spec"],
                )
            self.turns += 1

        def observe_request(self, body):
            self.last = body
            write_json(directory / f"request_{self.count:04}.json", body)
            self.count += 1
            return self.count - 1

        async def observe_http_response(self, response):
            if config["spec"].get("use_mode") == "477_mesh.v1":
                from scenesmith.scene_expert.group_accounting import record_response

                await record_response(response, directory)

    if config["spec"].get("use_mode") == "477_mesh.v1":
        from scenesmith.scene_expert.group_accounting import journal_agent

        kwargs["starting_agent"] = journal_agent(
            kwargs["starting_agent"], owner, directory
        )
    requests = Requests()
    try:
        with capture_wire(directory, observer=requests):
            result, decision_id = await invoke(owner, role=role, event=event, **kwargs)
    except BaseException as exc:
        write_json(
            directory / "failure.json",
            dict(
                error_type=type(exc).__name__,
                elapsed_sec=monotonic() - started,
                requests=requests.count,
            ),
        )
        raise
    after = save_endpoint(root, directory, "after", owner)
    states = {
        s: json.loads((directory / f"{s}_proof.json").read_bytes())["raw_state_sha256"]
        for s in ("before", "after")
    }
    trace = _extract_agent_result_trace(result, result.final_output or "")
    payload = dict(
        stage="furniture",
        agent_role=role,
        event=event,
        agent_trace=trace,
        group_window=dict(
            **states, run_id=launch["run_id"], task=config["task"]["raw_row_sha256"]
        ),
    )
    write_json(directory / "payload.json", payload)
    write_json(
        directory / "window.json",
        dict(
            schema_version="sceneexpert.group_window.v1",
            run_id=launch["run_id"],
            plan_sha256=launch["plan_sha256"],
            task=config["task"],
            spec=config["spec"],
            rule=RULE,
            before=before,
            after=after,
            payload=reference(root, directory / "payload.json"),
            requests=[
                reference(root, directory / f"request_{i:04}.json")
                for i in range(requests.count)
            ],
            elapsed_sec=monotonic() - started,
        ),
    )
    return result, decision_id


async def record_planner(invoke, owner, *, role, event, **kwargs):
    """Record what the common upstream planner actually received, without changing its prefix."""
    from scenesmith.scene_expert.slow_memory.paired_wire import capture_wire
    from scenesmith.scene_expert.slow_memory.paired import read_json

    out = Path(os.environ["SCENEEXPERT_GROUP_OUTPUT"])
    from scenesmith.scene_expert.group_source import verify_first_request

    verify_first_request(owner, out)
    directory = out / "planner" / uuid4().hex
    directory.mkdir(parents=True)
    launch = read_json(out / "launch.json")
    receipts = []
    plan_path = out / "plan.json"
    is_mesh = (
        plan_path.is_file()
        and read_json(plan_path)["spec"].get("use_mode") == "477_mesh.v1"
    )

    class Observer:
        def observe_request(self, body):
            tools = {
                x.get("function", {}).get("name", "") for x in body.get("tools", [])
            }
            if not any(
                "request_initial_design" in name or "request_design_change" in name
                for name in tools
            ):
                return
            if is_mesh:
                path = directory / f"request_{len(receipts):04}.json"
                write_json(path, body)
                if not (out / "first_planner_request.json").exists():
                    write_json(
                        out / "first_planner_request.json",
                        dict(
                            launch=launch,
                            request=reference(out.resolve(), path),
                            state=read_json(out / "first_state.json"),
                        ),
                    )
            receipts.append(
                dict(
                    ordinal=len(receipts),
                    model=body["model"],
                    wire_sha256=digest(body),
                    messages_sha256=digest(body["messages"]),
                    ordered_tools_sha256=digest(body["tools"]),
                )
            )
            write_json(
                directory / "requests.json",
                dict(**launch, role=role, event=event, requests=receipts),
            )

            return len(receipts) - 1 if is_mesh else None

        async def observe_http_response(self, response):
            if is_mesh:
                from scenesmith.scene_expert.group_accounting import record_response

                await record_response(response, directory)

    try:
        with capture_wire(directory, observer=Observer()):
            return await invoke(owner, role=role, event=event, **kwargs)
    except BaseException as exc:
        if is_mesh:
            write_json(
                directory / "error.json",
                dict(error_type=type(exc).__name__, requests=len(receipts)),
            )
        raise


def has_planner_wire(out, plan, launch):
    """Check the first dispatched planner body against the launch, model and room."""
    from scenesmith.scene_expert.replay_provenance import bound_json
    from scenesmith.scene_expert.slow_memory.paired import read_json
    from scenesmith.scene_expert.group_source import effective_identity

    path = out / "first_planner_request.json"
    if not path.exists():
        return False
    receipt = read_json(path)
    ref = receipt["request"]
    where = (out / ref["path"]).resolve()
    if (
        receipt["launch"] != launch
        or receipt["state"] != read_json(out / "first_state.json")
        or receipt["state"]
        != dict(
            plan_sha256=launch["plan_sha256"],
            start_sha256=digest(plan["start"]),
            restored_sha256=effective_identity(plan),
            state=plan["start"]["state"],
        )
        or where.parent.parent != out.resolve() / "planner"
        or where.name != "request_0000.json"
    ):
        raise ValueError("planner transport differs from assigned launch or prestate")
    body = bound_json(out, ref, "first planner wire")
    return bool(
        body.get("model") == plan["backbone"]["base_model_alias"]
        and body.get("messages")
        and any(
            "request_initial_design" in t.get("function", {}).get("name", "")
            or "request_design_change" in t.get("function", {}).get("name", "")
            for t in body.get("tools", [])
        )
    )
