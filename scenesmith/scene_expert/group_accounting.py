"""Allocation and transport evidence for exact 477 collection, including incomplete runs."""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from scenesmith.scene_expert.slow_memory.paired import digest, read_json

MUTATIONS = {
    "move_furniture_tool",
    "add_furniture_to_scene_tool",
    "remove_furniture_tool",
    "rescale_furniture_tool",
    "snap_to_object_tool",
}


def publish_once(path, value):
    """Publish one whole receipt, accepting an identical replay."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        tmp = Path(f.name)
        json.dump(value, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if read_json(path) != value:
                raise ValueError(
                    "conflicting immutable receipt: " + path.name
                ) from None
    finally:
        tmp.unlink()


def ledger(out):
    return out.parent / (out.name + ".allocation")


def scheduler_identity(allocation):
    # Model-service receipts may arrive after the scheduler issued its Worker UID.
    return {
        key: allocation[key]
        for key in (
            "plan_sha256",
            "arm",
            "job_uid",
            "worker_uid",
            "gpu_count",
            "replicas",
            "restarts",
            "hard_limit_sec",
        )
    }


def register(out, plan, sha, arm, approval, allocation):
    from scenesmith.scene_expert.group_trial import validate_launch

    validate_launch(plan, sha, arm, approval, allocation)
    publish_once(
        ledger(out) / "binding.json",
        dict(approval=approval, allocation=scheduler_identity(allocation)),
    )


def journal_agent(agent, owner, directory):
    """Wrap only native mutators on this invocation's agent. Preserve SDK tool schemas."""

    def wrap(tool):
        async def invoke(ctx, arguments):
            call_id = ctx.tool_call_id
            if not isinstance(call_id, str) or not call_id:
                raise ValueError("missing native tool call ID")
            path = directory / "tool_calls" / digest(call_id)
            path.mkdir(parents=True, exist_ok=False)
            request = dict(
                call_id=call_id,
                tool=tool.name,
                arguments=arguments,
                before_sha256=digest(owner.scene.to_state_dict()),
            )
            publish_once(path / "request.json", request)
            output = await tool.on_invoke_tool(ctx, arguments)
            publish_once(
                path / "result.json",
                dict(
                    call_id=call_id,
                    request_sha256=digest(request),
                    output=output,
                    after_sha256=digest(owner.scene.to_state_dict()),
                ),
            )
            return output

        return replace(tool, on_invoke_tool=invoke)

    return agent.clone(
        tools=[wrap(t) if t.name in MUTATIONS else t for t in agent.tools]
    )


def action_counts(out, windows):
    """Count successful native receipts once per call, including interrupted invocations."""
    from scenesmith.scene_expert.memory.placement_execution import (
        DesignerAudit,
        furniture_mutations,
    )

    known = {
        (Path(w["source"]["path"]).parent.name, a["call_id"])
        for w in windows
        for a in w["actions"]
    }
    unknown = set()
    interrupted = 0
    for wd in (out / "windows").glob("*"):
        if not wd.is_dir():
            continue
        partial = not (wd / "window.json").exists()
        interrupted += int(partial)
        calls = list((wd / "tool_calls").glob("*"))
        if partial and not calls:
            unknown.add((wd.name, None))
        for path in calls:
            if not (path / "request.json").exists():
                unknown.add((wd.name, path.name))
                continue
            req = read_json(path / "request.json")
            call = req["call_id"]
            key = (wd.name, call)
            if digest(call) != path.name or req["tool"] not in MUTATIONS:
                raise ValueError("tool request identity differs")
            if not (path / "result.json").exists():
                unknown.add(key)
                continue
            result = read_json(path / "result.json")
            if result["request_sha256"] != digest(req) or result["call_id"] != call:
                raise ValueError("tool result identity differs")
            trace = dict(
                stage="furniture",
                agent_role="designer",
                event="request_design_change",
                agent_trace=dict(
                    tool_calls=[
                        dict(
                            id=call,
                            function=dict(name=req["tool"], arguments=req["arguments"]),
                        )
                    ],
                    tool_results=[dict(tool_call_id=call, output=result["output"])],
                ),
            )
            mutations, complete = furniture_mutations(
                DesignerAudit(str(path), digest(trace), trace)
            )
            if mutations:
                known.add(key)
            elif not complete:
                unknown.add(key)
    return dict(
        action_observed=int(bool(known)),
        successful_tool_calls=len(known),
        action_unknown=int(bool(unknown - known)),
        interrupted_windows=interrupted,
    )


def valid_completion(body, model):
    """Require a successful, model-matched assistant message or structured tool call."""
    try:
        response = json.loads(body)
        if response["model"] != model or response["object"] != "chat.completion":
            return False
        choice = response["choices"][0]
        msg = choice["message"]
        if msg["role"] != "assistant":
            return False
        if choice.get("finish_reason") == "stop":
            return isinstance(msg.get("content"), str) and bool(msg["content"].strip())
        calls = msg.get("tool_calls")
        return (
            choice.get("finish_reason") == "tool_calls"
            and bool(calls)
            and all(
                c["id"]
                and c["type"] == "function"
                and c["function"]["name"]
                and isinstance(json.loads(c["function"]["arguments"]), dict)
                for c in calls
            )
        )
    except (ValueError, AttributeError, TypeError, IndexError, KeyError):
        return False


def designer_attribution(window, requests, actions, model):
    """Join the designer HTTP response, SDK action and completed tool journal within one window."""
    from hashlib import sha256
    from scenesmith.scene_expert.memory.evidence import evidence_hash

    by_call = {}
    for index, request in enumerate(requests):
        path = window / f"response_{index:04}.json"
        header = window / f"http_{index:04}.json"
        if not path.is_file():
            continue
        raw = path.read_bytes()
        try:
            record = json.loads(raw)
            status = record["status_code"]
            ack = read_json(header) if header.is_file() else record
            if (
                request["model"] != model
                or ack["request_sha256"] != digest(request)
                or record["request_sha256"] != digest(request)
                or ack["status_code"] != status
                or not 200 <= status < 300
                or not valid_completion(record["body"], model)
            ):
                continue
            calls = json.loads(record["body"])["choices"][0]["message"].get(
                "tool_calls", []
            )
            for call in calls:
                fn = call["function"]
                by_call.setdefault(call["id"], []).append(
                    dict(
                        tool=fn["name"],
                        arguments=evidence_hash(fn["arguments"]),
                        response_sha256=sha256(raw).hexdigest(),
                        response=path.name,
                        request_sha256=record["request_sha256"],
                    )
                )
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    result = []
    for action in actions:
        call = action["call_id"]
        row = dict(
            call_id=call,
            tool=action["tool"],
            arguments_sha256=action["arguments"],
            status="unknown",
        )
        result.append(row)
        matches = by_call.get(call, [])
        if len(matches) != 1:
            continue
        match = matches[0]
        original = window / "tool_calls" / digest(call)
        try:
            req = read_json(original / "request.json")
            res = read_json(original / "result.json")
            # HTTP and native journal retain wire strings; the Agents SDK may decode them.
            wire_hash = evidence_hash(req["arguments"])
            object_hash = evidence_hash(json.loads(req["arguments"]))
            if (
                match["tool"] == req["tool"] == action["tool"]
                and req["call_id"] == res["call_id"] == call
                and match["arguments"] == wire_hash
                and action["arguments"] in (wire_hash, object_hash)
                and res["request_sha256"] == digest(req)
                and evidence_hash(res["output"]) == action["result"]
            ):
                row.update(
                    status="matched",
                    wire_arguments_sha256=wire_hash,
                    parsed_arguments_sha256=object_hash,
                    response_sha256=match["response_sha256"],
                    response=match["response"],
                    request_sha256=match["request_sha256"],
                    tool_result_sha256=sha256(
                        (original / "result.json").read_bytes()
                    ).hexdigest(),
                )
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return result


def transport_counts(out, model):
    """No response is an unknown server receipt. Count only status/body pairs bound to a request."""
    attempts = responses = success = planner_success = 0
    statuses = {}
    for stage in ("planner", "windows"):
        for path in (out / stage).glob("*/request_*.json"):
            body = read_json(path)
            if body.get("model") != model:
                raise ValueError("transport model differs from assigned model")
            attempts += 1
            response = path.with_name(path.name.replace("request_", "response_", 1))
            header = path.with_name(path.name.replace("request_", "http_", 1))
            if not header.exists() and not response.exists():
                continue
            record = read_json(response) if response.exists() else None
            acknowledgement = read_json(header) if header.exists() else record
            status = acknowledgement["status_code"]
            if (
                acknowledgement["request_sha256"] != digest(body)
                or type(status) != int
                or not 100 <= status < 600
            ):
                raise ValueError("transport response mismatch")
            if record and (
                record["request_sha256"] != digest(body)
                or record["status_code"] != status
            ):
                raise ValueError("response body does not match HTTP acknowledgement")
            responses += 1
            statuses[str(status)] = statuses.get(str(status), 0) + 1
            ok = bool(
                record
                and 200 <= status < 300
                and valid_completion(record["body"], model)
            )
            success += int(ok)
            planner_success += int(ok and stage == "planner")
    return dict(
        client_attempts=attempts,
        http_responses=responses,
        response_statuses=statuses,
        receipt_unknown=attempts - responses,
        valid_model_outputs=success,
        valid_planner_outputs=planner_success,
        service_seconds=None,
    )


async def record_response(response, directory):
    ordinal = response.request.extensions.get("sceneexpert_wire_ordinal")
    if ordinal is None:
        return
    body = json.loads(response.request.content)
    if read_json(directory / f"request_{ordinal:04}.json") != body:
        raise ValueError("response request differs from captured body")
    publish_once(
        directory / f"http_{ordinal:04}.json",
        dict(request_sha256=digest(body), status_code=response.status_code),
    )
    await response.aread()
    publish_once(
        directory / f"response_{ordinal:04}.json",
        dict(
            request_sha256=digest(body),
            status_code=response.status_code,
            body=response.text,
        ),
    )


def service_time(receipt, allocation):
    """Read a separately supplied service-side duration for the exact allocation."""
    keys = ("plan_sha256", "arm", "job_uid", "worker_uid")
    if (
        receipt.get("schema_version") != "sceneexpert.model_service_duration.v1"
        or any(receipt.get(k) != allocation[k] for k in keys)
        or receipt.get("source") != "model_server"
        or receipt.get("complete") is not True
    ):
        raise ValueError(
            "model-service duration is not bound to this complete allocation"
        )
    seconds = receipt.get("service_seconds")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid model-service duration")
    return seconds


if __name__ == "__main__":
    import argparse
    from scenesmith.scene_expert.group_capture import reference
    from scenesmith.scene_expert.group_trial import check_assignment, output_dir
    from scenesmith.scene_expert.group_delivery import binding

    parser = argparse.ArgumentParser(
        description="Reconcile one scheduled 477 allocation before model startup."
    )
    for name in ("plan", "batch", "approval", "allocation"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    plan = read_json(args.plan)
    if (
        plan["kind"] != "source"
        or plan["task"]["task_id"] != "477"
        or plan["spec"]["use_mode"] != "477_mesh.v1"
    ):
        parser.error("expected exact 477 source assignment")
    check_assignment(root, plan)
    out = output_dir(root, plan, "collect")
    assignment = binding(
        root, out.name, args.plan.read_bytes(), args.batch.read_bytes()
    )
    register(
        out,
        plan,
        assignment["plan_sha256"],
        "collect",
        read_json(args.approval),
        read_json(args.allocation),
    )
    print(json.dumps(reference(root, ledger(out) / "binding.json")))
