"""Recover exactly one furniture-repair SDK decision from sealed HTTP artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path

from scenesmith.scene_expert.prospective_sources import verified_bytes
from scenesmith.scene_expert.slow_memory.repair_policy import SCHEMA, target


def _body(root: Path, receipt: dict, case: str, rid: str, kind: str) -> dict:
    expected = Path("repair_wire") / case / f"{rid}.{kind}.json"
    path = (root / expected).resolve()
    if receipt["path"] != expected.as_posix() or not path.is_relative_to(
        root.resolve()
    ):
        raise ValueError("repair body belongs to another request")
    return _read_json(verified_bytes(path, receipt["sha256"]))


def _read_json(raw: bytes) -> dict:
    def unique(items: list) -> dict:
        fields = dict(items)
        if len(items) != len(fields):
            raise ValueError("duplicate wire field")
        return fields

    return json.loads(raw, object_pairs_hook=unique)


def _sdk_returns(run: Path, case: str, issued: set[tuple[str, str]], *, strict: bool = False, frames: dict | None = None, initial: set | None = None) -> dict:
    """Read only this decision's terminal-sealed SDK tool outputs."""
    terminal = run / "policy_exit.json"
    results = {}
    if not terminal.is_file() or not issued:
        return results
    decisions = {decision for decision, _ in issued}
    for name, sha in json.loads(terminal.read_bytes())["application_artifact_sha256"][case].items():
        path = (run / name).resolve()
        if "/llm_payloads/" not in name or not any(d in path.name for d in decisions):
            continue
        if not path.is_relative_to(run.resolve()):
            raise ValueError("SDK receipt outside visit")
        payload = _read_json(verified_bytes(path, sha))
        decision = payload.get("decision_id")
        route = payload.get("stage"), payload.get("agent_role"), payload.get("event")
        if decision not in decisions or decision not in path.name:
            continue
        if decision in (initial or set()):
            if route != ("furniture","designer","request_initial_design"):
                raise ValueError("foreign initial trace")
        elif not target(*route):
            continue
        for item in (payload.get("agent_trace") or {}).get("tool_results", []):
            key = (decision, item.get("tool_call_id"))
            value = item.get("output")
            if frames and key in frames:
                from ..qwen4.observation import sdk_confirmation
                value = sdk_confirmation(value, frames[key])
            if strict and (key not in issued or key in results or not isinstance(value, str)):
                from ..qwen4.designer_feedback import FeedbackError

                raise FeedbackError("result", len(results))
            if key in issued:
                _record_return(results, key, value)
    return results


def _record_return(results: dict, key: tuple[str, str], value) -> None:
    if key in results and results[key] != value:
        raise ValueError(f"conflicting current tool returns: {key}")
    results[key] = value


def _ordered_tools(items: list[dict] | None) -> list[dict]:
    # Preserve every key except a redundant, correctly positioned top-level index.
    out = []
    for i, item in enumerate(items or []):
        if not isinstance(item, dict):
            raise ValueError("malformed tool echo")
        data = dict(item)
        index = data.pop("index", i)
        if type(index) is not int or index != i:
            raise ValueError("invalid echoed ordinal")
        out.append(data)
    return out


def native_tool_results(
    calls: list[dict], run: Path, case: str, *, require_sdk: bool = False
) -> dict:
    """Bind each result to one issued action. Compare SDK and wire when both exist."""
    issued = [(row["decision_id"], a["id"]) for row in calls for a in row["actions"]]
    if len(issued) != len(set(issued)):
        raise ValueError("duplicate issued tool ID within a decision")
    frames, initial = {}, set()
    if require_sdk:
        from ..qwen4.observation import issued_frames
        frames, initial = issued_frames(run, case, calls)
    results = _sdk_returns(run, case, set(issued), strict=require_sdk, frames=frames, initial=initial)
    if require_sdk:
        # Never promote a follow-up's own content into an independent native receipt.
        # visit._feedback checks completeness in order and reports the first bad slot.
        return results
    for call in calls:
        ids = {a["id"] for a in call["actions"]}
        if not ids:
            continue
        issued_tools = _ordered_tools(call["assistant"].get("tool_calls"))
        decision, prefix = call["decision_id"], call["prompt"]
        n = len(prefix)
        for followup in calls:
            messages = followup["prompt"]
            if followup["decision_id"] != decision or len(messages) < n + 2 or messages[:n] != prefix:
                continue
            assistant = messages[n]
            if assistant.get("role") != "assistant":
                continue
            reply = messages[n + 1]
            if reply.get("role") != "tool":
                continue
            echo = assistant.get("tool_calls") or []
            if not any(isinstance(a, dict) and a.get("id") in ids for a in echo):
                continue
            if (_ordered_tools(echo) != issued_tools
                    or (assistant.get("content") or "") != (call["assistant"].get("content") or "")):
                raise ValueError("inconsistent current assistant echo")
            seen = set()
            for message in messages[n + 1:]:
                if message.get("role") != "tool":
                    break
                cid = message.get("tool_call_id")
                if cid not in ids or cid in seen:
                    raise ValueError("ambiguous tool return after issuing turn")
                seen.add(cid)
                _record_return(results, (decision, cid), message["content"])
    return results


def read_call(root: Path, dispatch: dict, response: dict, *, audit_attempts: bool = False, q4_initial: bool = False) -> dict:
    """Recover student-visible input and one complete assistant output; never label a scene."""
    case, rid = dispatch["case_id"], dispatch["request_id"]
    initial = (q4_initial and "designer_context" in dispatch
               and (dispatch["stage"],dispatch["role"],dispatch["event"]) == ("furniture","designer","request_initial_design"))
    if (
        dispatch.get("repair_policy_schema") != SCHEMA
        or not (initial or target(dispatch["stage"], dispatch["role"], dispatch["event"]))
        or (response["case_id"], response["request_id"]) != (case, rid)
        or response["http_status"] != 200
    ):
        raise ValueError("unmatched or unsuccessful target call")
    request = _body(root, dispatch["request_body"], case, rid, "request")
    raw = _body(root, response["response_body"], case, rid, "response")
    if (
        dispatch["request_sha256"] != dispatch["request_body"]["sha256"]
        or raw["id"] != response["service_response_id"]
        or not (
            request["model"]
            == raw["model"]
            == dispatch["requested_model"]
            == response["served_model"]
        )
    ):
        raise ValueError("conflicting model, request digest or service identity")
    from scenesmith.scene_expert.choice_fork import embedded_images

    # Image bytes and processor identity must be reproducible offline.
    images = [reference for _, _, reference in embedded_images(request["messages"])]
    (choice,) = raw["choices"]
    msg = choice["message"]
    if msg.get("role") != "assistant" or choice["finish_reason"] not in {
        "stop",
        "tool_calls",
    }:
        raise ValueError("partial or invalid assistant response")
    calls = []
    seen = set()
    for item in msg.get("tool_calls") or []:
        fn = item["function"]
        args = fn["arguments"]
        args = json.loads(args) if isinstance(args, str) else args
        if (not isinstance(item.get("id"), str) or not item["id"]
                or (not audit_attempts and item["id"] in seen) or not isinstance(args, dict)):
            raise ValueError("invalid or duplicate assistant tool call")
        seen.add(item["id"])
        move = fn["name"] == "move_furniture_tool"
        if move and (
            not isinstance(args.get("object_id"), str)
            or not args["object_id"]
            or any(
                type(args.get(k)) not in (float, int) or not math.isfinite(args[k])
                for k in ("x", "y")
            )
            or args.get("yaw") is not None
            and (
                type(args["yaw"]) not in (int, float) or not math.isfinite(args["yaw"])
            )
        ):
            raise ValueError("invalid native model movement")
        calls.append(
            {
                "id": item["id"],
                "name": fn["name"],
                "arguments": args,
                "model_selected_coordinates": move,
            }
        )
    return {
        **({"initial_audit_only": True} if initial else {}),
        "request_id": rid,
        "decision_id": dispatch["decision_id"],
        "prompt": request["messages"],
        "tools": request.get("tools", []),
        "chat_template_kwargs": request.get("chat_template_kwargs", {}),
        "assistant": msg,
        "images": images,
        "actions": calls,
        "request_sha256": dispatch["request_sha256"],
        "response_sha256": response["response_body"]["sha256"],
    }
