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
    return json.loads(verified_bytes(path, receipt["sha256"]))


def read_call(root: Path, dispatch: dict, response: dict) -> dict:
    """Recover student-visible input and one complete assistant output; never label a scene."""
    case, rid = dispatch["case_id"], dispatch["request_id"]
    if (
        dispatch.get("repair_policy_schema") != SCHEMA
        or not target(dispatch["stage"], dispatch["role"], dispatch["event"])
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
        if not item.get("id") or item["id"] in seen or not isinstance(args, dict):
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
