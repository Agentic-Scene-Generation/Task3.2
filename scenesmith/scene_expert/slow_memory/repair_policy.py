"""Opt-in furniture repair policy at the SDK model and HTTP boundaries."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SCHEMA = "sceneexpert.furniture_repair_policy.v1"


def target(stage: str, role: str, event: str) -> bool:
    return (stage, role, event) == ("furniture", "designer", "request_design_change")


def model_for(policy: dict, stage: str, role: str, event: str) -> str:
    """Resolve an explicit served model for each SDK invocation under this protocol."""
    if policy.get("schema") != SCHEMA or policy.get("condition") not in {
        "base",
        "adapter",
    }:
        raise ValueError("unknown repair policy")
    for key in ("base_sha256", "fast_sha256", "processor_sha256"):
        if not re.fullmatch("[a-f0-9]{64}", policy.get(key, "")):
            raise ValueError(f"missing frozen {key}")
    base = policy.get("base_model")
    if not isinstance(base, str) or not base.strip():
        raise ValueError("missing served base model")
    if policy["condition"] == "adapter":
        alias = policy.get("adapter_model")
        if (
            not isinstance(alias, str)
            or not alias.strip()
            or alias == base
            or not re.fullmatch("[a-f0-9]{64}", policy.get("adapter_sha256", ""))
            or type(policy.get("adapter_scale")) not in (float, int)
            or policy["adapter_scale"] != 1
        ):
            raise ValueError(
                "adapter condition requires a distinct served adapter at scale one"
            )
        if target(stage, role, event):
            return alias
    return base


def store_body(root: Path, case: str, request_id: str, kind: str, body: bytes) -> dict:
    """Publish exact HTTP entity bytes without any HTTP headers."""
    if (
        kind not in {"request", "response"}
        or not re.fullmatch("[a-zA-Z0-9_.-]+", case)
        or case in {".", ".."}
        or not re.fullmatch("[a-f0-9]{32}", request_id)
    ):
        raise ValueError("invalid repair capture identity")
    path = root / "repair_wire" / case / f"{request_id}.{kind}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(body)
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(body).hexdigest(),
    }


def designer_route(row: dict) -> bool:
    """Bind initial Q4 turns too, without changing the repair-only policy target."""
    return (row["stage"] == "furniture" and row["role"] == "designer"
            and row["event"] in ("request_initial_design", "request_design_change"))


def capture_request(root: Path, policy: dict, row: dict, request) -> None:
    expected = model_for(policy, row["stage"], row["role"], row["event"])
    body = json.loads(request.content)
    if body.get("model") != expected:
        raise ValueError("repair protocol wire model differs from the assigned role")
    row.update(repair_policy_schema=SCHEMA, requested_model=expected)
    if target(row["stage"], row["role"], row["event"]) or (
        request.extensions.get("q4_dispatch") is row and designer_route(row)
    ):
        if (
            not request.url.path.endswith("/chat/completions")
            or body.get("stream")
            or not body.get("messages")
        ):
            raise ValueError(
                "repair capture requires a complete non-streaming chat request"
            )
        row["request_body"] = store_body(
            root, row["case_id"], row["request_id"], "request", request.content
        )
        request.extensions[SCHEMA] = expected


def capture_response(root: Path, case: str, request_id: str, response) -> dict:
    """Bind the server-reported alias independently of the requested alias."""
    expected = response.request.extensions.get(SCHEMA)
    if expected is None:
        return {}
    if not 200 <= response.status_code < 300:
        return {}
    body = store_body(root, case, request_id, "response", response.content)
    value = response.json()
    if (
        value.get("model") != expected
        or not value.get("id")
        or len(value.get("choices", [])) != 1
    ):
        raise ValueError(
            "server repair response did not identify the assigned chat model"
        )
    return {
        "response_body": body,
        "served_model": value["model"],
        "service_response_id": value["id"],
    }
