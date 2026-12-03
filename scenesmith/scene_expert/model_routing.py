"""Typed audit of actual adapter delivery at the furniture-initial decision."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def count_wire_routes(index: dict[str, Any], case_id: str) -> dict[str, int]:
    """Recompute route counts from the complete indexed requests of one case."""
    if (
        index.get("schema_version") != "sceneexpert.native_routing_index.v1"
        or index.get("case_id") != case_id
        or index.get("complete") is not True
        or not isinstance(index.get("requests"), list)
    ):
        raise ValueError(f"{case_id}: missing complete native route index")
    requests = set()
    counts = dict.fromkeys(
        (
            "initial_requests",
            "initial_adapter_requests",
            "non_initial_adapter_requests",
        ),
        0,
    )
    for row in index["requests"]:
        if not isinstance(row, dict):
            raise ValueError(f"{case_id}: native request entries must be objects")
        fingerprint = row.get("request_sha256")
        request_id = row.get("request_id")
        scale = row.get("adapter_scale")
        if (
            not is_sha256(fingerprint)
            or not isinstance(request_id, str)
            or not request_id
            or request_id in requests
            or type(scale) not in (int, float)
            or scale not in (0, 1)
            or not all(
                isinstance(row.get(s), str) and row[s]
                for s in ("stage", "role", "event")
            )
        ):
            raise ValueError(f"{case_id}: invalid or duplicate native request identity")
        requests.add(request_id)
        initial = (
            row["stage"] == "furniture"
            and row["role"] == "designer"
            and row["event"] == "request_initial_design"
        )
        counts["initial_requests"] += int(initial)
        counts["initial_adapter_requests"] += int(initial and scale == 1)
        counts["non_initial_adapter_requests"] += int(not initial and scale == 1)
    return counts


def attach_routing_review(
    output: Path, metrics_path: Path, run: dict[str, Any]
) -> None:
    """Bind the route evidence to the exact plan, arm and frozen run bytes."""
    output = output.resolve()
    receipt = json.loads((output / "policy_run_receipt.json").read_bytes())
    review = json.loads((output / "model_routing_review.json").read_bytes())
    if (
        review.get("schema_version") != "sceneexpert.routing_review.v1"
        or review.get("run_metrics_sha256")
        != hashlib.sha256(metrics_path.read_bytes()).hexdigest()
        or review.get("plan_sha256") != receipt["plan_sha256"]
        or review.get("arm") != receipt["arm"]
        or receipt["arm"] not in {"base", "adapter"}
    ):
        raise ValueError(
            "routing review is not bound to this plan, arm, and metric bundle"
        )
    entries = review["cases"]
    by_case = {row["case_id"]: row for row in entries}
    if len(entries) != len(by_case) or by_case.keys() != {
        row["case_id"] for row in run["scenes"]
    }:
        raise ValueError("routing review must cover all assignments exactly once")
    routes = {}
    for case_id, evidence in by_case.items():
        ref = evidence["wire_index"]
        path = (output / ref["path"]).resolve()
        if not path.is_relative_to(output):
            raise ValueError("routing index must remain inside its arm output")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if (
            digest != ref["sha256"]
            or evidence.get("base_model_sha256") != receipt.get("base_model_sha256")
            or receipt["arm"] == "adapter"
            and evidence.get("adapter_sha256") != receipt.get("adapter_sha256")
        ):
            raise ValueError(
                "routing review differs from the bound index or model identity"
            )
        counts = count_wire_routes(json.loads(data), case_id)
        routes[case_id] = {
            **evidence,
            **counts,
            "wire_inventory_complete": True,
            "wire_index_sha256": digest,
        }
    for row in run["scenes"]:
        row["model_routing"] = routes[row["case_id"]]
    run["routing_plan_sha256"] = receipt["plan_sha256"]


def assess_routing(
    before: dict[str, Any],
    after: dict[str, Any],
) -> tuple[str, str, int] | None:
    """Return common base, used adapter identity, and delivered request count."""
    base, adapter = (row.get("model_routing") for row in (before, after))
    if not all(isinstance(row, dict) for row in (base, adapter)):
        return None
    for row in (base, adapter):
        if (
            row.get("wire_inventory_complete") is not True
            or not is_sha256(row.get("wire_index_sha256"))
            or not is_sha256(row.get("base_model_sha256"))
            or any(
                type(row.get(key)) is not int or row[key] < 0
                for key in (
                    "initial_requests",
                    "initial_adapter_requests",
                    "non_initial_adapter_requests",
                )
            )
            or row["non_initial_adapter_requests"] != 0
        ):
            return None
    if (
        base["base_model_sha256"] != adapter["base_model_sha256"]
        or base["initial_adapter_requests"] != 0
        or adapter["initial_adapter_requests"] != adapter["initial_requests"]
        or not is_sha256(adapter.get("adapter_sha256"))
    ):
        return None
    return (
        base["base_model_sha256"],
        adapter["adapter_sha256"],
        adapter["initial_adapter_requests"],
    )
