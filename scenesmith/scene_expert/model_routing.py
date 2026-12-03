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
            raise TypeError(f"{case_id}: native request entries must be objects")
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


def _read_bound_receipt(output: Path, ref: dict[str, str]) -> tuple[dict, str]:
    path = (output / ref["path"]).resolve()
    if not path.is_relative_to(output):
        raise ValueError("Routing originals must remain inside their arm output")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != ref["sha256"]:
        raise ValueError("Routing original differs from its reviewed digest")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise TypeError("Routing original must be a JSON object")
    return value, digest


def _wire_identity(row: dict, hash_key: str) -> tuple:
    scale = row.get("adapter_scale")
    if type(scale) not in (int, float) or scale not in (0, 1):
        raise ValueError("Invalid recorded adapter scale")
    return (
        row["request_id"],
        row["stage"],
        row["role"],
        row["event"],
        scale,
        row[hash_key],
    )


def attach_routing_review(
    output: Path, metrics_path: Path, run: dict[str, Any], *, terminal: dict
) -> None:
    """Bind the route evidence to the exact plan, arm and frozen run bytes."""
    output = output.resolve()
    review = json.loads((output / "model_routing_review.json").read_bytes())
    if (
        review.get("schema_version") != "sceneexpert.routing_review.v2"
        or review.get("run_metrics_sha256")
        != hashlib.sha256(metrics_path.read_bytes()).hexdigest()
        or review.get("run_metrics_sha256") != terminal["run_metrics_sha256"]
        or review.get("plan_sha256") != terminal["plan_sha256"]
        or review.get("arm") != terminal["arm"]
        or terminal["arm"] not in {"base", "adapter"}
    ):
        raise ValueError(
            "routing review is not bound to this plan, arm, and metric bundle"
        )
    identity = {
        key: terminal[key] for key in ("plan_sha256", "arm", "job_uid", "worker_uid")
    }
    loaded, _ = _read_bound_receipt(output, review["model_load_receipt"])
    adapter_sha = (
        terminal.get("adapter_sha256") if terminal["arm"] == "adapter" else None
    )
    if (
        loaded.get("schema_version") != "sceneexpert.native_model_load.v1"
        or any(loaded.get(key) != value for key, value in identity.items())
        or loaded.get("loaded") is not True
        or not is_sha256(loaded.get("base_model_sha256"))
        or loaded["base_model_sha256"] != terminal.get("base_model_sha256")
        or loaded.get("adapter_sha256") != adapter_sha
        or terminal["arm"] == "adapter"
        and not is_sha256(adapter_sha)
    ):
        raise ValueError("Loaded model receipt differs from the native allocation")
    entries = review["cases"]
    by_case = {row["case_id"]: row for row in entries}
    if len(entries) != len(by_case) or by_case.keys() != {
        row["case_id"] for row in run["scenes"]
    }:
        raise ValueError("routing review must cover all assignments exactly once")
    routes = {}
    for case_id, evidence in by_case.items():
        index, digest = _read_bound_receipt(output, evidence["wire_index"])
        transport, _ = _read_bound_receipt(output, evidence["transport_receipt"])
        counts = count_wire_routes(index, case_id)
        forwarded = transport.get("forwarded")
        if (
            transport.get("schema_version")
            != "sceneexpert.native_forwarded_inventory.v1"
            or any(transport.get(key) != value for key, value in identity.items())
            or transport.get("case_id") != case_id
            or transport.get("complete") is not True
            or not isinstance(forwarded, list)
            or type(transport.get("forwarded_count")) is not int
            or len(forwarded) != transport["forwarded_count"]
            or len(forwarded) != len(index["requests"])
        ):
            raise ValueError(f"{case_id}: original forwarding inventory is incomplete")

        if (
            any(row.get("sent") is not True for row in forwarded)
            or {_wire_identity(row, "forwarded_wire_sha256") for row in forwarded}
            != {_wire_identity(row, "request_sha256") for row in index["requests"]}
            or terminal["arm"] == "base"
            and any(row["adapter_scale"] != 0 for row in forwarded)
        ):
            raise ValueError(f"{case_id}: wire index disagrees with forwarded requests")
        routes[case_id] = {
            **counts,
            "base_model_sha256": loaded["base_model_sha256"],
            "adapter_sha256": adapter_sha,
            "wire_inventory_complete": True,
            "wire_index_sha256": digest,
        }
    for row in run["scenes"]:
        row["model_routing"] = routes[row["case_id"]]
    run["routing_plan_sha256"] = terminal["plan_sha256"]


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
