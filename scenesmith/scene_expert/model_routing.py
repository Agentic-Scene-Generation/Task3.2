"""Typed audit of actual adapter delivery at the furniture-initial decision."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from scenesmith.scene_expert.routing_dispatch import CAPTURE_SCHEMA, capture_files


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


def _app_identity(row: dict, hash_key: str) -> tuple:
    identity = tuple(
        row[key]
        for key in ("request_id", "decision_id", "stage", "role", "event", hash_key)
    )
    if any(
        not isinstance(value, str) or not value for value in identity
    ) or not is_sha256(identity[-1]):
        raise ValueError("invalid application request identity")
    return identity


def _application_inventory(
    output, scene, case_id, terminal, identity
) -> tuple[dict, dict, set]:
    files = capture_files(output, case_id, scene)
    if files != terminal["application_artifact_sha256"][case_id]:
        raise ValueError(
            f"{case_id}: application receipts changed after arm termination"
        )
    requests = {}
    responses = {}
    completed_events = set()
    for relative, sha in files.items():
        row, _ = _read_bound_receipt(output, {"path": relative, "sha256": sha})
        name = Path(relative).name
        if relative.startswith("application_dispatch/"):
            request_id = row["request_id"]
            if row.get("case_id") != case_id:
                raise ValueError(
                    f"{case_id}: application receipt belongs to another case"
                )
            if name == f"{request_id}.dispatch.json":
                if row.get("schema_version") != CAPTURE_SCHEMA or any(
                    row.get(key) != value for key, value in identity.items()
                ):
                    raise ValueError(
                        f"{case_id}: dispatch belongs to another native launch"
                    )
                requests[request_id] = _app_identity(row, "request_sha256")
            elif name == f"{request_id}.response.json":
                status = row.get("http_status")
                if type(status) is not int or not 100 <= status <= 599:
                    raise ValueError(f"{case_id}: invalid application HTTP status")
                responses[request_id] = status
            else:
                raise ValueError(f"{case_id}: unexpected application receipt filename")
        elif (
            row.get("event_kind", "llm") == "llm"
            and not row.get("error")
            and (row.get("output") or row.get("raw_response") or row.get("tool_calls"))
        ):
            event = row.get("event")
            if event == "get_current_scene_state_direct":
                continue
            role = row.get("agent_role")
            if role == "critic" and event in {
                "observe_scene",
                "get_current_scene_state",
                "score_scene",
            }:
                event = "request_critique"
            completed_events.add((row.get("stage"), role, event))
    if responses.keys() - requests.keys():
        raise ValueError(f"{case_id}: application response without its dispatch")
    return requests, responses, completed_events


def attach_routing_review(
    output: Path,
    metrics_path: Path,
    run: dict[str, Any],
    *,
    terminal: dict,
    scene_directories: dict[str, Path],
    native_outcomes: dict[str, bool | None],
) -> None:
    """Bind the route evidence to the exact plan, arm and frozen run bytes."""
    output = output.resolve()
    review = json.loads((output / "model_routing_review.json").read_bytes())
    if (
        review.get("schema_version") != "sceneexpert.routing_review.v3"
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
    if (terminal.get("dispatch_capture") or {}).get("schema_version") != CAPTURE_SCHEMA:
        raise ValueError(
            "routing requires application dispatch capture bound at launch"
        )
    application = run["application_dispatch"] = {}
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
        requests, responses, app_events = _application_inventory(
            output, scene_directories[case_id], case_id, terminal, identity
        )
        diagnostics = application[case_id] = {
            "attempted": len(requests),
            "http_responses": len(responses),
            "model_responses": sum(200 <= code < 300 for code in responses.values()),
            "without_client_response": sorted(requests.keys() - responses.keys()),
        }
        index, digest = _read_bound_receipt(output, evidence["wire_index"])
        transport, _ = _read_bound_receipt(output, evidence["transport_receipt"])
        counts = count_wire_routes(index, case_id)
        forwarded = transport.get("forwarded")
        if (
            transport.get("schema_version")
            != "sceneexpert.native_forwarded_inventory.v2"
            or any(transport.get(key) != value for key, value in identity.items())
            or transport.get("case_id") != case_id
            or transport.get("complete") is not True
            or not isinstance(forwarded, list)
            or type(transport.get("forwarded_count")) is not int
            or len(forwarded) != transport["forwarded_count"]
            or len(forwarded) != len(index["requests"])
        ):
            raise ValueError(f"{case_id}: original forwarding inventory is incomplete")

        incoming = transport["received"]
        received = {
            row["request_id"]: _app_identity(row, "received_request_sha256")
            for row in incoming
        }
        forwarded_app = {
            row["request_id"]: _app_identity(row, "received_request_sha256")
            for row in forwarded
        }
        diagnostics.update(
            received=len(received),
            forwarded=len(forwarded_app),
            missing_server_receipts=sorted(requests.keys() - received.keys()),
        )
        witnessed_events = {
            requests[key][2:5] for key, code in responses.items() if 200 <= code < 300
        }
        if (
            len(received) != len(incoming)
            or received != requests
            or len(forwarded_app) != len(forwarded)
            or any(received.get(key) != app for key, app in forwarded_app.items())
            or any(
                200 <= code < 300 and key not in forwarded_app
                for key, code in responses.items()
            )
            or app_events - witnessed_events
        ):
            raise ValueError(
                f"{case_id}: application attempts and service ingress/forwarding do not reconcile"
            )
        if (
            (
                not requests
                and (
                    native_outcomes[case_id] is not False
                    or transport.get("terminal_phase") != "pre_dispatch_failure"
                )
            )
            or native_outcomes[case_id] is True
            and counts["initial_requests"] == 0
        ):
            raise ValueError(
                f"{case_id}: zero requests lack independent early-failure evidence"
            )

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
            "application_inventory_complete": True,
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
            or row.get("application_inventory_complete") is not True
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
