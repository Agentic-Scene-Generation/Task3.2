"""Application request receipts for experimental C/D routing verification."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

CAPTURE_SCHEMA = "sceneexpert.app_dispatch.v2"
REPAIR_OBSERVER: ContextVar[Any] = ContextVar("repair_observer", default=None)
_SCOPE: ContextVar[dict[str, str] | None] = ContextVar(
    "routing_dispatch_scope", default=None
)


def frozen_dispatch_capture(assigned: dict) -> dict:
    return {
        "schema_version": CAPTURE_SCHEMA,
        "cases_by_scene": {
            case.scene_id: case_id for case_id, case in assigned.items()
        },
    }


def _capture() -> tuple[Path, dict] | None:
    value = os.getenv("SCENEEXPERT_ROUTING_CAPTURE_ROOT")
    if not value:
        return None
    root = Path(value).resolve()
    launch = json.loads((root / "policy_run_receipt.json").read_bytes())
    if (launch.get("dispatch_capture") or {}).get("schema_version") != CAPTURE_SCHEMA:
        raise ValueError("experimental request capture lacks a frozen launch")
    if "q4_visit" in launch:
        from scenesmith.scene_expert.qwen4.visit import validate_roots
        validate_roots(root, os.environ)
    if launch.get("schema_version") == "sceneexpert.natural_train_visit.v1":
        from scenesmith.scene_expert.slow_memory.repair_policy import model_for
        model_for(launch["repair_policy"], "furniture", "designer", "request_design_change")
    return root, launch


def repair_model_for(stage: str, role: str, event: str) -> str | None:
    """Select the served model only for a launch with explicit repair policy."""
    capture = _capture()
    if capture is None or "repair_policy" not in capture[1]:
        return None
    from scenesmith.scene_expert.slow_memory.repair_policy import model_for

    if os.getenv("SCENEEXPERT_GROUP_OUTPUT") or os.getenv("SCENEEXPERT_CHOICE_FORK"):
        raise ValueError("repair policy requires the normal entry point")
    return model_for(capture[1]["repair_policy"], stage, role, event)


def _decision(launch: dict, path: Path, stage: str, role: str, event: str) -> dict:
    scenes = launch["dispatch_capture"]["cases_by_scene"]
    scene = next(
        (part for part in reversed(path.resolve().parts) if part in scenes), None
    )
    if scene is None or any(
        not re.fullmatch(r"[A-Za-z0-9_.-]+", name) for name in (stage, role, event)
    ):
        raise ValueError(
            "model dispatch is missing its assigned scene, stage, role, or event"
        )
    return {
        "case_id": scenes[scene],
        "decision_id": uuid.uuid4().hex,
        "stage": stage,
        "role": role,
        "event": event,
    }


def _write(root: Path, case_id: str, request_id: str, suffix: str, row: dict) -> None:
    directory = root / "application_dispatch" / case_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{request_id}.{suffix}.json").open(
        "x", encoding="utf-8"
    ) as file:
        json.dump(row, file, sort_keys=True)
        file.flush()
        os.fsync(file.fileno())


def _begin(root: Path, launch: dict, request: Any, context: dict | None) -> None:
    if not request.url.path.endswith(("/chat/completions", "/responses")):
        return
    if context is None:
        raise ValueError("model dispatch occurred outside an assigned decision")
    request_id = uuid.uuid4().hex
    row = {
        "schema_version": CAPTURE_SCHEMA,
        **{key: launch[key] for key in ("plan_sha256", "arm", "job_uid", "worker_uid")},
        **context,
        "request_id": request_id,
        "request_sha256": hashlib.sha256(request.content).hexdigest(),
    }
    if launch.get("schema_version") in {"sceneexpert.natural_train_visit.v1", "scenersi.qwen4.inference.v1"}:
        from scenesmith.scene_expert.experiment_identity import FIRST_VISIT_TRANSPORT
        # SDK per-role options have already resolved at this HTTP boundary.
        timeout = dict(request.extensions.get("timeout", {}))
        timeout["read"] = FIRST_VISIT_TRANSPORT["read_timeout_sec"]
        request.extensions["timeout"] = timeout
        row["http_read_timeout_sec"] = timeout["read"]
    if launch.get("schema_version") == "scenersi.qwen4.inference.v1":
        from scenesmith.scene_expert.qwen4.contract import check_request, require

        require(str(request.url) == launch["endpoint"] + "/chat/completions",
                "Q8 client escaped the observed gateway")
        check_request(json.loads(request.content), row["stage"], row["role"])
        request.extensions["q8_receipt"] = True
        if "q4_visit" in launch:
            request.extensions["q4_dispatch"] = row
    if "repair_policy" in launch:
        from scenesmith.scene_expert.slow_memory.repair_policy import capture_request
        capture_request(root, launch["repair_policy"], row, request)
    if "q4_visit" in launch:
        from .slow_memory.repair_policy import designer_route
        if designer_route(row):
            from .qwen4.designer_session import ACTIVE
            session = ACTIVE.get()
            if session is None:
                raise ValueError("missing Q4 Designer session")
            session.dispatch(row, request.content)
            request.extensions["designer_session"] = session
    _write(root, row["case_id"], request_id, "dispatch", row)
    observer = REPAIR_OBSERVER.get()
    if observer is not None:
        observer.request(row, request.content)
    # Correlation identifiers only. Never copy authorization headers or bodies.
    for key in (*context, "request_id"):
        request.headers[f"X-SceneExpert-{key.replace('_', '-')}"] = row[key]
    request.extensions[CAPTURE_SCHEMA] = (row["case_id"], request_id)


def _respond(root: Path, response: Any) -> None:
    receipt = response.request.extensions.get(CAPTURE_SCHEMA)
    if receipt is not None:
        case_id, request_id = receipt
        from scenesmith.scene_expert.slow_memory.repair_policy import capture_response
        extra = capture_response(root, case_id, request_id, response)
        if response.request.extensions.get("q8_receipt"):
            response.read()
            extra["response_sha256"] = hashlib.sha256(response.content).hexdigest()
            if row := response.request.extensions.get("q4_dispatch"):
                from .qwen4.visit import record_response

                record_response(root, row, response)
        _write(
            root,
            case_id,
            request_id,
            "response",
            {
                "case_id": case_id,
                "request_id": request_id,
                "http_status": response.status_code,
                **extra,
            },
        )

        if session := response.request.extensions.get("designer_session"):
            if response.status_code != 200:
                raise ValueError("unsuccessful Q4 response")
            session.receive(request_id, response.content)


def async_dispatch_hooks() -> dict:
    """Record HTTP attempts against the application invocation that owns them."""
    capture = _capture()
    if capture is None:
        return {}
    root, launch = capture

    async def request(value: Any) -> None:
        scope = _SCOPE.get()
        try:
            _begin(root, launch, value, scope)
        except Exception as exc:
            # Route checks can fail before _begin has attached any extensions.
            if "q4_visit" not in launch or scope is None:
                raise
            from .slow_memory.repair_policy import designer_route
            from .qwen4.designer_feedback import DesignerRequestError

            if not designer_route(scope):
                raise
            raise DesignerRequestError("dispatch", -1) from exc

    async def response(value: Any) -> None:
        from scenesmith.scene_expert.slow_memory.repair_policy import SCHEMA
        if SCHEMA in value.request.extensions or value.request.extensions.get("q8_receipt"):
            await value.aread()
        # Only classify after aread: a broken stream is still a transport failure.
        try:
            _respond(root, value)
        except Exception as exc:
            session = value.request.extensions.get("designer_session")
            if session is None:
                raise
            from .qwen4.designer_feedback import (
                DesignerResponseError,
                DesignerStatusError,
                FeedbackError,
            )
            if value.status_code != 200:
                raise DesignerStatusError("http", value.status_code) from exc
            if isinstance(exc, FeedbackError):
                raise DesignerResponseError(exc.category, exc.position) from exc
            raise DesignerResponseError("response", session.turn) from exc

    return {"request": [request], "response": [response]}


def sync_dispatch_options() -> dict:
    """Observe direct structured requests in their task-local role context."""
    capture = _capture()
    if capture is None:
        return {}
    from openai import DefaultHttpxClient

    root, launch = capture
    return {
        "http_client": DefaultHttpxClient(
            event_hooks={
                "request": [lambda req: _begin(root, launch, req, _SCOPE.get())],
                "response": [lambda res: _respond(root, res)],
            }
        )
    }


def structured_dispatch_identity(
    path: Path | None, *, stage: str, role: str, event: str
) -> dict | None:
    capture = _capture()
    if capture is None:
        return None
    if path is None:
        raise ValueError("structured model dispatch lacks a scene audit path")
    root, launch = capture
    identity = _decision(launch, path, stage or "scene", role, event)
    _decision_receipt(root, launch, identity, "started")
    return identity


def _decision_receipt(root: Path, launch: dict, identity: dict, state: str) -> None:
    _write(
        root,
        identity["case_id"],
        identity["decision_id"],
        "decision_start" if state == "started" else "decision_end",
        {
            "schema_version": CAPTURE_SCHEMA,
            **{
                key: launch[key]
                for key in ("plan_sha256", "arm", "job_uid", "worker_uid")
            },
            **identity,
            "state": state,
        },
    )


def finish_dispatch_decision(identity: dict | None, *, completed: bool) -> None:
    """Seal the logical outcome independently of the HTTP client callbacks."""
    if identity is not None:
        root, launch = _capture()
        _decision_receipt(
            root, launch, identity, "completed" if completed else "failed"
        )


@contextmanager
def structured_decision(identity: dict | None):
    token = _SCOPE.set(identity)
    try:
        yield
    finally:
        _SCOPE.reset(token)


@contextmanager
def routed_invocation(path: Path | None, *, stage: str, role: str, event: str):
    """Scope one SDK Runner invocation, including its retries and nested tools."""
    identity = structured_dispatch_identity(path, stage=stage, role=role, event=event)
    with structured_decision(identity):
        observer = REPAIR_OBSERVER.get()
        if observer is not None and identity is not None:
            observer.boundary("before", identity)
        try:
            yield identity["decision_id"] if identity is not None else None
        except BaseException:
            finish_dispatch_decision(identity, completed=False)
            raise
        else:
            if observer is not None and identity is not None:
                observer.boundary("runner", identity)
            finish_dispatch_decision(identity, completed=True)


def capture_files(output: Path, case_id: str, scene: Path) -> dict[str, str]:
    """Seal actual application files at native arm termination."""
    paths = list((output / "application_dispatch" / case_id).glob("*.json"))
    observations = output / "repair_boundaries" / case_id
    if observations.is_dir():
        paths.extend(observations.glob("*.json"))
        for name in ("worker_states/returned.json", "bank_admission.json", "worker_inventory.json"):
            if (output / name).is_file():
                paths.append(output / name)
    paths.extend((scene / "scene_expert/audit/llm_payloads").glob("*.json"))
    digests = {}
    for path in sorted(set(paths)):
        if not path.resolve().is_relative_to(output):
            raise ValueError("application evidence resolves outside its arm")
        digests[path.relative_to(output).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    if (output / "q4_order.json").is_file():
        from scenesmith.scene_expert.qwen4.visit import seal_paths
        digests.update(seal_paths(output))
    return digests
