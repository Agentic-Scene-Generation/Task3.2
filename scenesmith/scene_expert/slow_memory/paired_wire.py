"""Task-local capture at the actual HTTP request boundary, after SDK filtering."""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator

from scenesmith.scene_expert.slow_memory.paired import EXPECTED_MODEL, write_json

_target: ContextVar[Path | None] = ContextVar("sceneexpert_pair_wire", default=None)
_observer: ContextVar[Any] = ContextVar("sceneexpert_pair_observer", default=None)
_sampler: ContextVar[Any] = ContextVar("sceneexpert_pair_scope_sampler", default=None)
_expected: ContextVar[dict[str, Any] | None] = ContextVar(
    "sceneexpert_pair_expected", default=None
)


@contextmanager
def capture_wire(
    candidate_dir: Path | None,
    *,
    observer: Any = None,
    expected_request: dict[str, Any] | None = None,
    scope_sampler: Any = None,
) -> Iterator[None]:
    token = _target.set(candidate_dir)
    observer_token = _observer.set(observer)
    expected_token = _expected.set(expected_request)
    sampler_token = _sampler.set(scope_sampler)
    try:
        yield
    finally:
        _sampler.reset(sampler_token)
        _expected.reset(expected_token)
        _observer.reset(observer_token)
        _target.reset(token)


def wrap_pair_provider(provider: Any) -> Any:
    """Observe native model results only inside a direct-decision collection."""
    sampler = _sampler.get()
    if sampler is not None:
        from scenesmith.scene_expert.slow_memory.scope_sampling import (
            ScopeSamplingProvider,
        )

        return ScopeSamplingProvider(provider, sampler)
    observer = _observer.get()
    if not callable(getattr(observer, "observe_response", None)):
        return provider
    from scenesmith.scene_expert.slow_memory.decision_pair import DecisionProvider

    return DecisionProvider(provider, observer)


def client_options(*, dispatch_hooks: dict | None = None) -> dict[str, Any]:
    """Keep the normal SDK client unchanged when collection is disabled."""
    destination = _target.get()
    import os
    playback = None
    if os.getenv("SCENEEXPERT_GROUP_OUTPUT") or os.getenv("SCENEEXPERT_CHOICE_FORK"):
        from scenesmith.scene_expert.group_scene import transport
        playback = transport()
    if destination is None and not dispatch_hooks and playback is None:
        return {}
    from openai import DefaultAsyncHttpxClient

    observer = _observer.get()
    expected = _expected.get()
    sampler = _sampler.get()

    async def on_request(request: Any) -> None:
        if not request.url.path.endswith("/chat/completions"):
            return
        payload = json.loads(request.content)
        if payload.get("model") != EXPECTED_MODEL:
            raise ValueError("paired collection observed a different request model")
        if callable(getattr(observer, "observe_request", None)):
            ordinal = observer.observe_request(payload)
            if type(ordinal) is int:
                request.extensions["sceneexpert_wire_ordinal"] = ordinal
            return
        if sampler is not None:
            sampler.observe_request(payload)
        path = destination / "first_request.json"
        if not path.exists():
            if expected is not None and payload != expected:
                raise ValueError("shadow decision request differs before execution")
            # Request body only; credentials in HTTP headers are never persisted.
            write_json(path, payload)

    hooks = dict(dispatch_hooks or {})
    if destination is not None:
        hooks["request"] = [on_request, *hooks.get("request", [])]
    if callable(getattr(observer,"observe_http_response",None)):
        async def on_response(response):
            if response.request.url.path.endswith("/chat/completions"):
                await observer.observe_http_response(response)
        hooks["response"]=[*hooks.get("response",[]),on_response]
    if os.environ.get("SCENEEXPERT_GROUP_METER") and destination is not None:
        from scenesmith.scene_expert.slow_memory.paired import read_json
        path = Path(os.environ["SCENEEXPERT_GROUP_METER"]) / "http_bodies.json"
        async def archive_response(response):
            if not response.request.url.path.endswith("/chat/completions") or response.status_code != 200:
                return
            await response.aread()
            records = read_json(path) if path.is_file() else []
            records.append(dict(request=json.loads(response.request.content),response=response.json()))
            write_json(path,records)
        hooks["response"] = [*hooks.get("response",[]),archive_response]
    options = {"transport":playback()} if playback is not None else {}
    if os.getenv("SCENEEXPERT_NATURAL_VISIT_ROOT"):
        from scenesmith.scene_expert.experiment_identity import FIRST_VISIT_TRANSPORT

        timeout = FIRST_VISIT_TRANSPORT["read_timeout_sec"]
        return {"timeout": timeout, "http_client": DefaultAsyncHttpxClient(event_hooks=hooks, timeout=timeout, **options)}
    return {"http_client": DefaultAsyncHttpxClient(event_hooks=hooks, **options)}
