"""Reserve capacity before each native SDK response and debit actual model usage."""

from __future__ import annotations

import math
from pathlib import Path
from time import monotonic

from scenesmith.scene_expert.slow_memory.paired import read_json, write_json


def metered_provider(provider, slot: Path):
    """Wrap a single isolated Designer. Refuse unsupported streamed execution."""
    from agents.models.interface import Model, ModelProvider

    reservation = read_json(slot / "reservation.json")
    remaining = {k: reservation[k] for k in ("model_calls", "tokens", "tool_calls")}
    events = []

    class Meter(Model):
        def __init__(self, model):
            self.model = model

        async def get_response(self, *args, **kwargs):
            if (
                remaining["model_calls"] <= 0
                or remaining["tokens"] < reservation["model_context_tokens"]
            ):
                raise ValueError("insufficient group budget for a complete request")
            remaining["model_calls"] -= 1
            event = {"completed": False}
            events.append(event)
            write_json(slot / "service.json", events)
            started = monotonic()
            try:
                response = await self.model.get_response(*args, **kwargs)
            finally:
                event["service_sec"] = monotonic() - started
                write_json(slot / "service.json", events)
            tokens = response.usage.total_tokens
            calls = sum(item.type == "function_call" for item in response.output)
            if (
                type(tokens) is not int
                or not 0 < tokens <= reservation["model_context_tokens"]
            ):
                raise ValueError(
                    "native token usage is absent or exceeds loaded service context"
                )
            event.update(completed=True, tokens=tokens, requested_tools=calls)
            write_json(slot / "service.json", events)
            remaining["tokens"] -= tokens
            spent_inside_tool = 0
            for receipt in (slot / "joint_decisions").glob("*/outcome.json"):
                spent_inside_tool += len(read_json(receipt)["calls"])
            if calls > remaining["tool_calls"] - spent_inside_tool:
                raise ValueError("tool-call budget exhausted before dispatch")
            remaining["tool_calls"] -= calls
            return response

        def stream_response(self, *args, **kwargs):
            raise ValueError("group slot requires a nonstreaming SDK response")

    class Provider(ModelProvider):
        def get_model(self, model_name):
            return Meter(provider.get_model(model_name))

    return Provider()


def service_cost(slot: Path):
    events = (
        read_json(slot / "service.json") if (slot / "service.json").is_file() else []
    )
    if not events or any(
        e.get("completed") is not True
        or not math.isfinite(e.get("service_sec", -1))
        or e["service_sec"] < 0
        for e in events
    ):
        return None
    return dict(
        service_sec=sum(e["service_sec"] for e in events),
        tokens=sum(e["tokens"] for e in events),
        model_calls=len(events),
        tool_calls=sum(e["requested_tools"] for e in events),
    )
