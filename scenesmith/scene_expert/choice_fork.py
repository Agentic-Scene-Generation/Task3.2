"""Fork an allocated Qwen draw after one displayed, measured repair menu."""

from __future__ import annotations

import json
from pathlib import Path

from scenesmith.scene_expert.group_accounting import publish_once
from scenesmith.scene_expert.slow_memory.paired import digest, read_json
from scenesmith.scene_expert.slow_memory.paired_restoration import (
    compare_executable_state,
)


def without_seed(body: dict) -> dict:
    """Preserve every model-visible field and sampling setting apart from the draw seed."""
    return {k: v for k, v in body.items() if k != "seed"}


def offered_identity(slot: Path, state: dict, local_identity: str) -> str:
    """Bind each fresh native scene to the same allocated prestate before showing a menu."""
    snapshot = read_json(slot / "snapshot.json")
    compare_executable_state(
        snapshot["state"], state, snapshot, slot / "input_scene", slot / "B/scene"
    )
    if slot.name == "slot_00":
        return local_identity
    first = slot.parent / "slot_00"
    seal = read_json(first / "offered_request.json")
    if digest(snapshot) != seal["snapshot"]:
        raise ValueError("choice fork belongs to another prestate")
    return seal["menu"]["decision_id"]


def embedded_images(messages):
    """Yield original model-input images in message order, rejecting mutable references."""
    import base64
    import hashlib
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") in {"text", "input_text", "output_text"}:
                continue
            if part.get("type") not in {"image_url", "input_image"}:
                raise ValueError("unsupported modality at the choosing request")
            url = part.get("image_url")
            url = url.get("url") if isinstance(url, dict) else url
            if not isinstance(url, str) or not url.startswith("data:image/"):
                raise ValueError("choice media requires immutable inline image bytes")
            mime, sep, encoded = url.partition(";base64,")
            if not sep:
                raise ValueError("choice media lacks its base64 payload")
            data = base64.b64decode(encoded, validate=True)
            if not data:
                raise ValueError("empty choice image")
            yield part, data, dict(mime=mime[5:], sha256=hashlib.sha256(data).hexdigest(), size=len(data))


def build_seal(slot: Path, body: dict, prior: dict) -> dict:
    """Verify the actual SDK inspect reply, its tool result and the native remaining budget."""
    (offer_file,) = (slot / "joint_decisions").glob("*/offer.json")
    offer = read_json(offer_file)
    message = prior["response"]["choices"][0]["message"]
    (call,) = message["tool_calls"]
    if (
        call["function"]["name"] != "inspect_joint_repair"
        or json.loads(call["function"]["arguments"]) != {}
        or offer["call_id"] != call["id"]
    ):
        raise ValueError("choice fork needs one observed nonmutating inspector call")
    returned = body["messages"][-1]
    if (
        returned.get("role") != "tool"
        or returned.get("tool_call_id") != call["id"]
        or json.loads(returned["content"]) != offer["offer"]
    ):
        raise ValueError("choosing request differs from displayed native menu")
    remaining = without_seed(read_json(slot / "reservation.json"))
    remaining["model_calls"] -= 1
    remaining["tool_calls"] -= 1
    remaining["tokens"] -= prior["response"]["usage"]["total_tokens"]
    if min(remaining.values()) < 0:
        raise ValueError("shared prefix exceeds the reserved budget")
    return dict(
        protocol="offered_request.v1",
        snapshot=digest(read_json(slot / "snapshot.json")),
        first_request=without_seed(prior["request"]),
        inspect_response=prior["response"],
        choice_request=without_seed(body),
        media=[ref for _, _, ref in embedded_images(body["messages"])],
        menu=offer["offer"],
        task=offer["task"],
        remaining=remaining,
        policy=offer["budget"],
    )


class ChoiceFork:
    """Reuse only the source inspection. Each actual choice is independently sampled."""

    def __init__(self, slot: Path):
        self.slot = slot
        self.first = slot.parent / "slot_00"
        self.ordinal = 0

    def reply(self, body: dict):
        turn = self.ordinal
        self.ordinal += 1
        if turn > 1:
            return None
        path = self.first / "offered_request.json"
        if turn == 0:
            if self.slot == self.first:
                return None
            source = read_json(path)
            if without_seed(body) != source["first_request"]:
                raise ValueError("fork inspection input changed")
            return source["inspect_response"]
        (prior,) = read_json(self.slot / "http_bodies.json")
        seal = build_seal(self.slot, body, prior)
        if self.slot == self.first:
            publish_once(path, seal)
        elif seal != read_json(path):
            raise ValueError(
                "fork changed the shown menu, prefix, prestate or remaining budget"
            )
        publish_once(
            self.slot / "choice_branch.json",
            dict(
                source_slot="slot_00",
                seal_sha256=digest(seal),
                inspection="sampled" if self.slot == self.first else "replayed",
                choosing_request_sha256=digest(body),
            ),
        )
        return None


def verify_branch(slot: Path, unit: dict) -> str:
    """Rebuild the branch from original wire bytes before admitting a preference."""
    branch = read_json(slot / "choice_branch.json")
    wire = read_json(slot / "http_bodies.json")
    seal = build_seal(slot, wire[1]["request"], wire[0])
    first = slot.parent / "slot_00"
    first_wire = read_json(first / "http_bodies.json")
    source_seal = build_seal(first, first_wire[1]["request"], first_wire[0])
    if (
        source_seal != seal or branch["source_slot"] != first.name
        or branch["inspection"] != ("sampled" if slot == first else "replayed")
        or wire[1]["request"] != unit["request"]
        or seal != read_json(first / "offered_request.json")
        or branch["seal_sha256"] != digest(seal)
        or branch["choosing_request_sha256"] != digest(unit["request"])
    ):
        raise ValueError("choice branch is not bound to the common decision")
    return digest(seal)
