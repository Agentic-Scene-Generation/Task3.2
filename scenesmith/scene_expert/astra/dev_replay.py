"""Serialized native recovery points and exactly one developer intervention.

The SDK may reserialize Python objects. Check the bytes reaching HTTPX, not
an unordered JSON digest or an approximation of the SDK prompt.
"""

from __future__ import annotations

import base64
import io
import json
import random
from pathlib import Path
from typing import Any

from .dev_memory import Card, Opportunity, first_opportunity, slots
from .responses_wire import digest, parse, require, sha, validate_body


def encode(item: object) -> bytes:
    """HTTPX compact JSON, retaining all key and list order."""
    return json.dumps(
        item, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def pictures(history: list) -> list:
    """Decode the actual inline PNGs. Hash dimensions, mode, pixels and order."""
    from PIL import Image

    images = []
    paired_tool_output = False
    for message in history:
        parts = (
            message.get("output")
            if message.get("type") == "function_call_output"
            else message.get("content")
        )
        if not isinstance(parts, list):
            continue
        count = sum(
            isinstance(v, dict) and v.get("type") == "input_image" for v in parts
        )
        if message.get("type") == "function_call_output" and count:
            require(count == 2 and len(images) % 2 == 0, "unpaired observation")
            paired_tool_output = True
        for part in parts:
            if not isinstance(part, dict) or part.get("type") != "input_image":
                continue
            head, encoded = part["image_url"].split(",", 1)
            require(head == "data:image/png;base64", "nonlocal image")
            with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as im:
                require(im.format == "PNG", "PNG required")
                i = len(images)
                images.append(
                    {
                        "round": i // 2,
                        "view": ("top", "side")[i % 2],
                        "mode": im.mode,
                        "size": list(im.size),
                        "pixels_sha256": sha(im.tobytes()),
                    }
                )
    require(
        (len(images) >= 4 or paired_tool_output) and len(images) % 2 == 0,
        "missing paired views",
    )
    return images


class Intervention:
    """One branch. A retry or an injected follow-up is a protocol failure."""

    def __init__(
        self, arm: str, card: Card, stream: list[Opportunity], pre: str, baseline: bytes
    ):
        point = first_opportunity(card, stream)
        require(
            arm in ("M", "P") and point and point == stream[-1] and point.pre == pre,
            "not the first legal fork",
        )
        body = parse(baseline)
        require(
            body["input"] and baseline == encode(body) and body.get("tools"),
            "missing wire baseline",
        )
        self.original = sha(baseline)
        self.arm, self.event = arm, card.event
        self.slot = slots(card, point)[arm]
        self.item = {"role": "developer", "content": self.slot}
        require(
            not any(
                x.get("role") == "developer" and x.get("content") == self.slot
                for x in body["input"]
            ),
            "preexisting slot",
        )
        self.sent = False
        self.wire = ""

    def decorate(self, stage: str, role: str, event: str, items: list) -> list:
        """Do not change the SDK session. Never sanitize the model's natural echoes."""
        if self.sent:
            return items
        require(
            (stage, role, event) == ("furniture", "designer", self.event)
            and isinstance(items, list),
            "wrong trigger",
        )
        return [*items, dict(self.item)]

    def check(
        self, identity: dict, raw: bytes, *, check_only: bool = False
    ) -> str | None:
        """Compare the entire unperturbed byte stream including images and schemas."""
        b = parse(raw)
        items = b["input"]
        require(
            identity["arm"] == self.arm and isinstance(items, list), "foreign branch"
        )
        count = sum(
            x.get("role") == "developer" and x.get("content") == self.slot
            for x in items
        )
        if self.sent:
            require(count == 0, "repeated intervention")
            return None
        require(
            count == 1
            and items[-1] == self.item
            and encode(b) == raw
            and (identity["stage"], identity["role"], identity["event"])
            == ("furniture", "designer", self.event),
            "unbound slot",
        )
        items.pop()
        require(sha(encode(b)) == self.original, "baseline byte drift")
        if not check_only:
            self.sent = True
            self.wire = sha(raw)
        return digest(self.slot)


def freeze_point(
    scene: Any,
    room: Path,
    rt: Any,
    request: bytes,
    *,
    seed: int,
    version: str,
    budget: dict,
    source: dict,
    layout: dict,
    image_policy: dict,
) -> bytes:
    """Seal a pre-dispatch request and the native state to which its tools refer.

    Call at the first eligible boundary, after the authorised image filter.
    Nothing from the future reply or either branch enters this structure.
    """
    import numpy as np

    from scenesmith.scene_expert.slow_memory.repair_index import snapshot

    from .provider import _history

    require(
        room.is_absolute()
        and room.resolve() == room
        and rt.arm == "Y"
        and not hasattr(rt, "intervention")
        and not rt.slot,
        "wrong receiver",
    )
    b = parse(request)
    validate_body(b, budget["per_output"])
    require(
        encode(b) == request and b["tools"] and isinstance(b["input"], list),
        "invalid request encoding",
    )
    history = b["input"]
    results = {**rt.results, **rt.filtered}
    _history(history, rt.groups, results, ("furniture", "designer"))
    frame = snapshot(scene, room)
    frame.update(room_id=str(scene.room_id), room_type=scene.room_type)
    rng = np.random.get_state()
    return encode(
        {
            "room": str(room),
            "before": frame,
            "request": b,
            "session": history,
            "groups": rt.groups,
            "results": results,
            "images": pictures(history),
            "tools": b["tools"],
            "random": random.getstate(),
            "numpy_random": [rng[0], rng[1].tolist(), *rng[2:]],
            "seed": seed,
            "version": version,
            "budget": budget,
            "entry": [
                "floor_plan",
                "furniture",
                "wall_mounted",
                "ceiling_mounted",
                "manipuland",
            ],
            "provider_randomness": "uncontrolled",
            "source": source,
            "layout": digest(layout),
            "image_policy": image_policy,
        }
    )


def restore_point(raw: bytes, pin: str, workspace: Path) -> tuple[dict, Any]:
    """Deserialize a private copy, verify native asset references and reset RNG."""
    from scenesmith.scene_expert.slow_memory.repair_edits import _digest
    from scenesmith.scene_expert.slow_memory.repair_fork import restore

    require(sha(raw) == pin, "point changed")
    p = parse(raw)
    f = p["before"]
    room = Path(p["room"])
    require(
        room.is_absolute()
        and room.resolve() == room
        and room not in workspace.resolve().parents,
        "non-isolated workspace",
    )
    require(
        p["images"] == pictures(p["session"])
        and p["tools"] == p["request"]["tools"]
        and p["request"]["input"] == p["session"]
        and sum(p["budget"]["roles"].values()) > 0
        and p["entry"]
        == ["floor_plan", "furniture", "wall_mounted", "ceiling_mounted", "manipuland"],
        "changed prefix",
    )
    validate_body(p["request"], p["budget"]["per_output"])
    scene = restore(
        {
            "room": room,
            "frames": {"before": f},
            "hashes": {"before": _digest(f["state"])},
        }
    )
    require(digest(scene.to_state_dict()) == digest(f["state"]), "native restore drift")
    workspace.mkdir(mode=0o700)
    scene.scene_dir = workspace
    v, state, gauss = p["random"]
    random.setstate((v, tuple(state), gauss))
    import numpy as np

    name, keys, *other = p["numpy_random"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), *other))
    return p, scene


def attach(
    runtime: Any, p: dict, card: Card, stream: list[Opportunity], pin: str
) -> None:
    """Bind a verified receiver prefix to a fresh process before the first SDK call."""
    require(
        not runtime.closed
        and not runtime.groups
        and not runtime.slot
        and not hasattr(runtime, "intervention")
        and not hasattr(runtime, "repair")
        and p["budget"] == runtime.ledger.seg.model_dump(exclude={"run"}),
        "foreign receiver",
    )
    runtime.intervention = Intervention(
        runtime.arm, card, stream, pin, encode(p["request"])
    )
    runtime.groups = {
        i: (tuple(role), seq, parts, calls)
        for i, (role, seq, parts, calls) in p["groups"].items()
    }
    runtime.prefix_length = max((v[1] for v in runtime.groups.values()), default=0)
    runtime.results = dict(p["results"])
    with runtime.ledger.transaction() as db:
        require(
            not any(
                r["kind"] in ("sent", "retrieval") for r in runtime.ledger.records(db)
            ),
            "receiver already used",
        )
        runtime.ledger.log(
            db,
            "retrieval",
            arm=runtime.arm,
            run=runtime.run,
            parent=pin,
            slot=digest(runtime.intervention.slot),
            card=card.evidence,
        )
