"""Independent, disconnected readback of B's *synthetic* two-arm protocol v1 only."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace

from .restore_check import MOVE, disconnect
from .contract import digest, require, sha

READ = "get_current_scene_state"


def _views(history: list) -> list:
    from PIL import Image

    require(
        [m.get("role", m.get("type")) for m in history]
        == ["user", "function_call", "function_call_output", "assistant", "user"]
        and history[1]["name"] == READ
        and history[1]["call_id"]
        and history[1]["call_id"] == history[2]["call_id"],
        "history order",
    )
    views = []
    for i, msg in enumerate((history[0], history[-1])):
        images = [p for p in msg["content"] if p["type"] == "input_image"]
        for view, entry in zip(("top", "side"), images, strict=True):
            mime, data = entry["image_url"].split(",", 1)
            require(mime == "data:image/png;base64", "external image")
            with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as image:
                require(image.format == "PNG", "expected PNG")
                views.append(
                    dict(
                        round=i,
                        view=view,
                        mode=image.mode,
                        size=list(image.size),
                        pixels_sha256=sha(image.tobytes()),
                    )
                )
    return views


def read_fixture(manifest: dict, arm: str) -> tuple:
    """Read six externally pinned members, dereferencing no paths from event names."""
    from ..astra.responses_wire import parse

    require(
        arm in ("M", "P")
        and manifest["scope"] == "synthetic offline only"
        and manifest["approved"] is False
        and manifest["training"] is False
        and manifest["summary"]["protocol_only"] is True,
        "synthetic only",
    )
    root = Path(manifest["location"])
    require(root.is_absolute() and root.resolve() == root, "redirected root")
    pins = manifest["sha256"]

    def read(name: str) -> dict:
        path = root / name
        require(
            path.resolve() == path
            and path.is_file()
            and path.stat().st_size <= 16 << 20,
            "unsafe member",
        )
        raw = path.read_bytes()
        require(sha(raw) == pins[name], name)
        return parse(raw)

    events = read("review/events.json")
    ledger = read("review/accounting.json")
    idx = read("review/evidence_index.json")
    run = manifest["summary"]["run_id"]
    require(
        idx["run_id"] == ledger["run_id"] == run == root.name
        and idx["schema_version"] == "scenersi.b.offline.v1"
        and idx["training"] is idx["official_test"] is False
        and idx["development_only"] is True
        and idx["purpose"] == ledger["purpose"] == "offline_protocol"
        and idx["events_sha256"] == pins["review/events.json"]
        and idx["accounting_sha256"] == pins["review/accounting.json"],
        "index or purpose",
    )
    mock = ledger["mock"]
    require(
        ledger["real_requests"]
        == ledger["real_cost"]
        == mock["pending_unknown"]
        == mock["pending_cost"]
        == 0
        and set(mock["arms"]) == set("XYMP")
        and all(x["closed"] is True for x in mock["arms"].values()),
        "usage unresolved",
    )
    point = read("private/point.json")
    room = root / "private" / "Y" / "room"
    require(
        room.resolve() == room
        and str(room) == point["room"]
        and point["request"]["input"] == point["session"]
        and point["request"]["tools"] == point["tools"]
        and point["images"] == _views(point["session"])
        and point["budget"]["roles"]["designer"] > 0,
        "point or session",
    )
    baseline = sha(
        json.dumps(point["request"], ensure_ascii=False, separators=(",", ":")).encode()
    )
    records = {}
    for label, event in zip(("M", "P"), events, strict=True):
        name = f"private/{label}.json"
        item = read(name)
        require(
            all(
                point[k] == item[k]
                for k in ("room", "seed", "tools", "session", "images", "budget")
            )
            and item["point_sha256"]
            == pins["private/point.json"]
            == manifest["summary"]["point"]
            and item["baseline"] == baseline == manifest["summary"]["baseline"]
            and item["tool"] == MOVE
            and item["call_id"]
            and item["call_id"] != point["session"][1]["call_id"],
            "foreign state or action",
        )
        expected = dict(
            event_id=label,
            run_id=run,
            arm=label,
            step=1,
            purpose="offline_protocol",
            provenance_chain=["Astra", "mock"],
            tool=MOVE,
            evidence_sha256=pins[name],
            pre_sha256=digest(item["before"]["state"]),
            post_sha256=digest(item["after"]["state"]),
            arguments_sha256=digest(item["arguments"]),
            result_sha256=digest(item["receipt"]),
        )
        require(digest(event) == digest(expected), "event mapping")
        records[label] = item
    m, p = records["M"], records["P"]
    require(
        m["call_id"] != p["call_id"]
        and m["before"] == p["before"]
        and m["wire"] != p["wire"],
        "reused receipt or unequal prestate",
    )
    return room, point, records[arm]


async def verify(room: Path, point: dict, item: dict, scratch: Path) -> dict:
    """Recreate the private branch, checking real schemas, SDK result and full state."""
    from hydra import initialize_config_dir, compose
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools
    from ..slow_memory.repair_fork import restore
    from ..slow_memory.repair_index import snapshot
    from ..slow_memory.repair_edits import _digest

    frame = point["before"]
    state = frame["state"]
    for row in [state["room_geometry"] or {}, *state["objects"].values()]:
        for key in ("geometry_path", "sdf_path"):
            if row.get(key):
                require(
                    (room / row[key]).resolve(strict=True).is_relative_to(room),
                    "asset escape",
                )
    scene = restore(
        dict(room=room, frames=dict(before=frame), hashes=dict(before=_digest(state)))
    )
    scene.scene_dir = scratch
    version, values, gauss = point["random"]
    random.setstate((version, tuple(values), gauss))
    with initialize_config_dir(
        version_base=None,
        config_dir=str(Path(__file__).resolve().parents[3] / "configurations"),
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    move = FurnitureTools(scene=scene, asset_manager=None, cfg=cfg).tools[MOVE]
    observe = SceneTools(scene, cfg).tools[READ]
    for native, recorded in zip((observe, move), point["tools"], strict=True):
        require(
            native.name == recorded["name"]
            and recorded["type"] == "function"
            and native.strict_json_schema == recorded["strict"]
            and native.params_json_schema == recorded["parameters"],
            "native schema",
        )

    def check(phase: str) -> str:
        actual = dict(
            **snapshot(scene, room),
            room_id=str(scene.room_id),
            room_type=scene.room_type,
        )
        require(digest(actual) == digest(item[phase]), phase + " native state")
        return digest(actual["state"])

    before = check("before")
    reply = json.loads(
        await move.on_invoke_tool(
            SimpleNamespace(context=None, tool_call_id=item["call_id"]),
            json.dumps(item["arguments"], allow_nan=False),
        )
    )
    require(
        reply["success"] is True and digest(reply) == digest(item["receipt"]),
        "native receipt",
    )
    after = check("after")
    require(before != after, "no native change")
    return dict(
        before=before,
        after=after,
        receipt=digest(reply),
        views=len(point["images"]),
        requests=0,
        trainable=0,
        network="seccomp",
        delivery_verified=False,
        wire_reconstructed=False,
    )


def main() -> None:
    """Read the external synthetic manifest and write only an audit digest."""
    _, path, pin, arm, out = sys.argv
    disconnect()
    from ..astra.responses_wire import parse

    raw = Path(path).read_bytes()
    require(sha(raw) == pin, "fixture manifest changed")
    args = read_fixture(parse(raw), arm)
    with tempfile.TemporaryDirectory() as scratch:
        result = asyncio.run(verify(*args, Path(scratch)))
    with Path(out).open("x") as stream:
        json.dump(dict(result, manifest=pin, arm=arm), stream)


if __name__ == "__main__":
    main()
