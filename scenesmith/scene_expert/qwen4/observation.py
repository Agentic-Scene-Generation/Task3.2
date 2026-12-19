"""Q4-only, lossless projection of native furniture observations."""

from __future__ import annotations

import base64
import io
import json
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Callable, Any

from .contract import sha
from .designer_feedback import FeedbackError, VIEW, _echo, _hash, _ordered

CAPTURE: ContextVar[Callable | None] = ContextVar("q4_observe", default=None)
PNG = "data:image/png;base64,"
VIEWS = ("0_top", "0_side")


def media(urls: list[str]) -> list[dict]:
    """Verify file type, decoded pixels and the two distinct camera inputs."""
    from PIL import Image

    records = []
    for i, (name, url) in enumerate(zip(VIEWS, urls, strict=True)):
        if not url.startswith(PNG):
            raise FeedbackError("encoding", i)
        raw = base64.b64decode(url[len(PNG) :], validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            if (
                image.format != "PNG"
                or image.size != (1536, 1536)
                or getattr(image, "is_animated", False)
            ):
                raise FeedbackError("encoding", i)
            pixels = sha(image.convert("RGB").tobytes())
        records.append(
            dict(
                view=name,
                sha256=sha(raw),
                rgb_sha256=pixels,
                size=len(raw),
                mime="image/png",
            )
        )
    if len({v["rgb_sha256"] for v in records}) != 2:
        raise FeedbackError("encoding", 1)
    return records


def render_urls(directory: Path) -> list[str]:
    """Use the frozen camera identifiers, never lexicographic file order."""
    from ..native_completion import FINAL_VIEW_NAMES

    paths = [p for p in directory.iterdir() if p.suffix.lower() == ".png"]
    if len(paths) != 2 or any(p.is_symlink() or not p.is_file() for p in paths):
        raise FeedbackError("encoding", -1)
    files = {p.stem: p for p in paths}
    if set(files) != set(VIEWS) or tuple(FINAL_VIEW_NAMES) != VIEWS:
        raise FeedbackError("encoding", -1)
    return [
        PNG + base64.b64encode(files[name].read_bytes()).decode("ascii")
        for name in VIEWS
    ]


def callback_parts(output: list) -> tuple[list[str], str]:
    """Read native ToolOutput objects or their JSON trace representation."""
    parts = [p if isinstance(p, dict) else p.model_dump(mode="json") for p in output]
    if [p.get("type") for p in parts] != ["image", "image", "text"] or not parts[2].get(
        "text"
    ):
        raise FeedbackError("result", -1)
    return [p["image_url"] for p in parts[:2]], parts[2]["text"]


def carrier(urls: list[str]) -> dict:
    """Add no user text or new task constraints."""
    return dict(
        role="user",
        content=[
            dict(type="image_url", image_url=dict(url=url, detail="auto"))
            for url in urls
        ],
    )


def version(scene: Any) -> str:
    """Bind the live RoomScene, including the identity and transforms of objects."""
    from ..slow_memory.repair_edits import _digest, _objects

    if scene is None or not (scene_hash := scene.content_hash()):
        raise FeedbackError("history", -1)
    return _digest([scene_hash, _objects(scene)])


def observation(ref: dict, cid: str, state: str, urls: list[str], text: str) -> dict:
    """Stamp the observed state before releasing the callback to the SDK."""
    return dict(
        **ref,
        call_id=cid,
        observed_ns=time.time_ns(),
        scene_sha256=state,
        views=media(urls),
        confirmation_sha256=_hash(text),
    )


def normalized(
    events: list, observations: dict, live: str | None, *, allow_trim: bool = True
) -> list:
    """Copy SDK inputs. Only an older frame may match the native trim placeholder."""
    clean = []
    for i, event in enumerate(events):
        if event.get("type") == "function_call_output":
            value = event["output"]
            cid = event["call_id"]
            if cid in observations:
                record = observations[cid]
                if not isinstance(value, list) or len(value) != 3:
                    raise FeedbackError("result", i)
                images = value[:2]
                trimmed = (
                    images == [dict(type="input_text", text="[image removed]")] * 2
                )
                if trimmed:
                    if not allow_trim or cid == live:
                        raise FeedbackError("encoding", i)
                else:
                    for part, view in zip(images, record["views"], strict=True):
                        url = part.get("image_url", "")
                        if (
                            part.get("type") != "input_image"
                            or not url.startswith(PNG)
                            or sha(base64.b64decode(url[len(PNG) :], validate=True))
                            != view["sha256"]
                        ):
                            raise FeedbackError("encoding", i)
                if (
                    value[2].get("type") != "input_text"
                    or _hash(value[2].get("text")) != record["confirmation_sha256"]
                ):
                    raise FeedbackError("result", i)
                event = dict(event, output=value[2]["text"])
            elif not isinstance(value, str):
                raise FeedbackError("result", i)
        clean.append(event)
    return clean


def result_slot(messages: list, position: int, cid: str) -> int:
    """Locate the end of the issuing batch, never split adjacent tool replies."""
    if type(position) is not int or not 0 <= position < len(messages):
        raise FeedbackError("history", -1)
    try:
        _, calls = _echo(messages[position])
        ids = [key for key, _, _ in calls]
        observers = [key for key, name, _ in calls if name == VIEW]
        if len(set(ids)) != len(ids) or observers != [cid]:
            raise ValueError("foreign observation")
        for j, key in enumerate(ids, position + 1):
            result = messages[j]
            if (
                set(result) != {"role", "tool_call_id", "content"}
                or result["role"] != "tool"
                or result["tool_call_id"] != key
                or not isinstance(result["content"], str)
                or not result["content"].strip()
            ):
                raise ValueError("missing or reordered result")
        end = position + 1 + len(ids)
        if end < len(messages) and messages[end].get("role") == "tool":
            raise ValueError("unexpected extra result")
        return end
    except (IndexError, KeyError, TypeError, ValueError, AttributeError):
        raise FeedbackError("result", position) from None


def echo(msg: dict) -> dict:
    """Canonical assistant envelope of a sealed Chat reply."""
    item = dict(role="assistant")
    if msg.get("tool_calls"):
        _echo(msg)
        item["tool_calls"] = [
            dict(
                id=c["id"],
                type="function",
                function=dict(
                    name=c["function"]["name"], arguments=c["function"]["arguments"]
                ),
            )
            for c in msg["tool_calls"]
        ]
    else:
        item["content"] = msg["content"]
    if "reasoning_content" in msg:
        item["reasoning_content"] = msg["reasoning_content"]
    return item


def check_sources(root: Path, dispatch: dict, messages: list, refs: list) -> set[int]:
    """Reopen the actual response and tie each projected assistant to its original turn."""
    from ..prospective_sources import verified_bytes
    from ..slow_memory.repair_wire import _read_json

    case = dispatch["case_id"]
    restored = set()
    last = -1
    used = set()
    for ref in refs:
        i = ref["position"]
        rid = ref["request_id"]
        if (
            rid in used
            or not last < i < len(messages)
            or len(rid) != 32
            or not all(c in "0123456789abcdef" for c in rid)
        ):
            raise FeedbackError("history", i)
        used.add(rid)
        last = i
        app = root / "application_dispatch" / case
        source = json.loads((app / f"{rid}.dispatch.json").read_bytes())
        response = json.loads((app / f"{rid}.response.json").read_bytes())
        if (
            source["stage"] != "furniture"
            or source["role"] != "designer"
            or source["event"]
            not in ("request_initial_design", "request_design_change")
            or any(
                source[key] != dispatch[key]
                for key in ("arm", "plan_sha256", "case_id", "job_uid", "worker_uid")
            )
            or source["decision_id"] != ref["decision_id"]
            or source["request_id"] != rid
            or source["designer_binding"]["turn"] != ref["turn"]
            or response["request_id"] != rid
            or response["response_sha256"] != ref["response_sha256"]
        ):
            raise FeedbackError("history", i)
        raw = verified_bytes(
            root / "repair_wire" / case / f"{rid}.response.json", ref["response_sha256"]
        )
        (choice,) = _read_json(raw)["choices"]
        msg = choice["message"]
        if (
            choice["finish_reason"] != ("tool_calls" if msg.get("tool_calls") else "stop")
            or msg.get("role") != "assistant"
            or _ordered(echo(msg)) != _ordered(messages[i])
        ):
            raise FeedbackError("echo", i)
        if "reasoning_content" in messages[i]:
            restored.add(i)
    if restored != {i for i, m in enumerate(messages) if "reasoning_content" in m}:
        raise FeedbackError("history", -1)
    return restored


def replay(root: Path, dispatch: dict, messages: list) -> set[int]:
    """Check the camera carrier against the issuing observation and raw SDK bytes."""
    context = dispatch["designer_context"]
    items = messages.copy()
    slot = context["slot"]
    frame = context["observation"]
    if frame is not None:
        if type(slot) is not int or not 0 < slot < len(items):
            raise FeedbackError("encoding", -1)
        image_message = items.pop(slot)
        urls = [p["image_url"]["url"] for p in image_message["content"]]
        if (
            image_message != carrier(urls)
            or media(urls) != frame["views"]
            or not frame["scene_sha256"]
            or frame["observed_ns"] <= 0
            or slot != result_slot(items, frame["position"], frame["call_id"])
            or not any(
                all(frame[k] == value for k, value in r.items())
                for r in context["sources"]
            )
        ):
            raise FeedbackError("encoding", slot)
        result = next(
            m for m in items[frame["position"] + 1 : slot]
            if m["tool_call_id"] == frame["call_id"]
        )
        if _hash(result["content"]) != frame["confirmation_sha256"]:
            raise FeedbackError("result", slot)
    elif slot is not None:
        raise FeedbackError("encoding", -1)
    return check_sources(root, dispatch, items, context["sources"])


def issued_frames(run: Path, case: str, calls: list) -> tuple[dict, set]:
    """Require a receipt in the very next model request, not a later observation."""
    frames = {}
    initial = set()
    for i, row in enumerate(calls):
        if row.get("initial_audit_only"):
            initial.add(row["decision_id"])
        for action in row["actions"]:
            if action.get("name") != "observe_scene":
                continue
            if i + 1 >= len(calls) or calls[i + 1]["decision_id"] != row["decision_id"]:
                raise FeedbackError("result", i)
            rid = calls[i + 1]["request_id"]
            dispatch = json.loads(
                (
                    run / "application_dispatch" / case / f"{rid}.dispatch.json"
                ).read_bytes()
            )
            frame = dispatch.get("designer_context", {}).get("observation")
            if (
                not frame
                or frame["call_id"] != action["id"]
                or any(
                    frame[k] != row[k]
                    for k in ("request_id", "decision_id", "response_sha256")
                )
            ):
                raise FeedbackError("result", i)
            frames[row["decision_id"], action["id"]] = frame
    return frames, initial


def sdk_confirmation(output: Any, frame: dict) -> str:
    """Project only after matching the independent native callback trace."""
    if not isinstance(output, list):
        raise FeedbackError("result", -1)
    urls, text = callback_parts(output)
    if media(urls) != frame["views"] or _hash(text) != frame["confirmation_sha256"]:
        raise FeedbackError("result", -1)
    return text
