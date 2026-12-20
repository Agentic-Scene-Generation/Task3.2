"""Read-only rehearsal of the first D opportunity in one live Q8 Designer invocation.

The observer records a pending request before transport. Only a MockTransport can
exercise continuation here. The production D command remains independently signed.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from control import d_geometry, d_prepare, d_render
from control import d_provider as dp
from scenesmith.scene_expert import natural_visit
from scenesmith.scene_expert import routing_dispatch as routing
from scenesmith.scene_expert.group_accounting import MUTATIONS
from scenesmith.scene_expert.qwen4 import designer_feedback as feedback
from scenesmith.scene_expert.qwen4 import designer_intent as intent
from scenesmith.scene_expert.qwen4 import designer_session as sdk
from scenesmith.scene_expert.qwen4 import observation as vision
from scenesmith.scene_expert.qwen4 import visit
from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e
from scenesmith.scene_expert.slow_memory.opsd import fast_v2 as f
from scenesmith.scene_expert.slow_memory.opsd.schema import check, digest


class Parent:
    """A frozen cold origin. Geometry names select assets, never future instance identities."""

    def __init__(self, draft: bytes, root: Path, seat: str, table: str):
        from scenesmith.agent_utils.room import RoomScene, SceneObject

        self.draft = draft
        self.root = root
        source = f._read_json(draft)
        self.site = source["site"]
        self.geometry = d_prepare.Geometry.model_validate_json(
            e._wire(source["geometry"])
        )
        self.seat, self.table = seat, table
        check(
            self.geometry.partner == seat
            and self.geometry.table == table
            and seat != table
            and seat == self.site["duty"]["required_asset"],
            "unbound prefix selectors",
        )
        check(
            self.site["admission"] == {"records": {"success": [], "failure": []}}
            and not self.site.get("preview"),
            "prefix requires cold origin",
        )
        self.spec = f._read_json(source["visit"].encode())
        self.policy = source["policy"]
        visit.validate_binding(self.spec, self.policy)
        self.text = self.site["room"]["text_description"]
        check(
            self.spec["purpose"] == "natural_first_visit"
            and self.spec["fast_condition"] == "cold_empty"
            and self.spec["training_authorized"] is False
            and self.spec["arm_order"] == ["base"]
            and not self.spec.get("prior_assignment")
            and self.spec["target"]["geometry_source"] == "fresh_text"
            and self.spec["target"]["prompt_sha256"]
            == self.site["origin"]
            == digest(self.text.encode())
            and self.site["assignment"] == self.spec["assignment_id"]
            and self.text in self.site["prompt"]
            and self.spec["policy_content_sha256"]
            == natural_visit.row_sha256(self.policy)
            and not any(
                self.policy.get(k)
                for k in ("adapter_model", "adapter_sha256", "adapter_scale")
            ),
            "wrong visit or policy",
        )
        self.assets = [
            SceneObject.from_dict(self.site["assets"][key], scene_dir=root)
            for key in self.site["visible"]
        ]
        self.resolve = dp.catalog(self.assets, tuple(self.site["visible"]))
        self.inventory = dp.asset_rows(self.assets)
        check(
            set(self.site["assets"]) == set(self.site["visible"]),
            "unregistered catalog",
        )
        self.initial = RoomScene(None, root)
        self.initial.restore_from_state_dict(self.site["room"])
        first = e.Snapshot.read(self.initial, 0, self.resolve)
        check(
            all(x.asset in {"floor", "wall"} for x in first.objects), "prefilled parent"
        )
        self.initial_bytes = e._wire(dp.room_frame(self.initial))
        geo = self.geometry
        self.files = d_prepare._assets(root, self.site)
        d_geometry.measure(root, self.site, self.files, geo.limits.uncertainty_m)
        d_render.profile(self.site["config"])
        boundary = self.site["room"]["room_geometry"]
        xs, ys = zip(*boundary["footprint_vertices"], strict=True)
        rect = (min(xs), min(ys), max(xs), max(ys))
        check(
            len(xs) == 4
            and len(set(xs)) == len(set(ys)) == 2
            and len(set(zip(xs, ys))) == 4
            and all((xs[i] == xs[i - 1]) != (ys[i] == ys[i - 1]) for i in range(4)),
            "unsupported prefix boundary",
        )
        d_geometry.entrances(
            root, boundary, self.files, rect, geo.passages, geo.limits.uncertainty_m
        )
        d_geometry.distinct(geo.options, geo.limits)
        self.remaining = sorted(self.site["duty"]["remaining"])
        check(
            self.remaining
            and all(
                sorted(p.asset for p in group) == self.remaining
                for group in geo.options
            ),
            "incomplete options",
        )

    def local_draft(self, record: dict, seat: str, table: str) -> bytes:
        """Bind a derived unsigned D draft to the exact pre-action state and observed identities."""
        draft = f._read_json(self.draft)
        draft["site"].update(room=record["room"], room_matrices=record["matrices"])
        draft["geometry"].update(partner=seat, table=table)
        return e._wire(draft)

    def assess(self, record: dict, *, listed: bool, viewed: bool, missed: bool) -> dict:
        """Consult the strict initial readers only when the declared roles exist."""
        room = record["room"]
        scene = dp.restore_room(room, self.root, record["matrices"])
        snap = e.Snapshot.read(scene, 0, self.resolve)
        seats = [o.identity for o in snap.objects if o.asset == self.seat]
        tables = [o.identity for o in snap.objects if o.asset == self.table]
        if missed or len(seats) > 1:
            return {"status": "ALREADY_PLACED"}
        if not {self.seat, self.table, *self.remaining} <= set(self.site["visible"]):
            return {"status": "MISSING_ASSET"}
        if not seats or not tables:
            return {"status": "NO_OPPORTUNITY"}
        check(len(tables) == 1, "ambiguous table")
        if not (listed and viewed):
            return {"status": "NEEDS_OBSERVATION"}
        draft = self.local_draft(record, seats[0], tables[0])
        data, programs, report = d_prepare.build(draft, self.root)
        site = dp.Site.model_validate_json(e._wire(f._read_json(data)["site"]))
        check(report["files"] == self.files, "prefix dependency drift")
        rows = [
            dp.prepared_reader(self.root, site, key, code)(snap.encode(), "initial")
            for key, code in programs.items()
        ]
        check(
            all(
                r
                and r.state == snap.state
                and r.target is False
                and r.survivors is not None
                for r in rows
            )
            and rows[0].guards == rows[1].guards
            and rows[0].survivors == rows[1].survivors,
            "unconfirmed opportunity",
        )
        status = (
            "UNSAFE_PARENT"
            if rows[0].guards.safe is False
            else "READY"
            if len(rows[0].survivors) >= 2
            else "NO_SPACE"
        )
        check(rows[0].guards.safe is not None, "unknown parent")
        return {
            "status": status,
            "options": rows[0].survivors,
            "all_options": report["options"],
            "readers": list(programs),
            "partner": seats[0],
            "table": tables[0],
            "draft": digest(draft),
        }


class Blobs:
    """Content-addressed originals. A checkpoint digest authenticates the ordered inventory."""

    def __init__(self, root: Path):
        self.root = root

    def put(self, raw: bytes) -> str:
        pin = digest(raw)
        path = self.root / pin
        try:
            with path.open("xb") as out:
                out.write(raw)
        except FileExistsError:
            check(self.get(pin) == raw, "changed evidence")
        return pin

    def get(self, pin: str) -> bytes:
        import re

        check(re.fullmatch("[0-9a-f]{64}", pin), "invalid evidence reference")
        return e._pinned(self.root / pin, pin)

    def json(self, pin: str) -> Any:
        return f._read_json(self.get(pin))


def _catalog(value: str, parent: Parent) -> bool:
    record = f._read_json(value.encode())
    return (
        isinstance(record, dict)
        and record.get("success") is True
        and type(record.get("count")) is int
        and record["count"] == len(parent.inventory)
        and e._wire(record.get("assets")) == e._wire(parent.inventory)
    )


def _added(before: e.Snapshot, after: e.Snapshot, call: dict, result: str) -> None:
    """Verify the actual native receipt against an independently restored transform."""
    name = call["function"]["name"]
    if name not in MUTATIONS:
        check(before == after, "read changed the scene")
        return
    receipt = f._read_json(result.encode())
    check(type(receipt.get("success")) is bool, "unknown write receipt")
    if not receipt["success"]:
        check(
            before.objects == after.objects and before.state == after.state,
            "failed write changed state",
        )
        return
    args = f._read_json(call["function"]["arguments"].encode())
    obj = receipt["object_id"]
    check(before.changes(after) == (obj,), "wrong affected instance")
    if name == "remove_furniture_tool":
        check(
            args["object_id"] == obj and obj in before.ids and obj not in after.ids,
            "wrong removal",
        )
        return
    check(
        name in (f.ADD, "move_furniture_tool", "snap_to_object_tool"),
        "unsupported prefix mutation",
    )
    if name == f.ADD:
        check(
            obj not in before.ids
            and receipt.get("has_geometry") is True
            and receipt.get("asset_id") == args["asset_id"],
            "wrong addition",
        )
    else:
        check(obj in before.ids and args["object_id"] == obj, "wrong move")
    posed = dp.poses(after.encode())[obj]
    rp = receipt.get("position", receipt.get("new_position"))
    rr = receipt.get("rotation", receipt.get("new_rotation"))
    check(
        isinstance(rp, dict)
        and isinstance(rr, dict)
        and (name != f.ADD or posed.asset_id == args["asset_id"])
        and all(getattr(posed, k) == rp[k] for k in ("x", "y", "z"))
        and all(
            f.same_angle(getattr(posed, k), rr[k]) for k in ("roll", "pitch", "yaw")
        ),
        "receipt/geometry mismatch",
    )


def _program(*, signed: bool = False) -> dict[str, str]:
    """Fingerprint the prefix, native visit, observation and geometry implementations."""
    from . import d_native, d_read_poly, d_read_sat, d_shell

    sources = (
        d_native,
        d_prepare,
        dp,
        d_geometry,
        d_shell,
        d_render,
        d_read_poly,
        d_read_sat,
        visit,
        sdk,
        feedback,
        intent,
        vision,
        routing,
        natural_visit,
        e,
        f,
    )
    files = [Path(__file__), *(Path(module.__file__) for module in sources)]
    scene_root = Path(__file__).resolve().parents[1] / "scenesmith"
    # A read-only verifier needs the exact source bytes, not the retrieval server dependencies.
    files.extend(
        scene_root / name
        for name in (
            "agent_utils/room.py",
            "agent_utils/physics_tools.py",
            "furniture_agents/tools/furniture_tools.py",
            "furniture_agents/tools/vision_tools.py",
        )
    )
    if signed:
        files.extend(
            Path(__file__).with_name(n) for n in ("d_cold_visit.py", "d_registered.py")
        )
        files.append(scene_root / "scene_expert/qwen4/service.py")
    return {path.name: digest(path.read_bytes()) for path in files}


def _scope(
    parent: Parent,
    launch: dict,
    tools: list,
    budget: e.c.Budget,
    seed: int,
    deadline: int,
    session_id: str,
) -> dict:
    spec = parent.spec
    # The mock sampling identity is registered before the first request. Actual seed
    # and model process ownership belong to a separately issued real prefix.
    check(
        type(seed) is int
        and session_id
        and min(budget.model_dump().values()) > 0
        and deadline > 0
        and launch["plan_sha256"]
        == digest(f._read_json(parent.draft)["visit"].encode())
        and launch["attempt_id"] == spec["attempt_id"]
        and launch["assignment_id"] == spec["assignment_id"]
        and launch["arm"] == "base"
        and launch["fast_condition"] == "cold_empty",
        "scope drift",
    )
    messages = sdk.initial_messages(
        parent.site["instructions"],
        [{"role": "user", "content": parent.site["prompt"]}],
    )
    frozen = intent.freeze_sdk_turn(messages, tools)
    return {
        "type": "synthetic-prefix-v1",
        "visit": spec["attempt_id"],
        "launch": digest(e._wire(launch)),
        "source": spec["target"],
        "draft": digest(parent.draft),
        "files": parent.files,
        "session": session_id,
        "seed": seed,
        "budget": budget.model_dump(),
        "deadline_ns": deadline,
        "program": _program(),
        "initial": digest(parent.initial_bytes),
        "messages": frozen.messages_sha256,
        "tools": frozen.tools_sha256,
        "physics_config": digest(e._wire(parent.site["config"])),
    }


_DIAGNOSTIC = "scenebenchmark_physics_evidence"
_NO_VIOLATIONS = "No physics violations detected. All objects are properly placed."


def _dynamic(scene: Any) -> bytes | None:
    # Detach before the callback. A missing attribute is distinct from JSON null.
    return e._wire(getattr(scene, _DIAGNOSTIC)) if hasattr(scene, _DIAGNOSTIC) else None


# Missing on replay means "no live observation here", never "observed absent".
_REPLAY = object()


@dataclass(frozen=True)
class _PhysicsTrail:
    """Derived only from accepted callbacks within one prefix. Never deserialize a trail."""

    pin: str
    scope: str
    report: bytes
    epoch: int
    frame: str
    content: str
    version: str
    seen: frozenset[str]
    retired: frozenset[str]
    writes: tuple[str, ...] = ()

    def matches(self, scope: dict, frame: str, epoch: int, content: str, version: str) -> None:
        check(
            self.scope == digest(e._wire(scope))
            and self.frame == frame and self.epoch + len(self.writes) == epoch
            and self.content == content and self.version == version,
            "disconnected physics history",
        )

    def written(
        self, blobs: Blobs, event: dict, scope: dict, ref: dict,
        before: e.Snapshot, after: e.Snapshot, old_hash: str, new_hash: str,
    ) -> _PhysicsTrail:
        """Extend a verified receipt after _added has checked the actual native write."""
        self.matches(scope, event["before"], before.version, old_hash, before.state)
        receipt = f._read_json(blobs.get(event["output"]))
        call = event["call"]
        check(
            call["function"]["name"] in MUTATIONS and receipt.get("success") is True
            and after.version == before.version + 1 and after.state != before.state
            and new_hash not in self.seen and event["before"] != event["after"],
            "unwitnessed or repeated physics state",
        )
        obj = receipt["object_id"]
        check(
            before.changes(after) == (obj,) and obj not in self.retired,
            "ambiguous physics write",
        )
        # All non-target objects, room fields (including metadata), and matrices
        # must survive byte for byte. A move may only change the target transform.
        left, right = (blobs.json(event[key]) for key in ("before", "after"))
        removed = obj not in after.ids
        for frame in (left, right):
            room = frame["room"]
            check(e._wire(room["metadata"].get(_DIAGNOSTIC)) == self.report,
                  "lost physics predecessor")
            objects = room["objects"]
            check(set(frame["matrices"]) == set(objects)
                  and all(k == v["object_id"] for k, v in objects.items()),
                  "aliased physics object")
            frame["matrices"].pop(obj, None)
            if obj in objects:
                if obj in before.ids and not removed:
                    objects[obj].pop("transform")
                else:
                    objects.pop(obj)
        check(e._wire(left) == e._wire(right), "unrelated write drift")
        witness = digest(e._wire(dict(
            source=ref, call=call, output=event["output"], epoch=after.version,
            before=event["before"], after=event["after"], content=new_hash,
            instance=obj, version=after.state,
        )))
        return replace(
            self, frame=event["after"], content=new_hash, version=after.state,
            seen=self.seen | {new_hash},
            retired=self.retired | ({obj} if removed else set()),
            writes=(*self.writes, witness),
        )


def _accepted(raw: bytes, previous: _PhysicsTrail | None) -> _PhysicsTrail:
    """Advance only from the locally derived receipt after all comparisons pass."""
    row = f._read_json(raw)
    return _PhysicsTrail(
        pin=digest(raw), scope=row["scope"], report=e._wire(row["dynamic"]),
        epoch=row["epoch"], frame=row["after"], content=row["content"],
        version=row["version"],
        seen=previous.seen if previous else frozenset({row["content"]}),
        retired=previous.retired if previous else frozenset(),
    )


def _live_predecessor(scene: Any, trail: _PhysicsTrail | None, bound: Any) -> None:
    """Require the original pair of native references, even if a copy is equal."""
    if trail is None:
        check(_DIAGNOSTIC not in scene.metadata and not hasattr(scene, _DIAGNOSTIC),
              "foreign initial physics evidence")
    else:
        check(
            bound is not None and scene.metadata.get(_DIAGNOSTIC) is bound
            and getattr(scene, _DIAGNOSTIC, None) is bound and _dynamic(scene) == trail.report,
            "displaced live physics evidence",
        )


def _diagnostic(
    before: bytes, after: bytes, call: dict, result: str, config: dict,
    old: tuple, new: tuple, scope: dict, ref: dict, epoch: int,
    trail: _PhysicsTrail | None = None,
) -> bytes | None:
    """Derive one read receipt. Never infer safety or write permission from it."""
    import re

    op = call["function"]
    check(
        call["type"] == "function" and type(call["id"]) is str and call["id"].strip()
        and op["name"] == "check_physics"
        and f._read_json(op["arguments"].encode()) == {}
        and result == _NO_VIOLATIONS,
        "unsupported physics call or result",
    )
    content, version, prior = old
    check(
        new[:2] == old[:2]
        and all(re.fullmatch("[0-9a-f]{64}", h) for h in (content, version)),
        "stale physics observation",
    )
    # Only the v1 evidence tolerance is a literal in the native writer.
    # All operational limits come from the frozen visit, including clearance.
    physics = config["physics_validation"]
    limits = (
        physics["object_penetration_threshold_m"], physics["floor_penetration_tolerance_m"],
        physics["manipuland_furniture_tolerance_m"], physics["wall_thickness"],
        config["clearance_zones"]["passage_size"],
        config["clearance_zones"]["open_connection_clearance"],
    )
    check(
        digest(e._wire(config)) == scope["physics_config"]
        and all(type(v) in (float, int) and v >= 0 for v in limits)
        and e._wire(limits[0]) == e._wire(0.001),
        "unverified physics configuration",
    )
    report = dict(
        schema_version="scenesmith.physics_evidence.v1", available=True,
        source_phase="physics_validation", penetration_tolerance_m=0.001,
        collisions=[], scene_hash=content,
    )
    frame = f._read_json(before)
    metadata = frame["room"]["metadata"]
    check(before == e._wire(frame) and type(metadata) is dict and new[2] == e._wire(report),
          "invalid diagnostic predecessor or dynamic copy")
    link = {}
    if trail is None:
        check((prior is _REPLAY or prior is None) and _DIAGNOSTIC not in metadata,
              "foreign initial physics evidence")
    else:
        trail.matches(scope, digest(before), epoch, content, version)
        check(
            (prior is _REPLAY or prior == trail.report)
            and e._wire(metadata.get(_DIAGNOSTIC)) == trail.report,
            "invalid diagnostic predecessor or dynamic copy",
        )
        if not trail.writes:
            check(before == after and trail.report == new[2], "physics change without write")
            return None
        check(before != after and f._read_json(trail.report)["scene_hash"] != content,
              "reused physics content")
        link = dict(predecessor=trail.pin, prior_epoch=trail.epoch, writes=trail.writes)
    metadata[_DIAGNOSTIC] = report
    check(e._wire(frame) == after, "non-diagnostic room change")
    return e._wire(dict(
        kind="registered-physics-read.v3" if link else "registered-physics-read.v2",
        scope=digest(e._wire(scope)), source=ref,
        epoch=epoch, call=call, before=digest(before), after=digest(after),
        output=digest(result.encode()), config=digest(e._wire(config)),
        content=content, version=version, dynamic=report, **link,
    ))


def _restored(raw: bytes, parent: Parent) -> Any:
    frame = f._read_json(raw)
    return dp.restore_room(frame["room"], parent.root, frame["matrices"])


def _audit_read(
    blobs: Blobs, event: dict, parent: Parent, scope: dict,
    ref: dict, epoch: int, call: dict, trail: _PhysicsTrail | None = None,
) -> _PhysicsTrail | None:
    """Replay from verified bytes without assigning a dynamic attribute to a scene."""
    check(event["call"] == call, "wrong read identity")
    same = event["before"] == event["after"]
    if same:
        check("physics" not in event, "extraneous diagnostic")
        if call["function"]["name"] != "check_physics":
            return trail
        check(trail is not None, "unattested physics reread")
        dynamic = trail.report
    else:
        proof = blobs.get(event["physics"])
        dynamic = e._wire(f._read_json(proof)["dynamic"])

    before, after = blobs.get(event["before"]), blobs.get(event["after"])
    start, end = _restored(before, parent), _restored(after, parent)
    expected = _diagnostic(
        before, after, call, blobs.get(event["output"]).decode(), parent.site["config"],
        (start.content_hash(), vision.version(start), _REPLAY),
        (end.content_hash(), vision.version(end), dynamic), scope, ref, epoch, trail,
    )
    if same:
        check(expected is None, "missing physics receipt")
        return trail
    check(expected is not None and proof == expected, "foreign physics receipt")
    return _accepted(expected, trail)


async def _observe_physics(
    tool: Any, registered: Any, scene: Any, ctx: Any, args: str, config: dict,
    binding: list | None = None,
) -> tuple[Any, bool]:
    """Bind one synchronous write and native return to this exact SDK invocation."""
    import asyncio
    import threading

    from omegaconf import OmegaConf

    from scenesmith.agent_utils.physics_tools import PHYSICS_READ
    from scenesmith.furniture_agents.tools.vision_tools import VisionTools

    task, thread = asyncio.current_task(), threading.get_ident()
    session, cid = sdk.ACTIVE.get(), ctx.tool_call_id
    frozen = e._wire(config)
    events = []
    active = True

    def matches(cfg: Any) -> bool:
        try:
            return e._wire(OmegaConf.to_container(cfg, resolve=False)) == frozen
        except (TypeError, ValueError):
            return False

    def capture(phase: str, source: Any, cfg: Any, value: Any) -> None:
        # The closure identity is the per-invocation nonce. Child tasks can
        # inherit it, and a copied context can outlive the parent invocation.
        if (not active or threading.get_ident() != thread or asyncio.current_task() is not task
                or PHYSICS_READ.get() is not capture):
            return
        if session is not sdk.ACTIVE.get() or ctx.tool_call_id != cid or not matches(cfg):
            events.append(None)
        elif phase == "store" and source is scene:
            events.append((phase, cfg, value, _dynamic(scene)))
        elif (phase == "return" and isinstance(source, VisionTools)
              and source.scene is scene and source.cfg is cfg
              and source.tools.get("check_physics") is registered):
            events.append((phase, cfg, value, source))
        else:
            events.append(None)

    token = PHYSICS_READ.set(capture)
    try:
        result = await tool.on_invoke_tool(ctx, args)
    finally:
        active = False
        PHYSICS_READ.reset(token)
    if len(events) != 2 or not events[0] or not events[1]:
        return result, False
    (first, cfg, evidence, snapshot), (last, final_cfg, output, owner) = events
    if binding is not None:
        binding.extend((registered, owner, cfg))
    return result, (
        first == "store" and last == "return"
        and cfg is final_cfg is owner.cfg and matches(cfg)
        and owner.scene is scene and owner.tools.get("check_physics") is registered
        and evidence is scene.metadata.get(_DIAGNOSTIC) is getattr(scene, _DIAGNOSTIC, None)
        and snapshot == _dynamic(scene) and output == result
        and session is sdk.ACTIVE.get() and ctx.tool_call_id == cid
        and ctx.tool_name == registered.name == "check_physics" and ctx.tool_arguments == args
    )


def _frame(blobs: Blobs, key: str, parent: Parent, version: int):
    record = blobs.json(key)
    scene = dp.restore_room(record["room"], parent.root, record["matrices"])
    return e.Snapshot.read(scene, version, parent.resolve)


def _receipt(launch: dict, row: dict) -> None:
    check(
        all(
            row[key] == launch[key]
            for key in ("plan_sha256", "arm", "job_uid", "worker_uid")
        )
        and (row["case_id"], row["stage"], row["role"], row["event"])
        == (
            launch["target"]["case_id"],
            "furniture",
            "designer",
            "request_initial_design",
        ),
        "foreign dispatch",
    )


def restore(
    directory: Path, pin: str, scope: dict, parent: Parent
) -> tuple[dict, bytes]:
    """Replay each original request, response, tool execution and restored RoomScene up to the locked request."""
    # Recheck the external pre-action source, not merely an inventory listed in the checkpoint.
    check(
        scope["draft"] == digest(parent.draft)
        and scope["files"] == parent.files
        and all(
            digest((parent.root / k).read_bytes()) == v for k, v in parent.files.items()
        )
        and scope["program"] == _program(signed=scope["type"] == "signed-cold-v3"),
        "stale prefix source",
    )
    e._pinned(directory / "scope.json", digest(e._wire(scope)))
    checkpoint = f._read_json(e._pinned(directory / "checkpoint.json", pin))
    check(checkpoint["scope"] == digest(e._wire(scope)), "wrong prefix scope")
    blobs = Blobs(directory / "blobs")
    session_items = blobs.json(checkpoint["session_items"])
    check(isinstance(session_items, list), "invalid SDK session history")
    check(
        blobs.get(scope["draft"]) == parent.draft
        and scope["initial"] == digest(parent.initial_bytes),
        "foreign initial state",
    )
    events = checkpoint["turns"]
    launch = blobs.json(checkpoint["launch"])
    check(digest(e._wire(launch)) == scope["launch"], "foreign launch")
    messages = sdk.initial_messages(
        parent.site["instructions"],
        [{"role": "user", "content": parent.site["prompt"]}],
    )
    previous = None
    trail = None
    check(_DIAGNOSTIC not in blobs.json(scope["initial"])["room"]["metadata"],
          "foreign initial physics evidence")
    frame = scope["initial"]
    epoch = spent = 0
    ids = set()
    call_ids = set()
    catalog = False
    for m in messages:
        for line in m["content"].splitlines():
            if line.startswith("["):
                try:
                    catalog |= e._wire(f._read_json(line.encode())) == e._wire(
                        parent.inventory
                    )
                except ValueError:
                    pass
    live = None
    observed = {}
    missed = False
    when = 0
    for i, turn in enumerate(events):
        pending = i == len(events) - 1
        raw = blobs.get(turn["request"])
        body = f._read_json(raw)
        req = blobs.json(turn["dispatch"])
        rid = req["request_id"]
        _receipt(launch, req)
        check(
            rid not in ids
            and req["request_sha256"] == digest(raw)
            and req["decision_id"] == checkpoint["decision"]
            and req["designer_binding"]["turn"] == i
            and req["designer_binding"]["previous_response_sha256"] == previous
            and epoch == turn["epoch"]
            and frame == turn["room"]
            and when <= turn["time_ns"] < scope["deadline_ns"],
            "broken turn chain",
        )
        when = turn["time_ns"]
        ids.add(rid)
        projection = list(messages)
        if live is not None:
            cid, urls, reference, position, ordinal, response_pin = live
            slot = vision.result_slot(messages, position, cid)
            projection.insert(slot, vision.carrier(urls))
            obs = req["designer_context"]["observation"]
            check(
                obs["call_id"] == cid
                and obs["scene_sha256"] == _frame(blobs, frame, parent, epoch).state
                and obs["views"] == vision.media(urls)
                and obs["request_id"] == reference
                and obs["position"] == position
                and obs["turn"] == ordinal
                and obs["response_sha256"] == response_pin
                and obs["decision_id"] == checkpoint["decision"]
                and obs["confirmation_sha256"] == observed[cid]["confirmation_sha256"]
                and req["designer_context"]["slot"] == slot,
                "changed view provenance",
            )
        else:
            check(req["designer_context"]["observation"] is None, "unexplained image")
        expected = intent.freeze_turn(
            projection, body["tools"], tool_choice=body.get("tool_choice")
        )
        intent.verify_request(expected, raw)
        check(
            expected.tools_sha256 == scope["tools"]
            and (i or expected.messages_sha256 == scope["messages"]),
            "changed toolset or prompt",
        )
        state = blobs.json(frame)
        effective = parent.assess(
            state, listed=catalog, viewed=live is not None, missed=missed
        )
        check(
            e._wire(effective) == e._wire(turn["opportunity"]),
            "unreproducible opportunity",
        )
        if pending:
            history = vision.normalized(
                session_items, observed, live[0] if live else None, allow_trim=False
            )
            check(
                sdk.initial_messages(
                    parent.site["instructions"], history, require_user=False
                )
                == messages,
                "SDK history differs from original calls",
            )
            check(
                blobs.get(effective["draft"])
                == parent.local_draft(state, effective["partner"], effective["table"]),
                "changed local draft",
            )
            left = {
                "calls": scope["budget"]["calls"] - i,
                "tokens": scope["budget"]["tokens"] - spent,
                "nanoseconds": scope["deadline_ns"] - when,
            }
            check(
                not {"reply", "http", "callbacks"}.intersection(turn)
                and effective["status"] == "READY"
                and left == checkpoint["remaining"]
                and min(left.values()) > 0
                and i == checkpoint["event"]
                and epoch == checkpoint["writes"]
                and checkpoint["session"] == scope["session"],
                "invalid stopping point",
            )
            return state["room"], raw
        check(effective["status"] != "READY", "skipped earlier opportunity")
        previous = turn["reply"]
        reply = f._read_json(blobs.get(previous))
        http = blobs.json(turn["http"])
        check(
            http["http_status"] == 200
            and http["case_id"] == req["case_id"]
            and http["request_id"] == rid
            and http["response_sha256"] == previous
            and http["served_model"] == reply["model"] == visit.ALIAS,
            "wrong response receipt",
        )
        charge = reply["usage"]["completion_tokens"]
        check(type(charge) is int and charge >= 0, "missing token usage")
        spent += charge
        (choice,) = reply["choices"]
        msg = choice["message"]
        calls = msg["tool_calls"]
        check(
            choice["finish_reason"] == "tool_calls"
            and calls
            and msg["role"] == "assistant",
            "incomplete history",
        )
        props = {a["id"]: a for a in calls}
        outputs = {}
        check(
            len(props) == len(calls) and not call_ids.intersection(props), "reused call"
        )
        feedback.validated_batch(
            msg, {t["function"]["name"] for t in body["tools"]}, call_ids, len(messages)
        )
        if any(a["function"]["name"] == feedback.VIEW for a in calls):
            check([x["call"] for x in turn["callbacks"]] == calls, "view callback order")
        for event in turn["callbacks"]:
            call = event["call"]
            cid = call["id"]
            name = call["function"]["name"]
            check(
                cid not in outputs
                and props.get(cid) == call
                and event["before"] == frame,
                "wrong callback or predecessor",
            )
            prior = _frame(blobs, frame, parent, epoch)
            if scope["type"] == "signed-cold-v3":
                role = parent.execution_role(prior, call)
                check(
                    event["role"] == role and role != "second_sofa",
                    "unaccounted earlier target attempt",
                )
            if name in MUTATIONS:
                epoch += 1
                live = None
            frame = event["after"]
            after = _frame(blobs, frame, parent, epoch)
            missed |= sum(x.asset == parent.seat for x in after.objects) > 1
            result = blobs.get(event["output"]).decode()
            _added(prior, after, call, result)
            ref = dict(position=len(messages), decision_id=req["decision_id"],
                       request_id=rid, turn=i, response_sha256=previous)
            if name not in MUTATIONS:
                trail = _audit_read(blobs, event, parent, scope, ref, epoch, props[cid], trail)
            else:
                check("physics" not in event, "diagnostic on write")
                if trail is not None:
                    trail = trail.written(
                        blobs, event, scope, ref, prior, after,
                        _restored(blobs.get(event["before"]), parent).content_hash(),
                        _restored(blobs.get(frame), parent).content_hash(),
                    )
                else:
                    check(_DIAGNOSTIC not in blobs.json(frame)["room"]["metadata"],
                          "unattested diagnostic on write")
            outputs[cid] = result
            if name == "list_available_assets":
                catalog = _catalog(result, parent)
            if name == "observe_scene":
                urls = [blobs.get(k).decode() for k in event["views"]]
                check(
                    vision.media(urls) == event["media"],
                    "bad observation callback",
                )
                observed[cid] = {
                    "views": event["media"],
                    "confirmation_sha256": digest(e._wire(result)),
                }
                live = (cid, urls, rid, len(messages), i, previous)
        check(set(outputs) == set(props), "missing callback")
        messages.append(vision.echo(msg))
        messages.extend(
            {"role": "tool", "tool_call_id": cid, "content": outputs[cid]}
            for cid in props
        )
    raise ValueError("empty prefix")


class FirstOpportunity:
    """Attach inside the ordinary SDK/tool run, before the first eligible HTTP transport."""

    def __init__(self, directory: Path, parent: Parent, scope: dict, launch: dict):
        self.directory = directory
        directory.mkdir(mode=0o700)
        self.blobs = Blobs(directory / "blobs")
        self.blobs.root.mkdir(mode=0o700)
        self.parent, self.scope, self.launch = parent, scope, launch
        self.blobs.put(parent.initial_bytes)
        self.blobs.put(parent.draft)
        self.turns = []
        self.spent = 0
        self.catalog = False
        self.missed = False
        self.first = None
        self.seal = None
        self.locked_turn = None
        self.pending = None
        self.stopped = None
        self.session = None
        self.epoch = 0
        self.frame = scope["initial"]
        self.closed = False
        self._trail: _PhysicsTrail | None = None
        self._bound = self._owner = self._scene = self._objects = None

    def _check_live(self, scene: Any) -> None:
        _live_predecessor(scene, self._trail, self._bound)
        if self._scene is not None:
            check(
                self._scene is scene and self._objects.keys() == scene.objects.keys()
                and all(scene.objects[k] is obj for k, obj in self._objects.items()),
                "displaced scene or object",
            )
        if self._trail:
            self._trail.matches(self.scope, self.frame, self.epoch,
                                scene.content_hash(), vision.version(scene))

    def _exclusive(self, name: str, raw: bytes) -> str:
        with (self.directory / name).open("xb") as stream:
            stream.write(raw)
        return digest(raw)

    def _returned(self, session: Any) -> None:
        if not self.turns:
            return
        row = self.turns[-1]
        check("reply" not in row, "duplicate return")
        request = self.blobs.json(row["dispatch"])
        rid = request["request_id"]
        base = session.root
        case = request["case_id"]
        reply = (base / "repair_wire" / case / (rid + ".response.json")).read_bytes()
        http = (
            base / "application_dispatch" / case / (rid + ".response.json")
        ).read_bytes()
        receipt = f._read_json(http)
        check(
            receipt["http_status"] == 200
            and receipt["response_sha256"] == session.previous == digest(reply)
            and receipt["request_id"] == rid
            and receipt["served_model"] == visit.ALIAS,
            "foreign return",
        )
        charge = f._read_json(reply)["usage"]["completion_tokens"]
        check(type(charge) is int and charge >= 0, "missing usage")
        self.spent += charge
        check(self.spent <= self.scope["budget"]["tokens"], "prefix token budget")
        row.update(reply=self.blobs.put(reply), http=self.blobs.put(http))

    def boundary(self, phase: str, identity: dict) -> None:
        if phase == "runner" and self.session is not None:
            self._returned(self.session)
            self.closed = True
            if self.scope["type"] == "signed-cold-v3" and not self.first:
                end = self.parent.roster(self.blobs.json(self.frame))["status"]
                self.stopped = (
                    "ALREADY_PLACED"
                    if self.missed
                    else "PRIOR_TARGET_ATTEMPT"
                    if getattr(self, "prior_target", None)
                    else end
                    if end != "OUTSTANDING"
                    else "NO_OPPORTUNITY"
                )
            final = {
                "status": (
                    "RESUMED_SYNTHETIC"
                    if self.scope["type"] == "synthetic-prefix-v1"
                    else "SIGNED_CONTINUATION_RETURNED"
                )
                if self.first
                else "NO_OPPORTUNITY",
                **({"reason": self.stopped} if self.stopped else {}),
                "visit": self.scope["visit"],
                "scope": digest(e._wire(self.scope)),
                "checkpoint": self.first,
                "turns": self.turns,
                "tokens": self.spent,
                "writes": self.epoch,
            }
            self._exclusive("terminal.json", e._wire(final))

    def request(self, dispatch: dict, raw: bytes) -> None:
        session = sdk.ACTIVE.get()
        check(
            session
            and session.initial
            and session.state == "sent"
            and session.turn == len(self.turns)
            and session.session is not None
            and session.session.session_id == self.scope["session"]
            and (self.session is None or self.session is session)
            and not self.closed,
            "new or missing Designer session",
        )
        self._check_live(session.scene)
        self.session = session
        self._returned(session)
        when = time.time_ns()
        calls = len(self.turns)
        _receipt(self.launch, dispatch)
        check(
            session.rid == dispatch["request_id"]
            and dispatch["request_sha256"] == digest(raw)
            and self.epoch == session.writes.epoch
            and self.frame == digest(e._wire(dp.room_frame(session.scene)))
            and calls < self.scope["budget"]["calls"]
            and self.spent < self.scope["budget"]["tokens"]
            and when < self.scope["deadline_ns"],
            "unlogged state or exhausted prefix budget",
        )
        root = session.root
        case = dispatch["case_id"]
        original = (
            root / "repair_wire" / case / (session.rid + ".request.json")
        ).read_bytes()
        doc = (
            root / "application_dispatch" / case / (session.rid + ".dispatch.json")
        ).read_bytes()
        check(
            raw == original and e._wire(dispatch) == e._wire(f._read_json(doc)),
            "foreign original request",
        )
        if not calls:
            for m in f._read_json(raw)["messages"]:
                for line in (
                    m["content"].splitlines() if isinstance(m["content"], str) else ()
                ):
                    if line.startswith("["):
                        try:
                            self.catalog |= e._wire(
                                f._read_json(line.encode())
                            ) == e._wire(self.parent.inventory)
                        except ValueError:
                            pass
        room = self.blobs.json(self.frame)
        opportunity = (
            self.parent.assess(
                room, listed=self.catalog, viewed=bool(session.live), missed=self.missed
            )
            if self.first is None
            else {"status": "AFTER_CHECKPOINT"}
        )
        if self.first is None and getattr(self, "prior_target", None):
            opportunity.update(
                status="ALREADY_PLACED" if self.missed else "PRIOR_TARGET_ATTEMPT",
                original=self.prior_target,
            )
        row = {
            "request": self.blobs.put(raw),
            "dispatch": self.blobs.put(doc),
            "time_ns": when,
            "epoch": self.epoch,
            "room": self.frame,
            "opportunity": opportunity,
        }
        self.turns.append(row)
        if opportunity["status"] in {
            "ALREADY_PLACED",
            "MISSING_ASSET",
            "UNSAFE_PARENT",
            "NEEDS_REPAIR",
            "AMBIGUOUS",
            "FULFILLED",
            "EXCESS",
            "PRIOR_TARGET_ATTEMPT",
            "UNKNOWN",
        }:
            self.stopped = opportunity["status"]
            raise EndOfPrefix(self.stopped)
        if opportunity["status"] == "READY" and self.first is None:
            check(
                self.blobs.put(
                    self.parent.local_draft(
                        room, opportunity["partner"], opportunity["table"]
                    )
                )
                == opportunity["draft"],
                "derived draft drift",
            )
            seal = {
                "scope": digest(e._wire(self.scope)),
                "launch": self.blobs.put(e._wire(self.launch)),
                "session": self.scope["session"],
                "decision": session.decision,
                "event": calls,
                "writes": self.epoch,
                "remaining": {
                    "calls": self.scope["budget"]["calls"] - calls,
                    "tokens": self.scope["budget"]["tokens"] - self.spent,
                    "nanoseconds": self.scope["deadline_ns"] - when,
                },
                "turns": [*self.turns[:-1], dict(row)],
            }
            self.seal = seal
            self.locked_turn = calls
        row["callbacks"] = []

    def watch(self, tool: Any, *, registered: Any = None) -> Any:
        """Runs under the Q8 session's write lock at actual invocation, prior to SDK serialization."""

        async def invoke(ctx: Any, args: str) -> Any:
            session = sdk.ACTIVE.get()
            cid = ctx.tool_call_id
            name = tool.name
            check(
                session is self.session
                and cid in session.started
                and session.calls[cid] == (name, args)
                and self.frame == digest(e._wire(dp.room_frame(session.scene))),
                "unbound execution",
            )
            old = self.frame
            before = e.Snapshot.read(session.scene, self.epoch, self.parent.resolve)
            call = {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
            event = {"call": call, "before": old}
            if self.scope["type"] == "signed-cold-v3":
                event["role"] = self.parent.execution_role(before, call)
                if self.first is None and event["role"] == "second_sofa":
                    self.prior_target = {
                        "turn": len(self.turns) - 1,
                        "call": cid,
                        "before": old,
                    }
            scene = session.scene
            self._check_live(scene)
            metadata, identities = scene.metadata, dict(scene.objects)
            dynamic = _dynamic(scene)
            if name == "check_physics" or (self._trail and name in MUTATIONS):
                ref = f._read_json(e._wire(session.refs[-1]))
                writes, sdk_epoch = session.writes, session.writes.epoch
                content = scene.content_hash()
            if name == "check_physics":
                config = self.parent.site["config"]
                binding = []
                result, observed = await _observe_physics(
                    tool, tool if registered is None else registered, scene, ctx, args, config, binding,
                )
            else:
                result = await tool.on_invoke_tool(ctx, args)
            if name == "observe_scene":
                urls, output = vision.callback_parts(result)
                event.update(
                    views=[self.blobs.put(u.encode()) for u in urls],
                    media=vision.media(urls),
                )
            else:
                output = result
            if name in MUTATIONS:
                self.epoch += 1
            after = e.Snapshot.read(session.scene, self.epoch, self.parent.resolve)
            self.missed |= sum(x.asset == self.parent.seat for x in after.objects) > 1
            self.frame = self.blobs.put(e._wire(dp.room_frame(session.scene)))
            _added(before, after, call, output)
            if name == "list_available_assets":
                self.catalog = _catalog(output, self.parent)
            event.update(after=self.frame, output=self.blobs.put(output.encode()))
            check(session.scene is scene and scene.metadata is metadata
                  and all(k == str(v.object_id) for k, v in scene.objects.items())
                  and all(scene.objects[k] is obj for k, obj in identities.items()
                          if k in scene.objects), "aliased scene or object")
            if name == "check_physics" or (self._trail and name in MUTATIONS):
                check(
                    session.writes is writes and writes.scene is scene
                    and writes.lock.locked() and writes.epoch == sdk_epoch == self.epoch
                    and session.state == "tools" and cid in session.started
                    and session.session.session_id == self.scope["session"]
                    and ref == session.refs[-1] and ref["request_id"] == session.rid
                    and ref["decision_id"] == session.decision
                    and ref["turn"] + 1 == session.turn == len(self.turns)
                    and ref["position"] == len(session.expected)
                    and session.calls[cid] == (name, args) and cid not in session.results
                    and ctx.tool_call_id == cid and ctx.tool_name == name and ctx.tool_arguments == args,
                    "unverified physics callback",
                )
            if name == "check_physics":
                check(
                    observed and identities.keys() == scene.objects.keys()
                    and (self._owner is None or all(a is b for a, b in zip(
                        self._owner, binding, strict=True
                    ))),
                    "unverified physics callback",
                )
                raw = _diagnostic(
                    self.blobs.get(old), self.blobs.get(self.frame), call, output, config,
                    (content, before.state, dynamic), (scene.content_hash(), after.state, _dynamic(scene)),
                    self.scope, ref, self.epoch, self._trail,
                )
                if raw is not None:
                    event["physics"] = self.blobs.put(raw)
                    self._trail = _accepted(raw, self._trail)
                self._owner = tuple(binding)
                self._bound = scene.metadata[_DIAGNOSTIC]
            else:
                _live_predecessor(scene, self._trail, self._bound)
                if name not in MUTATIONS:
                    check(old == self.frame and dynamic == _dynamic(scene), "unlogged read edit")
                elif self._trail:
                    self._trail = self._trail.written(
                        self.blobs, event, self.scope, ref, before, after, content, scene.content_hash(),
                    )
            self._scene = scene
            self._objects = dict(scene.objects)
            self.turns[-1]["callbacks"].append(event)
            return result

        return replace(tool, on_invoke_tool=invoke)

    def resume_rehearsal(self, request: Any, pin: str) -> None:
        check(self.scope["type"] == "synthetic-prefix-v1", "not a rehearsal")
        self._consume(request, pin)

    def _consume(self, request: Any, pin: str) -> None:
        """Verify in RAM against the still-pending SDK request. Never opens a new connection or session."""
        session = sdk.ACTIVE.get()
        check(
            request is self.pending
            and session is self.session
            and session is not None
            and self.first == pin
            and request.extensions.get("designer_session") is session
            and session.state == "sent"
            and session.rid == request.extensions["q4_dispatch"]["request_id"]
            and not self.closed
            and time.time_ns() < self.scope["deadline_ns"],
            "invalid continuation",
        )
        if (self.directory / "continuation.intent").exists():
            raise FileExistsError("continuation already claimed")
        state, raw = restore(self.directory, pin, self.scope, self.parent)
        check(
            raw == request.content
            and e._wire(state) == e._wire(session.scene.to_state_dict())
            and self.frame == digest(e._wire(dp.room_frame(session.scene)))
            and session.turn + 1 == len(self.turns)
            and session.writes.epoch == self.epoch,
            "changed pending request",
        )
        check(
            time.time_ns() < self.scope["deadline_ns"],
            "prefix expired during verification",
        )
        self._exclusive(
            "continuation.intent",
            e._wire(
                {
                    "visit": self.scope["visit"],
                    "prefix": pin,
                    "decision": session.decision,
                    "session": self.scope["session"],
                    "request": digest(raw),
                }
            ),
        )


class EndOfPrefix(Exception):
    """The registered opportunity is unavailable. Preserve the unsent request and denominator."""


async def rehearse(
    runtime: Any,
    parent: Parent,
    cap: e.ColdCapture,
    budget: e.c.Budget,
    seed: int,
    session: Any,
    on_ready: Callable,
) -> FirstOpportunity:
    """Exercise the Q8 visit and its pause hook offline. Takes no real stage credential."""
    import httpx

    check(
        cap.rehearsal
        and budget == cap.plan.budget
        and type(runtime._transport) is httpx.MockTransport
        and not await session.get_items()
        and runtime.site.admission == parent.site["admission"]
        and e._wire(dp.room_frame(runtime.scene)) == parent.initial_bytes,
        "not an empty isolated rehearsal",
    )
    launch = natural_visit.launch_receipt(
        parent.spec,
        cap.plan.visit,
        parent.spec["target"],
        runtime.case,
        cap.private,
        parent.policy,
        {"job_uid": cap.plan.job.job, "worker_uid": cap.plan.job.worker},
        runtime.admission,
    )
    launch["endpoint"] = runtime.endpoint
    with (cap.private / "policy_run_receipt.json").open("xb") as out:
        out.write(e._wire(launch))
    return await drive(runtime, parent, cap, budget, seed, session, on_ready, launch)


async def drive(
    runtime,
    parent,
    cap,
    budget,
    seed,
    session,
    on_ready,
    launch,
    *,
    bridge=None,
    activate=None,
):
    """Observe one Runner throughout; a signed continuation shares the original dispatch and budget."""
    from control import d_native

    check(
        (bridge is not None and activate is not None) or cap.rehearsal,
        "missing signed visit context",
    )
    deadline = min(cap.deadline, time.time_ns() + budget.milliseconds * 10**6)
    scope = _scope(
        parent, launch, list(runtime.tools), budget, seed, deadline, session.session_id
    )
    if bridge is not None:
        scope.update(
            type="signed-cold-v3",
            release=cap.plan.pin,
            process=__import__("os").getpid(),
            program=_program(signed=True),
        )
    journal = FirstOpportunity(cap.private / "prefix", parent, scope, launch)
    journal._exclusive("scope.json", e._wire(scope))

    async def hold(request: Any) -> None:
        # Routing already prepared and archived the request; transport has not seen it.
        if journal.seal is not None and journal.locked_turn == journal.session.turn:
            journal.pending = request
            original_items = e._wire(await session.get_items())
            journal.seal["session_items"] = journal.blobs.put(original_items)
            journal.first = journal._exclusive("checkpoint.json", e._wire(journal.seal))
            pin = await on_ready(journal, request)
            check(
                journal.session.session is session
                and e._wire(await session.get_items()) == original_items,
                "session was replaced or edited",
            )
            if bridge is None:
                journal.resume_rehearsal(request, pin)
            else:
                journal._consume(request, pin)
            journal.pending = None

    with d_native._roots(cap.private):

        class Both:
            def request(self, row, raw):
                journal.request(row, raw)
                if journal.locked_turn == journal.session.turn:
                    activate(journal)
                bridge.request(row, raw)

            def boundary(self, phase, identity):
                journal.boundary(phase, identity)
                bridge.boundary(phase, identity)

        observer = routing.REPAIR_OBSERVER.set(journal if bridge is None else Both())
        try:
            hooks = routing.async_dispatch_hooks()
            hooks["request"].append(hold)
            async with runtime.designer(parent.text, hooks) as (config, kwargs):
                agent = kwargs["starting_agent"]
                tools = [
                    journal.watch(cap.watch(t) if bridge is not None else t, registered=t)
                    for t in agent.tools
                ]
                if bridge is not None:
                    check(not kwargs.get("hooks"), "conflicting hooks")
                    kwargs = {**kwargs, "hooks": bridge.hooks()}
                kwargs = {
                    **kwargs,
                    "session": session,
                    "max_turns": budget.calls,
                    "starting_agent": agent.clone(tools=tools),
                }
                with routing.routed_invocation(
                    cap.private / launch["native_scene"],
                    stage="furniture",
                    role="designer",
                    event="request_initial_design",
                ) as decision:
                    await sdk.run_designer(
                        decision, config, kwargs, runtime.scene, initial=True
                    )
        except BaseException as error:
            cause = error
            while cause.__cause__ is not None:
                cause = cause.__cause__
            if (
                isinstance(cause, EndOfPrefix)
                and str(cause) == journal.stopped
                and journal.first is None
            ):
                journal._exclusive(
                    "terminal.json",
                    e._wire(
                        {
                            "status": "NO_OPPORTUNITY"
                            if journal.stopped == "ALREADY_PLACED"
                            else journal.stopped,
                            "reason": journal.stopped,
                            "visit": scope["visit"],
                            "scope": digest(e._wire(scope)),
                            "checkpoint": None,
                            "turns": journal.turns,
                            "tokens": journal.spent,
                            "writes": journal.epoch,
                        }
                    ),
                )
                journal.closed = True
                return journal
            journal._exclusive(
                "interrupted.json",
                e._wire(
                    {
                        "failure": type(error).__name__,
                        "receipted_requests": sum("reply" in r for r in journal.turns),
                        "pending_checkpoint": journal.first,
                        "turns": journal.turns,
                    }
                ),
            )
            raise
        finally:
            routing.REPAIR_OBSERVER.reset(observer)
    return journal
