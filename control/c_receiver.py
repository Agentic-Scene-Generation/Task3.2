"""Offline C intake and four detached pending SDK turns. No model or transport."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections import Counter
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from typing import Literal

from pydantic import Field

from control import d_provider as dp
from scenesmith.scene_expert.memory import experience_v2 as api
from scenesmith.scene_expert.qwen4 import binding_v2 as codec
from scenesmith.scene_expert.qwen4 import contract
from scenesmith.scene_expert.qwen4 import designer_intent as intent
from scenesmith.scene_expert.qwen4 import designer_session as sdk
from scenesmith.scene_expert.qwen4 import native_history
from scenesmith.scene_expert.qwen4 import observation as vision
from scenesmith.scene_expert.slow_memory.opsd import calibration_v2 as c
from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e
from scenesmith.scene_expert.slow_memory.opsd import fast_v2 as f
from scenesmith.scene_expert.slow_memory.opsd.c_bridge import Taxonomy
from scenesmith.scene_expert.slow_memory.opsd.schema import (
    Assignment,
    Hash,
    Nat,
    check,
    digest,
    read,
)
from scenesmith.scene_expert.slow_memory.opsd.sources import NAMESPACE

MARK = b"<|vision_start|><|image_pad|><|vision_end|>"


class Prefix(f.F1):
    """The first observed, unmoved floor. Never accept a completed turn as a start."""

    prompt: str
    instructions: str
    items: bytes
    tools: bytes
    pending: bytes
    rendered_sha: Hash
    catalog: bytes
    state: f.Snapshot
    layout: c.geometry.Layout
    frame: c.SceneFrame
    duties: tuple[str, ...]
    menu: tuple[c.geometry.Pose, ...] = Field(min_length=2)
    policy: Hash
    seed: Nat
    remaining: c.Budget
    equivalent: bool


class ReadPrefix(Prefix):
    """An initial C prefix with per-answer records under the same external pin."""

    reads: native_history.InitialReads


def decode_prefix(raw: bytes) -> Prefix:
    """Never retry a malformed extended prefix as an ordinary flat history."""
    kind = ReadPrefix if "reads" in f._read_json(raw) else Prefix
    return kind.decode(raw)


class Order(f.F1):
    """A separately signed read-only permission. No production submission mode."""

    purpose: Literal["SR-20261217-BF16-F2/C-prepare-only/1"]
    assignments: tuple[Assignment, Assignment]
    window: Hash
    review: Hash
    bank: Hash
    audit: Hash
    prefix: Hash
    room: Hash
    assets: Hash
    files: Hash
    issued: Nat
    expires: Nat


def verify(order: Order, signature: bytes, public: bytes, now: int) -> None:
    """Neither a cold continuation nor a signed post-action archive authorizes C."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        Ed25519PublicKey.from_public_bytes(public).verify(
            signature, order.purpose.encode() + b"\0" + order.encode()
        )
    except InvalidSignature as ex:
        raise ValueError("invalid C preparation signature") from ex
    check(order.issued <= now < order.expires, "expired or premature C preparation")
    f.isolate(order.assignments, "C")
    d, r = order.assignments
    check(
        d.task.namespace == r.task.namespace == NAMESPACE
        and (d.task.case, r.task.case) == ("108", "105"),
        "unassigned source",
    )


def _raw(x: object) -> bytes:
    return json.dumps(
        x, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def _history(p: Prefix, items: list) -> tuple[list, list]:
    """Require a live observation and a public catalog at the initial floor."""
    check(
        items
        and items[0].get("role") == "user"
        and isinstance(items[0]["content"], str)
        and p.prompt.strip()
        and p.prompt in items[0]["content"],
        "unbound task",
    )
    if isinstance(p, ReadPrefix):
        check(p.state.version == 0 and p.reads.pending_sha256 == digest(p.pending)
              and _raw(items) == _raw(f._read_json(p.items)), "different initial state or items")
        messages, media, _, _ = p.reads.rebuild(p.instructions, p.items, p.catalog, p.state.state)
        check(_raw(messages) == _raw(f._read_json(p.pending)["messages"]), "visible prefix drift")
        return messages, media
    calls = {}
    outputs = {}
    # This first version cannot certify an earlier mutation or a skipped observation.
    for event in items[1:]:
        kind = event["type"]
        if kind == "reasoning":
            continue
        cid = event["call_id"]
        if kind == "function_call":
            name = event["name"]
            check(
                name in ("list_available_assets", "observe_scene")
                and cid not in calls
                and name not in calls.values()
                and "observe_scene" not in calls.values()
                and calls.keys() == outputs.keys(),
                "skipped or foreign action",
            )
            check(
                cid and f._read_json(event["arguments"].encode()) == {},
                "unexpected tool parameters",
            )
            calls[cid] = name
        else:
            check(
                kind == "function_call_output" and cid in calls and cid not in outputs,
                "wrong callback",
            )
            outputs[cid] = event["output"]
    check(
        calls.keys() == outputs.keys() and "observe_scene" in calls.values(),
        "missing live view",
    )
    key = next(k for k, v in calls.items() if v == "observe_scene")
    if len(calls) == 2:
        record = f._read_json(outputs[next(iter(calls))].encode())
        check(
            record["success"] is True
            and record["count"] == len(record["assets"])
            and e._wire(record["assets"]) == e._wire(f._read_json(p.catalog)),
            "wrong catalog",
        )
    else:
        check(
            p.catalog.decode() in items[0]["content"]
            or p.catalog.decode() in p.instructions,
            "missing public catalog",
        )
    check(
        items[-1].get("type") == "function_call_output" and items[-1]["call_id"] == key,
        "noncurrent observation",
    )
    first, second, text = outputs[key]
    urls = [first["image_url"], second["image_url"]]
    media = vision.media(urls)
    records = {
        key: {"views": media, "confirmation_sha256": digest(e._wire(text["text"]))}
    }
    history = vision.normalized(items, records, key, allow_trim=False)
    messages = sdk.initial_messages(p.instructions, history, require_user=False)
    check(messages[-1].get("tool_call_id") == key, "noncurrent observation")
    messages.append(vision.carrier(urls))
    return messages, media


def duty_table(p: Prefix, catalog: dict) -> tuple[tuple[str, str, int, str], ...]:
    """Resolve each instance key to a unique public role, count and verbatim span.

    Only the literal catalog-name grammar is decidable here. Synonyms and
    ambiguous counts need a reviewed roster before any draw.
    """
    parts = (p.layout.target, *p.layout.required)
    counts = Counter(part.asset for part in parts)
    by_asset = {}
    owners = {}
    result = []
    numbers = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
    ]
    for part, span in zip(parts, p.duties, strict=True):
        asset = part.asset
        name = catalog.get(asset, {}).get("name")
        check(isinstance(name, str) and len(name.strip()) > 1, "unbound role")
        count = counts[asset]
        forms = {str(count)}
        if count < len(numbers):
            forms.add(numbers[count])
        if count == 1:
            forms.update(("a", "an"))
        noun = name.strip().casefold()
        if count > 1:
            noun += "s"
        allowed = {f"{num} {noun}" for num in forms}
        if count == 1:
            allowed.add(noun)
        matches = list(re.finditer(r"(?<!\w)" + re.escape(span) + r"(?!\w)", p.prompt))
        check(
            len(matches) == 1
            and span.casefold() in allowed
            and by_asset.setdefault(asset, span) == span
            and owners.setdefault(span, asset) == asset,
            "unbound role or count",
        )
        if span.casefold() == noun:
            prefix = p.prompt[: matches[0].start()].casefold().split()
            check(
                not prefix or prefix[-1] not in numbers and not prefix[-1].isdigit(),
                "detached quantity",
            )
        result.append((part.key, asset, count, span))
    return tuple(result)


def _has_guidance(messages: list[dict], kind: api.Kind) -> bool:
    """Match whole, literal guidance within each decoded chat text part.

    Tool results, arguments and metadata are data, not prior advice. The
    separate rendered-wire guard still rejects reserved bytes in any role.
    """
    markers = (c.PROGRAM.decode().strip(), api.visible(kind).decode())
    for message in messages:
        if message["role"] not in ("system", "user", "assistant"):
            continue
        content = message.get("content")
        if isinstance(content, str):
            content = [content]
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                part = part.get("text")
            if isinstance(part, str) and any(marker in part for marker in markers):
                return True
    return False


def observe(
    p: Prefix, items: list
) -> tuple[f.Observation, tuple[tuple[Hash, ...], ...]]:
    """Derive the C category and containment witnesses without access to D or a reply."""
    messages, media = _history(p, items)
    tools = f._read_json(p.tools)
    turn = intent.freeze_turn(
        messages, tools, tool_choice=f._read_json(p.pending).get("tool_choice")
    )
    intent.verify_request(turn, p.pending)
    layout, s = p.layout, p.state
    schemas = {
        tool["function"]["name"]: tool["function"]["parameters"] for tool in tools
    }
    spec = schemas.get(f.ADD, {})
    properties = spec.get("properties", {})
    check(
        spec.get("type") == "object"
        and {"asset_id", "x", "y"} <= set(spec.get("required", ())) <= set(properties)
        and set(properties) == {"asset_id", "x", "y", "yaw"}
        and all(
            properties[k].get("type") == ("string" if k == "asset_id" else "number")
            for k in properties
        )
        and {"list_available_assets", "observe_scene"} <= schemas.keys(),
        "unsupported floor tools",
    )
    parts = (layout.target, *layout.required)
    catalog = f._read_json(p.catalog)
    by_id = {row["id"]: row for row in catalog}
    check(
        s.version == 0
        and layout.pre_sha == s.state
        and p.frame.shell
        and layout.openings
        and layout.passages
        and not layout.fixed
        and len(by_id) == len(catalog)
        and {x.asset for x in p.frame.shell} == {"wall", "floor"}
        and len(parts) == len(p.duties)
        and f.unique(tuple((x, y, yaw % 360) for x, y, yaw in p.menu))
        and min(p.remaining.model_dump().values()) > 0,
        "incomplete floor or duty",
    )
    duty_table(p, by_id)
    for part in parts:
        row = by_id.get(part.asset)
        check(
            row is not None
            and row["type"].casefold() == "furniture"
            and row["scale_factor"] == 1
            and row["dimensions"]
            and tuple(row["dimensions"][k] for k in ("width", "depth")) == part.size,
            "unavailable footprint",
        )
    slots = []
    for pose in p.menu:
        values = c.geometry._evaluate(layout, c.geometry._placed(layout, pose)).slots
        check(values is not None, "unsafe probe")
        slots.append(tuple(sorted(values)))
    check(set().union(*slots) == set(layout.witnesses.members), "unreachable member")
    terms = Taxonomy()
    rule = api.Applicability(
        duty_class_sha=digest(terms.duty.encode()),
        constraint_class_sha=digest(terms.constraint.encode()),
        boundary_sha=digest(terms.boundary.encode()),
        relation="joint_fit",
    )
    reg = f.Registry(
        protocol=f.VERSION,
        version=s.version,
        status="success",
        available_assets=tuple(by_id),
    )
    images = tuple(v["sha256"] for v in media)
    state = f.view_pin(s.ids, s.state, s.version, reg.pin, images, s.pin)
    views = tuple(
        api.View(view=name, image_sha=img, state_sha=state, scene_version=s.version)
        for name, img in zip(("top", "side"), images, strict=True)
    )
    pre = api.Pre(
        schema=f.VERSION,
        role="furniture.designer",
        stage="furniture",
        phase="request_initial_design",
        prompt_sha=digest(p.prompt.encode()),
        tools_sha=turn.tools_sha256,
        template_sha=contract.TEMPLATE_SHA,
        policy_sha=p.policy,
        observation_sha=s.state,
        history_sha=digest(p.pending),
        images=images,
        scene_version=s.version,
        assets_sha=reg.pin,
        instances_sha=state,
        candidates_sha=digest(b""),
        budget_sha=p.remaining.pin,
        opportunity=0,
        # Bind the complete prefix (including seed and capacity) into the signed registration.
        duty_sha=digest(e._wire([p.duties, layout.pin, p.menu, p.pin])),
        obligation_sha=layout.obligation_sha,
        witnesses_sha=digest(layout.witnesses.encode()),
        kind=rule.kind,
        context=api.PublicContext(views=views, applicability=rule),
    )
    obs = f.Observation(
        pre=pre,
        geometry=s.pin,
        registry=reg,
        instances=s.ids,
        witnesses=layout.witnesses,
        pending=True,
        current=s.version,
        required_observation=False,
        program_equivalent=p.equivalent or _has_guidance(messages, rule.kind),
    )
    p.frame.verify(layout, obs)
    c._project(s, layout, None, p.frame)
    return obs, tuple(slots)


class Renderer:
    """Exact local template bytes and vocabulary. Counts precede image expansion."""

    def __init__(self, root: Path) -> None:
        from jinja2 import nodes
        from jinja2.ext import Extension
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        class Generation(Extension):
            tags = frozenset({"generation"})

            def parse(self, parser):
                next(parser.stream)
                return nodes.Scope(
                    parser.parse_statements(("name:endgeneration",), drop_needle=True)
                )

        self.vocab = codec.FrozenVocabulary(root)
        raw = e._pinned(
            root / "tokenizer-compat/chat_template.jinja", contract.TEMPLATE_SHA
        ).removesuffix(b"\n")
        check(digest(raw) == contract.EFFECTIVE_SHA, "wrong effective template")
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=[Generation, "jinja2.ext.loopcontrols"],
        )
        env.filters["tojson"] = lambda value: json.dumps(
            value, ensure_ascii=False, allow_nan=False
        )

        def reject(message: str) -> None:
            raise ValueError(message)

        env.globals["raise_exception"] = reject
        self.template = env.from_string(raw.decode())

    def encode(self, raw: bytes) -> tuple[int, ...]:
        """Lossless text IDs only."""
        return self.vocab.encode(raw.decode())

    def render(self, raw: bytes) -> bytes:
        """Render the actual messages and tools, including the two image positions."""
        body = f._read_json(raw)
        contract.check_request(body, "furniture", "designer")
        # Chat wire arguments are strings. The pinned template accepts mappings.
        for msg in body["messages"]:
            for call in msg.get("tool_calls", ()):
                fn = call["function"]
                args = f._read_json(fn["arguments"].encode())
                check(isinstance(args, dict), "invalid tool arguments")
                fn["arguments"] = args
        return self.template.render(
            messages=body["messages"],
            tools=body["tools"],
            add_generation_prompt=True,
            **body["chat_template_kwargs"],
        ).encode()


def request(p: Prefix, arm: c.ArmName, payload: bytes) -> bytes:
    """Insert one text part only. Preserve the original N body byte-for-byte."""
    if arm == "N":
        return p.pending
    body = f._read_json(p.pending)
    text = c.inject(MARK, 0, arm, payload)[: -len(MARK)].decode()
    body["messages"][-1]["content"].insert(0, {"type": "text", "text": text})
    return _raw(body)


class Prepared(f.F1):
    """Offline measurements only. These hashes do not attest a send or authorize work."""

    prefix: Hash
    bank: Hash
    observation: Hash
    coverage: Literal["REDUNDANT", "FALLBACK", "NO_OPPORTUNITY", "HIT"]
    slots: tuple[tuple[Hash, ...], ...]
    containment: tuple[tuple[Nat, Nat], ...]
    registration: Hash | None
    requests: tuple[Hash, ...]
    text_lengths: tuple[Nat, ...]
    input_divergence: tuple[tuple[str, str, Nat], ...]
    sends: Literal[0] = 0


async def _fork(p: Prefix, folder: Path, raw: bytes) -> list:
    from agents import SQLiteSession

    folder.mkdir(mode=0o700)
    for name in ("cache", "results"):
        (folder / name).mkdir(mode=0o700)
    session = SQLiteSession(folder.name, db_path=str(folder / "session.db"))
    try:
        events = f._read_json(p.items)
        await session.add_items(events)
        restored = await session.get_items()
        check(_raw(events) == _raw(restored), "SDK session drift")
    finally:
        session.close()
    with (folder / "pending.json").open("xb") as handle:
        handle.write(raw)
    check((folder / "pending.json").read_bytes() == raw, "pending write drift")
    return restored


async def _prepare(
    prefix: Prefix,
    bank: f.Bank,
    source: api.Source,
    issued: int,
    renderer: Renderer,
    root: Path,
    restore: Callable[[], str],
) -> Prepared:
    p = prefix
    obs, slots = observe(p, f._read_json(p.items))
    pairs = tuple(
        (i, j)
        for i, a in enumerate(slots)
        for j, b in enumerate(slots)
        if set(a) < set(b)
    )
    status = c.coverage(bank, source, (obs,))
    summary = {
        "prefix": p.pin,
        "bank": bank.pin,
        "observation": obs.pin,
        "coverage": status,
        "slots": slots,
        "containment": pairs,
    }
    base = renderer.render(p.pending)
    check(
        digest(base) == p.rendered_sha
        and base.count(MARK) == base.count(b"<|image_pad|>") == 2,
        "template or view drift",
    )
    if status != "HIT":
        return Prepared(
            **summary,
            registration=None,
            requests=(),
            text_lengths=(),
            input_divergence=(),
        )
    reg = c.prepare(
        bank,
        source,
        (obs,),
        p.remaining,
        base,
        base.index(MARK),
        issued,
        codec.TOKENIZER,
        renderer.encode,
    )
    card = bank.retrieve(source, obs)
    check(reg is not None and card is not None, "missing registration")
    requests = []
    ids = []
    for arm, expected in zip(c.ARMS, reg.sent, strict=True):
        raw = request(p, arm, card)
        restored = await _fork(p, root / arm, raw)
        check(
            restore() == p.state.pin and observe(p, restored) == (obs, slots),
            "inexact fork",
        )
        rendered = renderer.render(raw)
        check(digest(rendered) == expected, "wrong pending template")
        ids.append(renderer.encode(rendered))
        requests.append(digest(raw))
    check(
        f.unique(tuple(requests)) and len(ids[2]) == len(ids[3]) and ids[2] != ids[3],
        "unmatched prompts",
    )
    differences = tuple(
        (c.ARMS[i], c.ARMS[j], codec.common_prefix(ids[i], ids[j]))
        for i, j in combinations(range(4), 2)
    )
    result = Prepared(
        **summary,
        registration=reg.pin,
        requests=tuple(requests),
        text_lengths=tuple(map(len, ids)),
        input_divergence=differences,
    )
    with (root / "registration.json").open("xb") as stream:
        stream.write(reg.encode())
    return result


async def rehearse(
    p: Prefix,
    roster: tuple[Assignment, Assignment],
    window: f.Window,
    review: f.Review,
    review_pin: Hash,
    issued: int,
    renderer: Renderer,
    root: Path,
) -> Prepared:
    """Public synthetic test adapter. No native sources or execution."""
    f.isolate(roster, "C")
    check(
        window.source == f.component(roster[0], "synthetic"), "synthetic donor required"
    )
    bank = f.snapshot(window, review, review_pin)
    return await _prepare(
        p,
        bank,
        f.component(roster[1], "synthetic"),
        issued,
        renderer,
        root,
        lambda: f.Snapshot.decode(p.state.encode()).pin,
    )


def _corners(vertices: list, room: tuple[float, float]) -> None:
    """The rectangle reader uses the same zero origin as the native poses."""
    width, height = room
    check(
        len(vertices) == 4
        and set(map(tuple, vertices))
        == {(0, 0), (0, height), (width, height), (width, 0)}
        and all(
            (a[0] == b[0]) != (a[1] == b[1])
            for a, b in zip(vertices, vertices[1:] + vertices[:1], strict=True)
        ),
        "unsupported room coordinates",
    )


def _native_frame(tree: Path, order: Order, p: Prefix) -> Hash:
    from control.d_prepare import _assets
    from scenesmith.agent_utils.room import SceneObject

    base = tree / "private"
    frame = f._read_json(e._pinned(base / "C_ROOM.json", order.room))
    assets = f._read_json(e._pinned(base / "C_ASSETS.json", order.assets))
    _corners(frame["room"]["room_geometry"]["footprint_vertices"], p.layout.room)
    files = _assets(tree, {"room": frame["room"], "assets": assets})
    check(files and digest(e._wire(files)) == order.files, "changed asset geometry")
    scene = dp.restore_room(frame["room"], tree, frame["matrices"])
    visible = tuple(row["id"] for row in f._read_json(p.catalog))
    check(set(visible) == set(assets), "asset inventory drift")
    originals = [SceneObject.from_dict(assets[k], scene_dir=tree) for k in visible]
    check(
        e._wire(dp.asset_rows(originals)) == e._wire(f._read_json(p.catalog)),
        "catalog drift",
    )
    return e.Snapshot.read(scene, 0, dp.catalog(originals, visible)).pin


class Readback(f.F1):
    """Keep input differences, actual decisions and independently measured effects separate."""

    registration: Hash
    evidence: Hash
    immediate: str
    delivery: str
    first_changed_fields: tuple[tuple[str, str, tuple[str, ...] | None], ...]
    on_menu: tuple[bool | None, ...]
    strict_testable: bool
    geometry: str
    legacy: c.Status
    decision: Literal["NO_UPDATE"] = "NO_UPDATE"


def readback(
    prepared: Prepared, p: Prefix, cal: c.Calibration, result: c.SceneComparison
) -> Readback:
    """Attach only a comparison of the registered four pending turns to their receipt."""
    r = cal.registration
    q = result.official
    check(
        prepared.prefix == p.pin
        and prepared.registration == r.pin
        and prepared.bank == r.bank == q.bank
        and r.observations[-1].pin == prepared.observation
        and q.calibration == cal.pin
        and q.policy == p.policy
        and q.source == digest(r.source.encode())
        and q.policy == r.observations[-1].pre.policy_sha
        and q.static_input == r.sent[3]
        and r.budget == p.remaining
        and digest(r.original) == p.rendered_sha
        and r.fit is None,
        "wrong comparison or registration",
    )
    poses = []
    for native, arm in zip(q.native, cal.arms, strict=True):
        action = arm.trace.action(r.observations[-1]) if native else None
        poses.append(action[0] if action else None)

    def changed(i: int, j: int) -> tuple[str, ...] | None:
        a, b = poses[i], poses[j]
        if a is None or b is None:
            return None
        if a.asset_id != b.asset_id:
            return ("asset_id",)
        return tuple(sorted(c._differences(a, b)))

    diffs = tuple(
        (c.ARMS[i], c.ARMS[j], changed(i, j)) for i, j in combinations(range(4), 2)
    )
    # Probes never restrict model actions. A new position has no preflight certificate.
    on_menu = tuple(
        None
        if a is None
        else a.asset_id == p.layout.target.asset
        and any(
            a.x == x and a.y == y and f.same_angle(a.yaw or 0.0, yaw)
            for x, y, yaw in p.menu
        )
        for a in poses
    )
    return Readback(
        registration=r.pin,
        evidence=result.pin,
        immediate=q.immediate,
        delivery=q.delivery,
        first_changed_fields=diffs,
        on_menu=on_menu,
        strict_testable=bool(prepared.containment) and all(on_menu),
        geometry=result.status,
        legacy=q.verdict.status,
    )


async def receive(tree: Path, vocabulary: Path) -> Prepared:
    """Signed open data only. Claim before forking. Never call a service."""
    check(
        tree == tree.resolve() == Path.cwd()
        and str(tree) == os.environ["RELEASE_TREE"],
        "foreign C root",
    )
    control, private = tree / "control", tree / "private"
    order = Order.decode(
        e._pinned(control / "C_RECEIVE.json", os.environ["PI_C_RECEIVE_SHA"])
    )
    key = e._pinned(tree.parent / "pi_f2_ed25519.pub", os.environ["PI_C_KEY_SHA"])
    sig = e._pinned(control / "C_RECEIVE.sig", os.environ["PI_C_RECEIVE_SIG_SHA"])
    verify(order, sig, key, time.time_ns())
    window = f.Window.decode(e._pinned(private / "D_WINDOW.json", order.window))
    review = f.Review.decode(e._pinned(control / "D_REVIEW.json", order.review))
    audit = read(private / "C_AUDIT.json", order.audit, c.Audit)
    check(audit.pin == order.audit, "noncanonical audit")
    d, r = order.assignments
    check(
        window.source == f.component(d, "open") and review.published < order.issued,
        "foreign donor",
    )
    bank = f.snapshot(window, review, order.review)
    check(bank.pin == order.bank, "bank drift")
    prompts = f.intake(
        tree,
        audit,
        order.audit,
        order.assignments,
        "C",
        parent_u=window.parent_u,
        bank=order.bank,
        card=bank.card.event_sha,
    )
    event = f.extract(window).event
    audit.pure(
        {d.task.raw_row, d.task.component, event.pre.policy_sha, event.proposal_sha}
    )
    p = decode_prefix(e._pinned(private / "C_PREFIX.json", order.prefix))
    check(
        digest(prompts[d.pin].encode()) == event.pre.prompt_sha
        and p.prompt == prompts[r.pin]
        and event.pre.template_sha == contract.TEMPLATE_SHA
        and event.pre.tools_sha == digest(_raw(f._read_json(p.tools)))
        and _native_frame(tree, order, p) == p.state.pin,
        "source or frame mismatch",
    )
    render = Renderer(vocabulary)
    verify(order, sig, key, time.time_ns())
    ledger = tree.parent / "C_prepare_ledger"
    check(ledger.resolve() == ledger, "linked C ledger")
    root = e.claim_once(ledger, order.prefix, order.pin)
    result = await _prepare(
        p,
        bank,
        f.component(r, "open"),
        order.issued,
        render,
        root,
        lambda: _native_frame(tree, order, p),
    )
    verify(order, sig, key, time.time_ns())
    with (root / "prepared.json").open("xb") as stream:
        stream.write(result.encode())
    return result


if __name__ == "__main__":
    asyncio.run(receive(Path.cwd(), Path(os.environ["QWEN_VOCAB_ROOT"])))
