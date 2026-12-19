"""A-side C reconstruction. No generation, job creation, scoring or learning."""

from __future__ import annotations

import base64
import json
from dataclasses import replace
from pathlib import Path
from typing import Literal

from ...qwen4 import bf16_readonly as ro
from ...qwen4 import bf16_runtime as bf
from ...qwen4 import binding_v2 as codec
from ...qwen4 import contract, native_history, native_replay
from . import calibration_v2 as c
from . import fast_v2 as f
from .schema import Hash, Nat, check, digest


class TemplatePair(f.F1):
    """Ordered, non-interchangeable identities of one template."""

    protocol: Literal["scenersi.f1.v2"] = f.VERSION
    file_sha: Literal[contract.TEMPLATE_SHA]
    effective_sha: Literal[contract.EFFECTIVE_SHA]

    @classmethod
    def measure(cls, raw: bytes) -> TemplatePair:
        """Validate before removing exactly one final LF."""
        check(
            type(raw) is bytes and digest(raw) == contract.TEMPLATE_SHA, "template file"
        )
        return cls(file_sha=digest(raw), effective_sha=digest(raw.removesuffix(b"\n")))


class TextScope(f.F1):
    """CPU contract only. No claim of visual expansion or BF16 execution."""

    templates: TemplatePair
    receiver: bf.Receiver
    source: Hash
    roles: tuple[tuple[str, str, int, str], ...]
    tool_order: tuple[str, ...]
    q8_tools: Hash
    native_instances: Hash
    native_version: Nat | None
    initial: f.Snapshot
    registration: c.Registration
    text_lengths: tuple[Nat, Nat, Nat, Nat]

    def shared_target(self) -> bytes:
        """Bridge the public pre-action subset only, in the consumer's exact field order."""
        from ...qwen4 import bf16_ingress as ingress

        pre = self.registration.observations[-1].pre
        check(
            self.native_version == pre.scene_version == self.initial.version,
            "missing native history",
        )
        target = ingress.Target(
            protocol=pre.schema_id,
            role=pre.role,
            stage=pre.stage,
            phase=pre.phase,
            policy_sha=pre.policy_sha,
            tools_sha=pre.tools_sha,
            tool_order=self.tool_order,
            template_sha=pre.template_sha,
            history_sha=pre.history_sha,
            images=pre.images,
            scene_version=self.native_version,
            instances_sha=self.native_instances,
        )
        ingress.match_receiver(
            target, self.receiver, ingress.Templates.from_bytes(self.templates.encode())
        )
        return target.model_dump_json().encode()


class ExpandedScope(f.F1):
    """The only admissible scope for the extended signed archive."""

    text: Hash
    layout_sha: tuple[Hash, Hash, Hash, Hash]
    lengths: tuple[Nat, Nat, Nat, Nat]
    pixels_sha: Hash


def _native_prefix(p, wire: bytes, tools: Hash, images: tuple[Hash, Hash]) -> codec.FrozenSource:
    """Retain one history record per original reply on the extended C path only."""
    from control import c_receiver as rx

    if isinstance(p, rx.ReadPrefix):
        capture = native_history.InitialInput(
            wire, tools, images, reads=p.reads, items=p.items, catalog=p.catalog,
            state=p.state.state, instructions=p.instructions, pending=p.pending,
        )
        count = len(p.reads.turns)
    else:
        capture = native_history.NativeInput(wire, tools, images)
        count = 2
    native, events = capture.project(b"", b"")
    check(len(events) == count and p.state.version == 0, "native prefix drift")
    return native


def reconstruct(
    root: Path,
    prefix: bytes,
    bank: f.Bank,
    recipient: c.api.Source,
    issued: int,
    receiver: bf.Receiver,
) -> tuple[TextScope, codec.FrozenSource]:
    """Recover only the observed SDK history. Render a fresh BF16 request without a reply."""
    from control import c_receiver as rx

    receiver = bf.Receiver.model_validate(receiver.model_dump())
    templates = TemplatePair.measure(
        (root / "tokenizer-compat/chat_template.jinja").read_bytes()
    )
    renderer = rx.Renderer(root)
    p = rx.decode_prefix(prefix)
    items = f._read_json(p.items)
    observed, _ = rx.observe(p, items)
    check(digest(renderer.render(p.pending)) == p.rendered_sha, "history render drift")
    messages, _ = rx._history(p, items)
    tools = f._read_json(p.tools)
    encoded_tools = json.dumps(tools, ensure_ascii=False, allow_nan=False).encode()
    order = tuple(row["function"]["name"] for row in tools)
    check(
        receiver.policy != p.policy
        and receiver.template == templates.effective_sha
        and observed.pre.tools_sha == digest(rx._raw(tools))
        and receiver.tools == digest(encoded_tools)
        and f.unique(order)
        and (recipient.domain == "synthetic" or len(order) == 13),
        "receiver or tool drift",
    )
    # Commit both encodings from *one* ordered schema. NativeInput preserves
    # JSON spaces, whereas the donor hashes compact JSON.
    wire = rx._raw({"messages": messages, "tools": tools})
    for message in messages:
        for call in message.get("tool_calls", ()):
            fn = call["function"]
            args = f._read_json(fn["arguments"].encode())
            check(isinstance(args, dict), "tool arguments")
            fn["arguments"] = args
    parts = messages[-1]["content"]
    check(len(parts) == 2 and messages[-1]["role"] == "user", "carrier")
    images = tuple(
        base64.b64decode(
            part["image_url"]["url"].removeprefix(rx.vision.PNG), validate=True
        )
        for part in parts
    )
    check(
        tuple(map(digest, images)) == observed.pre.images and f.unique(images),
        "ordered images",
    )
    messages[-1]["content"] = [
        {"type": "text", "text": ""},
        {"type": "image"},
        {"type": "image"},
    ]
    history = json.dumps(messages, allow_nan=False).encode()
    check(
        not any(
            token in history + p.tools for token in (b"<|", b"<think>", b"<tool_call>")
        ),
        "reserved input",
    )
    # Snapshot sequence numbers are local to the journal. A pristine native
    # journal starts at 1. Never relabel an effect from an earlier visit.
    native = None
    initial, registry = p.state, observed.registry
    if len(order) == 13:
        native = _native_prefix(p, wire, receiver.tools, observed.pre.images)
        registry = f.Registry.decode(native.registry)
        check(
            registry.version == 1
            and registry.available_assets == observed.registry.available_assets,
            "native prefix drift",
        )
        initial = f.Snapshot(
            version=registry.version, state=p.state.state, objects=p.state.objects
        )
    state = f.view_pin(
        initial.ids,
        initial.state,
        initial.version,
        registry.pin,
        observed.pre.images,
        initial.pin,
    )
    context = observed.pre.context
    views = tuple(
        v.model_copy(update={"scene_version": initial.version, "state_sha": state})
        for v in context.views
    )
    target = c.api.Pre(
        **{
            **observed.pre.model_dump(),
            "policy_sha": receiver.policy,
            "tools_sha": receiver.tools,
            "template_sha": templates.effective_sha,
            "history_sha": digest(history),
            "scene_version": initial.version,
            "assets_sha": registry.pin,
            "instances_sha": state,
            "context": context.model_copy(update={"views": views}),
        }
    )
    obs = f.Observation(
        **{
            **observed.model_dump(),
            "pre": target,
            "registry": registry,
            "geometry": initial.pin,
            "current": initial.version,
        }
    )
    card = bank.retrieve(recipient, obs)
    check(
        card is not None and c.coverage(bank, recipient, (obs,)) == "HIT",
        "no opportunity",
    )
    source = codec.FrozenSource(
        messages=history,
        tools=encoded_tools,
        images=images,
        registry=registry.encode(),
        control=c.CONTROL[target.kind],
        card=card,
        reply=b"",
    )

    if native is not None:
        check(
            replace(native, control=source.control, card=card) == source,
            "native prefix drift",
        )
    inventory = [
        native_replay.Instance(**item.model_dump()).model_dump()
        for item in p.state.objects
    ]

    def render(insert: bytes) -> bytes:
        messages[-1]["content"][0]["text"] = insert.decode()
        return renderer.template.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=True,
            reasoning_effort="high",
            preserve_thinking=True,
        ).encode()

    base = render(b"")
    check(
        base.count(rx.MARK) == 2 and base != renderer.render(p.pending), "BF16 render"
    )
    reg = c.prepare(
        bank,
        recipient,
        (obs,),
        p.remaining,
        base,
        base.index(rx.MARK),
        issued,
        codec.TOKENIZER,
        renderer.encode,
    )
    check(reg is not None, "no registration")
    wires = tuple(
        render(x)
        for x in (b"", c.PROGRAM, c.PROGRAM + source.control, c.PROGRAM + card)
    )
    check(
        tuple(map(digest, wires)) == reg.sent and f.unique(reg.sent), "BF16 injection"
    )
    catalog = {row["id"]: row for row in f._read_json(p.catalog)}
    return TextScope(
        templates=templates,
        receiver=receiver,
        source=source.pin(),
        roles=rx.duty_table(p, catalog),
        tool_order=order,
        q8_tools=observed.pre.tools_sha,
        native_instances=contract.digest(inventory),
        native_version=initial.version if native is not None else None,
        initial=initial,
        registration=reg,
        text_lengths=tuple(len(renderer.encode(x)) for x in wires),
    ), source


def expand(
    root: Path, text: TextScope, source: codec.FrozenSource, expected: Hash
) -> ExpandedScope:
    """Replay all token, pixel, mask and spatial positions using the pinned CPU processor."""
    check(
        text.pin == expected and source.pin() == text.source and source.reply == b"",
        "receiver scope drift",
    )
    check(len(text.tool_order) == 13, "missing full tools")
    text.shared_target()
    codec._pinned(root / "config.json", codec.CONFIG_SHA)
    codec._pinned(root / "preprocessor_config.json", codec.PROCESSOR_SHA)
    base = codec.prepare_views(root, source, text.source)[0]
    messages = json.loads(source.messages)
    messages[-1]["content"][-3]["text"] += c.PROGRAM.decode()
    program = replace(source, messages=json.dumps(messages).encode())
    views = (base, *codec.prepare_views(root, program, program.pin()))
    reg = text.registration
    for arm, view, n in zip(c.ARMS, views, text.text_lengths, strict=True):
        check(
            view.wire == c.inject(reg.original, reg.offset, arm, source.card)
            and view.text_tokens == n
            and view.layout.pixels_sha == base.layout.pixels_sha
            and tuple(v.image_sha for v in view.views)
            == reg.observations[-1].pre.images,
            "unbound expansion",
        )
    lengths = tuple(len(v.prompt) for v in views)
    check(
        0 < lengths[0] < lengths[1] < lengths[2] == lengths[3] <= 32768,
        "visual lengths",
    )
    return ExpandedScope(
        text=text.pin,
        layout_sha=tuple(map(ro._layout, views)),
        lengths=lengths,
        pixels_sha=base.layout.pixels_sha,
    )
