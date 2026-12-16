"""One unmodified furniture registry, separate capture and local replay policies."""

from __future__ import annotations

import asyncio
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import provider
from .decision_audit import ArmAudit, export_audit
from .dev_memory import MOVE, Card, Opportunity, first_opportunity
from .dev_replay import attach, encode, freeze_point, restore_point
from .responses_wire import digest, parse, require, sha


def native_tools(scene: Any, cfg: Any) -> list:
    """Build the same declarations as the Designer without starting any service."""
    from scenesmith.furniture_agents.stateful_furniture_agent import (
        StatefulFurnitureAgent,
    )

    owner = SimpleNamespace(
        scene=scene,
        cfg=cfg,
        asset_manager=None,
        rendering_manager=None,
        blender_server=None,
    )
    tools = StatefulFurnitureAgent._create_designer_tools(owner)
    require(len({t.name for t in tools}) == len(tools) == 13, "unreviewed registry")
    return tools


def store(path: Path, raw: bytes) -> str:
    """Exclusive durable write of a private record or a redacted receipt."""
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return sha(raw)


def disposition(calls: list[dict], scene: Any) -> str:
    """Only replay a single, schema-checked native move of a movable object."""
    if not calls:
        return "no_call"
    if len(calls) > 1:
        return "indivisible_group"
    call = calls[0]
    if call["name"] != MOVE:
        return "unverified_tool"
    args = parse(call["arguments"])
    target = scene.objects.get(args.get("object_id"))
    if (
        target is None
        or target.immutable
        or target.object_type.value != "furniture"
        or set(args) - {"object_id", "x", "y", "yaw"}
        or any(
            type(args.get(k)) not in (float, int) or not math.isfinite(args[k])
            for k in ("x", "y", "yaw")
            if k != "yaw" or args.get(k) is not None
        )
    ):
        return "unsafe_arguments"
    return "decision_only"


async def capture(
    rt: Any, scene: Any, cfg: Any, p: dict, card: Card, *, mock: Any = None
) -> dict:
    """Seal the raw model choice before any possible invocation. No Runner.run here."""
    from agents import Agent, ModelSettings
    from agents.models.interface import ModelTracing

    ledger = rt.ledger
    body = p["request"]
    tools = native_tools(scene, cfg)
    require(
        ledger.plan.mode == "prefix_pair"
        and rt.arm in ("M", "P")
        and ledger.seg.roles == {"designer": 1}
        and not rt.intervention.sent
        and rt.intervention.event == card.event
        and [v["name"] for v in p["tools"]] == [t.name for t in tools]
        and body.get("tool_choice", "auto") in (None, "auto")
        and body["tools"] == p["tools"]
        and not ledger.report()["sent"],
        "not a free, full-registry decision",
    )
    directory = rt.capture_dir
    store(directory / "slot.txt", rt.intervention.slot.encode())
    before = digest(scene.to_state_dict())
    key = "offline-test" if mock is not None else os.environ.pop("SCENERSI_B_ASTRA_KEY")
    with rt.bind(key, mock):
        model = provider.model_for(rt, "furniture", "designer", card.event)
        try:
            reply = await asyncio.wait_for(
                model.get_response(
                    system_instructions=body.get("instructions"),
                    input=p["session"],
                    model_settings=ModelSettings(
                        max_tokens=body["max_output_tokens"],
                        tool_choice=body.get("tool_choice"),
                    ),
                    tools=tools,
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.DISABLED,
                ),
                timeout=ledger.seg.request_seconds,
            )
        finally:
            await rt.aio.close()
        wire = (directory / "request.json").read_bytes()
        raw = parse((directory / "reply.json").read_bytes())
        calls = [c for c in raw["output"] if c["type"] == "function_call"]
        require(
            raw["id"] == reply.response_id
            and [(c["call_id"], c["name"], c["arguments"]) for c in calls]
            == [
                (c.call_id, c.name, c.arguments)
                for c in reply.output
                if c.type == "function_call"
            ]
            and before == digest(scene.to_state_dict())
            and rt.intervention.wire == sha(wire)
            and ledger.report()["executed_tools"] == 0,
            "selection identity or premature execution",
        )
        reason = disposition(calls, scene)
        receipt = None
        if reason != "decision_only":
            ledger.selection_only([c["call_id"] for c in calls], reason, digest(raw))
        else:
            call = calls[0]
            native = next(t for t in tools if t.name == MOVE)
            move = rt.wrap_tools(Agent(name="Replay", tools=[native]), scene).tools[0]
            ctx = SimpleNamespace(context=None, tool_call_id=call["call_id"])
            receipt = parse(await move.on_invoke_tool(ctx, call["arguments"]))
        report = ledger.report()
        require(
            report["clean"]
            and report["sent"] == 1
            and report["exposed_requests"] == [1]
            and report["executed_tools"] == int(receipt is not None),
            "unreconciled selection",
        )
        return dict(
            reason=reason,
            calls=calls,
            receipt=receipt,
            response=digest(raw),
            wire=sha(wire),
            baseline=rt.intervention.original,
        )


def arm_record(
    rt: Any, result: dict, pre: dict, post: dict, point: str, card: Card
) -> dict:
    """Bind the immutable raw response, local execution and the actual settlement."""
    ledger = rt.ledger
    with ledger.transaction() as db:
        ledger.audit(db)
        rows = ledger.records(db)
    (charge,) = [r for r in rows if r["kind"] == "settled"]
    (sent,) = [r for r in rows if r["kind"] == "sent"]
    require(
        charge["response_sha"] == result["response"]
        and sent["wire_sha"] == result["wire"]
        and charge["calls"] == [c["call_id"] for c in result["calls"]],
        "unbound meter",
    )
    executed = result["receipt"] is not None
    return ArmAudit(
        arm=rt.arm,
        run_id=rt.run,
        job_id=None if rt.mock else ledger.window.job,
        worker_id=None if rt.mock else ledger.window.worker,
        point_sha256=point,
        baseline_sha256=result["baseline"],
        pre_sha256=digest(pre["state"]),
        card_sha256=card.evidence,
        wire_sha256=result["wire"],
        response_sha256=result["response"],
        calls=[
            dict(
                tool=c["name"],
                call_id=c["call_id"],
                arguments_sha256=digest(parse(c["arguments"])),
            )
            for c in result["calls"]
        ],
        executed=executed,
        post_sha256=digest(post["state"]) if executed else None,
        receipt_sha256=digest(result["receipt"]) if executed else None,
        terminal=None,
        missing_reason=result["reason"],
        retention="private_audit",
        input_tokens=charge["input"],
        cached_tokens=charge["cached"],
        output_tokens=charge["output"],
        cost_units=charge["cost"],
    ).model_dump(mode="json")


def decision(
    ledger: Any,
    private: Path,
    raw: bytes,
    stream: list[Opportunity],
    card: Card,
    cfg: Any,
    *,
    mock: Any = None,
) -> tuple[dict, dict | None]:
    """Restore once into a fresh process, close one segment and optionally export both."""
    from scenesmith.scene_expert.slow_memory.repair_index import snapshot

    from .dev_cycle import one_decision

    arm = ledger.window.arm
    point = sha(raw)
    directory = private / arm
    directory.mkdir(mode=0o700)
    p, scene = restore_point(raw, point, directory / "independent")
    if mock is None:
        require(
            p["image_policy"]
            == dict(engine="EEVEE", resolution=1536, samples=4, views=["top", "side"])
            and all(min(im["size"]) >= 1536 for im in p["images"]),
            "unverified native views",
        )
    rt = provider.Runtime(ledger, ledger.window.run, arm)
    attach(rt, p, card, stream, point)
    rt.capture_dir = directory
    rt.decision_grant = (ledger.pin, ledger.window.allocation, arm, rt.run)
    # The scene serializer renders asset paths relative to scene_dir. The frozen
    # prestate has already been checked before rebasing in restore_point. Compare
    # both frame and asset identities again in the isolated execution workspace.
    copied = snapshot(scene, Path(p["room"]))
    result = asyncio.run(one_decision(rt, scene, cfg, p, card, mock=mock))
    post = dict(
        snapshot(scene, Path(p["room"])),
        room_id=str(scene.room_id),
        room_type=scene.room_type,
    )
    require(
        result["receipt"] is not None
        or copied == {k: post[k] for k in ("state", "assets")},
        "non-execution mutated state",
    )
    row = arm_record(rt, result, p["before"], post, point, card)
    call = result["calls"][0] if len(result["calls"]) == 1 else None
    evidence = {
        k: p[k]
        for k in ("before", "room", "session", "budget", "seed", "images", "tools")
    }
    evidence.update(
        copy_before=copied,
        after=post,
        point_sha256=point,
        baseline=result["baseline"],
        wire=result["wire"],
        receipt=result["receipt"],
        action=row,
        tool=call["name"] if call else None,
        arguments=parse(call["arguments"]) if call else None,
        call_id=call["call_id"] if call else None,
        slot_bytes=len(rt.intervention.slot.encode()),
    )
    store(private / (arm + ".json"), encode(evidence))
    proof = store(ledger.root / (arm + ".json"), encode(row))
    pair = None
    if arm == "P":
        other = (ledger.root / "M.json").read_bytes()
        require(sha(other) == ledger.proof("M"), "changed M")
        pair = export_audit(
            {"M": parse(other), "P": row},
            synthetic=rt.mock,
            campaign=ledger.pin,
            prices=ledger.plan.prices,
        )
    ledger.close_segment(proof)
    return row, pair


class Boundary:
    """Check every Designer request in order. Stop inside HTTPX before reservation."""

    def __init__(self, private: Path, card: Card, version: str, observe: Any):
        self.private, self.card, self.version, self.observe = (
            private,
            card,
            version,
            observe,
        )
        self.stream: list[Opportunity] = []
        self.pin: str | None = None

    def __call__(self, rt: Any, ident: dict, raw: bytes) -> None:
        """No extra baseline response and no search after an eligible observation."""
        require(rt.arm == "Y" and not self.pin and not rt.slot, "closed receiver")
        if (ident["stage"], ident["role"]) != ("furniture", "designer"):
            return
        require(
            ident["event"] in ("request_initial_design", "request_design_change"),
            "unknown event",
        )
        body = parse(raw)
        observation, placed, batch, context = self.observe(body)
        offered = [t["name"] for t in body["tools"]]
        require(len(set(offered)) == len(offered) == 13, "incomplete registry")
        if observation.options:
            require(observation.options.tools == offered, "capability drift")
        require(body.get("tool_choice", "auto") in (None, "auto"), "forced action")
        point = Opportunity(
            index=len(self.stream),
            event=ident["event"],
            pre=sha(raw),
            observation=observation,
            already_placed=placed,
            indivisible_batch=batch,
        )
        self.stream.append(point)
        if not first_opportunity(self.card, self.stream):
            return
        frozen = freeze_point(
            rt=rt,
            request=raw,
            version=self.version,
            budget=rt.ledger.plan.segments["M"].model_dump(exclude={"run"}),
            **context,
        )
        self.pin = store(self.private / "point.json", frozen)
        self.stream[-1] = point.model_copy(update={"pre": self.pin})
        store(self.private / "baseline.json", raw)
        store(
            self.private / "prefix.json", encode([x.model_dump() for x in self.stream])
        )
        raise provider.PrefixCaptured()


def review_pack(
    review: Path,
    ledger: Any,
    *,
    status: str,
    synthetic: bool,
    events: list,
    pair: dict | None,
    trace: list,
    run_id: str,
) -> None:
    """Only release whitelisted audit fields. Private inputs stay in place."""
    review.mkdir(parents=True, exist_ok=True)
    summary = ledger.balance()
    with ledger.transaction() as db:
        journal = ledger.audit(db)
    accounting = {
        **summary,
        "currency": ledger.plan.prices.currency,
        "units_per_currency": ledger.plan.prices.units_per_currency,
        "actual_cost_units": 0 if synthetic else None,
        "charges": [
            {
                k: r[k]
                for k in (
                    "arm",
                    "seq",
                    "input",
                    "output",
                    "cached",
                    "cost",
                    "response_sha",
                )
            }
            for r in journal
            if r["kind"] == "settled"
        ],
    }
    files = {
        "config.json": dict(
            run_id=run_id,
            campaign_sha256=ledger.pin,
            mode="prefix_pair",
            model=ledger.plan.model,
            synthetic=synthetic,
            segments={k: v.model_dump() for k, v in ledger.plan.segments.items()},
        ),
        "summary.json": dict(
            status=status,
            synthetic=synthetic,
            training_rows=0,
            terminal=None,
            ready_for_training=False,
            worker_replay=None,
        ),
        "audit.json": dict(
            paired=pair is not None,
            journal_sha256=summary["chain"],
            pending_unknown=summary["pending_unknown"],
            training=False,
            missing=["external_worker_receipt", "paired_delivery"],
        ),
        "metrics.json": dict(
            decisions=len(events),
            executed=sum(e["executed"] for e in events),
            benefit=None,
            terminal=None,
            real_requests=0 if synthetic else None,
        ),
        "trace.json": trace,
        "events.json": events,
        "accounting.json": accounting,
    }
    if pair is not None:
        files["decision_audit.json"] = pair
    hashes = {
        name: store(review / name, encode(value)) for name, value in files.items()
    }
    hashes["run.log"] = store(
        review / "run.log", f"{run_id} {status} synthetic={synthetic}\n".encode()
    )
    store(
        review / "evidence_index.json",
        encode(
            dict(
                schema_version="scenersi.b.prefix_pair.v1",
                purpose="development_only",
                run_id=run_id,
                training=False,
                official_test=False,
                synthetic=synthetic,
                sha256=hashes,
                omitted={
                    "private": "restricted sessions, raw replies, assets, ledger and snapshots",
                    "models_meshes_databases": "server only",
                    "terminal": "no continuation",
                },
            )
        ),
    )
