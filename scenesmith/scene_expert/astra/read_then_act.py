"""Pre-registered, network-free B receiver. Deliberately unreachable from v1 entry."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from .action_effect import PROTOCOL, READS, compare, copy_scene, frame, invoke, signal
from .bank import GUIDE
from .campaign_budget import Segment
from .dev_memory import ACCESS_FIRST, MOVE, Card, Opportunity, first_opportunity, slots
from .dev_replay import encode, pictures
from .prefix_pair import disposition, native_tools, store
from .provider import _history, _settings
from .responses_wire import MODEL, decode, digest, parse, require, sha, validate_body


def registration() -> dict:
    """Separate the dry two-response policy from any paid campaign or job grant."""
    return dict(
        protocol=PROTOCOL,
        offline_only=True,
        approved=False,
        training=False,
        scope="development",
        model=MODEL,
        returned_model="deployment-version",
        arms=["M", "P"],
        tools=13,
        reads=sorted(READS),
        maximum_replies=2,
        maximum_read_groups=1,
        maximum_moves=1,
        retries=0,
        continued_delivery=False,
        sequence="first_eligible",
        selection="free",
        unresolved=None,
        baseline="unmodified_wire",
        hint=ACCESS_FIRST,
        hold="same_state",
        source="first_single_repair",
        claims=[],
        paid_requests=0,
    )


def census(
    stream: list[Opportunity], requests: list[bytes], card: Card | None
) -> list[dict]:
    """Register policies at every public opportunity up to the first intervention.

    A real no-slot request is distinct from P (a matched neutral slot). Static
    policy hashes are computed without a lookup. Neither is a third dispatch.
    """
    require(
        card is None
        or (card.kind == "net_repair" and card.instruction == ACCESS_FIRST),
        "unregistered risk",
    )
    records = []
    for i, (point, wire) in enumerate(zip(stream, requests, strict=True)):
        require(i == point.index and point.pre == sha(wire), "prefix gap")
        body = parse(wire)
        require(
            encode(body) == wire
            and len(body["tools"]) == 13
            and body.get("tool_choice") in (None, "auto"),
            "altered registry",
        )
        options = point.observation.options
        require(
            not options or options.tools == [t["name"] for t in body["tools"]],
            "public registry drift",
        )

        def augmented(slot: str) -> str:
            return sha(
                encode(
                    dict(
                        body,
                        input=[*body["input"], dict(role="developer", content=slot)],
                    )
                )
            )

        program = (
            point.observation.program()
            if point.observation.permits("net_repair")
            else GUIDE
        )
        fixed = augmented(
            program + ("" if GUIDE in program else " " + GUIDE) + "\n" + ACCESS_FIRST
        )
        triggered = bool(card and first_opportunity(card, stream[: i + 1]))
        require(not triggered or i == len(stream) - 1, "bypassed first eligible point")
        variants = slots(card, point) if triggered else {}
        memory = augmented(variants["M"]) if triggered else sha(wire)
        records.append(
            dict(
                index=i,
                no_slot=sha(wire),
                available=card is not None,
                triggered=triggered,
                retrieval_policy=memory,
                neutral=augmented(variants["P"]) if triggered else None,
                fixed=fixed,
                identical_to_fixed=memory == fixed,
            )
        )
    return records


def prepare(
    stream: list[Opportunity],
    requests: list[bytes],
    card: Card | None,
    budget: Segment,
    *,
    frame_pin: str | None = None,
) -> dict:
    """Freeze once before revealing outputs. An empty opportunity set is terminal."""
    require(
        budget.roles == {"designer": 2}
        and budget.seconds
        >= 2 * budget.request_seconds + budget.flush_seconds + budget.start_seconds,
        "invalid two-reply budget",
    )
    for wire in requests:
        validate_body(parse(wire), budget.per_output)
    records = census(stream, requests, card)
    active = bool(records and records[-1]["triggered"])
    require(
        not active or (frame_pin is not None and len(frame_pin) == 64),
        "missing prestate pin",
    )
    return dict(
        frame=frame_pin,
        registration=registration(),
        opportunities=records,
        stream=digest([p.model_dump() for p in stream]),
        card=digest(card.model_dump()) if card else None,
        budget=budget.model_dump(exclude={"run"}),
        eligible=active,
        distinguishable=bool(active and not records[-1]["identical_to_fixed"]),
    )


async def _response(
    directory: Path, n: int, tools: list, expected: bytes, raw: bytes, seconds: int
) -> bytes:
    """Send only through an in-memory transport. Reject SDK drift before the reply."""
    import httpx
    from agents import ModelSettings
    from agents.models.interface import ModelTracing
    from agents.models.openai_responses import OpenAIResponsesModel
    from openai import AsyncOpenAI

    body = parse(expected)

    def respond(request: httpx.Request) -> httpx.Response:
        require(request.content == expected, "SDK request drift")
        store(directory / f"request_{n}.json", request.content)
        store(directory / f"reply_{n}.json", raw)
        return httpx.Response(
            200, content=raw, headers={"content-type": "application/json"}
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), trust_env=False
    ) as http:
        client = AsyncOpenAI(
            api_key="offline-test",
            base_url="https://offline.invalid/v1",
            http_client=http,
            max_retries=0,
        )
        model = OpenAIResponsesModel(MODEL, client)
        response = await asyncio.wait_for(
            model.get_response(
                system_instructions=body.get("instructions"),
                input=body["input"],
                model_settings=_settings(
                    ModelSettings(tool_choice=body.get("tool_choice")),
                    body["max_output_tokens"],
                ),
                tools=tools,
                output_schema=None,
                handoffs=[],
                tracing=ModelTracing.DISABLED,
            ),
            timeout=seconds,
        )
    obj = parse(raw)
    require(
        obj["id"] == response.response_id
        and [
            (x["call_id"], x["name"], x["arguments"])
            for x in obj["output"]
            if x["type"] == "function_call"
        ]
        == [
            (x.call_id, x.name, x.arguments)
            for x in response.output
            if x.type == "function_call"
        ],
        "unbound reply",
    )
    return (directory / f"request_{n}.json").read_bytes()


async def _read_group(
    scene: Any, room: Path, tools: dict, calls: list, directory: Path
) -> tuple[list, list]:
    initial = frame(scene, room)
    receipts, returns = [], []
    for i, c in enumerate(calls):
        name, cid = c["name"], c["call_id"]
        require(name in READS and frame(scene, room) == initial, "not a read group")
        value = await invoke(tools[name], c)
        receipt = signal(name, value)
        require(frame(scene, room) == initial, "read changed state or assets")
        item = dict(type="function_call_output", call_id=cid, output=value)
        store(directory / f"feedback_{i}.json", encode(item))
        receipts.append(
            dict(
                call=cid,
                name=name,
                arguments=digest(parse(c["arguments"])),
                result=digest(value),
                state=digest(initial),
                findings=receipt,
            )
        )
        returns.append(item)
    return receipts, returns


async def branch(
    *,
    arm: str,
    workspace: Path,
    start: dict,
    room: Path,
    cfg: Any,
    card: Card,
    stream: list[Opportunity],
    requests: list[bytes],
    budget: Segment,
    replies: tuple[bytes, ...],
    plan_pin: str,
    frame_pin: str,
) -> dict:
    """Exercise a fresh branch on scripted, untrusted replies. Never dispatch arbitrary tools."""
    from openai import OpenAIError

    plan = prepare(stream, requests, card, budget, frame_pin=frame_pin)
    require(
        arm in ("M", "P")
        and digest(plan) == plan_pin
        and plan["eligible"]
        and digest(start) == frame_pin
        and 1 <= len(replies) <= 2,
        "unregistered branch",
    )
    workspace.mkdir(mode=0o700)
    store(workspace / "preregistration.json", encode(plan))
    scene = copy_scene(start, room, workspace / "reads")
    initial = frame(scene, room)
    tools = native_tools(scene, cfg)
    lookup = {t.name: t for t in tools}
    point = stream[-1]
    body = parse(requests[-1])
    require(list(lookup) == [t["name"] for t in body["tools"]], "registry drift")
    pictures(body["input"])
    hint = dict(role="developer", content=slots(card, point)[arm])
    require(hint not in body["input"], "duplicate slot")
    body["input"].append(hint)
    pin = plan["opportunities"][-1]["retrieval_policy" if arm == "M" else "neutral"]
    require(sha(encode(body)) == pin, "different intervention")
    original = encode(body)
    result = dict(
        protocol=PROTOCOL,
        arm=arm,
        plan=plan_pin,
        pre=frame_pin,
        synthetic=True,
        paid=0,
        attempts=1,
        requests=[],
        reads=[],
        executed=False,
        transition=None,
        terminal=None,
        reason="no_response",
    )
    seen = {x[k] for x in body["input"] for k in ("call_id", "id") if x.get(k)}
    groups, returns = {}, {}
    stage = ("furniture", "designer")
    for n in (1, 2):
        if len(replies) < n:
            result["reason"] = "missing_reply"
            break
        row = dict(ordinal=n)
        result["requests"].append(row)
        try:
            validate_body(body, budget.per_output)
            require(frame(scene, room) == initial, "prestate drift")
            if n == 2:
                base = parse(original)
                size = len(base["input"])
                require(
                    encode(dict(body, input=body["input"][:size])) == original
                    and result["reads"],
                    "unbound continuation",
                )
                _history(body["input"][size:], groups, returns, stage)
            wire = await _response(
                workspace,
                n,
                tools,
                encode(body),
                replies[n - 1],
                budget.request_seconds,
            )
            raw = parse(replies[n - 1])
            row.update(wire=sha(wire), reply=sha(replies[n - 1]))
            _, calls, (i, o, c) = decode(parse(wire), raw, capture_group=True)
            row.update(
                input=i, output=o, cached=c, calls=[item["name"] for item in calls]
            )
            require(
                raw["model"] == plan["registration"]["returned_model"]
                and i <= budget.per_input
                and o <= body["max_output_tokens"],
                "unbound version or usage",
            )
            ids = [
                raw["id"],
                *[x["id"] for x in raw["output"]],
                *[x["call_id"] for x in calls],
            ]
            require(
                all(ids) and len(set(ids)) == len(ids) and not seen.intersection(ids),
                "duplicate call",
            )
            seen.update(ids)
        except (
            ValueError,
            KeyError,
            TypeError,
            TimeoutError,
            OpenAIError,
            AttributeError,
            IndexError,
        ):
            result["reason"] = "invalid_response"
            break
        if not calls:
            result["reason"] = "no_call"
            break
        if all(call["name"] in READS for call in calls):
            if n == 2:
                result["reason"] = "second_read"
                break
            try:
                receipts, feedback = await _read_group(
                    scene, room, lookup, calls, workspace
                )
                results = [
                    parse((workspace / f"feedback_{k}.json").read_bytes())
                    for k in range(len(calls))
                ]
                require(results == feedback, "modified result")
            except (ValueError, KeyError, TypeError, OSError, RuntimeError):
                result["reason"] = "failed_read"
                break
            groups[raw["output"][0]["id"]] = (
                stage,
                n,
                [digest(x) for x in raw["output"]],
                [v["call"] for v in receipts],
            )
            returns = {r["call"]: r["result"] for r in receipts}
            result["reads"] = receipts
            body["input"].extend([*raw["output"], *results])
            continue
        reason = disposition(calls, scene)
        if reason != "decision_only":
            result["reason"] = reason
            break
        try:
            result["transition"] = await compare(start, room, workspace, cfg, calls[0])
        except (ValueError, KeyError, TypeError, OSError, RuntimeError):
            result["executed"] = None
            result["reason"] = "unverified_write"
            break
        result["executed"] = True
        result["reason"] = result["transition"]["effect"]
        break
    store(workspace / "outcome.json", encode(result))
    return result
