"""Opt-in B routing. No global SDK patches, Chat transport or environment credentials."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, AsyncIterator, Iterator
from uuid import uuid4

from .responses_wire import (
    BASE,
    INCLUDE,
    MODEL,
    Ledger,
    decode,
    digest,
    parse,
    require,
    sha,
)

_active: ContextVar[Runtime | None] = ContextVar("astra_arm", default=None)
_decision: ContextVar[dict | None] = ContextVar("astra_decision", default=None)
_stage_client: ContextVar[tuple | None] = ContextVar("astra_stage_client", default=None)


def _connection_transport(*, asynchronous: bool, cold: bool, stage: bool = False) -> Any:
    """Retry only socket establishment, never HTTP writes, reads or responses."""
    import httpx

    # HTTPcore retries ConnectError / ConnectTimeout inside _connect, before
    # handing a stream to the HTTP protocol. No SDK or application retries.
    options = dict(trust_env=False, retries=5 if cold else 0)
    if asynchronous:
        # Only the client closed inside the same planner loop may retain a socket.
        return httpx.AsyncHTTPTransport(
            **options,
            limits=httpx.Limits(
                max_keepalive_connections=1 if stage else 0,
                keepalive_expiry=3.0,
            ),
        )
    if cold:
        # Structured calls can be separated by minutes of rendering. Match
        # the async path instead of attempting a write on an idle connection.
        options["limits"] = httpx.Limits(max_keepalive_connections=0)
    return httpx.HTTPTransport(**options)


def _transport_status(seq: int, event: str, info: dict) -> None:
    """Log only the transport phase and error class, never request/response data."""
    if event.endswith(".failed"):
        logging.getLogger(__name__).warning(
            "B transport seq=%d phase=%s type=%s",
            seq,
            event,
            type(info.get("exception")).__name__,
        )


def current() -> Runtime | None:
    runtime = _active.get()
    require(runtime or not os.getenv("SCENERSI_B_WORKER"), "missing B worker context")
    return runtime


def reject_overlap() -> None:
    from scenesmith.scene_expert.slow_memory import paired_wire

    require(
        not any(
            v.get() is not None
            for v in (
                paired_wire._sampler,
                paired_wire._target,
                paired_wire._observer,
                paired_wire._expected,
            )
        ),
        "paired observer or sampler active",
    )
    require(
        not any(
            os.getenv(k)
            for k in (
                "SCENEEXPERT_ROUTING_CAPTURE_ROOT",
                "SCENEEXPERT_NATURAL_VISIT_ROOT",
                "VLLM_HOST_IP",
                "VLLM_PORT",
                "SCENEEXPERT_LOCAL_SERVER",
            )
        ),
        "another runtime active",
    )
    require(os.getenv("OPENAI_AGENTS_DISABLE_TRACING") == "1", "tracing must be off")


def _history(items: list, groups: dict, results: dict, stage_role: tuple) -> None:
    """Whole earlier turns may be trimmed. Orphaned, transplanted or changed items may not."""
    cursor = 0
    seen = set()
    position = 0
    while cursor < len(items):
        item = items[cursor]
        if item.get("type", "message") == "message" and item.get("role") in (
            "user",
            "developer",
            "system",
        ):
            cursor += 1
            continue
        recipe = groups.get(item.get("id"))
        require(
            recipe and recipe[0] == stage_role and recipe[1] > position,
            "unbound or reordered history",
        )
        _, position, hashes, calls = recipe
        require(
            [digest(x) for x in items[cursor : cursor + len(hashes)]] == hashes,
            "changed response group",
        )
        cursor += len(hashes)
        for cid in calls:
            require(
                cid not in seen and cursor < len(items), "missing or repeated return"
            )
            result = items[cursor]
            require(
                result.get("type") == "function_call_output"
                and result["call_id"] == cid
                and results.get(cid) == digest(result["output"]),
                "orphan or altered return",
            )
            seen.add(cid)
            cursor += 1


class PrefixCaptured(BaseException):
    """Stop the native Y stack before HTTPX writes or reserves the fork request."""


class Runtime:
    """Bound to one process and arm. Opaque reasoning only survives in this process."""

    def __init__(
        self, ledger: Ledger, run: str, arm: str, *, mode: str = "astra", slot: str = ""
    ):
        require(
            mode in ("astra", "joint")
            and (
                arm in ("X", "H", "P", "M", "joint")
                or (arm == "Y" and hasattr(ledger, "sending"))
            )
            and (mode == "joint") == (arm == "joint"),
            "scope",
        )
        self.ledger, self.run, self.arm, self.mode, self.slot = (
            ledger,
            run,
            arm,
            mode,
            slot,
        )
        self.groups, self.calls, self.results = {}, {}, {}
        self.delivery = ""
        self.filtered = {}
        self.closed = False
        self.sync = self.aio = None

    def record_receiver(self, identity: dict) -> None:
        """Enable ephemeral recording for a dedicated offline receiver."""
        from .joint import ordered_digest

        require(
            self.arm == "H"
            and self.run == identity["session"]
            and not self.closed
            and self.sync is None,
            "receiver session",
        )
        self.receiver_pin = ordered_digest(identity)
        self.turns = []
        self.filters = []

    def attach_repair(self, branch: dict, batch) -> None:
        """Bind a read-only arm before the first repair request, never to the planner."""
        from pathlib import Path

        require(
            self.arm in ("H", "P", "M")
            and self.arm == branch["arm"]
            and self.run == branch["session"]
            and Path(self.ledger.path).resolve().parent
            == Path(branch["directory"]).resolve()
            and branch["consumer"] == "before_designer_repair"
            and digest(self.ledger.limits) == branch["budget"]
            and not self.slot
            and not hasattr(self, "repair")
            and not self.closed,
            "invalid repair branch",
        )
        with self.ledger.transaction() as db:
            require(
                not any(
                    r["kind"] in ("sent", "retrieval") for r in self.ledger.records(db)
                ),
                "branch already active",
            )
            self.ledger.log(
                db,
                "retrieval",
                arm=self.arm,
                run=self.run,
                parent=branch["parent"],
                slot=digest(branch["slot"]),
                rejections=branch["rejections"],
            )
        batch.attach(self, branch)
        self.batch = batch
        self.repair = dict(branch)
        self.slot = branch["slot"]
        self.repair_seen = False

    @contextmanager
    def bind(self, key: str, transport: Any = None) -> Iterator[Runtime]:
        import httpx
        from openai import AsyncOpenAI, OpenAI

        reject_overlap()
        require(
            _active.get() is None
            and not self.closed
            and key
            and (transport is None or isinstance(transport, httpx.MockTransport)),
            "invalid scope",
        )
        require(
            transport is not None
            or (
                self.mode == "astra"
                and self.arm == "X"
                and not hasattr(self.ledger, "sending")
                and not hasattr(self, "intervention")
                and os.getenv("SCENERSI_B_WORKER") == self.run
            )
            or (
                hasattr(self, "cold_grant")
                and self.arm in ("X", "Y")
                and self.ledger.plan.mode == "prefix_pair"
                and not self.slot
                and self.cold_grant
                == (self.ledger.pin, self.ledger.window.allocation, self.arm, self.run)
                and self.ledger.window.arm == self.arm
                and self.ledger.window.run == self.run
                and os.getenv("SCENERSI_B_WORKER") == self.run
                and not hasattr(self, "intervention")
            )
            or (
                hasattr(self, "decision_grant")
                and self.arm in ("M", "P")
                and hasattr(self, "intervention")
                and self.ledger.plan.mode == "prefix_pair"
                and self.decision_grant
                == (self.ledger.pin, self.ledger.window.allocation, self.arm, self.run)
                and self.ledger.window.run == self.run
                and self.ledger.window.arm == self.arm
            ),
            "unapproved network",
        )
        self.mock = transport is not None
        # Give a slow reply time to arrive on the original connection. Leave
        # room to validate and commit it before the signed absolute deadline.
        segment = getattr(self.ledger, "seg", None)
        timeout = segment.request_seconds - 30 if segment is not None else 90
        cold = self.arm in ("X", "Y") and timeout >= 300
        options = dict(
            base_url=BASE,
            api_key=key,
            max_retries=0,
            timeout=httpx.Timeout(timeout, connect=8) if cold else timeout,
        )
        http = dict(trust_env=False, follow_redirects=False)

        async def before(req: Any) -> None:
            if hasattr(self, "batch"):
                await self.batch.stage(self, req)
            self.before(req)
            if cold:
                async def trace(event: str, info: dict) -> None:
                    _transport_status(req.extensions["astra_seq"], event, info)

                req.extensions["trace"] = trace
            if hasattr(self.ledger, "sending"):
                self.ledger.sending(req.extensions["astra_seq"], req.content)

        def before_sync(req: Any) -> None:
            serial = hasattr(self.ledger, "sending")
            if serial:
                require(
                    self.arm in ("X", "Y") and self.ledger.plan.mode == "prefix_pair",
                    "serial async writer only",
                )
            self.before(req)
            if cold:
                req.extensions["trace"] = lambda event, info: _transport_status(
                    req.extensions["astra_seq"], event, info
                )
            if serial:
                self.ledger.sending(req.extensions["astra_seq"], req.content)

        async def after(resp: Any) -> None:
            await resp.aread()
            self.after(resp)

        self.sync = OpenAI(
            **options,
            http_client=httpx.Client(
                **http,
                transport=transport or _connection_transport(asynchronous=False, cold=cold),
                event_hooks={"request": [before_sync], "response": [self.after]},
            ),
        )
        def async_client(*, stage: bool = False) -> Any:
            return AsyncOpenAI(
                **options,
                http_client=httpx.AsyncClient(
                    **http,
                    transport=transport or _connection_transport(
                        asynchronous=True, cold=cold, stage=stage
                    ),
                    event_hooks={"request": [before], "response": [after]},
                ),
            )

        self.aio = async_client()
        self._stage_factory = async_client if cold and not self.mock else None
        token = _active.set(self)
        try:
            yield self
        finally:
            _active.reset(token)
            self._stage_factory = None
            self.closed = True
            self.sync.close()
            self.groups.clear()
            self.calls.clear()
            self.results.clear()

    @asynccontextmanager
    async def planner_connection(self) -> AsyncIterator[None]:
        """Reuse one warm connection within a single native planner loop only."""
        factory = getattr(self, "_stage_factory", None)
        if factory is None:
            yield
            return
        require(self is current() and _stage_client.get() is None, "nested stage")
        async with factory(stage=True) as client:
            token = _stage_client.set((self, client))
            try:
                yield
            finally:
                _stage_client.reset(token)

    @contextmanager
    def decision(
        self, stage: str, role: str, event: str, decision_id: str | None = None
    ) -> Iterator[None]:
        require(self is current() and not self.closed, "stale scope")
        require(
            self.mode == "astra" or role in ("memory_extract", "memory_adapt"),
            "joint action route",
        )
        identity = dict(
            run=self.run,
            arm=self.arm,
            stage=stage,
            role=role,
            event=event,
            decision=decision_id or uuid4().hex,
        )
        if decision_id is not None:
            with self.ledger.transaction() as db:
                if not any(
                    r.get("decision") == decision_id for r in self.ledger.records(db)
                ):
                    self.ledger.log(db, "decision_start", **identity)
        token = _decision.set(identity)
        try:
            yield
        except PrefixCaptured:
            raise
        except BaseException as e:
            if self.mode == "astra":
                logging.getLogger(__name__).warning(
                    "B request failure stage=%s role=%s type=%s cause=%s",
                    stage, role, type(e).__name__, type(e.__cause__).__name__,
                )
            with self.ledger.transaction() as db:
                self.ledger.log(db, "stop", **identity, reason=type(e).__name__)
            raise
        finally:
            _decision.reset(token)

    def before(self, req: Any, *, check_only: bool = False) -> None:
        reject_overlap()
        ident = _decision.get()
        require(ident and current() is self and not self.closed, "unbound request")
        require(
            str(req.url) == BASE + "/responses" and req.method == "POST",
            "wrong endpoint",
        )
        require(
            not any(
                k.startswith(("x-scene", "x-pair", "x-repair")) for k in req.headers
            ),
            "local correlation header",
        )
        body = parse(req.content)
        slot_sha = None
        if hasattr(self, "intervention"):
            require(not self.slot and not hasattr(self, "repair"), "mixed intervention")
            slot_sha = self.intervention.check(
                ident, req.content, check_only=check_only
            )
        if hasattr(self, "repair") and not self.repair_seen:
            from .joint import ordered_digest

            require(
                (ident["stage"], ident["role"], ident["event"])
                == ("furniture", "designer", "request_design_change"),
                "early exposure",
            )
            history = list(body["input"])
            if self.slot:
                require(
                    history
                    and history.pop() == {"role": "developer", "content": self.slot},
                    "wrong repair slot",
                )
            require(
                ordered_digest(history) == self.repair["history"]
                and ordered_digest(body.get("tools", [])) == self.repair["tools"],
                "changed repair input",
            )
            require(check_only or self.batch.ready.is_set(), "unstaged branch")
            self.repair_seen = not check_only
        if self.mode == "joint":
            require(
                not body.get("tools")
                and body.get("text", {}).get("format", {}).get("type") == "json_schema",
                "joint tools",
            )
        if isinstance(body["input"], list):
            _history(
                body["input"],
                self.groups,
                {**self.results, **self.filtered},
                (ident["stage"], ident["role"]),
            )
        import json

        text = json.dumps([body.get("instructions"), body["input"]], ensure_ascii=False)
        visible = bool(self.slot and self.slot in text)
        delivered = bool(
            self.delivery
            and json.dumps(self.delivery, ensure_ascii=False)[1:-1] in text
        )
        if visible or delivered:
            with self.ledger.transaction() as db:
                require(
                    any(r["kind"] == "retrieval" for r in self.ledger.records(db))
                    or not hasattr(self, "scope"),
                    "premature exposure",
                )
        extra = {}
        if (
            not check_only
            and hasattr(self, "donor_observation")
            and (ident["stage"], ident["role"]) == ("furniture", "designer")
        ):
            extra["public_sha"] = self.donor_observation(body, sha(req.content))
            if self.arm == "X" and os.environ.get("SCENERSI_B_READ_AUDIT") == "1":
                from .dev_replay import pictures

                try:
                    views = pictures(body["input"])
                    extra["public_views"] = digest(views[-2:])
                except (
                    TypeError,
                    KeyError,
                    ValueError,
                    AttributeError,
                    IndexError,
                    OSError,
                ):
                    extra["public_views"] = None
        if not check_only and hasattr(self, "receiver_boundary"):
            self.receiver_boundary(self, ident, req.content)
        if not check_only and hasattr(self, "capture_dir"):
            with (self.capture_dir / "request.json").open("xb") as f:
                f.write(req.content)
        seq = self.ledger.reserve(
            body,
            dict(
                **ident,
                **extra,
                wire_sha=sha(req.content),
                feedback=[
                    [r["call_id"], digest(r["output"])]
                    for r in body["input"]
                    if isinstance(r, dict) and r.get("type") == "function_call_output"
                ],
                delivery_sha=digest(self.delivery) if delivered else None,
                slot_sha=digest(self.slot) if visible else slot_sha,
            ),
            check_only=check_only,
        )
        req.extensions["astra_seq"] = seq

    def after(self, resp: Any) -> None:
        resp.read()
        seq = resp.request.extensions["astra_seq"]
        if hasattr(self.ledger, "sending"):
            # The SDK wraps hook failures as connection errors. Keep a minimal
            # transport receipt even if validation rejects the response below.
            # Never let a receipt authorize execution or clear a reservation.
            try:
                result = parse(resp.content)
            except (ValueError, UnicodeError):
                result = {}
            if not isinstance(result, dict):
                result = {}

            def fields(key: str) -> dict:
                value = result.get(key)
                return value if isinstance(value, dict) else {}

            def label(value: Any) -> str | None:
                import re

                if isinstance(value, str) and re.fullmatch(r"[\w.\[\]-]{1,96}", value):
                    return value
                return None

            with self.ledger.transaction() as db:
                self.ledger.log(
                    db,
                    "http_receipt",
                    seq=seq,
                    http=resp.status_code,
                    status=label(result.get("status")),
                    model=label(result.get("model")),
                    error=label(fields("error").get("code")),
                    parameter=label(fields("error").get("param")),
                    incomplete=label(fields("incomplete_details").get("reason")),
                    response_sha=sha(resp.content),
                    usage={
                        k: fields("usage")[k]
                        for k in ("input_tokens", "output_tokens", "total_tokens")
                        if type(fields("usage").get(k)) is int
                    },
                )
        require(resp.status_code == 200, "http " + str(resp.status_code))
        if hasattr(self, "capture_dir"):
            with (self.capture_dir / "reply.json").open("xb") as f:
                f.write(resp.content)
                f.flush()
                os.fsync(f.fileno())
        body = parse(resp.request.content)
        reply = parse(resp.content)
        if hasattr(self, "turns") and self.mock:
            self.turns.append((resp.request.content.decode(), reply))
        _, calls, usage = decode(
            body,
            reply,
            capture_group=(
                hasattr(self, "capture_dir")
                and self.arm in ("M", "P")
                and self.ledger.plan.mode == "prefix_pair"
            ),
        )
        self.ledger.settle(seq, reply, usage, resp.headers.get("x-request-id"), calls)
        ident = _decision.get()
        if self.ledger.limits.get("returned_model"):
            require(
                reply["model"] == self.ledger.limits["returned_model"],
                "unexpected model revision",
            )
        if calls:
            for call in calls:
                self.calls[call["call_id"]] = (
                    seq,
                    call["name"],
                    digest(parse(call["arguments"])),
                )
        first = reply["output"][0].get("id")
        if first:
            require(first not in self.groups, "duplicate response item id")
            self.groups[first] = (
                (ident["stage"], ident["role"]),
                seq + getattr(self, "prefix_length", 0),
                [digest(x) for x in reply["output"]],
                [c["call_id"] for c in calls],
            )

    def acknowledge(self, response_id: str, model_calls: list | None = None) -> None:
        """Require SDK and settled HTTP identities to agree before execution."""
        with self.ledger.transaction() as db:
            rows = self.ledger.records(db)
            matched = [
                r
                for r in rows
                if r.get("response") == response_id and r["kind"] == "settled"
            ]
            require(
                len(matched) == 1
                and not any(
                    r.get("response") == response_id and r["kind"] == "sdk"
                    for r in rows
                ),
                "SDK receipt mismatch",
            )
            row = matched[0]
            require(row["calls"] == (model_calls or []), "SDK tool group differs")
            self.ledger.log(db, "sdk", seq=row["seq"], response=response_id)

    def wrap_tools(self, agent: Any, scene: Any) -> Any:
        from agents import FunctionTool

        from scenesmith.scene_expert.slow_memory.repair_edits import _objects

        def wrap(tool: Any) -> Any:
            require(isinstance(tool, FunctionTool), "hosted tools disabled")

            async def invoke(ctx: Any, arguments: str) -> Any:
                cid = ctx.tool_call_id
                require(current() is self and cid in self.calls, "orphan call")
                seq, name, params = self.calls[cid]
                require(
                    (tool.name, digest(parse(arguments))) == (name, params),
                    "dispatch drift",
                )

                def state() -> dict | None:
                    return _objects(scene) if hasattr(scene, "objects") else None

                pre = state()
                with self.ledger.transaction() as db:
                    rows = self.ledger.records(db)
                    require(
                        not any(
                            r.get("call_id") == cid or r["kind"] in ("stop", "selected")
                            for r in rows
                        ),
                        "tool replay",
                    )
                    self.ledger.log(
                        db,
                        "executing",
                        seq=seq,
                        call_id=cid,
                        name=name,
                        arguments_sha=params,
                        pre=digest(pre),
                    )
                from .capture import witness

                record = (
                    hasattr(scene, "to_state_dict")
                    and getattr(self, "scope", None) is not None
                )
                if record:
                    witness(
                        self,
                        "before",
                        scene,
                        call_id=cid,
                        seq=seq,
                        proposal=parse(arguments),
                        name=tool.name,
                    )
                try:
                    output = await tool.on_invoke_tool(ctx, arguments)
                except PrefixCaptured:
                    # The enclosing planner has no return; never invent an execution.
                    require(
                        self.arm == "Y"
                        and self.receiver_boundary.pin
                        and tool.name
                        in ("request_initial_design", "request_design_change"),
                        "unexpected prefix interruption",
                    )
                    with self.ledger.transaction() as db:
                        self.ledger.log(
                            db,
                            "cut",
                            seq=seq,
                            call_id=cid,
                            point=self.receiver_boundary.pin,
                            tool=tool.name,
                        )
                    raise
                post = state()
                from agents.items import ItemHelpers

                value = ItemHelpers._convert_tool_output(output)
                self.results[cid] = digest(value)
                if record:
                    # Keep native move feedback private for independent replay, never reasoning or imagery.
                    native = None
                    if name == "move_furniture_tool":
                        from ..slow_memory.repair_edits import _json_object

                        oid = parse(arguments).get("object_id")
                        native = dict(
                            output=_json_object(output),
                            raw=value if isinstance(value, str) else None,
                            before=(pre or {}).get(oid),
                            after=(post or {}).get(oid),
                        )
                    # Only the opt-in X audit records interpreted native findings.
                    # The tool's return and the model's history are untouched.
                    extra = {}
                    if (
                        self.arm == "X"
                        and hasattr(self, "cold_grant")
                        and os.environ.get("SCENERSI_B_READ_AUDIT") == "1"
                    ):
                        from .action_effect import READS, signal

                        if name in READS:
                            try:
                                extra["read_signal"] = signal(name, value)
                            except (
                                ValueError,
                                TypeError,
                                KeyError,
                                AttributeError,
                                IndexError,
                                OSError,
                            ):
                                extra["read_signal"] = None
                    witness(
                        self,
                        "runner",
                        scene,
                        call_id=cid,
                        seq=seq,
                        feedback_sha=self.results[cid],
                        native=native,
                        **extra,
                    )
                with self.ledger.transaction() as db:
                    self.ledger.log(
                        db,
                        "executed",
                        seq=seq,
                        call_id=cid,
                        result=self.results[cid],
                        post=digest(post),
                        changed=pre != post if pre is not None else None,
                        **(
                            {
                                "read_success": (
                                    parse(value).get("success") is True
                                    if name == "get_current_scene_state"
                                    else value.startswith(
                                        ("Room is fully reachable -", "Room has ")
                                    )
                                )
                            }
                            if name in ("get_current_scene_state", "check_reachability")
                            and getattr(
                                getattr(self.ledger, "plan", None), "mode", None
                            )
                            == "prefix_pair"
                            else {}
                        ),
                    )
                return output

            return replace(tool, on_invoke_tool=invoke)

        # Match the SDK's name-to-handler map before serialization. Both native
        # floor-plan registries supply the same zero-argument ASCII read, with
        # the vision implementation last. Never collapse ambiguous write tools.
        registry = {}
        for tool in agent.tools:
            require(isinstance(tool, FunctionTool), "hosted tools disabled")
            previous = registry.get(tool.name)
            if previous is not None:
                require(
                    tool.name == "render_ascii"
                    and previous.params_json_schema == tool.params_json_schema
                    and previous.strict_json_schema == tool.strict_json_schema
                    and not tool.params_json_schema.get("properties"),
                    "ambiguous native tool",
                )
            registry[tool.name] = tool
        return agent.clone(model=MODEL, tools=[wrap(t) for t in registry.values()])


def _old_turn_outputs(items: list, memory: Any, results: dict) -> dict:
    """Bind the configured cross-turn image reduction to original tool receipts."""
    from scenesmith.agent_utils.turn_trimming_session import (
        _parse_turns,
        _strip_images_from_item,
    )

    if not memory.enabled or memory.enable_summarization:
        return {}
    turns, _ = _parse_turns(items)
    expected = {}
    for turn in turns[: -memory.keep_last_n_turns]:
        for item in turn.items:
            if item.get("type") != "function_call_output":
                continue
            cid = item["call_id"]
            require(results.get(cid) == digest(item["output"]), "changed stored return")
            expected[cid] = digest(_strip_images_from_item(item)["output"])
    return expected


def filter_history(
    runtime: Runtime, filterer: Any, data: Any, *, session: Any = None
) -> Any:
    """Validate both the session's old turns and the native intra-turn reduction."""
    raw = data.model_data.input
    runtime.filtered.clear()
    expected = getattr(getattr(session, "wrapped_session", None), "old_outputs", {})
    for item in raw:
        if isinstance(item, dict) and item.get("type") == "function_call_output":
            cid = item["call_id"]
            require(
                cid in runtime.results
                and expected.get(cid, runtime.results[cid]) == digest(item["output"]),
                "changed pre-filter return",
            )
    result = filterer(data)
    for item in result.input:
        if isinstance(item, dict) and item.get("type") == "function_call_output":
            cid = item["call_id"]
            runtime.filtered[cid] = digest(item["output"])
            if hasattr(runtime, "filters"):
                runtime.filters.append(
                    [cid, runtime.results[cid], runtime.filtered[cid]]
                )
    return result


def _settings(old: Any, cap: int) -> Any:
    from agents import ModelSettings
    from openai.types.shared import Reasoning

    return ModelSettings(
        store=False,
        parallel_tool_calls=False,
        tool_choice=old.tool_choice,
        max_tokens=old.max_tokens or cap,
        reasoning=Reasoning(effort="medium"),
        response_include=INCLUDE,
    )


def model_for(runtime: Runtime, stage: str, role: str, event: str) -> Any:
    """RunConfig.model wins even over a model bound directly on the agent."""
    from agents.models.openai_responses import OpenAIResponsesModel

    # One run configuration per routed decision. HTTP seq stays per response.
    decision_id = uuid4().hex

    class BoundModel(OpenAIResponsesModel):
        async def get_response(self, *, model_settings: Any, **kw: Any) -> Any:
            nonlocal decision_id
            with runtime.decision(stage, role, event, decision_id):
                model_settings = _settings(
                    model_settings, runtime.ledger.limits["per_output"]
                )
                if hasattr(runtime, "intervention"):
                    kw["input"] = runtime.intervention.decorate(
                        stage, role, event, kw["input"]
                    )
                if (
                    hasattr(runtime, "repair")
                    and not runtime.repair_seen
                    and runtime.slot
                ):
                    require(isinstance(kw["input"], list), "unbound history")
                    kw["input"] = [
                        *kw["input"],
                        dict(role="developer", content=runtime.slot),
                    ]
                reply = await super().get_response(model_settings=model_settings, **kw)
                runtime.acknowledge(
                    reply.response_id,
                    [
                        item.call_id
                        for item in reply.output
                        if item.type == "function_call"
                    ],
                )
                if not any(item.type == "function_call" for item in reply.output):
                    decision_id = uuid4().hex
                return reply

        async def stream_response(self, *args: Any, **kwargs: Any) -> Any:
            raise ValueError("streaming outside signed route")
            yield

    stage_client = _stage_client.get()
    if stage_client is not None:
        require(stage_client[0] is runtime, "cross-runtime connection")
    return BoundModel(MODEL, stage_client[1] if stage_client else runtime.aio)


def _request(limit: int) -> dict:
    return dict(
        model=MODEL,
        reasoning={"effort": "medium"},
        store=False,
        parallel_tool_calls=False,
        include=INCLUDE,
        max_output_tokens=limit,
    )


def _inputs(messages: list) -> list:
    from copy import deepcopy

    result = deepcopy(messages)
    for msg in result:
        require(
            msg["role"] in ("developer", "system", "user")
            and set(msg) == {"role", "content"},
            "unsupported direct history",
        )
        if isinstance(msg["content"], list):
            for part in msg["content"]:
                if part["type"] == "image_url":
                    image = part["image_url"]
                    url = image["url"]
                    # SceneAnalyzer labels its JPEG-encoded renders as PNG.
                    # FF D8 FF is the JPEG signature, encoded as /9j/ in base64.
                    if url.startswith("data:image/png;base64,/9j/"):
                        url = url.replace("data:image/png;", "data:image/jpeg;", 1)
                    part.update(
                        type="input_image",
                        image_url=url,
                        detail=image.get("detail", "auto"),
                    )
                elif part["type"] == "text":
                    part["type"] = "input_text"
                else:
                    require(
                        part["type"] in ("input_text", "input_image"),
                        "unsupported part",
                    )
    return result


class Direct:
    """Text-only result adapter for existing parsers. Wire evidence always stays Responses."""

    def __init__(self, runtime: Runtime, role: str):
        self.runtime, self.role = runtime, role
        self.chat = SimpleNamespace(completions=self)
        self.responses = self

    def with_options(self, **kw: Any) -> Direct:
        require(set(kw) <= {"timeout", "max_retries"}, "client override")
        return self

    def create(self, **kw: Any) -> Any:
        direct = "messages" in kw
        runtime = self.runtime
        with runtime.decision(
            kw.get("_stage", "scene"), kw.get("_role", self.role), self.role
        ):
            options = _request(
                kw.get("max_tokens")
                or kw.get("max_completion_tokens")
                or runtime.ledger.limits["per_output"]
            )
            options["input"] = _inputs(kw["messages"]) if direct else kw["input"]
            fmt = kw.get("response_format", {})
            if fmt:
                options["text"] = {
                    "format": (
                        dict(type="json_schema", **fmt["json_schema"])
                        if fmt.get("type") == "json_schema"
                        else fmt
                    )
                }
            if "text" in kw:
                options["text"] = kw["text"]
            reply = runtime.sync.responses.create(**options)
            runtime.acknowledge(reply.id)
            if not direct:
                return reply
            message = SimpleNamespace(content=reply.output_text)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message, finish_reason="stop")]
            )

    async def summary(self, **kw: Any) -> Any:
        with self.runtime.decision(self.role, "summary", "summarize"):
            reply = await self.runtime.aio.responses.create(
                **_request(self.runtime.ledger.limits["per_output"]),
                input=kw["input"],
                instructions=kw["instructions"],
            )
            self.runtime.acknowledge(reply.id)
            return reply


def client_for(role: str, factory: Any, **kwargs: Any) -> Any:
    """Create the original client untouched outside a bounded Astra worker."""
    runtime = current()
    if runtime and runtime.mode == "astra":
        return Direct(runtime, role)
    return factory(**kwargs)


def agent_class(original: type) -> type:
    """Decorate only this worker's five factory products, leaving native loops intact."""
    runtime = current()
    if not runtime or runtime.mode != "astra":
        return original
    from agents import RunConfig, SQLiteSession

    class ScopedAgent(original):
        async def _run_planner_workflow(self, **kwargs: Any) -> Any:
            async with runtime.planner_connection():
                return await super()._run_planner_workflow(**kwargs)

        def _end_furniture_design_transaction(self, *args: Any, **kw: Any) -> Any:
            from .capture import witness

            result = super()._end_furniture_design_transaction(*args, **kw)
            witness(runtime, "adopted", self.scene)
            return result

        def _restore_furniture_scene_state(self, *args: Any, **kw: Any) -> Any:
            from .capture import witness

            result = super()._restore_furniture_scene_state(*args, **kw)
            witness(runtime, "rollback", self.scene)
            return result

        async def _request_initial_design_impl(self, *args: Any, **kw: Any) -> Any:
            from .capture import witness

            result = await super()._request_initial_design_impl(*args, **kw)
            if self.agent_type.value == "furniture":
                witness(runtime, "returned", self.scene)
            return result

        async def _request_design_change_impl(self, *args: Any, **kw: Any) -> Any:
            from .capture import witness

            result = await super()._request_design_change_impl(*args, **kw)
            if self.agent_type.value == "furniture":
                witness(runtime, "returned", self.scene)
            return result

        def _create_run_config(self, *, role: str = "", event: str = "") -> Any:
            if (
                hasattr(runtime, "cold_grant")
                and role == "designer"
                and self.agent_type.value == "furniture"
            ):
                from .prefix_native import bind_scene

                bind_scene(runtime, self.scene)
            cfg = self.cfg.session_memory.intra_turn_observation_stripping
            filtering = None
            if cfg.enabled:
                from scenesmith.agent_utils.base_stateful_agent import (
                    IntraTurnImageFilter,
                )

                def filtering(data: Any) -> Any:
                    # No cross-prefix cache reuse after edits or rollback.
                    session_filter = IntraTurnImageFilter(cfg=self.cfg)
                    return filter_history(
                        runtime,
                        session_filter,
                        data,
                        session=getattr(self, f"{role}_session", None),
                    )

            return RunConfig(
                tracing_disabled=True,
                model=model_for(runtime, self.agent_type.value, role, event),
                call_model_input_filter=filtering,
            )

        def _create_sessions(
            self,
            session_prefix: str = "",
            *,
            stage_execution_attempt: int | None = None,
        ) -> tuple:
            attempt = (
                self._stage_execution_attempt
                if stage_execution_attempt is None
                else stage_execution_attempt
            )
            require(type(attempt) is int and attempt > 0, "attempt")
            self._stage_execution_attempt = attempt
            memory = self.cfg.session_memory

            class CheckedSession(SQLiteSession):
                async def get_items(self, limit: int | None = None) -> list:
                    # Inspect the very same read that TurnTrimmingSession will
                    # transform. Never retain image bytes or reuse a prior view.
                    self.old_outputs = {}
                    items = await super().get_items(limit=limit)
                    self.old_outputs = _old_turn_outputs(items, memory, runtime.results)
                    return items

            def session(role: str) -> Any:
                inner = CheckedSession(
                    session_id=f"{session_prefix}{role}_attempt_{attempt:02d}",
                    db_path=":memory:",
                )
                if not self.cfg.session_memory.enabled:
                    return inner
                from scenesmith.agent_utils.turn_trimming_session import (
                    TurnTrimmingSession,
                )

                summary = Direct(runtime, self.agent_type.value)
                client = SimpleNamespace(
                    responses=SimpleNamespace(create=summary.summary)
                )
                return TurnTrimmingSession(
                    wrapped_session=inner,
                    cfg=self.cfg,
                    stage=self.agent_type.value,
                    scene_path=self.logger.output_dir,
                    client_factory=lambda: client,
                )

            self.planner_session = session("planner")
            return session("designer"), session("critic")

        def _create_designer_agent(self, *a: Any, **kw: Any) -> Any:
            return runtime.wrap_tools(
                super()._create_designer_agent(*a, **kw), getattr(self, "scene", None)
            )

        def _create_critic_agent(self, *a: Any, **kw: Any) -> Any:
            return runtime.wrap_tools(
                super()._create_critic_agent(*a, **kw), getattr(self, "scene", None)
            )

        def _create_planner_agent(self, *a: Any, **kw: Any) -> Any:
            return runtime.wrap_tools(
                super()._create_planner_agent(*a, **kw), getattr(self, "scene", None)
            )

    return ScopedAgent
