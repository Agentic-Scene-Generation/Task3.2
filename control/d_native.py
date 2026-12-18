"""One signed F2 D, using native Q4 receipts and the unmodified Designer runner."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from scenesmith.scene_expert import natural_visit
from scenesmith.scene_expert import routing_dispatch as routing
from scenesmith.scene_expert.qwen4 import designer_session, visit
from scenesmith.scene_expert.slow_memory import repair_index
from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e
from scenesmith.scene_expert.slow_memory.opsd import fast_v2 as f
from scenesmith.scene_expert.slow_memory.opsd.schema import check, digest


@contextmanager
def _roots(root: Path) -> Iterator[None]:
    keys = ("SCENEEXPERT_ROUTING_CAPTURE_ROOT", "SCENEEXPERT_NATURAL_VISIT_ROOT")
    old = {k: os.environ.get(k) for k in keys}
    check(
        not any(old.values()) and routing.REPAIR_OBSERVER.get() is None,
        "nested capture",
    )
    try:
        os.environ.update(dict.fromkeys(keys, str(root)))
        visit.validate_roots(root, os.environ)
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def launch(capture: e.ColdCapture, source: str, data: bytes, runtime: Any) -> dict:
    """Rebuild the base launch using the independently pinned inner plan bytes."""
    p = capture.plan
    check(digest(data) == p.inputs, "changed visit inputs")
    inputs = f._read_json(data)
    raw = inputs["visit"].encode()
    check(digest(raw) == p.visit, "changed visit plan")
    plan = f._read_json(raw)
    policy = inputs["policy"]
    target = plan["target"]
    task = p.assignment.task
    check(
        plan["purpose"] == "natural_first_visit"
        and plan["fast_condition"] == "cold_empty"
        and plan["policy_content_sha256"] == p.policy
        and plan["attempt_id"] == p.job.run
        and plan["assignment_id"] == p.assignment.pin
        and plan["training_authorized"] is False
        and plan["f2_use"] == "D_candidate_only"
        and plan["arm_order"] == ["base"]
        and target["namespace"] == task.namespace
        and target["raw_row_sha256"] == task.raw_row
        and target["case_id"] == task.case
        and target["family"] == task.family
        and target["geometry_source"] == "fresh_text"
        and target["prompt_sha256"] == p.prompt == digest(source.encode())
        and not plan.get("prior_assignment")
        and {"success", "failure"} <= set(runtime.admission["records"])
        and not any(runtime.admission["records"].values()),
        "foreign D assignment",
    )
    repair_index.validate_semantics(plan["repair_observation"], source)
    receipt = natural_visit.launch_receipt(
        plan,
        p.visit,
        target,
        runtime.case,
        capture.private,
        policy,
        {"job_uid": p.job.job, "worker_uid": p.job.worker},
        runtime.admission,
    )
    receipt["endpoint"] = runtime.endpoint
    capture.bind(source, receipt, runtime.asset)
    capture._save("visit_plan.json", raw)
    capture._save("origin.txt", source.encode())
    capture._save("outer.json", p.encode())
    capture._save("visit_inputs.json", data)
    capture._save("policy_run_receipt.json", e._wire(receipt))
    return receipt


class Bridge:
    """Receive untouched dispatches and join SDK callbacks before the next turn."""

    def __init__(self, capture: e.ColdCapture, runtime: Any):
        self.capture = capture
        self.runtime = runtime
        self.root = capture.private
        self.case = capture.plan.assignment.task.case
        self.app = self.root / "application_dispatch" / self.case
        self.wire = self.root / "repair_wire" / self.case
        self.completed: set[str] = set()
        self.pending: set[str] = set()
        self.missing = False
        capture.on_change = self.protect
        capture.inventory = e._wire(runtime.inventory)

    def boundary(self, phase: str, identity: dict) -> None:
        """An incomplete native decision is never a candidate."""
        if phase == "runner":
            check(
                self.capture.terminal and self.completed == self.capture.requests,
                "unfinished decision",
            )

    def request(self, row: dict, raw: bytes) -> None:
        """Called by routing_dispatch after the original dispatch receipt is sealed."""
        cap = self.capture
        session = designer_session.ACTIVE.get()
        check(
            session
            and digest((self.root / "policy_run_receipt.json").read_bytes())
            == cap.launch
            and cap.native(self.wire / f"{session.rid}.request.json") == raw
            and e._wire(
                json.loads(cap.native(self.app / f"{session.rid}.dispatch.json"))
            )
            == e._wire(row),
            "unbound application request",
        )
        cap.disclosure = cap.visible_catalog(raw)
        obs = None
        if session.live:
            snap = cap.snapshot()
            obs = self.runtime.observe(
                snap,
                session.observations[session.live],
                len(cap.traces),
                request=raw,
                listed=cap.disclosure is not None,
            )
            check(obs is not None, "missing observation")
        cap.sent(session, obs, raw, row)

    def protect(self, snap: f.Snapshot) -> None:
        """A later mutation may cause irreversible harm even if the tool then aborts."""
        if not self.capture.failed_callback and not any(
            t.immediate for t in self.capture.traces
        ):
            return
        rows = self._readers(snap, "transition", str(snap.version))
        self.missing |= len(rows) != 2 or any(r.guards.safe is not True for r in rows)

    def _readers(self, snap: f.Snapshot, phase: str, tag: str) -> list[f.Reading]:
        cap = self.capture
        raw = (self.root / f"scene.{snap.version}.json").read_bytes()
        check(digest(raw) == snap.pin, "snapshot drift")
        readings = []
        for key in cap.plan.readers:
            item = self.runtime.readers[key](raw, phase)
            if item is None:
                continue
            check(item.reader == key and item.state == snap.state, "foreign reader")
            cap._save(f"{tag}.{phase}.{key}.json", item.encode())
            if item.guards.safe is False:
                cap.halted = True
                cap._save(
                    "stop.json",
                    e._wire(
                        {"status": "STOP_HARM", "version": snap.version, "phase": phase}
                    ),
                )
                raise ValueError("STOP_HARM")
            readings.append(item)
        return readings

    def read(self, index: int, phase: str) -> f.Outcome | None:
        """Read the full pose table blind, then select only the confirmed instance."""
        cap = self.capture
        snap = cap.snapshot()
        table = self.runtime.poses(snap.encode())
        check(set(table) == set(snap.ids), "incomplete pose table")
        readings = self._readers(snap, phase, str(index))
        if len(readings) != 2 or self.missing:
            return None
        if phase == "instant":
            if not cap.pending or len(cap.history) < 2:
                return None
            before = cap.history[-2]
            added = set(snap.ids) - set(before.ids)
            ids = [cid for cid, (name, _) in cap.active.calls.items() if name == f.ADD]
            if len(added) != 1 or len(ids) != 1 or before.ids != cap.pending.instances:
                return None
            identity = added.pop()
            receipt = f._read_json(cap.active.results[ids[0]].encode())
            if (
                not isinstance(receipt, dict)
                or receipt.get("success") is not True
                or receipt.get("object_id") != identity
            ):
                return None
        else:
            identity = cap.traces[index].immediate.instance_id
        if identity not in table:
            return None
        pose = table[identity]
        if pose.asset_id != getattr(self.runtime, "required_asset", pose.asset_id):
            return None
        return f.Outcome(
            state=snap.state,
            version=snap.version,
            instances=snap.ids,
            instance_id=identity,
            pose=pose,
            reads=tuple(readings),
        )

    def returned(self, terminal: bool) -> None:
        """Use the response recorded by the native HTTP hook, once per request."""
        session = designer_session.ACTIVE.get()
        cap = self.capture
        check(
            session and cap.active is session and session.rid not in self.completed,
            "unexpected return",
        )
        if not terminal and self.pending != set(session.calls):
            return
        self.pending.clear()
        rid = session.rid
        check(
            e._wire(json.loads((self.app / f"{rid}.dispatch.json").read_bytes()))
            == (self.root / f"{len(cap.requests) - 1}.dispatch").read_bytes(),
            "changed dispatch",
        )
        receipt = json.loads(cap.native(self.app / f"{rid}.response.json"))
        raw = cap.native(self.wire / f"{rid}.response.json")
        check(
            receipt["request_id"] == rid
            and receipt["case_id"] == self.case
            and receipt["http_status"] == 200
            and receipt["served_model"] == e.contract.ALIAS
            and receipt["response_sha256"] == digest(raw) == session.previous,
            "foreign response",
        )
        instant = None
        if not terminal and any(x[0] == f.ADD for x in session.calls.values()):
            instant = self.read(len(cap.traces), "instant")
        cap.returned(session, raw, instant)
        self.completed.add(rid)

    def hooks(self) -> Any:
        """SDK end hooks run outside session.wrap, after all tool outputs are sealed."""
        from agents import RunHooks

        bridge = self

        class Hooks(RunHooks):
            async def on_tool_end(
                self, context: Any, agent: Any, tool: Any, result: Any
            ) -> None:
                check(context.tool_call_id not in bridge.pending, "duplicate callback")
                bridge.pending.add(context.tool_call_id)
                bridge.returned(False)

            async def on_agent_end(self, context: Any, agent: Any, output: Any) -> None:
                bridge.returned(True)

        return Hooks()


async def exercise(
    cap: e.ColdCapture, description: str, data: bytes, runtime: Any
) -> dict:
    """One cold visit in a dedicated process. No model, tool or network fallback."""
    bridge = Bridge(cap, runtime)
    try:
        receipt = launch(cap, description, data, runtime)
        with _roots(cap.private):
            token = routing.REPAIR_OBSERVER.set(bridge)
            try:
                async with runtime.designer(
                    description, routing.async_dispatch_hooks()
                ) as (config, kwargs):
                    agent = kwargs["starting_agent"]
                    check(not kwargs.get("hooks"), "conflicting hooks")
                    kwargs = {
                        **kwargs,
                        "hooks": bridge.hooks(),
                        "starting_agent": agent.clone(
                            tools=[cap.watch(t) for t in agent.tools]
                        ),
                    }
                    with routing.routed_invocation(
                        cap.private / receipt["native_scene"],
                        stage="furniture",
                        role="designer",
                        event="request_initial_design",
                    ) as decision:
                        await designer_session.run_designer(
                            decision, config, kwargs, runtime.scene, initial=True
                        )
            finally:
                routing.REPAIR_OBSERVER.reset(token)
        cap.snapshot()
        await runtime.deliver(cap.transition)
        cap.snapshot()
        deliveries = {}
        for i, t in enumerate(cap.traces):
            if t.immediate:
                out = bridge.read(i, "delivery")
                if out:
                    deliveries[i] = (
                        out,
                        tuple(w for w in cap.writes if w.version > t.immediate.version),
                    )
        return deliveries
    except BaseException as exc:
        cap.interrupt()
        cap._save(
            "interruption.json",
            e._wire(
                {
                    "error": type(exc).__name__,
                    "sent": len(cap.requests),
                    "returned": len(bridge.completed),
                    "tokens": cap.spent,
                    "halted": cap.halted,
                }
            ),
        )
        raise


def run(capture: e.ColdCapture, description: str, data: bytes) -> dict:
    """Production requires the PI-frozen native dependencies and independent readers."""
    check(not capture.rehearsal, "no rehearsal in live entry")
    from control import d_provider

    check(
        Path(d_provider.__file__).resolve()
        == Path(__file__).with_name("d_provider.py").resolve(),
        "wrong runtime provider",
    )
    runtime = d_provider.open_visit(capture.private, description, data)
    try:
        return asyncio.run(exercise(capture, description, data, runtime))
    finally:
        runtime.close()
