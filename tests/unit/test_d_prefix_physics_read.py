"""Isolated read observer tests. No physics solver, network, model or scene edits."""
from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace

from omegaconf import OmegaConf

from control import d_prefix as prefix
from scenesmith.agent_utils import physics_tools
from scenesmith.furniture_agents.tools.vision_tools import VisionTools


class ObserverTests(unittest.IsolatedAsyncioTestCase):
    """Exercise notification ownership independently of the report acceptance policy."""

    def setUp(self) -> None:
        self.cfg = {"limits": {"case": 1}}
        self.scene = SimpleNamespace(metadata={}, content_hash=lambda: "a" * 64)
        self.owner = VisionTools(self.scene, None, OmegaConf.create(self.cfg), None)
        self.tool = self.owner.tools["check_physics"]
        self.ctx = SimpleNamespace(tool_call_id="probe", tool_name=self.tool.name, tool_arguments="{}")
        self.channel = physics_tools.PHYSICS_READ
        self.result = "untrusted probe; not a report"

    def emit(self, owner=None, cfg=None) -> None:
        """Use the actual synchronous writer and an isolated return notification."""
        owner = self.owner if owner is None else owner
        physics_tools._store_physics_evidence(
            owner.scene, cfg=owner.cfg if cfg is None else cfg, available=True, collisions=[]
        )
        self.channel.get()("return", owner, owner.cfg, self.result)

    async def observe(self, run) -> bool:
        """Check cleanup even if the enclosing SDK call is cancelled."""
        prior = self.channel.get()

        async def invoke(ctx, args):
            await run()
            return self.result

        try:
            result, bound = await prefix._observe_physics(
                SimpleNamespace(on_invoke_tool=invoke), self.tool, self.scene, self.ctx, "{}", self.cfg
            )
            self.assertEqual(result, self.result)
            return bound
        finally:
            self.assertIs(self.channel.get(), prior)

    async def test_independent_overlapping_tasks(self) -> None:
        """The first observer exits while the second is still active."""
        other = ObserverTests()
        other.setUp()
        a, b, done = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def first():
            a.set()
            await b.wait()
            self.emit()

        async def second():
            b.set()
            await done.wait()
            other.emit()

        first_call = asyncio.create_task(self.observe(first))
        await a.wait()
        second_call = asyncio.create_task(other.observe(second))
        try:
            self.assertTrue(await first_call)
        finally:
            done.set()
        self.assertTrue(await second_call)

    async def test_child_cannot_supply_parent_receipt(self) -> None:
        """A child can inherit a ContextVar, but cannot attest its parent's event."""
        async def child():
            self.assertIsNotNone(self.channel.get())
            self.emit()

        async def parent():
            await asyncio.create_task(child())

        self.assertFalse(await self.observe(parent))

    async def test_failure_and_cancellation_restore_parent(self) -> None:
        """Nested context is restored on exceptional and cancelled exits."""
        token = self.channel.set(lambda *args: None)
        try:
            async def fail():
                self.emit()
                raise RuntimeError("aborted")

            async def wait():
                asyncio.current_task().cancel()
                await asyncio.sleep(0)

            with self.assertRaises(RuntimeError):
                await self.observe(fail)
            with self.assertRaises(asyncio.CancelledError):
                await self.observe(wait)
        finally:
            self.channel.reset(token)

    async def test_mismatch_and_duplicate(self) -> None:
        """Equal values from the wrong object or mixed calls are insufficient."""
        async def duplicate():
            self.emit()
            self.emit()

        async def wrong_owner():
            self.emit(VisionTools(self.scene, None, self.owner.cfg, None))

        async def wrong_cfg():
            self.emit(cfg=OmegaConf.create(self.cfg))

        async def wrong_scene():
            self.emit(VisionTools(SimpleNamespace(metadata={}, content_hash=self.scene.content_hash),
                                  None, self.owner.cfg, None))

        async def drift():
            self.owner.cfg.limits.case = 2
            self.emit()

        async def late_drift():
            self.emit()
            self.owner.cfg.limits.case = 2

        async def late_rebind():
            self.emit()
            self.owner.cfg = OmegaConf.create(self.cfg)

        async def wrong_call():
            self.emit()
            self.ctx.tool_call_id = "different"

        for case in (duplicate, wrong_owner, wrong_cfg, wrong_scene, wrong_call, late_drift, late_rebind, drift):
            with self.subTest(case=case.__name__):
                self.owner.cfg = OmegaConf.create(self.cfg)
                self.ctx.tool_call_id = "probe"
                self.assertFalse(await self.observe(case))

    async def test_no_observer(self) -> None:
        """The default path has no observer, including construction failure."""
        self.assertIsNone(self.channel.get())
        result = physics_tools._store_physics_evidence(
            self.scene, available=False, error="failed", collisions=[]
        )
        self.assertIsNone(result)
        report = self.scene.metadata[prefix._DIAGNOSTIC]
        self.assertIs(report, getattr(self.scene, prefix._DIAGNOSTIC))
        self.assertIs(report["available"], False)
        self.assertEqual(report["error"], "failed")


class AuditTests(unittest.TestCase):
    def test_unchanged_read(self) -> None:
        """An unchanged frame never accepts an extra diagnostic receipt."""
        call = dict(id="unchanged", function=dict(name="observe_scene"))
        event = dict(call=call, before="a"*64, after="a"*64)
        prefix._audit_read(None, event, None, {}, {}, 0, call)
        with self.assertRaises(ValueError):
            prefix._audit_read(None, dict(event, physics="x"), None, {}, {}, 0, call)


class ReplacementTests(unittest.TestCase):
    """Boundary tests with controlled byte inputs, separate from the native gate."""

    def setUp(self) -> None:
        self.wire = prefix.e._wire
        self.cfg = dict(
            physics_validation=dict(object_penetration_threshold_m=0.001,
                floor_penetration_tolerance_m=0.05, manipuland_furniture_tolerance_m=0.02,
                wall_thickness=0.05),
            clearance_zones=dict(passage_size=0.5, open_connection_clearance=0.7),
        )
        self.scope = dict(session="local", physics_config=prefix.digest(self.wire(self.cfg)))
        self.call = dict(type="function", id="p", function=dict(name="check_physics", arguments="{}"))
        self.scene = SimpleNamespace(metadata={}, content_hash=lambda: "a" * 64)
        physics_tools._store_physics_evidence(self.scene, available=True, collisions=[])
        self.report = self.scene.metadata[prefix._DIAGNOSTIC]
        self.frame = self.wire(dict(room=dict(metadata=self.scene.metadata, objects={}), matrices={}))
        self.empty = self.wire(dict(room=dict(metadata={}, objects={}), matrices={}))
        self.old = ("a"*64, "b"*64, None)
        self.current = (*self.old[:2], self.wire(self.report))
        self.raw = self.diagnose()
        self.anchor = prefix._accepted(self.raw, None)

    def diagnose(self, **kwargs) -> bytes | None:
        options = dict(before=self.empty, after=self.frame, call=self.call,
                       result=prefix._NO_VIOLATIONS, config=self.cfg, old=self.old,
                       new=self.current, scope=self.scope, ref={"turn": 0}, epoch=0)
        return prefix._diagnostic(**{**options, **kwargs})

    def test_untrusted_origin_and_missing_pair(self) -> None:
        for invalid in [dict(before=self.frame), dict(old=self.current),
                        dict(new=self.old), dict(result="not empty"),
                        dict(call=dict(self.call, id="")), dict(scope=dict(self.scope, physics_config=""))]:
            with self.assertRaises(ValueError):
                self.diagnose(**invalid)
        with self.assertRaises(ValueError):
            prefix._live_predecessor(self.scene, None, None)

    def test_identical_reread_and_detached_copy(self) -> None:
        prefix._live_predecessor(self.scene, self.anchor, self.report)
        self.assertIsNone(self.diagnose(before=self.frame, old=self.current, trail=self.anchor))
        for wrong in (None, dict(self.report), dict(self.report, available=False)):
            setattr(self.scene, prefix._DIAGNOSTIC, wrong)
            with self.assertRaises(ValueError):
                prefix._live_predecessor(self.scene, self.anchor, self.report)
        setattr(self.scene, prefix._DIAGNOSTIC, self.report)
        self.scene.metadata.clear()
        with self.assertRaises(ValueError):
            prefix._live_predecessor(self.scene, self.anchor, self.report)

    def test_reject_scope_epoch_and_extra_edits(self) -> None:
        for invalid in [dict(scope=dict(self.scope, session="other")), dict(epoch=1),
                        dict(before=self.empty), dict(old=(*self.current[:2], b"{}"))]:
            with self.assertRaises(ValueError):
                self.diagnose(**{**dict(before=self.frame, old=self.current,
                                        trail=self.anchor), **invalid})
        edited = prefix.f._read_json(self.frame)
        edited["room"]["metadata"]["other"] = True
        with self.assertRaises(ValueError):
            self.diagnose(after=self.wire(edited))

    def test_writes_cannot_bridge_gaps_or_cycles(self) -> None:
        # Deliberately incomplete inputs. None of these may advance the chain.
        blobs = SimpleNamespace(get=lambda _: self.wire(dict(success=False)))
        event = dict(before=self.anchor.frame, after="e"*64, output="x",
                     call=dict(function=dict(name=prefix.f.ADD)))
        before = SimpleNamespace(state=self.old[1], version=0)
        after = SimpleNamespace(state="f"*64, version=1)
        def advance(source, change=event, target=after, content="c"*64):
            return self.anchor.written(source, change, self.scope, {}, before, target,
                                       self.old[0], content)
        with self.assertRaises(ValueError):
            advance(blobs)
        blobs.get = lambda _: self.wire(dict(success=True))
        for invalid in [dict(content=self.old[0]), dict(change=dict(event, before="x")),
                        dict(target=SimpleNamespace(version=2, state=after.state)),
                        dict(target=SimpleNamespace(version=1, state=before.state))]:
            with self.assertRaises(ValueError):
                advance(blobs, **invalid)
