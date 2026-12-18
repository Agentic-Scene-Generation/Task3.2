"""Isolated, model-free native D render preflight and pre-claim replay."""

from __future__ import annotations

import asyncio
import re
import tempfile
from pathlib import Path
from typing import Any

from control import d_provider as dp
from scenesmith.scene_expert.qwen4 import observation as vision
from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e
from scenesmith.scene_expert.slow_memory.opsd.schema import check, digest

PROFILE = {
    "layout": "top_plus_sides",
    "top_view_width": 1536,
    "top_view_height": 1536,
    "side_view_width": 1536,
    "side_view_height": 1536,
    "side_view_count": 1,
    "taa_samples": 4,
}


def profile(config: dict) -> None:
    """Check explicit final settings and any active intermediate overrides."""
    render = config.get("rendering", {})
    profiles = [render]
    intermediate = render.get("intermediate_profile") or {}
    if intermediate.get("enabled"):
        profiles.append({**render, **intermediate})
    for item in profiles:
        check(
            all(
                type(item.get(k)) is type(v) and item[k] == v
                for k, v in PROFILE.items()
            )
            and item.get("engine", "EEVEE") in ("EEVEE", "BLENDER_EEVEE_NEXT"),
            "wrong D render profile",
        )


def observe_tools(work: Path, tools: list) -> list[str]:
    """Take a fresh observation without a model request or a Designer session."""
    (observe,) = [t for t in tools if t.name == "observe_scene"]
    captured = []

    def capture(directory: Path) -> list[str]:
        check(
            work.resolve() in directory.resolve().parents and not captured,
            "nonlocal or duplicate render",
        )
        captured.extend(vision.render_urls(directory))
        return captured

    token = vision.CAPTURE.set(capture)
    try:
        output = asyncio.run(observe.on_invoke_tool(None, "{}"))
    finally:
        vision.CAPTURE.reset(token)
    urls, _ = vision.callback_parts(output)
    check(captured and captured == urls, "unmatched native observation")
    return urls


def _inventory(scene: Any) -> int:
    """Account for every restored rigid model before calling the renderer."""
    from pydrake.multibody.parsing import LoadModelDirectivesFromString

    directives = LoadModelDirectivesFromString(scene.to_drake_directive())
    models = [x.add_model for x in directives.directives if x.add_model is not None]
    paths = [
        scene.room_geometry.sdf_path,
        *(o.sdf_path for o in scene.objects.values()),
    ]
    check(
        sorted(o.file for o in models)
        == sorted("file://" + str(p.absolute()) for p in paths)
        and len({o.name for o in models}) == len(paths),
        "incomplete native inventory",
    )
    return len(models)


def native(site: dp.Site, scene: Any, assets: list) -> tuple[list, list[str]]:
    """Construct production tools on a detached parent, only invoking observe_scene."""
    from omegaconf import OmegaConf

    from scenesmith.furniture_agents.stateful_furniture_agent import (
        StatefulFurnitureAgent,
    )
    from scenesmith.utils.logging import ConsoleLogger

    with tempfile.TemporaryDirectory(prefix="scenersi-preview-") as work:
        actor = StatefulFurnitureAgent(
            cfg=OmegaConf.create(site.config), logger=ConsoleLogger(Path(work))
        )
        try:
            actor.scene = scene
            actor._configure_furniture_safety_for_scene(scene.text_description)
            actor._synchronize_task_required_counts()
            manager = actor.asset_manager
            check(not manager.list_available_assets(), "dirty preview registry")
            for item in assets:
                manager.registry.register(item)
            tools = actor._create_designer_tools()
            actor.rendering_manager.clear_cache()
            check(
                actor.rendering_manager.active_render_profile() == "final",
                "wrong render phase",
            )
            urls = observe_tools(Path(work), tools)
            check(
                dp.asset_rows(manager.list_available_assets()) == dp.asset_rows(assets),
                "preview registry drift",
            )
            return tools, urls
        finally:
            actor.cleanup()


def inspect_parent(site: dp.Site, root: Path, reference: list) -> dict:
    """Check final media, frozen SDK definitions and the immutable input across rendering."""
    profile(site.config)
    scene, assets = dp.restore(site, root)
    resolve = dp.catalog(assets, site.visible)
    inventory = _inventory(scene)
    tools, urls = native(site, scene, assets)
    check(
        e.Snapshot.read(scene, 0, resolve).pin == site.duty.initial,
        "observation changed parent",
    )
    views = vision.media(urls)
    messages = dp.designer_session.initial_messages(
        site.instructions, [{"role": "user", "content": site.prompt}]
    )
    a, b = (dp.designer_intent.freeze_sdk_turn(messages, s) for s in (reference, tools))
    check(
        a.tools_sha256 == b.tools_sha256 and a.messages_sha256 == b.messages_sha256,
        "native tool drift",
    )
    return {
        "schema": "D-preflight-v1",
        "inventory": inventory,
        "views": views,
        "tools": b.tools_sha256,
        "rendered": b.messages_sha256,
        "parent": site.duty.initial,
        "registry": digest(e._wire(dp.asset_rows(assets))),
    }


def before_claim(tree: Path, plan: e.ColdPlan, text: str, data: bytes) -> None:
    """Fail before the unique claim if an old, changed or missing preparation is supplied."""
    site = dp.validate_site(plan, text, data)
    profile(site.config)
    proof = site.preview
    check(
        proof
        and proof["schema"] == "D-preflight-v1"
        and proof["parent"] == site.duty.initial
        and proof["tools"] == plan.tools
        and proof["rendered"] == plan.rendered
        and tuple(r["view"] for r in proof["views"]) == vision.VIEWS
        and all(
            r["mime"] == "image/png"
            and type(r["size"]) is int
            and r["size"] > 0
            and all(
                re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("sha256", "rgb_sha256")
            )
            for r in proof["views"]
        )
        and len({r["sha256"] for r in proof["views"]}) == 2
        and len({r["rgb_sha256"] for r in proof["views"]}) == 2,
        "unverified native preflight",
    )
    scene, assets = dp.restore(site, tree / "private")
    check(proof["inventory"] == _inventory(scene), "changed native inventory")
    check(
        proof["registry"] == digest(e._wire(dp.asset_rows(assets))),
        "stale preflight registry",
    )
    start = e.Snapshot.read(scene, 0, dp.catalog(assets, site.visible))
    for read in dp.load_readers(tree, site, plan.readers).values():
        row = read(start.encode(), "initial")
        check(
            row
            and row.guards.safe is True
            and row.target is False
            and row.state == start.state
            and row.survivors == site.duty.candidates,
            "stale initial witness",
        )
