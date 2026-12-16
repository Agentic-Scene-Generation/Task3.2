"""B development adapter for the existing native scene and floor subprocesses.

A cold house is a candidate for review only. A prefix is an observation only.
Neither permits a subsequent job to start by itself.
"""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Any

from .campaign_budget import Campaign, CampaignLedger, Window
from .dev_cycle import (
    ASSIGNMENT,
    Layout,
    SEEDS,
    WorldFeature,
    independent,
    registration_source,
)
from .dev_memory import ACCESS_FIRST, Card, Observation, PublicOptions, READ, offsets
from .dev_replay import encode
from .prefix_pair import Boundary, store
from .responses_wire import digest, parse, require, sha

POLICY = dict(engine="EEVEE", resolution=1536, samples=4, views=["top", "side"])


def layout(scene: Any, scope: dict) -> Layout:
    """Freeze the whole shell, including the directions and heights of openings."""
    from itertools import product
    from .geometry import _body

    g = scene.room_geometry
    parts = []
    for wall in g.walls:
        body = _body(wall)
        parts.append(
            WorldFeature(
                kind="wall",
                corners=tuple(
                    (x, y, z) for x, y in body["footprint"] for z in body["vertical"]
                ),
            )
        )
    for o in g.openings:
        dx, dy = (b - a for a, b in zip(o.wall_start[:2], o.wall_end[:2], strict=True))
        scale = math.hypot(dx, dy)
        require(scale > 0 and o.width > 0 and o.height > 0, "degenerate opening")
        x, y, _ = o.center_world
        parts.append(
            WorldFeature(
                kind="opening" if o.opening_type == "open" else o.opening_type,
                corners=tuple(
                    (
                        float(x + t * dx / scale),
                        float(y + t * dy / scale),
                        float(o.sill_height + h),
                    )
                    for t, h in product((-o.width / 2, o.width / 2), (0, o.height))
                ),
            )
        )
    arm = scope["arm"]
    name = scope["run"]
    record = Layout.model_validate_json(
        encode(
            dict(
                arm=arm,
                seed=SEEDS[arm],
                workspace=name,
                session=name + "-session",
                cache=name + "-cache",
                world=[w.model_dump(mode="json") for w in parts],
                **scope["lineage"],
            )
        )
    )
    record.shell()
    return record


def _unavailable() -> Observation:
    return Observation(
        subject_unique=False,
        anchor_unique=False,
        visible_front=None,
        geometry_complete=False,
        safe=False,
        front_gap=None,
        lateral_offset=None,
        min_gap=None,
        max_gap=None,
    )


def _recent(items: list) -> tuple[bool, dict, bool]:
    """Use the current view and public state only until a possible mutation."""
    from .visible import objects_of
    from .dev_memory import ACCESS

    issued = {}
    visible = {}
    current = checked = False
    for item in items:
        if item.get("role") == "user":
            # Earlier designs may have been rolled back between turns.
            issued.clear()
            visible = {}
            current = checked = False
        if item.get("type") == "function_call":
            name = item["name"]
            if name not in (
                READ,
                "observe_scene",
                "check_physics",
                ACCESS,
                "list_available_assets",
                "check_facing_tool",
                "designer_todo_manager",
            ):
                issued.clear()
                visible = {}
                checked = current = False
            issued[item["call_id"]] = name
        if item.get("type") == "function_call_output":
            tool = issued.pop(item["call_id"], None)
            output = item["output"]
            if tool == "observe_scene":
                current = (
                    isinstance(output, list)
                    and sum(
                        v.get("type") == "input_image"
                        for v in output
                        if isinstance(v, dict)
                    )
                    == 2
                )
            if tool == READ:
                visible = objects_of(parse(output))
            if tool == ACCESS:
                checked = True
    return current, visible, checked


def _required_access(items: list) -> bool:
    """Check the actual feedback, excluding only the frozen conditional workflow.

    The native workflow always names check_reachability conditionally. Counting
    this as an explicit request would suppress every repair opportunity.
    """
    from scenesmith.prompts.registry import FurnitureAgentPrompts as F, PromptRegistry
    from scenesmith.prompts.manager import PromptManager

    latest = next(
        (m["content"] for m in reversed(items) if m.get("role") == "user"), ""
    )
    if isinstance(latest, list):
        latest = "\n".join(v["text"] for v in latest if v.get("type") == "input_text")
    registry = PromptRegistry(
        PromptManager(Path(__file__).resolve().parents[2] / "prompts" / "data")
    )
    marker = "__DYNAMIC_FEEDBACK__"
    template = registry.get_prompt(
        F.DESIGNER_CRITIQUE_INSTRUCTION_STATEFUL, instruction=marker
    )
    head, tail = template.split(marker)
    if latest.startswith(head) and tail and latest.count(tail) == 1:
        latest = latest[len(head) :].replace(tail, "", 1)
    text = " ".join(latest.lower().replace("-", " ").split())
    return any(
        w in text
        for w in (
            "check_reachability",
            "reachability",
            "traversability",
            "passage blocking",
            "blocked passage",
            "blocked aisle",
            "blocked access",
            "blocked doorway",
            "blocking the door",
            "obstructed path",
            "verify access",
            "check access",
            "unreachable",
            "通行",
            "可达性",
        )
    )


def public_read(scene: Any, body: dict, spec: dict) -> tuple[Observation, bool]:
    """Restrict geometry to a current public observation and uniquely visible roles.

    The interval is an outer physical bound from the room, never a quality
    threshold. Only two non-mutating inspection orders can be selected.
    """
    from .geometry import _body
    from .oriented import candidates

    subjects, anchors = candidates(spec, scene.to_state_dict())["primary"]
    placed = bool(subjects)
    current, visible, checked = _recent(body["input"])
    unknown = _unavailable(), placed
    if not current or len(anchors) != 1 or len(subjects) != 1 or checked:
        return unknown
    from shapely.geometry import Polygon

    g = scene.room_geometry
    if not g.floor or not any(o.opening_type == "door" for o in g.openings):
        return unknown
    room = g.room_local_footprint_vertices
    floor = _body(g.floor)
    items = {
        str(i): o
        for i, o in scene.objects.items()
        if o.object_type.value == "furniture"
    }
    if (
        not set(items).difference(anchors + subjects)
        or not set(items) <= visible.keys()
    ):
        return unknown
    anchor = _body(items[anchors[0]])
    facing = visible[anchors[0]]
    if (
        facing.get("front_direction_x") is None
        or facing.get("front_direction_y") is None
        or math.dist(
            [facing["front_direction_x"], facing["front_direction_y"]], anchor["front"]
        )
        > 1e-8
    ):
        return unknown
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools
    from .visible import objects_of

    if visible != objects_of(
        parse(SceneTools(scene, None)._get_current_scene_impl())
    ) or _required_access(body["input"]):
        return unknown

    def supported(b: dict) -> bool:
        return abs(b["vertical"][0] - floor["vertical"][1]) <= 1e-8 and Polygon(
            room
        ).covers(Polygon(b["footprint"]))

    if not supported(anchor):
        return unknown
    gap = lateral = minimum = maximum = None
    if placed:
        b = _body(items[subjects[0]])
        if b["immutable"] or not supported(b):
            return unknown
        gap, lateral = offsets(anchor["footprint"], b["footprint"], anchor["front"])

        def support(poly: list) -> float:
            return max(
                sum(a * b for a, b in zip(pt, anchor["front"], strict=True))
                for pt in poly
            )

        minimum = 0.0
        maximum = support(room) - support(anchor["footprint"])
        if maximum <= 0:
            return unknown
    tools = [t["name"] for t in body["tools"]]
    return (
        Observation(
            subject_unique=True,
            anchor_unique=True,
            visible_front=True,
            geometry_complete=True,
            safe=True,
            front_gap=gap,
            lateral_offset=lateral,
            min_gap=minimum,
            max_gap=maximum,
            options=PublicOptions(
                orders=["use_views", "access_first"],
                door_observed=True,
                support_observed=True,
                neighbor_observed=True,
                state_already_checked=True,
                access_already_checked=checked,
                tools=tools,
            ),
        ),
        placed,
    )


def configure(rt: Any, scope: dict, worker: str) -> None:
    """Reopen exactly the signed budget and seed in both isolated workers."""
    import numpy as np

    arm = rt.arm
    require(
        arm in SEEDS and scope["seed"] == SEEDS[arm] and scope["slot"] == "",
        "cold route",
    )
    random.seed(SEEDS[arm])
    np.random.seed(SEEDS[arm])
    rt.cold_grant = (rt.ledger.pin, rt.ledger.window.allocation, arm, rt.run)
    if worker == "_generate_floor_plan_worker":
        return
    require(worker == "_generate_single_scene", "unknown child")
    if arm == "X":

        def record(body: dict, wire: str) -> str:
            scene = rt.furniture_scene
            require(layout(scene, scope) == rt.prefix_layout, "changed X shell")
            obs, _ = public_read(scene, body, scope["spec"])
            raw = encode(obs.model_dump())
            path = Path(scope["dir"]) / "private" / ("public_" + wire + ".json")
            if path.exists():
                require(
                    not path.is_symlink() and path.read_bytes() == raw,
                    "ambiguous public view",
                )
            else:
                store(path, raw)
            return digest(obs.model_dump())

        rt.donor_observation = record
    if arm == "Y":
        card = Card.model_validate(scope["card"])

        def observe(body: dict) -> tuple:
            scene = rt.furniture_scene
            current = layout(scene, scope)
            require(current == rt.prefix_layout, "changed Y shell")
            obs, placed = public_read(scene, body, scope["spec"])
            return (
                obs,
                placed,
                False,
                dict(
                    scene=scene,
                    room=Path(scene.scene_dir).resolve(),
                    seed=SEEDS["Y"],
                    source=registration_source(),
                    layout=current.model_dump(mode="json"),
                    image_policy=POLICY,
                ),
            )

        rt.receiver_boundary = Boundary(
            Path(scope["dir"]) / "private", card, scope["version"], observe
        )


def bind_scene(rt: Any, scene: Any) -> None:
    """Register a new layout once. Cross-arm ownership fails before exposure."""
    scope = rt.scope
    frozen = layout(scene, scope)
    if hasattr(rt, "prefix_layout"):
        require(
            rt.prefix_layout == frozen and rt.furniture_scene is scene,
            "unexpected room",
        )
        return
    if rt.arm == "Y":
        independent(
            Layout.model_validate_json(encode(scope["X"])),
            frozen,
            set(scope["excluded"]),
        )
    else:
        require(
            not {
                frozen.shell(),
                frozen.family_shell,
                frozen.parent,
                frozen.source,
                *frozen.chain,
            }.intersection(scope["excluded"]),
            "excluded X",
        )
    rt.prefix_layout = frozen
    rt.furniture_scene = scene
    store(
        Path(scope["dir"]) / "private" / "layout.json",
        encode(frozen.model_dump(mode="json")),
    )


def worker_ledger(scope: dict) -> CampaignLedger:
    """No new per-worker limits. One run, one window, one durable ledger."""
    plan = Campaign.model_validate(scope["campaign"])
    window = Window.model_validate(scope["window"])
    root = Path(scope["dir"])
    require(
        root.name == window.arm == scope["arm"]
        and plan.mode == "prefix_pair"
        and root.parent.name == plan.campaign_id
        and window.run == scope["run"]
        and os.environ.get("B_WORKER_UID") == window.worker
        and os.environ.get("B_JOB_UID") == window.job,
        "foreign process",
    )
    return CampaignLedger(root.parent, plan, window)


def acknowledge_prefix(rt: Any) -> None:
    """Only a complete durable prefix may unwind an enclosing planner call."""
    path = Path(rt.scope["dir"]) / "private"
    point = sha((path / "point.json").read_bytes())
    require(
        rt.arm == "Y" and rt.receiver_boundary.pin == point and not rt.slot,
        "missing frozen point",
    )
    with rt.ledger.transaction() as db:
        rt.ledger.log(db, "prefix_captured", point=point)


def _load_donor(ledger: CampaignLedger, binding: dict) -> tuple[dict, Card | None, str]:
    from .bank import EMPTY
    from .dev_memory import Review, publish, reviewed_version
    from .run import CSV, SOURCES, source

    archive = ledger.root / "X"
    seal = (archive / "cold.json").read_bytes()
    require(
        sha(seal) == ledger.proof("X") == binding["cold_sha256"], "changed cold receipt"
    )
    raw = (archive / "independent_review.json").read_bytes()
    require(sha(raw) == binding["review_sha256"], "changed cold review")
    item = parse(raw)
    require(
        item["cold"] == sha(seal)
        and item["worker_replay"] is True
        and item["PI"] is True,
        "missing donor replay",
    )
    rows = item["events"]
    reviews = [Review.model_validate_json(encode(x)) for x in item["readers"]]
    cold = parse(seal)
    require(
        len(rows) == len(reviews)
        and all(
            row["event"]["archive"] == str(archive)
            and row["event"]["run"] == cold["run"]
            and row["event"]["ledger"] == cold["ledger"]
            and row["event"]["frames"][-1]["pin"] == cold["house"]
            for row in rows
        ),
        "foreign donor evidence",
    )
    if not rows:
        return cold["layout"], None, ""
    version = reviewed_version(
        rows,
        reviews,
        arm="X",
        parent=None,
        parent_pin=EMPTY,
        approved=item["approved"],
        source_spec=source(CSV, "461", *SOURCES["461"])[0],
    )
    # This receiver requires a current state read. A repeat read is redundant.
    if not version.card or version.card.instruction != ACCESS_FIRST:
        return cold["layout"], None, ""
    pin = publish(
        ledger.root / "Y" / ASSIGNMENT,
        version,
        approved=digest([version.model_dump(), {}]),
    )
    return cold["layout"], version.card, pin


def _render_check(cfg: dict) -> None:
    r = cfg["furniture_agent"]["rendering"]
    require(
        r["layout"] == "top_plus_sides"
        and r["side_view_count"] == 1
        and r["taa_samples"] == 4
        and not r.get("intermediate_profile", {}).get("enabled")
        and all(
            r[k] == 1536
            for k in (
                "top_view_width",
                "top_view_height",
                "side_view_width",
                "side_view_height",
            )
        ),
        "unverified render settings",
    )


def generate(ledger: CampaignLedger, cfg: dict, binding: dict) -> str:
    """Use the native five-stage generator. An incomplete X can never release Y."""
    from omegaconf import OmegaConf
    from .run import CSV, SOURCES, source, validate_config
    from .dev_memory import first_opportunity, Opportunity
    from . import bank

    arm = ledger.window.arm
    root = ledger.root / arm
    private = root / "private"
    require(
        arm in SEEDS
        and binding["seed"] == SEEDS[arm]
        and binding["parent"] == bank.EMPTY
        and binding["excluded"]
        and binding["render"] == POLICY
        and not any(k in cfg for k in ("_astra", "_resume")),
        "cold scope",
    )
    validate_config(cfg, root, registration_source())
    _render_check(cfg)
    for name in ("tmp", "cache", "memory", "scene", "private"):
        (root / name).mkdir(mode=0o700)
    scope = dict(
        run=ledger.window.run,
        arm=arm,
        dir=str(root),
        seed=SEEDS[arm],
        slot="",
        rejections=[],
        use="isolated_fast_only",
        spec=source(CSV, "461", *SOURCES["461"])[0],
        lineage=binding["lineage"],
        excluded=binding["excluded"],
        campaign=ledger.plan.model_dump(),
        window=ledger.window.model_dump(),
    )
    if arm == "Y":
        x, card, pin = _load_donor(ledger, binding)
        if not card:
            with ledger.transaction() as db:
                ledger.log(db, "stop", reason="no_transfer")
            return "no_transfer"
        scope.update(X=x, card=card.model_dump(), version=pin)
    cfg["_astra"] = scope
    config = OmegaConf.create(cfg)
    require(
        digest(OmegaConf.to_container(config, resolve=True)) == digest(cfg),
        "unresolved configuration",
    )
    require(
        not any((root / "memory").iterdir()) and not ledger.report()["sent"], "not cold"
    )
    os.environ.update(
        SCENERSI_B_WORKER=ledger.window.run,
        SCENERSI_B_SCOPE=digest(scope),
        # A private AFS TMPDIR can exceed the Unix socket path limit of forkserver.
        SCENEEXPERT_MP_START_METHOD="spawn",
        TMPDIR=str(root / "tmp"),
        XDG_CACHE_HOME=str(root / "cache"),
    )
    from scenesmith.experiments.indoor_scene_generation import (
        IndoorSceneGenerationExperiment,
    )

    IndoorSceneGenerationExperiment(config).generate_scenes()
    with ledger.transaction() as db:
        rows = ledger.records(db)
    require(
        not any((root / "memory").iterdir())
        and not ledger.report()["exposed_requests"]
        and not ledger.report()["delivered_requests"]
        and not any(r["kind"] in ("stop", "binding_unknown") for r in rows),
        "contaminated cold stage",
    )
    geometry = parse((private / "layout.json").read_bytes())
    if arm == "X":
        (house,) = [r for r in rows if r["kind"] == "house"]
        path = Path(house["path"])
        require(
            path.resolve() == path
            and path.is_relative_to(root / "scene")
            and path.parts[-2:] == ("combined_house", "house_state.json")
            and sha(path.read_bytes()) == house["sha256"]
            and len(parse(path.read_bytes())["rooms"]) == 1,
            "unverified house",
        )
        stages = (
            "prefix",
            "furniture",
            "wall_mounted",
            "ceiling_mounted",
            "manipuland",
        )
        require(
            [r["phase"] for r in rows if r["kind"] == "frame" and r["phase"] in stages]
            == list(stages)
            and any(
                r["kind"] == "start" and r["worker"] == "_generate_floor_plan_worker"
                for r in rows
            )
            and ledger.report()["clean"],
            "incomplete cold trajectory",
        )
        proof = store(
            root / "cold.json",
            encode(
                dict(
                    run=scope["run"],
                    layout=geometry,
                    ledger=digest(rows),
                    house=house["sha256"],
                    review_required=True,
                )
            ),
        )
        ledger.close_segment(proof)
        return "cold_pending_review"
    if not (private / "point.json").exists():
        with ledger.transaction() as db:
            ledger.log(db, "stop", reason="no_opportunity")
        return "no_opportunity"
    point = (private / "point.json").read_bytes()
    stream = [
        Opportunity.model_validate(v)
        for v in parse((private / "prefix.json").read_bytes())
    ]
    require(
        stream
        and first_opportunity(card, stream) == stream[-1]
        and stream[-1].pre == sha(point)
        and encode(parse(point)["request"]) == (private / "baseline.json").read_bytes(),
        "late or changed fork",
    )
    receiver = dict(
        purpose="isolated_fast_only",
        fixture=False,
        assignment=ASSIGNMENT,
        mode="prefix_pair",
        donor_delivered=True,
        frozen_before_branch=True,
        excluded=scope["excluded"],
        X=x,
        Y=geometry,
        prefix=[s.model_dump() for s in stream],
        version=pin,
        point=sha(point),
        evidence=card.evidence,
    )
    proof = store(root / "receiver.json", encode(receiver))
    ledger.close_prefix(proof, sha(point))
    return "prefix_pending_review"


def released_pair(
    ledger: CampaignLedger, cfg: dict, binding: dict, private: Path
) -> tuple[dict, dict | None]:
    """Read original Y bytes, with a separately pinned review and a shared M/P context."""
    from .dev_cycle import prepare_receiver
    from .prefix_pair import decision
    from omegaconf import OmegaConf

    root = ledger.root / "Y"
    require(
        binding["packet_sha256"] == ledger.proof("Y")
        and binding["input_root"] == str(root),
        "unbound receiver",
    )
    review = (root / "independent_review.json").read_bytes()
    require(
        sha(review) == binding["review_sha256"]
        and parse(review)
        == dict(
            receiver=binding["packet_sha256"],
            point=binding["point_sha256"],
            version=binding["version"],
            worker_replay=True,
            PI=True,
            independent=True,
            visible=True,
            private_audit=True,
            identical_cameras=True,
            render=POLICY,
        ),
        "unreviewed receiver",
    )
    raw, card, stream = prepare_receiver(binding, ledger.root, "prefix_pair")
    context = digest(
        [binding, sha(raw), card.model_dump(), [s.model_dump() for s in stream]]
    )
    marker = ledger.root / "receiver.sha256"
    if ledger.window.arm == "M":
        store(marker, context.encode())
    require(
        not marker.is_symlink() and marker.read_bytes() == context.encode(),
        "receiver drift",
    )
    return decision(
        ledger, private, raw, stream, card, OmegaConf.create(cfg).furniture_agent
    )
