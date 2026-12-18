"""Build an unsigned, private D input and two content-addressed blind readers.

Only a separate PI release can sign these bytes. Never generate a task, grant,
answer, model endpoint or mesh here. Preview a detached scene only.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from pydantic import Field

from control import d_geometry as geo
from control import d_provider as dp
from control import d_render
from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e
from scenesmith.scene_expert.slow_memory.opsd import fast_v2 as f
from scenesmith.scene_expert.slow_memory.opsd.schema import Key, check, digest

Rect = tuple[float, float, float, float]


class Placement(f.F1):
    """PI-specified alternative in the room's horizontal metre frame."""

    asset: Key
    x: float
    y: float
    yaw_deg: float

    def instance(self, index: int) -> f.Instance:
        """Build an upright rigid transform without consulting any model outputs."""
        a = math.radians(self.yaw_deg % 360.0 or 0.0)
        c, s = math.cos(a), math.sin(a)
        return f.Instance(
            identity=f"future_{index}",
            asset=self.asset,
            scale=1.0,
            matrix=(
                c,
                -s or 0.0,
                0.0,
                self.x or 0.0,
                s,
                c,
                0.0,
                self.y or 0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
            ),
        )


class Limits(f.F1):
    """All scientific tolerances come from the reviewed draft, in metres or degrees."""

    max_error_m: float = Field(gt=0)
    facing_deg: float = Field(gt=0, lt=90)
    floor_error_m: float = Field(gt=0)
    uncertainty_m: float = Field(gt=0)
    uncertainty_deg: float = Field(gt=0)


class Geometry(f.F1):
    """Supported task: one opposing partner and a centred table, on a flat floor."""

    partner: Key
    table: Key
    local_front: tuple[float, float]
    passages: tuple[Rect, ...] = Field(min_length=1)
    limits: Limits
    options: tuple[tuple[Placement, ...], ...] = Field(min_length=2, max_length=4)


def _assets(root: Path, site: dict) -> dict:
    pins = {}
    for record in [
        site["room"]["room_geometry"],
        *site["room"]["objects"].values(),
        *site["assets"].values(),
    ]:
        for name, path in record.items():
            if name.endswith("_path") and path:
                check(not Path(path).is_absolute(), "nonportable input")
                file = root / path
                check(
                    file.resolve(strict=True) == file
                    and file.is_relative_to(root)
                    and file.is_file(),
                    "external asset",
                )
                pins[path] = digest(file.read_bytes())
    check(bool(pins), "missing asset files")
    return pins


def build(draft: bytes, root: Path) -> tuple[bytes, dict[str, bytes], dict]:
    """Restore a supplied native export, derive facts and freeze a complete universe."""
    from scenesmith.agent_utils.room import RoomScene, SceneObject

    source = f._read_json(draft)
    check(
        set(source) == {"visit", "policy", "site", "geometry"}
        and root.resolve() == root,
        "draft format",
    )
    geom = Geometry.model_validate_json(e._wire(source.pop("geometry")))
    site = source["site"]
    check(site.pop("preview", None) is None, "precomputed preview")
    d_render.profile(site["config"])
    duty = site["duty"]
    check(
        not {"initial", "candidates", "generator", "tolerance"}.intersection(duty),
        "precomputed evidence",
    )
    pins = _assets(root, site)
    room = RoomScene(room_geometry=None, scene_dir=root)
    room.restore_from_state_dict(site["room"])
    assets = [
        SceneObject.from_dict(site["assets"][k], scene_dir=root)
        for k in site["visible"]
    ]
    visible = tuple(site["visible"])
    check(
        set(visible) == set(site["assets"])
        and not set(visible) & {"wall", "floor"}
        and tuple(r["id"] for r in dp.asset_rows(assets)) == visible,
        "catalog",
    )
    initial = e.Snapshot.read(room, 0, dp.catalog(assets, visible))
    frozen = {o.identity: o.model_dump(mode="json") for o in initial.objects}
    fixed = {
        o.identity: o.asset for o in initial.objects if o.asset not in ("wall", "floor")
    }
    check(
        fixed[geom.partner] == duty["required_asset"]
        and geom.table in fixed
        and fixed[geom.table] != fixed[geom.partner]
        and list(fixed.values()).count(fixed[geom.partner]) == 1
        and duty["rule"]["relation"] == "joint_fit"
        and abs(math.hypot(*geom.local_front) - 1.0) < 1e-12,
        "unbound pair",
    )
    check(all(x < X and y < Y for x, y, X, Y in geom.passages), "invalid passage")
    limits = geom.limits
    check(
        limits.uncertainty_m < min(limits.max_error_m, limits.floor_error_m)
        and limits.uncertainty_deg < limits.facing_deg,
        "unresolved measurement",
    )
    boundary = site["room"]["room_geometry"]["footprint_vertices"]
    xs, ys = zip(*boundary, strict=True)
    bounds = (min(xs), min(ys), max(xs), max(ys))
    check(
        len(boundary) == 4
        and len(set(xs)) == len(set(ys)) == 2
        and len(set(map(tuple, boundary))) == 4
        and all(
            (a[0] == b[0]) != (a[1] == b[1])
            for a, b in zip(boundary, boundary[1:] + boundary[:1], strict=True)
        ),
        "unsupported room footprint",
    )
    boxes, measured = geo.measure(root, site, pins, limits.uncertainty_m)
    openings = geo.entrances(
        root,
        site["room"]["room_geometry"],
        pins,
        bounds,
        geom.passages,
        limits.uncertainty_m,
    )
    geo.distinct(geom.options, limits)
    check(all(o.scale == 1 for o in initial.objects), "unsupported initial scale")
    options = {}
    for option in geom.options:
        check(
            sorted(p.asset for p in option) == sorted(duty["remaining"])
            and all(
                p.asset in boxes and p.asset != duty["required_asset"] for p in option
            ),
            "incomplete joint option",
        )
        group = tuple(p.instance(k) for k, p in enumerate(option))
        pin = f.joint_member(group)
        check(pin not in options, "duplicate option")
        options[pin] = [o.model_dump(mode="json") for o in group]
    spec = {
        "geometry": geom.model_dump(mode="json", exclude={"options"}),
        "initial": initial.pin,
        "fixed": frozen,
        "boxes": boxes,
        "measured": measured,
        "openings": openings,
        "bounds": bounds,
        "height": site["room"]["room_geometry"]["wall_height"],
        "options": options,
        "assets": pins,
        "obligation": dict(duty),
    }
    duty.update(
        initial=initial.pin,
        generator=digest(e._wire(spec)),
        tolerance=digest(e._wire(limits.model_dump(mode="json"))),
        candidates=sorted(options),
    )
    parsed = dp.Site.model_validate_json(e._wire(site))
    parsed.duty.validate_for(room.text_description, visible)
    dp.visit.validate_binding(f._read_json(source["visit"].encode()), source["policy"])
    check(
        parsed.valid_ports()
        and parsed.admission == {"records": {"success": [], "failure": []}}
        and not any(
            source["policy"].get(k)
            for k in ("adapter_model", "adapter_sha256", "adapter_scale")
        )
        and parsed.origin == digest(room.text_description.encode())
        and room.text_description in parsed.prompt,
        "foreign draft",
    )
    dp.restore(parsed, root)
    programs = {}
    for name in ("d_read_sat.py", "d_read_poly.py"):
        template = Path(__file__).with_name(name).read_bytes()
        code = (
            template + b"\nSPEC = json.loads(" + repr(e._wire(spec)).encode() + b")\n"
        )
        programs[digest(code)] = code
    check(len(programs) == 2, "duplicate readers")
    data = e._wire(source)
    return (
        data,
        programs,
        {
            "inputs": digest(data),
            "initial": initial.pin,
            "catalog": digest(e._wire(dp.asset_rows(assets))),
            "readers": list(programs),
            "generator": parsed.duty.generator,
            "options": sorted(options),
            "draft": digest(draft),
            "files": pins,
            "measured": measured,
            "openings": openings,
            "raw_options": geom.model_dump(mode="json")["options"],
            "competition": geo.competition(frozen, boxes, options, geom),
        },
    )


def native_tools(
    scene: object, assets: list, config: dict, *, renderer: object = None
) -> list:
    """Materialize native schemas with an isolated registry, no model or renderer startup."""
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from scenesmith.agent_utils.asset_registry import AssetRegistry
    from scenesmith.agent_utils.workflow_tools import WorkflowTools
    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools
    from scenesmith.furniture_agents.tools.vision_tools import VisionTools

    registry = AssetRegistry()
    for obj in assets:
        registry.register(obj)
    manager = SimpleNamespace(
        registry=registry,
        get_asset_by_id=registry.get,
        list_available_assets=registry.list_all,
    )
    check(
        dp.asset_rows(registry.list_all()) == dp.asset_rows(assets),
        "registration changed",
    )
    cfg = OmegaConf.create(config)
    families = (
        VisionTools(scene, renderer, cfg, None),
        FurnitureTools(scene, manager, cfg),
        SceneTools(scene, cfg),
        WorkflowTools(),
    )
    tools = [t for family in families for t in family.tools.values()]
    check(f.unique(tuple(t.name for t in tools)), "duplicate native tool")
    return tools


def prepare(tree: Path, draft: bytes, expected: str) -> dict:
    """Exclusive preparation into a clean staging tree. No signing or live model import."""
    check(
        tree.resolve(strict=True) == tree and expected == digest(draft),
        "unexpected draft",
    )
    ctrl = tree / "control"
    root = tree / "private"
    check(
        root.resolve() == root
        and ctrl.resolve() == ctrl
        and not any(
            (ctrl / name).exists()
            for name in (
                "PLAN.json",
                "APPROVAL.json",
                "ALLOCATION.json",
                "source.sha256",
                "readers",
            )
        )
        and not (root / "inputs.json").exists()
        and not (root / "preflight.json").exists(),
        "already prepared or issued",
    )
    data, programs, report = build(draft, root)
    where = ctrl / "readers"
    where.mkdir(mode=0o700)
    for pin, code in programs.items():
        with (where / (pin + ".py")).open("xb") as stream:
            stream.write(code)
    site = dp.Site.model_validate_json(e._wire(f._read_json(data)["site"]))
    scene, assets = dp.restore(site, root)
    start = e.Snapshot.read(scene, 0, dp.catalog(assets, site.visible))
    readers = dp.load_readers(tree, site, tuple(programs))
    for read in readers.values():
        result = read(start.encode(), "initial")
        check(
            result
            and result.guards.safe is True
            and result.state == start.state
            and result.target is False
            and result.survivors == site.duty.candidates,
            "unsupported initial geometry or infeasible option",
        )
    tools = native_tools(scene, assets, site.config)
    preview = d_render.inspect_parent(site, root, tools)
    # The rendering process must not change any dependency after measurement.
    dp.load_readers(tree, site, tuple(programs))
    payload = f._read_json(data)
    payload["site"]["preview"] = preview
    data = e._wire(payload)
    report.update(preview=preview, inputs=digest(data))
    intent = dp.designer_intent.freeze_sdk_turn(
        dp.designer_session.initial_messages(
            site.instructions, [{"role": "user", "content": site.prompt}]
        ),
        tools,
    )
    report.update(
        tool_names=[t.name for t in tools],
        tools=intent.tools_sha256,
        rendered=intent.messages_sha256,
    )
    with (root / "inputs.json").open("xb") as stream:
        stream.write(data)
    with (root / "preflight.json").open("xb") as stream:
        stream.write(e._wire(report))
    return report


def main() -> None:
    """Prepare only previously reviewed inputs in an isolated staging tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    prepare(args.tree, args.draft.read_bytes(), args.expected_sha256)


if __name__ == "__main__":
    main()
