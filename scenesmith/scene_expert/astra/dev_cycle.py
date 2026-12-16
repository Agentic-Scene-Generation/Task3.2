"""Development-only registration and release checks, separate from legacy cold.

No credential or model is needed for planning. A proposed order is never a
grant. The authority pins are supplied independently of the release tree.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

from pydantic import PositiveInt

from .campaign_budget import SAFETY, Arm, Campaign, Frozen, Name, Pin, Window
from .dev_memory import PROTECTIONS
from .responses_wire import MODEL, digest, parse, require, sha
from .run import CSV, SOURCES, revision, source, validate_config

LOGGER = logging.getLogger(__name__)
ASSIGNMENT = "b461_dev_cycle_v1"
TARGET = "461"
SEEDS = {"X": 46101, "Y": 46102}
KINDS = {k: "b_" + k.lower() for k in "XYMP"}
EVIDENCE = {
    "family_audit",
    "geometry_audit",
    "outbound_media",
    "retention",
    "reuse",
    "billing",
    "runtime",
    "independent_replay",
    "protocol",
    "resume",
    "no_pending",
    "single_writer",
}


def registration(raw: bytes, pin: str) -> dict:
    """Recompute both row identities from the original corpus before referring to A."""
    require(sha(raw) == pin, "changed blind lock")
    lock = parse(raw)
    t = lock["target"]
    spec, origin = source(CSV, TARGET, *SOURCES[TARGET])
    require(
        lock["schema"] == "scenersi.a.blind_lock.v1"
        and lock["owner"] == "A"
        and lock["training"] is False
        and lock["order_override"] is False
        and lock["approved"] is False
        and lock["changes_require_PI_review"] is True
        and lock["blind_until"] == "A terminal sealed or independent waiver"
        and t["case_id"] == origin["case_id"]
        and t["namespace"] == origin["namespace"]
        and t["purpose"] == "paired_engineering_only"
        and t["family"]
        and t["official_test"] is False
        and t["training"] is False
        and t["parent_sha256"] is None
        and t["geometry_source"] == "fresh_text"
        and t["excluded"]
        == {
            "sceneeval500": [179, 325, 334, 473, 474, 478],
            "extended": [132, 133, 134, 147],
        }
        and t["prompt_sha256"] == origin["prompt_sha256"]
        and t["raw_row_sha256"] == origin["row_sha256"]
        and lock["csv_sha256"] == origin["dataset_sha256"]
        and lock["obligations"]
        == origin["counts"]
        == {"ObjCount": 10, "ObjAttr": 10, "OORel": 8, "OARel": 5},
        "scope or raw source mismatch",
    )
    layout = lock["layout"]
    require(
        lock["policy"]["condition"] == "base"
        and lock["policy"]["base_model"]
        and layout["mode"] == "fresh_text"
        and layout["hydra"] == "scene_rsi_community"
        and type(layout["seed"]) is int
        and layout["seed"] not in SEEDS.values()
        and lock["budget"]["max_scenes"] == 1
        and lock["budget"]["restart"] == 0
        and lock["budget"]["max_wall_seconds"] <= 14400
        and lock["budget"]["stages"]
        and lock["render"]
        == {
            "engine": "EEVEE",
            "resolution": 1536,
            "samples": 4,
            "views": ["top", "side"],
        }
        and lock["focus"] == "wooden workbench near small window"
        and lock["source"]
        and all(
            lock["memory_sha256"][k + ".jsonl"] == sha(b"")
            for k in ("skills", "events", "success_cases", "failure_cases")
        ),
        "unsealed A inputs",
    )
    import re

    for x in (
        lock["source_scope_sha256"],
        lock["policy_sha256"],
        lock["template_sha256"],
        lock["tools_sha256"],
        layout["config_sha256"],
        lock["memory_sha256"]["manifest.json"],
        lock["policy"]["base_sha256"],
        lock["policy"]["mmproj_sha256"],
        lock["policy"]["processor_sha256"],
    ):
        require(re.fullmatch("[0-9a-f]{64}", x), "missing seal")
    return {
        "assignment": ASSIGNMENT,
        "owner": "B",
        "a_lock_sha256": pin,
        "source": origin,
        "a_row_binding": "canonical_row",
        "spec_sha256": digest(spec),
        "roles": list(SOURCES[TARGET]),
        "family": t["family"],
        "split": "development",
        "purpose": "isolated_fast_only",
        "training": False,
        "official_test": False,
        "teacher_eligible": False,
        "export": False,
        "model": MODEL,
        "layout_seeds": SEEDS.copy(),
        "render": lock["render"],
        "max_families": 1,
        "objective": "stool in front of wooden workbench",
        "protections": list(PROTECTIONS),
        "branches": ["M", "P"],
        "memory_source": "X",
        "next_writer": "M",
        "additional_teacher_budget": 0,
    }


def prefix_registration(raw: bytes, pin: str) -> dict:
    """Derive a distinct, observation-only protocol without editing the old A lock."""
    return {
        **registration(raw, pin),
        "protocol_id": "scenersi.b.prefix_pair.v1",
        "segments": list("XYMP"),
        "scope": "single_decision_per_arm",
        "registries": {"designer": 13},
        "procedure": "access_before_repair",
        "next_writer": None,
        "terminal_continuation": False,
    }


class WorldFeature(Frozen):
    """World-frame box of one wall or opening in metres. No asset/object IDs."""

    kind: Literal["wall", "door", "window", "opening"]
    corners: tuple[tuple[float, float, float], ...]

    def key(self) -> tuple:
        points = sorted(
            {tuple(0.0 if x == 0 else x for x in pt) for pt in self.corners}
        )
        require(len(points) >= 4, "degenerate shell")
        return self.kind, tuple(points)


class Layout(Frozen):
    """Separately audited native generation record including canonical family identity."""

    arm: Literal["X", "Y"]
    seed: PositiveInt
    source: Pin
    parent: Pin
    family_shell: Pin
    chain: tuple[Pin, ...]
    workspace: Name
    session: Name
    cache: Name
    world: tuple[WorldFeature, ...]

    def shell(self) -> str:
        """Canonicalize wall and opening order without rounding away collisions."""
        require(
            {"wall", "door", "window"} <= {w.kind for w in self.world},
            "incomplete world evidence",
        )
        return digest(sorted({w.key() for w in self.world}))


def independent(x: Layout, y: Layout, excluded: set[str]) -> None:
    """A new seed cannot prove independence. Reject any ancestor or shell overlap."""
    seen = excluded.copy()
    for arm, entry in (("X", x), ("Y", y)):
        require(entry.arm == arm and entry.seed == SEEDS[arm], "layout assignment")
        refs = {
            entry.parent,
            entry.source,
            entry.family_shell,
            entry.shell(),
            *entry.chain,
        }
        require(
            not refs.intersection(seen) and len(set(entry.chain)) == len(entry.chain),
            "repeated lineage or shell",
        )
        seen.update(refs)
    require(
        not {x.workspace, x.session, x.cache}.intersection(
            {y.workspace, y.session, y.cache}
        ),
        "shared mutable receiver",
    )


class Decision(Frozen):
    """Separately pinned PI replacement of exactly one execution-order clause."""

    reviewer: Literal["PI"]
    assignment: Literal["b461_dev_cycle_v1"]
    prior: Literal["A_then_B"]
    replaces: Literal["461_development_order_only"]
    new: Literal["A_blind_lock_then_B"]
    a_lock: Pin
    registration: Pin
    campaign: Pin
    expires: PositiveInt
    approved: Literal[True]
    resumed: Literal[True]
    training: Literal[False]
    pins: dict[Name, Pin]


def check_order(
    raw: bytes, authority: str, registration_data: dict, plan: Campaign, now: float
) -> Decision:
    """The independent decision cannot come from the unsigned plan or A lock."""
    from .campaign_budget import UsageMeter

    require(sha(raw) == authority, "independent order decision missing")
    d = Decision.model_validate_json(raw)
    if isinstance(plan.prices, UsageMeter):
        require(
            d.pins.get("billing") == plan.prices.authorization,
            "usage authorization mismatch",
        )
    require(
        d.registration == digest(registration_data)
        and d.assignment == registration_data["assignment"]
        and (registration_data.get("protocol_id") == "scenersi.b.prefix_pair.v1")
        == (plan.mode == "prefix_pair")
        and d.a_lock == registration_data["a_lock_sha256"]
        and d.campaign == digest(plan.model_dump())
        and d.expires >= plan.grant_end > now
        and plan.end > now
        and set(d.pins) == EVIDENCE
        and len(set(d.pins.values())) == len(EVIDENCE),
        "scope, evidence or expiry",
    )
    return d


class Approval(Frozen):
    """Bound to one segment. A changed source or allocation needs a new grant."""

    owner: Literal["B"]
    reviewer: Literal["PI"]
    decision: Pin
    allocation: Pin
    plan: Pin
    source: Pin
    entry: Pin
    kind: Name
    run: Name
    arm: Arm
    expires: PositiveInt
    approved: Literal[True]
    role: Literal["designer", "full"]
    usage: Literal["development_only"]
    training: Literal[False]
    retain: Literal["private_audit"]
    live: Literal[True]


def check_release(
    root: Path, kind: str, run: str, env: dict[str, str], now: float
) -> tuple:
    """Authenticate externally pinned inputs. No metadata from a checkout is needed."""
    from .provider import reject_overlap

    reject_overlap()
    require(
        kind in (*KINDS.values(), "b_decisions")
        and kind == env["KIND"]
        and run == env["RUN_ID"]
        and root == Path(env["RELEASE_TREE"]).resolve()
        and all(
            env.get(k) == "1"
            for k in (
                "OPENAI_AGENTS_DISABLE_TRACING",
                "OPENAI_AGENTS_DONT_LOG_MODEL_DATA",
                "OPENAI_AGENTS_DONT_LOG_TOOL_DATA",
            )
        ),
        "worker identity or logging",
    )
    control = root / "control"

    def read(name: str, pin: str) -> bytes:
        path = control / name
        require(path.resolve() == path and path.is_file(), "unsafe release")
        data = path.read_bytes()
        require(sha(data) == pin, "release pin " + name)
        return data

    packet = parse(read("PLAN.json", env["PI_PLAN_SHA"]))
    require(
        set(packet)
        == {
            "registration",
            "campaign",
            "kind",
            "arm",
            "runtime",
            "resolved_config",
            "bindings",
        },
        "unexpected plan",
    )
    campaign = Campaign.model_validate(packet["campaign"])
    arm = packet["arm"]
    single = campaign.mode in ("prefix_pair", "decisions") and arm in ("M", "P")
    require(
        packet["kind"] == kind == ("b_decisions" if single else KINDS[arm])
        and run == campaign.segments[arm].run
        and packet["runtime"] == revision()
        and packet["runtime"]["versions"]["openai-agents"] == "0.6.4"
        and packet["runtime"]["versions"]["openai"] == "2.44.0",
        "runtime mismatch",
    )
    reg = packet["registration"]
    lock = reg["a_lock_sha256"]
    require(
        (prefix_registration if campaign.mode == "prefix_pair" else registration)(
            read("a_blind_lock.json", lock), lock
        )
        == reg,
        "registration mismatch",
    )
    auth = Approval.model_validate_json(read("APPROVAL.json", env["PI_APPROVAL_SHA"]))
    read("entry.sh", env["PI_ENTRY_SHA"])
    read("source.sha256", env["PI_SOURCE_SHA"])
    decision = check_order(
        read("ORDER.json", auth.decision), auth.decision, reg, campaign, now
    )
    for key, pin in decision.pins.items():
        read("evidence/" + key + ".json", pin)
    if campaign.mode == "prefix_pair":
        require(
            auth.allocation == env.get("PI_ALLOCATION_SHA")
            and auth.expires <= campaign.grant_end
            and env.get("PI_ORDER_SHA") == auth.decision,
            "missing allocation or order pin",
        )
        binding = packet["bindings"]
        required = {"ledger_root"}
        if single:
            required.update(
                (
                    "packet_sha256",
                    "point_sha256",
                    "version",
                    "input_root",
                    "review_sha256",
                )
            )
        else:
            required.update(("parent", "seed", "lineage", "excluded", "render"))
            if arm == "Y":
                required.update(("cold_sha256", "review_sha256"))
        require(set(binding) == required, "unexpected stage binding")
    allocation = parse(read("ALLOCATION.json", auth.allocation))
    require(
        set(allocation)
        == {
            "project",
            "owner",
            "job",
            "worker",
            "run",
            "arm",
            "status",
            "started",
            "job_end",
            "gpu",
            "restart",
        }
        and allocation["project"] == campaign.project == env["B_PROJECT"]
        and allocation["owner"] == env["B_APPLICANT"] == "B"
        and allocation["status"] == "Running"
        and allocation["job"] == env["B_JOB_UID"]
        and allocation["worker"] == env["B_WORKER_UID"]
        and allocation["gpu"] in (0, 1)
        and allocation["restart"] == 0
        and allocation["run"] == auth.run == run
        and allocation["arm"] == auth.arm == arm
        and auth.entry == env["PI_ENTRY_SHA"]
        and auth.plan == env["PI_PLAN_SHA"]
        and auth.source == env["PI_SOURCE_SHA"]
        and auth.kind == kind
        and auth.expires > now
        and auth.role == ("designer" if single else "full"),
        "unbound allocation",
    )
    window = Window(
        arm=arm,
        run=run,
        worker=allocation["worker"],
        job=allocation["job"],
        allocation=auth.allocation,
        started=allocation["started"],
        job_end=allocation["job_end"],
        approval_end=auth.expires,
    )
    out = root / "outputs" / "scenersi" / run
    require(not out.exists() and out.resolve() == out, "output occupied")
    cfg = deepcopy(packet["resolved_config"])
    validate_config(cfg, out, reg["source"])
    s = campaign.segments[arm]
    require(
        window.started <= now
        and window.started + s.seconds <= min(window.job_end, window.approval_end)
        and now + s.start_seconds + s.flush_seconds + s.request_seconds + SAFETY
        < min(campaign.end, window.started + s.seconds),
        "job time",
    )
    return campaign, window, cfg, packet["bindings"], out


def prepare_receiver(bindings: dict, root: Path, regime: str) -> tuple:
    """Verify the signed lineage, card and first public opportunity before an arm."""
    from .dev_memory import Opportunity, first_opportunity, read_version
    from .dev_replay import Intervention, encode

    expected = {"packet_sha256", "point_sha256", "version", "input_root", "ledger_root"}
    if regime == "prefix_pair":
        expected.add("review_sha256")
    require(
        set(bindings) == expected,
        "invalid receiver",
    )
    src = Path(bindings["input_root"])
    require(
        src.is_absolute() and src.resolve() == src and src != root, "mutable source"
    )
    raw = (src / "receiver.json").read_bytes()
    require(sha(raw) == bindings["packet_sha256"], "changed receiver")
    rec = parse(raw)
    require(
        rec["purpose"] == "isolated_fast_only"
        and rec["fixture"] is False
        and rec["assignment"] == ASSIGNMENT
        and rec["mode"] == regime
        and rec["donor_delivered"] is True
        and rec["frozen_before_branch"] is True
        and rec["excluded"]
        and (
            (
                regime == "prefix_pair"
                and rec["point"] == bindings["point_sha256"]
                and rec["version"] == bindings["version"]
            )
            or (
                regime == "decisions"
                and rec["independent_review"]
                and rec["worker_replay"] is True
            )
        ),
        "unreviewed fork",
    )
    independent(
        Layout.model_validate_json(encode(rec["X"])),
        Layout.model_validate_json(encode(rec["Y"])),
        set(rec["excluded"]),
    )
    version = read_version(src / ASSIGNMENT, bindings["version"])
    require(version.provenance == "reviewed_native", "synthetic card")
    card = version.card
    require(card and rec["evidence"] == card.evidence, "NOOP or unbound card")
    stream = [Opportunity.model_validate(x) for x in rec["prefix"]]
    trigger = first_opportunity(card, stream)
    require(trigger and trigger == stream[-1], "no observable opportunity")
    point = (
        (src / "private" if regime == "prefix_pair" else src) / "point.json"
    ).read_bytes()
    require(sha(point) == trigger.pre == bindings["point_sha256"], "wrong prestate")
    p = parse(point)
    require(
        p["version"] == bindings["version"]
        and p["seed"] == SEEDS["Y"]
        and p["layout"] == digest(rec["Y"])
        and p["source"] == registration_source()
        and p["provider_randomness"] == "uncontrolled",
        "foreign receiver",
    )
    for arm in ("M", "P"):
        Intervention(arm, card, stream, trigger.pre, encode(p["request"]))
    return point, card, stream


def registration_source() -> dict:
    """Reconstruct the assignment from the original input rows."""
    return source(CSV, TARGET, *SOURCES[TARGET])[1]


async def one_decision(
    rt: Any, scene: Any, cfg: Any, p: dict, card: Any, *, mock: Any = None
) -> dict:
    """One serial reply and at most one native move/read. No fill-in or follow-up."""
    if rt.ledger.plan.mode == "prefix_pair":
        from .prefix_pair import capture

        return await capture(rt, scene, cfg, p, card, mock=mock)
    require(mock is not None, "retired two-tool rehearsal is offline only")
    import asyncio

    from agents import Agent, ModelSettings, RunConfig, Runner

    from scenesmith.furniture_agents.tools.furniture_tools import FurnitureTools
    from scenesmith.furniture_agents.tools.scene_tools import SceneTools

    from .provider import model_for

    require(
        rt.ledger.plan.mode == "decisions"
        and rt.intervention.event == card.event
        and rt.ledger.seg.roles == {"designer": 1},
        "not a single decision",
    )
    move = FurnitureTools(scene=scene, asset_manager=None, cfg=cfg).tools[
        "move_furniture_tool"
    ]
    read = SceneTools(scene, cfg).tools["get_current_scene_state"]
    registry = {t.name: t for t in (move, read)}
    names = [t["name"] for t in p["tools"]]
    require(
        len(names) == len(set(names))
        and set(names) <= registry.keys()
        and move.name in names,
        "unsupported native registry",
    )
    body = p["request"]
    agent = rt.wrap_tools(
        Agent(
            name="Designer",
            instructions=body["instructions"],
            tools=[registry[name] for name in names],
            tool_use_behavior="stop_on_first_tool",
            model_settings=ModelSettings(
                max_tokens=body["max_output_tokens"],
                tool_choice=body.get("tool_choice"),
            ),
        ),
        scene,
    )
    key = "offline-test" if mock is not None else os.environ.pop("SCENERSI_B_ASTRA_KEY")
    with rt.bind(key, mock):
        rc = RunConfig(
            tracing_disabled=True,
            model=model_for(rt, "furniture", "designer", card.event),
        )
        try:
            result = await asyncio.wait_for(
                Runner.run(agent, input=p["session"], run_config=rc, max_turns=1),
                timeout=rt.ledger.seg.request_seconds,
            )
        finally:
            await rt.aio.close()
        report = rt.ledger.report()
        require(
            report["sent"] == 1
            and report["clean"]
            and report["exposed_requests"] == [1],
            "unreconciled first decision",
        )
        calls = [i.raw_item for i in result.new_items if i.type == "tool_call_item"]
        require(len(calls) == report["executed_tools"], "dispatch mismatch")
        if not calls:
            return {"status": "no_native_action"}
        call = calls[0]
        outputs = [
            i.output for i in result.new_items if i.type == "tool_call_output_item"
        ]
        require(
            len(outputs) == 1 and digest(outputs[0]) == rt.results[call.call_id],
            "unbound native result",
        )
        return {
            "status": "native_return",
            "call_id": call.call_id,
            "tool": call.name,
            "arguments": parse(call.arguments),
            "receipt": parse(outputs[0]) if call.name == move.name else outputs[0],
        }


def _save(path: Path, data: dict | list) -> str:
    from .dev_replay import encode

    b = encode(data)
    with path.open("xb") as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    return sha(b)


def execute(root: Path, kind: str, run: str) -> None:
    """Only a newly registered prefix campaign can reach this production dispatch."""
    import signal
    from .campaign_budget import CampaignLedger
    from .prefix_native import generate, released_pair
    from .prefix_pair import review_pack, store
    from .dev_replay import encode

    plan, window, cfg, b, out = check_release(root, kind, run, os.environ, time.time())
    require(
        plan.mode == "prefix_pair" and os.getenv("SCENERSI_B_ASTRA_KEY"),
        "unsigned or retired campaign",
    )
    journal = Path(b["ledger_root"])
    require(
        journal.is_absolute()
        and journal.resolve() == journal
        and journal.is_dir()
        and journal.name == plan.campaign_id
        and not journal.is_relative_to(root),
        "isolated ledger required",
    )
    seg = plan.segments[window.arm]
    deadline = min(
        window.job_end, window.approval_end, window.started + seg.seconds, plan.end
    )
    remaining = int(deadline - time.time() - SAFETY - seg.flush_seconds)
    require(remaining > seg.request_seconds, "inner wall exhausted")

    def expire(*_: Any) -> None:
        raise TimeoutError("campaign wall")

    out.mkdir(mode=0o700, parents=True)
    private = out / "private"
    private.mkdir(mode=0o700)
    ledger = CampaignLedger(journal, plan, window)
    manifest = journal / "runtime.json"
    config = deepcopy(cfg)
    from .run import validate_config

    validate_config(config, journal, registration_source())
    fingerprint = encode(
        dict(
            campaign=ledger.pin,
            source=os.environ["PI_SOURCE_SHA"],
            entry=os.environ["PI_ENTRY_SHA"],
            order=os.environ["PI_ORDER_SHA"],
            config=digest(config),
        )
    )
    if window.arm == "X":
        store(manifest, fingerprint)
    require(
        not manifest.is_symlink() and manifest.read_bytes() == fingerprint,
        "campaign source drift",
    )
    state = "incomplete"
    events = []
    pair = None
    signal.signal(signal.SIGALRM, expire)
    signal.alarm(remaining)
    try:
        if window.arm in SEEDS:
            state = generate(ledger, cfg, b)
        else:
            row, pair = released_pair(ledger, cfg, b, private)
            state = row["missing_reason"]
            events = [row] if pair is None else list(pair["arms"].values())
    finally:
        signal.alarm(0)
        review_pack(
            out / "review",
            ledger,
            status=state,
            synthetic=False,
            events=events,
            pair=pair,
            trace=[
                dict(
                    arm=window.arm, report=ledger.report(), allocation=window.allocation
                )
            ],
            run_id=run,
        )


def main() -> None:
    """Generate an unsigned plan or check a separately pinned decision release."""
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    dry = sub.add_parser("plan")
    dry.add_argument("seal", type=Path)
    dry.add_argument("pin")
    dry.add_argument("out", type=Path)
    gate = sub.add_parser("entry")
    gate.add_argument("kind", choices=[*KINDS.values(), "b_decisions"])
    gate.add_argument("run")
    args = ap.parse_args()
    if args.command == "plan":
        reg = prefix_registration(args.seal.read_bytes(), args.pin)
        _save(
            args.out,
            {
                "registration": reg,
                "approved": False,
                "mode": "prefix_pair",
                "proposed_order": "A_blind_lock_then_B",
                "active_order": "A_then_B",
                "runtime": revision(),
                "campaign": None,
                "quota_end": None,
                "grant_end": None,
                "prices": None,
                "available": None,
                "other_reservations": None,
                "queue_seconds": None,
                "segments": {
                    k: {
                        "order": i,
                        "kind": KINDS[k] if k in SEEDS else "b_decisions",
                        "seconds": 14400 if k in SEEDS else 900,
                        "roles": None if k in SEEDS else {"designer": 1},
                        "per_input": None,
                        "per_output": None,
                        "request_seconds": None,
                        "start_seconds": None,
                        "flush_seconds": None,
                    }
                    for i, k in enumerate("XYMP", 1)
                },
                "max_decisions_seconds": 1800,
                "handoff_seconds": 28800,
                "original_claim": "protocol_only",
                "real_requests": 0,
            },
        )
        return
    try:
        execute(Path.cwd(), args.kind, args.run)
    except Exception as exc:  # noqa: BLE001
        # Never echo response bodies, credentials, environment or validation input.
        LOGGER.error(
            "B dispatch refused or incomplete (%s). Inspect the private journal.",
            type(exc).__name__,
        )
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
