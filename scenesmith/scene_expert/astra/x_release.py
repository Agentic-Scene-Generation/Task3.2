"""Prepare a private first cold Astra release. None of these commands sends a request."""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import os
from pathlib import Path
import time

from pydantic import NonNegativeInt, PositiveInt

from .bank import EMPTY
from .campaign_budget import (
    Campaign,
    Capacity,
    Frozen,
    Name,
    Pin,
    Prices,
    SAFETY,
    STOP,
    Segment,
    TARGET_CLOSE,
    UsageMeter,
)
from .dev_cycle import (
    Approval,
    Decision,
    EVIDENCE,
    SEEDS,
    check_order,
    check_release,
    prefix_registration,
)
from .dev_replay import encode
from .prefix_native import POLICY, _render_check
from .prefix_pair import store
from .responses_wire import MODEL, digest, parse, require, sha
from .run import CSV, STAGES, revision, validate_config

LOGGER = logging.getLogger(__name__)
CONTROL = Path("control")
LOCK = "ffd6ef810933f5c9e026e20de80e74284a8f4794e97ea0fbaf6f2610965c7076"
REG = "e9e8653abaf8635d13971e1fed230bf000bdc5d61ced767e96e387e998a91460"
BASE = Path("/mnt/afs/task3_2/L202500276_lwz")
ASSETS = Path("scenesmith/scene_expert/qwen4/runtime.json")


class Origin(Frozen):
    """Pins from the independent family and geometry audit, not derived from a seed."""

    source: Pin
    parent: Pin
    family_shell: Pin
    chain: list[Pin]


class Inputs(Frozen):
    """Real terms for PLAN assembly. This record cannot issue an order or approval."""

    project: Name
    returned_model: Name
    prices: Prices | UsageMeter
    available: Capacity
    other_reservations: Capacity
    quota_end: PositiveInt
    grant_end: PositiveInt
    queue_seconds: NonNegativeInt
    lineage: Origin
    excluded: list[Pin]


def limits(campaign: str) -> dict[str, Segment]:
    """Reserve the full v1 campaign, without allowing a successor to launch."""
    cold = {
        "task_compiler": 2,
        "global_planner": 10,
        # VLMService makes independent furniture/context selections before
        # the small-object designer runs. Keep the total cold cap unchanged.
        "scene_analyzer": 16,
        "designer": 240,
        "critic": 64,
        "planner": 64,
        "summary": 12,
    }
    return {
        arm: Segment(
            run=f"{campaign}_{arm.lower()}",
            roles=cold if arm in SEEDS else {"designer": 1},
            per_input=65536,
            per_output=24576,
            seconds=14400 if arm in SEEDS else 900,
            start_seconds=180 if arm in SEEDS else 60,
            request_seconds=330 if arm in SEEDS else 120,
            flush_seconds=120,
        )
        for arm in "XYMP"
    }


def role_limits(cfg: dict, ceiling: int) -> dict:
    """Pin effective SDK maxima without clipping any native stage setting."""
    result = {}
    for stage in STAGES:
        configured = cfg[stage + "_agent"]["openai"].get("max_output_tokens")
        roles = ("designer", "critic", "planner")
        result[stage] = {
            role: configured[role] if configured is not None else ceiling
            for role in roles
        }
    result["structured"] = {
        role: cfg["scene_expert"]["structured_llm"]["roles"][role]["max_tokens"]
        for role in ("global_planner", "task_compiler")
    }
    require(
        all(
            type(v) is int and 0 < v <= ceiling
            for group in result.values()
            for v in group.values()
        ),
        "native response exceeds reserved ceiling",
    )
    return result


def native_config() -> dict:
    """Mirror the Hydra run name and registry keys normally injected by main.py."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(
        version_base=None, config_dir=str(Path("configurations").resolve())
    ):
        cfg = compose(
            config_name="config",
            return_hydra_config=True,
            overrides=[
                "+name=scenersi_b_461",
                "experiment=scene_rsi_community",
                "llm.model_id=" + MODEL,
                "openai.reasoning_provider=openai",
                "paths.data_dir=" + str(BASE / "data"),
                "paths.models_dir=" + str(BASE / "models"),
                "paths.hssd_data_dir=" + os.environ["SCENEEXPERT_HSSD_DATA_DIR"],
            ],
        )
        choices = cfg.hydra.runtime.choices
        task = OmegaConf.masked_copy(cfg, [k for k in cfg if k != "hydra"])
        d = OmegaConf.to_container(task, resolve=True, throw_on_missing=True)
        for key in ("experiment", *(stage + "_agent" for stage in STAGES)):
            choice = choices[key]
            require(isinstance(choice, str) and choice, "missing Hydra choice " + key)
            d[key]["_name"] = choice
    return d


def compose_x(path: Path, origin: dict) -> dict:
    """Resolve dependencies and the exact source prompt before any service starts."""
    from omegaconf import OmegaConf
    from ..config_utils import resolve_component_flags

    d = native_config()
    exp = d["experiment"]
    with CSV.open(encoding="utf-8-sig", newline="") as f:
        (text,) = [
            r["Description"] for r in csv.DictReader(f) if r["ID"] == origin["case_id"]
        ]
    require(sha(text.encode()) == origin["prompt_sha256"], "original text changed")
    exp.update(prompts=[text], csv_path=None, num_workers=1, scene_retry_attempts=0)
    exp["pipeline"].update(
        start_stage="floor_plan",
        stop_stage="manipuland",
        resume_from_path=None,
        parallel_rooms=False,
    )
    for section in (d, exp):
        s = section["scene_expert"]
        s.update(mode="harness_only", enabled=True)
        s.setdefault("components", {}).update(
            {
                k: {"enabled": v}
                for k, v in dict(
                    fast_memory_retrieval=False,
                    memory_writer=False,
                    slow_memory_capture=False,
                    structured_llm=True,
                    repair=False,
                ).items()
            }
        )
    for role in d["scene_expert"]["structured_llm"]["roles"].values():
        role["max_attempts"] = 1
    for stage in STAGES[1:]:
        agent = d[stage + "_agent"]
        manager = agent["asset_manager"]
        require(
            manager["general_asset_source"] == "hssd"
            and manager["hssd"]["retrieval_backend"] == "clip"
            and not manager["articulated"]["sources"]["partnet_mobility"]["enabled"],
            "unbound assets",
        )
        render = agent["rendering"]
        render.update(
            top_view_width=1536,
            top_view_height=1536,
            side_view_width=1536,
            side_view_height=1536,
            layout="top_plus_sides",
            side_view_count=1,
            taa_samples=4,
        )
        if "intermediate_profile" in render:
            render["intermediate_profile"]["enabled"] = False
    validate_config(d, path, origin)
    _render_check(d)
    require(
        not resolve_component_flags(d)["repair"]
        and digest(OmegaConf.to_container(OmegaConf.create(d), resolve=True))
        == digest(d),
        "configuration drift",
    )
    return d


def inventory() -> dict:
    """Pin actual runtime data, without copying assets into the release tree."""
    manifest = parse(ASSETS.read_bytes())["assets"]
    for name, expected in manifest.items():
        f = Path(name)
        require(f.stat().st_size == expected["bytes"], "asset size")
        with f.open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest() == expected["sha256"],
                "asset fingerprint",
            )
    hssd = Path(os.environ["SCENEEXPERT_HSSD_DATA_DIR"])
    require(
        (hssd / "hssd-models/objects").is_dir()
        and (hssd / "hssd_rendered_assets").is_dir()
        and os.environ["SCENEEXPERT_OPENCLIP_CHECKPOINT"] in manifest,
        "HSSD or CLIP",
    )
    return manifest


def prepare(campaign: str, journal: Path) -> dict:
    """Build technical material in an empty, reviewed release, with no actual grant."""
    from ..config_utils import resolve_component_flags

    require(
        campaign.isascii()
        and campaign.replace("_", "").isalnum()
        and len(campaign) <= 66
        and journal == journal.resolve()
        and journal.name == campaign
        and journal.is_dir()
        and not journal.is_relative_to(Path.cwd())
        and not any(journal.iterdir()),
        "journal isolation",
    )
    reg = prefix_registration((CONTROL / "a_blind_lock.json").read_bytes(), LOCK)
    require(digest(reg) == REG, "assignment changed")
    segments = limits(campaign)
    cfg = compose_x(journal / "X", reg["source"])
    rt = revision()
    require(
        rt["versions"]["openai-agents"] == "0.6.4"
        and rt["versions"]["openai"] == "2.44.0",
        "SDK versions",
    )
    return dict(
        approved=False,
        training=False,
        real_requests=0,
        mode="prefix_pair",
        arm="X",
        kind="b_x",
        registration=reg,
        campaign_id=campaign,
        ledger_root=str(journal),
        runtime=rt,
        resolved_config=cfg,
        flags=resolve_component_flags(cfg),
        effective_response_limits=role_limits(cfg, segments["X"].per_output),
        segments={k: s.model_dump() for k, s in segments.items()},
        ceilings={
            k: dict(
                requests=sum(s.roles.values()),
                input=sum(s.roles.values()) * s.per_input,
                output=sum(s.roles.values()) * s.per_output,
                cost=None,
            )
            for k, s in segments.items()
        },
        identity={
            "entry": sha((CONTROL / "entry.sh").read_bytes()),
            "manifest": sha((CONTROL / "source.sha256").read_bytes()),
            "registration": digest(reg),
            "lock": LOCK,
        },
        assets=inventory(),
        handoff_seconds=28800,
        internal_stop=STOP,
        latest_before_queue=TARGET_CLOSE - 30600 - 28800 - SAFETY,
        permissions_pending=sorted(EVIDENCE),
        outbound_review=dict(
            deployment=MODEL,
            role_limits=segments["X"].roles,
            text=[
                "original",
                "system",
                "developer",
                "tool schemas",
                "arguments",
                "returns",
                "history",
                "opaque reasoning state",
            ],
            images=POLICY,
            store=False,
            retention="private_audit",
            reuse="isolated_fast_only",
            training=False,
            export=False,
            blind=True,
        ),
        independent_inputs=Inputs.model_json_schema(),
        order_schema=Decision.model_json_schema(),
        approval_schema=Approval.model_json_schema(),
        allocation_fields="project owner job worker run arm status started job_end gpu restart".split(),
    )


def materialize(draft: dict, terms: Inputs, now: float) -> dict:
    """Derive only the plan. Reject unknown pricing, late start and repeated lineage."""
    refs = [
        terms.lineage.parent,
        terms.lineage.source,
        terms.lineage.family_shell,
        *terms.lineage.chain,
    ]
    require(
        terms.excluded
        and not set(refs).intersection(terms.excluded)
        and len(set(terms.lineage.chain)) == len(terms.lineage.chain),
        "lineage unresolved",
    )
    require(
        terms.returned_model.lower() not in {"deployment-version", "test", "mock"},
        "invalid model revision",
    )
    if isinstance(terms.prices, UsageMeter):
        require(
            terms.available.cost == terms.available.input + terms.available.output
            and terms.other_reservations.cost
            == terms.other_reservations.input + terms.other_reservations.output,
            "expected total token limits",
        )
    else:
        require(
            terms.prices.currency == "USD"
            and terms.available.cost <= 10000 * terms.prices.units_per_currency,
            "invalid billing scope",
        )
    plan = Campaign(
        **terms.model_dump(exclude={"excluded", "lineage"}),
        campaign_id=draft["campaign_id"],
        model=MODEL,
        segments=limits(draft["campaign_id"]),
        mode="prefix_pair",
        handoff_seconds=28800,
    )
    require(
        now + 30600 + plan.handoff_seconds + plan.queue_seconds + SAFETY
        < min(plan.end, TARGET_CLOSE)
        and plan.grant_end <= STOP,
        "late or unbounded campaign",
    )
    return dict(
        registration=draft["registration"],
        campaign=plan.model_dump(),
        kind="b_x",
        arm="X",
        runtime=draft["runtime"],
        resolved_config=draft["resolved_config"],
        bindings=dict(
            ledger_root=draft["ledger_root"],
            parent=EMPTY,
            seed=SEEDS["X"],
            render=POLICY,
            lineage=terms.lineage.model_dump(),
            excluded=terms.excluded,
        ),
    )


def validate_order(plan: dict, now: float) -> None:
    """Check independent order evidence before any worker or credentials are needed."""

    def verified(name: str, pin: str) -> bytes:
        path = CONTROL / name
        require(
            path.resolve() == Path.cwd() / path and path.is_file(), "unsafe evidence"
        )
        raw = path.read_bytes()
        require(sha(raw) == pin, "independent pin mismatch")
        return raw

    for name, key in (
        ("entry.sh", "PI_ENTRY_SHA"),
        ("source.sha256", "PI_SOURCE_SHA"),
        ("PLAN.json", "PI_PLAN_SHA"),
    ):
        raw = verified(name, os.environ[key])
        if key == "PI_PLAN_SHA":
            require(raw == encode(plan), "stale plan")
    campaign = Campaign.model_validate(plan["campaign"])
    require(
        campaign.project == os.environ["B_PROJECT"]
        and campaign.segments["X"].run == os.environ["RUN_ID"],
        "identity mismatch",
    )
    pin = os.environ["PI_ORDER_SHA"]
    order = check_order(
        verified("ORDER.json", pin), pin, plan["registration"], campaign, now
    )
    for key, value in order.pins.items():
        verified("evidence/" + key + ".json", value)


def main() -> None:
    """Prepare, assemble or check locally. Never create credentials or sign anything."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase", choices=("prepare", "assemble", "order", "check", "review")
    )
    parser.add_argument("campaign")
    parser.add_argument("journal", type=Path)
    args = parser.parse_args()
    from ..qwen4.restore_check import disconnect

    disconnect()
    if args.phase == "review":
        import asyncio
        from .source_window import replay_cold

        raw = (CONTROL / "PLAN.json").read_bytes()
        require(sha(raw) == os.environ["PI_PLAN_SHA"], "unbound review plan")
        plan = parse(raw)
        require(
            plan["runtime"] == revision()
            and plan["campaign"]["campaign_id"] == args.campaign
            and plan["campaign"]["segments"]["X"]["run"] == os.environ["RUN_ID"],
            "review drift",
        )
        pin = asyncio.run(
            replay_cold(
                plan,
                args.journal,
                Path.cwd().parent / ("audit_" + os.environ["RUN_ID"]),
            )
        )
        LOGGER.warning("X private replay record %s", pin)
        return
    draft = prepare(args.campaign, args.journal)
    path = CONTROL / "technical.json"
    if args.phase == "prepare":
        pin = store(path, encode(draft))
    else:
        require(
            path.resolve() == Path.cwd() / path and path.read_bytes() == encode(draft),
            "technical draft changed",
        )
        raw = (CONTROL / "TERMS.json").read_bytes()
        require(sha(raw) == os.environ["PI_TERMS_SHA"], "terms")
        terms = Inputs.model_validate(parse(raw))
        plan = materialize(draft, terms, time.time())
        dest = CONTROL / "PLAN.json"
        if args.phase == "assemble":
            pin = store(dest, encode(plan))
            LOGGER.warning(
                "Campaign fingerprint for independent review %s",
                digest(plan["campaign"]),
            )
        else:
            validate_order(plan, time.time())
            pin = sha(encode(plan))
            if args.phase == "check":
                check_release(
                    Path.cwd(), "b_x", os.environ["RUN_ID"], os.environ, time.time()
                )
    LOGGER.warning("X %s verified %s", args.phase, pin)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        LOGGER.error("X technical gate stopped (%s)", type(exc).__name__)
        raise SystemExit(2) from None
