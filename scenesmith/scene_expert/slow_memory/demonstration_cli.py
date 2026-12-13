"""Offline build, SDK replay, audit, encode and lightweight evidence packaging."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import logging
import tarfile
import time
from pathlib import Path

from scenesmith.scene_expert.prospective_sources import verified_bytes
from .demonstration_sources import (
    State,
    controls,
    digest,
    validate_sources,
    comparison_panel,
)
from .demonstration_replay import replay, render
from .demonstration_export import audit, media, student_turns
from .repair_policy import model_for

LOG = logging.getLogger(__name__)
PROCESSOR = "b1113d65f77a25083588978eb8f7420e7a17c1bf43e53912b8d35700c52cc291"
BASE = "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"


def save(path: Path, value: object) -> None:
    """Exclusive receipt. A partial file never verifies against its seal."""
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode()
    with path.open("xb") as f:
        f.write(raw)


def inventory() -> dict:
    """Pin execution modules, public tool and rendering dependencies without Git."""
    paths = list(Path(__file__).parent.glob("demonstration_*.py"))
    paths.extend(
        Path(n)
        for n in (
            "scenesmith/agent_utils/room.py",
            "scenesmith/furniture_agents/tools/scene_tools.py",
            "scenesmith/furniture_agents/tools/furniture_tools.py",
            "scenesmith/furniture_agents/tools/response_dataclasses.py",
            "scripts/train_sceneexpert_repair_sft.py",
            "scripts/train_sceneexpert_dpo.py",
            "scripts/render_critic_final_views.py",
            "scenesmith/scene_expert/native_completion.py",
            "scenesmith/scene_expert/slow_memory/repair_policy.py",
            "scenesmith/scene_expert/choice_fork.py",
            "scenesmith/scene_expert/prospective_sources.py",
            "configurations/config.yaml",
            "configurations/experiment/scene_rsi_community.yaml",
        )
    )
    return {
        str(p.resolve().relative_to(Path.cwd())): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in paths
    }


def roster(plan: dict) -> list[State]:
    """Replay exactly the approved source order, or the built-in control set."""
    if plan["source"] is None:
        return controls()
    source = plan["source"]
    if not source["protected"]:
        raise ValueError("missing protection inventory")
    states = [State.model_validate_json(json.dumps(x)) for x in source["states"]]
    forbidden = set(source["protected"])
    forbidden.update(s.layout_sha for s in controls())
    forbidden.update(s.parent_sha for s in controls())
    validate_sources(states, source["reviewed"], forbidden)
    return states


def panel_for(states: list[State]) -> list[dict]:
    """Smaller engineering previews have no research panel or training entitlement."""
    if len(states) != 64:
        return []
    return comparison_panel(
        [
            dict(
                parent_sha=s.parent_sha,
                family=s.family,
                split=s.split,
                observed=s.observed,
                intervention_id=s.intervention_id,
                decision_id=digest(s.model_dump()),
            )
            for s in states
        ]
    )


def run_replay(root: Path, states: list[State], plan: dict) -> None:
    """Each failed state stays on the roster and leaves its own failure receipt."""
    from hydra import initialize_config_dir, compose

    with initialize_config_dir(
        version_base=None, config_dir=str(Path.cwd() / "configurations")
    ):
        cfg = compose(
            config_name="config", overrides=["experiment=scene_rsi_community"]
        ).furniture_agent
    from omegaconf import OmegaConf

    save(
        root / "config.json",
        dict(
            experiment="scene_rsi_community",
            component="furniture_agent",
            config_sha=digest(OmegaConf.to_yaml(cfg, resolve=False)),
            engine="eevee",
            resolution=1536,
            samples=4,
        ),
    )
    failures = []
    seals = []
    for idx, state in enumerate(states):
        start = time.monotonic()
        directory = root / str(idx)
        directory.mkdir()
        try:
            row = asyncio.run(replay(state, directory, cfg))
            render(state, row, directory)
            row["views"], _ = media(directory)
            if state.contract.transfer:
                render(state, row, directory, post=True)
                row["post_views"], _ = media(directory, post=True)
            row["seconds"] = time.monotonic() - start
            save(directory / "row.json", row)
            seals.append(digest(row))
        except Exception as exc:
            LOG.exception("Failed state %d", idx)
            save(
                directory / "failure.json",
                dict(reason=str(exc), seconds=time.monotonic() - start),
            )
            failures.append(idx)
            seals.append(None)
    save(
        root / "seal.json",
        dict(plan_sha=digest(plan), branches=seals, failures=failures),
    )
    if failures:
        raise RuntimeError(f"incomplete replay {failures}")


def pack(root: Path) -> None:
    """Preserve relative hierarchy and verify the archive against per-file digests."""
    manifest = []
    total = 0
    prefix = root.relative_to(Path.cwd())
    with tarfile.open(root / "review.tar.gz", "x:gz") as archive:
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.name == "review.tar.gz":
                continue
            if p.is_symlink() or not p.resolve().is_relative_to(root):
                raise ValueError("external evidence")
            name = (prefix / p.relative_to(root)).as_posix()
            size = p.stat().st_size
            allowed = (
                p.suffix in {".json", ".png", ".log", ".xml"}
                and p.name != "approved.json"
            )
            reason = (
                "excluded"
                if not allowed
                else "size" if size > 16 * 2**20 or total + size > 96 * 2**20 else ""
            )
            with p.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            manifest.append(
                dict(
                    path=name, sha256=sha, bytes=size, omission=reason, truncated=False
                )
            )
            if not reason:
                archive.add(p, arcname=name, recursive=False)
                total += size
        raw = json.dumps(manifest, indent=2).encode()
        entry = tarfile.TarInfo((prefix / "manifest.json").as_posix())
        entry.size = len(raw)
        archive.addfile(entry, io.BytesIO(raw))
    with tarfile.open(root / "review.tar.gz", "r:gz") as archive:
        for item in json.load(archive.extractfile(entry.name)):
            if (
                not item["omission"]
                and hashlib.file_digest(
                    archive.extractfile(item["path"]), "sha256"
                ).hexdigest()
                != item["sha256"]
            ):
                raise ValueError("archive verification failed")


def main() -> None:
    """Default to engineering controls. All authorizations are externally pinned."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["build", "replay", "audit", "encode", "pack"]
    )
    parser.add_argument("root", type=Path)
    for key in ("policy", "source", "review"):
        parser.add_argument("--" + key, type=Path)
        parser.add_argument("--" + key + "-sha256")
    parser.add_argument("--processor", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    root = args.root.resolve()

    def bound(name: str) -> dict:
        return json.loads(
            verified_bytes(getattr(args, name), getattr(args, name + "_sha256"))
        )

    if args.command == "pack":
        pack(root)
        return
    if args.command == "build":
        policy = bound("policy")
        alias = model_for(policy, "furniture", "designer", "request_design_change")
        if (
            alias != "unsloth/Qwen3.8-27B-GGUF"
            or policy["condition"] != "base"
            or policy["processor_sha256"] != PROCESSOR
            or policy["base_sha256"] != BASE
        ):
            raise ValueError("unrecognized student")
        plan = dict(
            source=bound("source") if args.source else None,
            policy=policy,
            files=inventory(),
        )
        states = roster(plan)
        plan["allocations"] = [digest(s.model_dump()) for s in states]
        plan["panel"] = panel_for(states)
        root.mkdir(parents=True)
        save(root / "plan.json", plan)
        save(root / "states.json", [s.model_dump() for s in states])
        return
    plan = json.loads((root / "plan.json").read_bytes())
    states = roster(plan)
    if plan["source"] is not None and (
        not args.source or bound("source") != plan["source"]
    ):
        raise ValueError("independent source review required")
    if (
        plan["panel"] != panel_for(states)
        or plan["files"] != inventory()
        or plan["allocations"] != [digest(s.model_dump()) for s in states]
    ):
        raise ValueError("source or allocation drift")
    if args.command == "replay":
        if any((root / str(i)).exists() for i in range(len(states))):
            raise FileExistsError("replay requires fresh branches")
        run_replay(root, states, plan)
        return
    seal = json.loads((root / "seal.json").read_bytes())
    if seal["plan_sha"] != digest(plan):
        raise ValueError("plan differs from replay")
    review = bound("review") if args.review else None
    if review and (
        review["seal_sha"] != digest(seal)
        or review["purpose"] != "local_warmup"
        or not plan["source"]
    ):
        raise ValueError("wrong review or engineering input")
    result = audit(states, root, plan["policy"], review)
    result["panel"] = plan["panel"]
    if (
        len(result["ledger"]) != len(seal["branches"])
        or [e.get("branch_sha") for e in result["ledger"]] != seal["branches"]
    ):
        save(
            root / "quarantine.json",
            dict(ledger=result["ledger"], reason="branch mismatch"),
        )
        raise ValueError("changed branch or missing original")
    if (
        result.get("quarantine")
        or seal["failures"]
        or any(
            e["outcome"] in {"incomplete", "inconsistent", "unsafe"}
            for e in result["ledger"]
        )
    ):
        save(
            root / "quarantine.json",
            dict(
                ledger=result["ledger"],
                reason=result.get("quarantine", "invalid evidence"),
            ),
        )
        raise ValueError("quarantine incomplete or unsafe evidence")
    if review and set(review["accepted"]) != {
        r["review_key"] for r in result["trajectories"]
    }:
        raise ValueError("unmatched accepted review item")
    verify_pairs(result, root)
    if args.command == "audit":
        if not plan["source"]:
            verify_controls(result, root)
        save(root / ("approved.json" if review else "audit.json"), result)
        return
    from .demonstration_fit import check_encoding

    turns = []
    for i, entry in enumerate(result["ledger"]):
        if entry["outcome"] == "verified_move" and (
            entry["eligible"] or not plan["source"]
        ):
            folder = root / str(i)
            row = json.loads((folder / "row.json").read_bytes())
            views, images = media(folder)
            if digest(row) != entry["branch_sha"] or digest(views) != digest(
                row["views"]
            ):
                raise ValueError("evidence changed before encoding")
            turns.extend(student_turns(states[i], row, images))
    save(root / "encoding.json", check_encoding(args.processor, PROCESSOR, turns))


def verify_controls(result: dict, root: Path) -> None:
    """Require opposing edits within each pair and an invariant hidden prefix."""
    if result["trajectories"] or len(result["ledger"]) != 8:
        raise ValueError("control contamination or missing allocation")
    for offset in (0, 4):
        a, b, good, blocked = result["ledger"][offset : offset + 4]
        if [x["outcome"] for x in [a, b, good, blocked]] != [
            "verified_move",
            "verified_move",
            "keep",
            "no_candidate",
        ]:
            raise ValueError("control outcomes changed")


def verify_pairs(result: dict, root: Path) -> None:
    """Reject a claimed contrast when a single blind endpoint would work on both."""
    pairs = {}
    for i, row in enumerate(result["ledger"]):
        if row["intervention_id"] in ("first", "second"):
            pairs.setdefault(row["parent_sha"], {})[row["intervention_id"]] = (i, row)
    for group in pairs.values():
        (i, a), (j, b) = group["first"], group["second"]
        if (
            (a["eligible"] or b["eligible"])
            and a.get("origin") == "authored_synthetic"
            and not all(
                e.get("shortcut", {}).get("distinguishes") is True for e in (a, b)
            )
        ):
            raise ValueError("non-discriminating diagnostic pair")
        if not (a["outcome"] == b["outcome"] == "verified_move"):
            # A failed mate counts against coverage. Never use it as evidence
            # that the student had to query before choosing an endpoint.
            if not a["observed"] and (a["eligible"] or b["eligible"]):
                raise ValueError("unverified hidden alternative")
            continue
        first_equal = a["visible_prefix_sha"][0] == b["visible_prefix_sha"][0]
        if (
            first_equal == a["observed"]
            or a["visible_prefix_sha"][-1] == b["visible_prefix_sha"][-1]
        ):
            raise ValueError("wrong information at supervised turn")
        intervals = []
        for idx, entry in ((i, a), (j, b)):
            row = json.loads((root / str(idx) / "row.json").read_bytes())
            if digest(row) != entry["branch_sha"] or not row["action"]["intervals"]:
                raise ValueError("missing or changed pair evidence")
            intervals.append(row["action"]["intervals"])
        left, right = intervals
        if any(max(x, z) <= min(y, w) for x, y in left for z, w in right):
            raise ValueError("opposing intervention did not separate actions")


if __name__ == "__main__":
    main()
