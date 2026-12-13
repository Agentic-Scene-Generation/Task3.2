"""Offline engineering parents. Their descendants stay outside research splits."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from typing import Literal
import re

from pydantic import BaseModel, ConfigDict, Field

from .demonstration_solver import Contract


def digest(value: object) -> str:
    """Hash a canonical JSON value, rejecting non-finite coordinates."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


class Asset(BaseModel):
    """Procedural solid dimensions and floor pose, in centimetres and degrees."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    kind: Literal["cart", "rack", "bench", "press"]
    x: int
    y: int
    width: int = Field(gt=0)
    depth: int = Field(gt=0)
    height: int = Field(gt=0)
    yaw: Literal[0, 90] = 0
    description: str
    source: Literal["sceneexpert.procedural.v1"] = "sceneexpert.procedural.v1"
    license: Literal["internal-only"] = "internal-only"


class State(BaseModel):
    """Construction metadata is isolated from the student prompt."""

    model_config = ConfigDict(extra="forbid", strict=True)
    family: str
    contract: Contract
    parent_sha: str
    intervention_id: str
    objects: dict[str, Asset]
    observed: bool
    origin: Literal["engineering_control", "authored_synthetic"]
    split: Literal["control", "train", "dev"]
    namespace: str
    support: str
    blocked_reason: Literal["no_candidate", "unobservable"] | None = Field(
        default=None, exclude_if=lambda x: x is None
    )

    @property
    def layout_sha(self) -> str:
        """Bind a role-independent geometric key, invariant to names and order."""
        return digest(
            [
                self.contract.room,
                sorted(
                    (a.x, a.y, a.width, a.depth, a.height, a.yaw)
                    for a in self.objects.values()
                ),
            ]
        )


def controls() -> list[State]:
    """Two workflow fixtures, each with a known good parent and four children."""
    states = []
    for printing in (False, True):
        family = "print_transfer" if printing else "props_intake"
        station = "press" if printing else "bench"
        cargo = "paper_trolley" if printing else "intake_cart"
        task = Contract(
            task=(
                "Position the paper trolley between a press and its drying rack. "
                "Keep the platen's test block supported."
                if printing
                else "Dock the intake cart at either inventory bench. Keep the sample supported."
            ),
            axis="y" if printing else "x",
            track=40 if printing else 0,
            room=(-500, 500, -400, 400),
            target=cargo,
            stations=("station_A", "station_B"),
            opposite=("drying_0", "drying_1") if printing else None,
            radius=18 if printing else 24,
            aisle=(-70, 70),
            door=(-500, -380, -60, 60) if printing else (-60, 60, -400, -270),
            gap=8,
            margin=5,
            centred_upright=True,
            unloaded=True,
            continuous=False,
        )

        def asset(
            kind: str, u: int, v: int, w: int = 74, d: int = 64, h: int = 90
        ) -> Asset:
            x, y = (v, u) if printing else (u, v)
            return Asset(
                kind=kind,
                x=x,
                y=y,
                width=w,
                depth=d,
                height=h,
                yaw=90 if printing else 0,
                description=cargo if kind == "cart" else kind,
            )

        left, right = (-205, 180) if printing else (-180, 235)
        fixed = dict(
            station_A=asset(station, left, task.track + 120, 112, 78),
            station_B=asset(station, right, task.track + 120, 112, 78),
        )
        if printing:
            for side, u in enumerate((left, right)):
                fixed[f"drying_{side}"] = asset("rack", u, -90, 120, 60, 168)
            for i, u in enumerate((-320, -200, -105, 115, 210, 320)):
                fixed[f"storage_{i}"] = asset("rack", u, -295, 68, 70, 160)
        else:
            for i, u in enumerate((-405, -285, -165, 145, 265, 385)):
                fixed[f"storage_{i}"] = asset("rack", u, -210, 86, 68, 180)
            for i, u in enumerate((-325, -145, 145, 325)):
                fixed[f"packing_{i}"] = asset("bench", u, 288, 114, 70)

        def layout(u: int, a: int, b: int) -> dict[str, Asset]:
            return dict(
                fixed,
                unit_7=asset("cart", u, task.track, 60, 48, 82),
                bin_1=asset("rack", a, task.track, 74, 60, 135),
                bin_2=asset("rack", b, task.track, 74, 60, 135),
            )

        parent = layout(left, right, 350)
        for intervention, objects in [
            ("first", layout(0, right, 350)),
            ("second", layout(0, left, 350)),
            ("compliant", parent),
            ("blocked", layout(0, left, right)),
        ]:
            states.append(
                State(
                    family=family,
                    contract=task,
                    objects=objects,
                    observed=printing,
                    parent_sha=digest({k: v.model_dump() for k, v in parent.items()}),
                    intervention_id=intervention,
                    support="station_A",
                    origin="engineering_control",
                    namespace="sceneexpert.control.v1",
                    split="control",
                )
            )
    return states


def validate_sources(states: list[State], reviewed: dict, protected: set[str]) -> None:
    """Check a separately pinned source review before any authored replay."""
    owners = {}
    layouts = set()
    parents = {}
    if not states or not protected:
        raise ValueError("missing sources or protection inventory")
    for state in states:
        ref = digest(state.model_dump())
        source = reviewed[ref]
        if (
            state.split not in {"train", "dev"}
            or state.origin != "authored_synthetic"
            or state.namespace != "sceneexpert.authored.v1"
            or source["approved"] is not True
            or source["original"] is not True
            or source["complex"] is not True
            or not re.fullmatch("[a-f0-9]{64}", state.parent_sha)
            or not re.fullmatch("[a-zA-Z0-9_]+", state.family)
            or any(not re.fullmatch("[a-zA-Z0-9_]+", k) for k in state.objects)
            or len(state.objects) < 3
            or state.support not in state.objects
            or not state.contract.centred_upright
            or not state.contract.unloaded
            or state.contract.transfer is None
            or state.contract.continuous
            or (state.intervention_id == "blocked")
            != (state.blocked_reason is not None)
            or not isinstance(source["ancestors"], list)
            or not source["ancestors"]
            or state.layout_sha in layouts
        ):
            raise ValueError("unapproved or duplicate source")
        layouts.add(state.layout_sha)
        group = parents.setdefault(state.parent_sha, {})
        if state.intervention_id in group:
            raise ValueError("duplicate intervention")
        group[state.intervention_id] = state
        for key in (
            state.family,
            state.parent_sha,
            state.layout_sha,
            *source["ancestors"],
        ):
            if (
                not isinstance(key, str)
                or not key.strip()
                or key in protected
                or owners.setdefault(key, (state.split, state.family))
                != (state.split, state.family)
            ):
                raise ValueError(
                    "protected or shared ancestry across splits or families"
                )
    if set(reviewed) != {digest(x.model_dump()) for x in states}:
        raise ValueError("incomplete source roster")
    for parent, group in parents.items():
        if set(group) != {"first", "second", "compliant", "blocked"}:
            raise ValueError("incomplete intervention set")
        base = group["compliant"]
        roles = set(base.contract.stations + (base.contract.opposite or ()))
        targets = [
            k for k, v in base.objects.items() if v.description == base.contract.target
        ]
        if (
            len(targets) != 1
            or not roles <= base.objects.keys()
            or targets[0] in roles | {base.support}
            or not targets[0].isidentifier()
        ):
            raise ValueError("ambiguous, fixed or loaded target")
        fixed = (*base.contract.stations, targets[0])
        if any(group["first"].objects[k] != group["second"].objects[k] for k in fixed):
            raise ValueError("diagnostic pair changed its reference or target")
        if digest({k: v.model_dump() for k, v in base.objects.items()}) != parent:
            raise ValueError("parent is not the compliant layout")
        for child in group.values():
            if (
                child.family != base.family
                or child.observed != base.observed
                or child.contract != base.contract
                or child.support != base.support
                or set(child.objects) != set(base.objects)
                or any(
                    a.model_dump(exclude={"x", "y"})
                    != base.objects[k].model_dump(exclude={"x", "y"})
                    for k, a in child.objects.items()
                )
            ):
                raise ValueError("unpaired intervention")


def validate_controls(ledger: list[dict]) -> None:
    """Apply one outcome policy in audit and admission, including development."""
    groups = defaultdict(dict)
    for r in ledger:
        key = r["intervention_id"]
        group = groups[r["parent_sha"]]
        if key in group or r["outcome"] not in {
            "verified_move",
            "keep",
            "unobservable",
            "no_candidate",
            "no_improvement",
            "out_of_domain",
        }:
            raise ValueError("quarantined batch")
        if r["eligible"] and (
            r["split"] != "train"
            or r["outcome"] != "verified_move"
            or key not in {"first", "second"}
        ):
            raise ValueError("ineligible allocation")
        group[key] = r
    for group in groups.values():
        if (
            set(group) != {"first", "second", "compliant", "blocked"}
            or len(
                {
                    (r["family"], r["split"], r["observed"], r["relation"])
                    for r in group.values()
                }
            )
            != 1
        ):
            raise ValueError("broken control group")
        blocked = group["blocked"]
        reason = blocked.get("blocked_reason")
        if (
            group["compliant"]["outcome"] != "keep"
            or reason not in {"no_candidate", "unobservable"}
            or blocked["outcome"] != reason
        ):
            raise ValueError("control failure")


def comparison_panel(ledger: list[dict]) -> list[dict]:
    """Freeze 16 edit opportunities from allocation order alone, before replay."""
    groups = defaultdict(dict)
    families = {}
    seen = set()
    for item in ledger:
        parent, family, split = item["parent_sha"], item["family"], item["split"]
        kind = item["intervention_id"]
        if (
            split not in {"train", "dev"}
            or type(item["observed"]) is not bool
            or families.setdefault(family, split) != split
            or kind in groups[parent]
            or item["decision_id"] in seen
        ):
            raise ValueError("duplicate or split-crossing allocation")
        groups[parent][kind] = item
        seen.add(item["decision_id"])
    for group in groups.values():
        if (
            set(group) != {"first", "second", "compliant", "blocked"}
            or len({(x["family"], x["observed"], x["split"]) for x in group.values()})
            != 1
        ):
            raise ValueError("inconsistent parent allocation")
    parents = [group["first"] for group in groups.values()]
    for split, count in (("train", 6), ("dev", 2)):
        cohort = [r for r in parents if r["split"] == split]
        if sorted(Counter(r["family"] for r in cohort).values()) != [2] * count or any(
            {r["observed"] for r in cohort if r["family"] == f} != {False, True}
            for f in {r["family"] for r in cohort}
        ):
            raise ValueError("incomplete or imbalanced family panel")

    # Alternate the side across parents within each observation condition.
    # The second pass takes two complementary edits per condition.
    primary, extra = [], []
    for observed in (False, True):
        cohort = [
            r for r in parents if r["split"] == "train" and r["observed"] == observed
        ]
        for i, row in enumerate(cohort):
            group = groups[row["parent_sha"]]
            pair = [group["first"], group["second"]]
            primary.append(pair[i % 2])
            if i < 2:
                extra.append(pair[1 - i % 2])
    return [
        dict(id=r["decision_id"], parent=r["parent_sha"], family=r["family"])
        for r in primary + extra
    ]
