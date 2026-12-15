"""Read-only B diagnostics for a reviewed, frozen public floor projection.

No action issuance or retrieval. Two floor roles require a verified static
packing before area ranking. No geometric proxy measures delivery.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict
from shapely.affinity import translate
from shapely.geometry import MultiPoint, Polygon

from .attribution import (
    Choices,
    Decision,
    Delivery,
    Name,
    Observation,
    Pin,
    Registration,
    daily,
    text_only,
)
from .packing import two_centres
from .responses_wire import digest, require

__all__ = [
    "Delivery",
    "Observation",
    "Panel",
    "PendingSpace",
    "Screening",
    "Transfer",
    "compare_space",
    "daily",
    "freeze_decision",
]

Point = tuple[float, float]
Ring = tuple[Point, ...]


class PendingSpace(BaseModel):
    """Public placement domain before subtracting the moving body's footprint.

    Centres must already respect fixed obstacles, openings, support, required
    paths and the pending relation. Offsets include the public size envelope
    and clearance. A carrier frame is valid only for a co-translating surface
    certified independent of external constraints over the entire pool.
    """

    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )
    frame: Literal["floor", "carrier", "fixed_surface"]
    centres: Ring | None
    offsets: Ring | None
    orientation_known: bool | None = True


class Screening(BaseModel):
    """External review input for diagnostics only. Never an execution ticket."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    pre: str
    frozen: str
    # Exactly those candidates passing identity, support, connectivity,
    # opening, prior-duty and target checks. Absence is not approval.
    safe_ids: frozenset[str]
    unloaded: bool | None
    domains_complete: bool
    domains: tuple[PendingSpace, ...]
    # Closed, static, pre-inflated footprints by contract. Set None if the
    # contact rule is unknown. Coupled path/support constraints need replay.
    contact: Literal["closed", "strict"] | None = "closed"
    independent_domains: bool | None = True


def _convex(points: Ring) -> Polygon:
    p = Polygon(points)
    require(
        p.is_valid and p.area > 0 and math.isfinite(p.area) and p.equals(p.convex_hull),
        "uncertified convex body",
    )
    return p


def _area(domain: PendingSpace, moving: Polygon) -> float | None:
    if domain.centres is None or domain.offsets is None:
        return None
    allowed = Polygon(domain.centres)
    require(
        allowed.is_valid and allowed.area > 0 and math.isfinite(allowed.area),
        "invalid centre region",
    )
    offset = _convex(domain.offsets)
    if domain.frame != "floor":
        return allowed.area
    # A centre c collides iff c belongs to moving + (-offset).
    # For two convex polygons, the hull of all vertex differences is exact.
    forbidden = MultiPoint(
        [
            (x - u, y - v)
            for x, y in moving.exterior.coords
            for u, v in offset.exterior.coords
        ]
    ).convex_hull
    area = allowed.difference(forbidden).area
    require(math.isfinite(area) and area >= 0, "invalid residual area")
    return area


def _shape(candidate: dict) -> Polygon:
    return _convex(candidate["footprint"])


def compare_space(view: dict, snap: dict, review: Screening) -> dict:
    """Compare only approved alternatives in a geometry.project result.

    Freezes a public P proposal and a counterproposal for *diagnosis*. No
    scores or decisions from a subsequent rollout are accepted. The weaker
    reference is the first eligible action in the original geometric order.
    """
    pool = view["choices"]
    require(
        view["pre"] == review.pre == digest(snap)
        and digest(pool) == review.frozen == (view["frozen"] if pool else digest({})),
        "stale public pool",
    )
    body = snap["objects"][view["original"]["object_id"]]
    before = _shape(body)
    ids = set()
    actions = []
    positions = set()
    for candidate in pool.values():
        cid = candidate["id"]
        args = candidate["args"]
        xy = args["x"], args["y"]
        require(
            cid
            == digest(
                [
                    view["pre"],
                    view["constraints"],
                    {k: v for k, v in candidate.items() if k != "id"},
                ]
            )
            and cid not in ids
            and xy not in positions
            and args["object_id"] == view["original"]["object_id"]
            and args["yaw"] is None
            and math.isfinite(candidate["travel"])
            and candidate["travel"] >= 0,
            "invalid or duplicate proposal",
        )
        x, y = body["origin"][:2]
        dx, dy = args["x"] - x, args["y"] - y
        require(
            _shape(candidate).equals_exact(translate(before, dx, dy), 1e-8)
            and abs(math.hypot(dx, dy) - candidate["travel"]) <= 1e-8,
            "proposal does not match public translation",
        )
        ids.add(cid)
        positions.add(xy)
        if cid in review.safe_ids:
            actions.append(candidate)
    require(review.safe_ids <= ids, "foreign safety record")
    result = {
        "program": None,
        "proposal": None,
        "diagnostic_alternative": None,
        "pre": review.pre,
        "frozen": review.frozen,
        "screen": digest(
            review.model_dump(mode="json") | {"safe_ids": sorted(review.safe_ids)}
        ),
        "residuals": {},
        "status": "no_safe_action",
        "screened_count": 0,
        "safe_count": 0,
        "eligible_ids": [],
        "contact": review.contact,
    }
    if not pool:
        return result
    if (
        review.unloaded is not True
        or body["immutable"] is not False
        or view["rules"]["locked"]
        or view["rules"]["blocked"]
        or view.get("missing")
    ):
        result["status"] = "protected_or_unknown"
        return result
    if not actions:
        return result
    # Mirror geometry.project's travel and change-in-lateral-offset tie break
    # via the original projection order. A JSON dictionary may be reordered.
    labels = {
        row["id"]: (0 if k == "projection" else int(k.removeprefix("alternative_")))
        for k, row in pool.items()
    }
    require(set(labels.values()) == set(range(len(pool))), "unbound projection order")
    actions.sort(key=lambda c: (round(c["travel"], 12), labels[c["id"]]))
    domains = review.domains
    primary = actions[0]["id"]
    result.update(program=primary, proposal=primary, screened_count=len(actions))
    if not review.domains_complete:
        result.update(status="unknown_domain", proposal=None)
        return result
    if (
        review.independent_domains is not True
        or review.contact is None
        or any(d.orientation_known is not True for d in domains)
        or len(domains) > 2
        or (len(domains) == 2 and any(d.frame != "floor" for d in domains))
    ):
        result.update(status="unknown_joint_constraints", proposal=None)
        return result
    prior = [_area(d, before) for d in domains]
    result["before_m2"] = prior
    if any(area is None for area in prior):
        result["status"] = "unknown_or_zero_denominator"
        if len(domains) > 1:
            result["proposal"] = None
        return result
    zero = any(area <= 0 for area in prior)
    if zero and len(domains) == 1:
        result["status"] = "unknown_or_zero_denominator"
        return result
    for candidate in actions:
        shape = _shape(candidate)
        after = [_area(d, shape) for d in domains]
        ratios = None if zero else [a / b for a, b in zip(after, prior, strict=True)]
        if len(domains) == 2:
            d1, d2 = domains
            joint = two_centres(
                shape,
                (Polygon(d1.centres), Polygon(d2.centres)),
                (_convex(d1.offsets), _convex(d2.offsets)),
                strict=review.contact == "strict",
            )
        else:
            # A zero area alone cannot disprove a boundary placement.
            joint = {
                "possible": True if all(after) else None,
                "reason": "single_area" if after else "no_pending_role",
            }
        cid = candidate["id"]
        result["residuals"][cid] = {
            "after_m2": after,
            "ratios": ratios,
            "minimum": min(ratios, default=1.0) if ratios is not None else None,
            "joint": joint,
        }
        if joint["possible"] is True:
            result["eligible_ids"].append(cid)
    eligible = result["eligible_ids"]
    result["safe_count"] = len(eligible)
    if not eligible:
        result.update(
            proposal=None,
            status="no_joint_placement" if len(domains) == 2 else "unknown_placement",
        )
        return result
    if zero:
        result.update(proposal=eligible[0], status="unknown_or_zero_denominator")
        return result
    chosen = max(
        eligible, key=lambda cid: round(result["residuals"][cid]["minimum"], 12)
    )
    result.update(
        proposal=chosen,
        status=(
            "single_safe_action"
            if len(eligible) == 1
            else ("public_proxy" if prior else "no_pending_domain")
        ),
        diagnostic_alternative=next((cid for cid in eligible if cid != chosen), None),
    )
    return result


class Transfer(BaseModel):
    """Externally paired history mapped to the receiver's public action digests.

    Each bool refers only to a donor's adjudicated target with intact protection.
    Admission, compatibility and the action mapping require independent review.
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    source: tuple[Name, Name, Pin]
    group: Pin
    purpose: Pin
    evidence: Pin
    outcomes: tuple[tuple[Pin, bool], ...]


class Panel(BaseModel):
    """Public purpose, simple lookup answer and complete reviewed donor set."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    purpose: Pin
    lookup: Pin | None
    pairs: tuple[Transfer, ...]

    def binding(self, registration: Registration, screen: str) -> str:
        """The external pre-action pin must cover the mapped table and all pairs."""
        return digest([registration.model_dump(), screen, self.model_dump()])


def _from_pairs(
    actions: tuple[str, ...], p: str, pairs: tuple[Transfer, ...], purpose: str | None
) -> str:
    """Conservative common-support rule of blind.compare on binary deliveries."""
    rows = [dict(pair.outcomes) for pair in pairs if pair.purpose == purpose]
    if not rows or any(p not in row for row in rows):
        return p
    # A minimum within families followed by a minimum across them is the
    # minimum over all records. Repetition can never outweigh one loss.
    winners = [
        a for a in actions if all(a in row and row[a] and not row[p] for row in rows)
    ]
    return winners[0] if len(winners) == 1 else p


def freeze_decision(
    registration: Registration,
    view: dict,
    snap: dict,
    review: Screening,
    *,
    panel: Panel | None = None,
    approved_panel: str | None = None,
) -> Decision:
    """Compute six read-only suggestions together, without any receiver outcome.

    No transfer means all history variants fall back to enhanced P. A
    missing shuffled contrast cannot establish attribution. No issuance.
    """
    require(
        type(registration) is Registration
        and not text_only(registration.source)
        and registration.pre == review.pre
        and registration.pool == review.frozen,
        "unavailable or unrelated public input",
    )
    report = compare_space(view, snap, review)
    candidates = {c["id"]: c for c in view["choices"].values()}
    actions = {}
    for cid in report["eligible_ids"]:
        c = candidates[cid]
        kind = "hold" if c["travel"] == 0 else "move"
        require(c["action"] == kind, "wrong native action kind")
        actions[cid] = digest(
            ["hold" if kind == "hold" else "move_furniture_tool", c["args"]]
        )
    safe = tuple(actions.values())
    require(len(set(safe)) == len(safe), "nonunique native action")
    if panel is None:
        require(approved_panel is None, "missing panel")
    else:
        require(
            approved_panel == panel.binding(registration, report["screen"]),
            "unverified transfer panel",
        )
        require(
            len({pair.evidence for pair in panel.pairs}) == len(panel.pairs),
            "duplicate donor evidence",
        )
        for pair in panel.pairs:
            require(
                pair.group != registration.group
                and pair.source[:2] != registration.source[:2]
                and not text_only(pair.source),
                "nonindependent source",
            )
            support = dict(pair.outcomes)
            require(
                2 <= len(support) == len(pair.outcomes) and support.keys() <= set(safe),
                "unmapped or incomplete pair",
            )
    choices = None
    if safe:
        p = actions[report["proposal"]]
        lookup = matched = shuffled = p
        if panel:
            if panel.lookup in safe:
                lookup = panel.lookup
            matched = _from_pairs(safe, p, panel.pairs, panel.purpose)
            keys = sorted({pair.purpose for pair in panel.pairs})
            if len(keys) > 1 and panel.purpose in keys:
                other = keys[(keys.index(panel.purpose) + 1) % len(keys)]
                shuffled = _from_pairs(safe, p, panel.pairs, other)
        choices = Choices(
            p0=safe[0], p=p, lookup=lookup, m=matched, removed=p, shuffled=shuffled
        )
    return Decision(
        **registration.model_dump(),
        safe_actions=safe,
        choices=choices,
        selection=digest([report, approved_panel]),
    )
