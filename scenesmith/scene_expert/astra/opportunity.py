"""Read-only B diagnostics for a reviewed, frozen public floor projection.

No action issuance or retrieval. A ratio measures one role's feasible centre
area at fixed orientation. It is neither a joint packing nor a delivery score.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from shapely.affinity import translate
from shapely.geometry import MultiPoint, Polygon

from .responses_wire import digest, require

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
        "safe_count": 0,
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
    primary = actions[0]["id"]
    result.update(
        program=primary,
        proposal=primary,
        safe_count=len(actions),
        status="single_safe_action",
    )
    if len(actions) == 1:
        return result
    if not review.domains_complete:
        result["status"] = "unknown_domain"
        return result
    prior = [_area(d, before) for d in review.domains]
    result["before_m2"] = prior
    if any(area is None or area <= 0 for area in prior):
        result["status"] = "unknown_or_zero_denominator"
        return result
    for candidate in actions:
        after = [_area(d, _shape(candidate)) for d in review.domains]
        ratios = [a / b for a, b in zip(after, prior, strict=True)]
        result["residuals"][candidate["id"]] = {
            "after_m2": after,
            "ratios": ratios,
            "minimum": min(ratios, default=1.0),
        }
    # Use the frozen geometric order only on numerical ties. Do not
    # suppress the denominator when all alternatives lose usable area.
    best = max(
        actions, key=lambda c: round(result["residuals"][c["id"]]["minimum"], 12)
    )
    chosen = best["id"]
    result.update(
        proposal=chosen,
        status="public_proxy" if prior else "no_pending_domain",
        diagnostic_alternative=next(c["id"] for c in actions if c["id"] != chosen),
    )
    return result


class Delivery(BaseModel):
    """PI-adjudicated receipt. The common protocol pins the public pre-state,
    pool, budget, follow-up policy, seed and matched camera settings.
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    protocol: str = Field(pattern=r"^[0-9a-f]{64}$")
    # Digest of actual native action, never a shadow recommendation.
    action: str = Field(pattern=r"^[0-9a-f]{64}$")
    review: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    target: bool | None
    protected: bool | None


class Observation(BaseModel):
    """One pre-registered representative per independent family, including failures."""

    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )
    family: str = Field(min_length=1)
    visible: bool
    safe_count: int = Field(ge=0)
    p: Delivery | None = None
    m: Delivery | None = None
    lookup: Delivery | None = None
    cost: float | None = Field(default=None, ge=0)


def daily(roster: dict[str, str], rows: dict[str, Observation]) -> dict:
    """Join by decision ID to a frozen ID -> family roster, not the observed subset.

    This is arithmetic over independently verified receipts. No inferred
    ties, automatic copying of a final state, permission or promotion.
    """
    n = len(roster)
    require(
        rows.keys() <= roster.keys()
        and len(set(roster.values())) == n
        and all(i and f for i, f in roster.items()),
        "invalid family roster",
    )
    scored = {name: Counter() for name in ("p", "lookup")}
    visible = multi = changed = damage = 0
    cost = 0.0
    cost_unknown = n - len(rows)
    for key, row in rows.items():
        require(
            roster[key] == row.family and (row.visible or not row.safe_count),
            "unbound family or safety check",
        )
        visible += row.visible
        multi += row.safe_count > 1
        cost += row.cost or 0.0
        cost_unknown += row.cost is None
        if row.m is None:
            continue
        m = row.m
        damage += m.protected is False
        for name, counts in scored.items():
            control = getattr(row, name)
            if control is None or not row.visible or control.protocol != m.protocol:
                continue
            if control.action != m.action:
                if row.safe_count < 2:
                    continue
                if name == "p":
                    changed += 1
            # Receipt reuse needs a separate PI identity proof. Otherwise abstain.
            if not m.review or not control.review or control.review == m.review:
                continue
            if None in (m.target, m.protected, control.target, control.protected):
                continue
            delta = int(m.target and m.protected) - int(
                control.target and control.protected
            )
            counts[delta] += 1

    def summary(counts: Counter) -> dict:
        w, t, l = counts[1], counts[0], counts[-1]
        u = n - w - t - l
        return {
            "w": w,
            "t": t,
            "l": l,
            "u": u,
            "judged": n - u,
            "bounds": [(w - l - u) / n, (w - l + u) / n] if n else None,
        }

    return {
        "assigned": n,
        "visible": visible,
        "multi": multi,
        "changed": changed,
        "m_damage": damage,
        "vs_p": summary(scored["p"]),
        "vs_lookup": summary(scored["lookup"]),
        "cost_known": cost,
        "missing_cost": cost_unknown,
        "trainable_b": 0,
    }
