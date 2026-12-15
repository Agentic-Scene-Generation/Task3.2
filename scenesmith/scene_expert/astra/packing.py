"""Static two-body certificate on closed polygonal centre domains.

All footprints have known, frozen orientations. Domains need not be convex.
Clearances are already included in the offset polygons. Work in rational
arithmetic on the supplied decimal vertices, including at exact contact.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from itertools import pairwise

from shapely.geometry import Polygon

from .responses_wire import require

XY = tuple[Fraction, Fraction]
Vertices = tuple[XY, ...]
# First point is in the closure. The second is a feasible point on the
# same segment, used to move a strict-contact witness off an open end.
End = tuple[XY, XY]


def _vertices(poly: Polygon) -> Vertices:
    return tuple(
        (Fraction(str(x)), Fraction(str(y))) for x, y in poly.exterior.coords[:-1]
    )


def _edges(poly: Vertices) -> Iterable[tuple[XY, XY]]:
    return pairwise((*poly, poly[0]))


def _dot(v: XY, n: XY) -> Fraction:
    return v[0] * n[0] + v[1] * n[1]


def _mix(a: XY, b: XY, t: Fraction) -> XY:
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


def _planes(a: Vertices, b: Vertices) -> Iterable[tuple[XY, Fraction]]:
    """A at u and B at v separate iff some signed normal has n.(v-u) >= gap."""
    seen = set()
    for vertices in (a, b):
        for (x, y), (w, h) in _edges(vertices):
            dx, dy = h - y, x - w
            norm = abs(dx) or abs(dy)
            if not norm:
                continue
            for sign in (1, -1):
                n = sign * dx / norm, sign * dy / norm
                if n not in seen:
                    seen.add(n)
                    yield n, max(_dot(p, n) for p in a) - min(_dot(p, n) for p in b)


def _ends(domain: Vertices, body: Vertices, moving: Vertices, strict: bool) -> set[End]:
    """Clip boundary edges by each separating half-plane independently.

    For any feasible centre, the line through it parallel to the separating
    plane meets the domain boundary on both sides. A linear objective is at
    least as good at one endpoint. Thus boundary supports suffice, including
    disconnected residuals and isolated tangencies missed by area subtraction.
    """
    ends = set()
    for n, gap in _planes(moving, body):
        for a, b in _edges(domain):
            u, v = _dot(a, n) - gap, _dot(b, n) - gap
            if u > v:
                a, b, u, v = b, a, v, u
            if v < 0 or (strict and v == 0):
                continue
            ends.add((b, b))
            if u > 0 or (not strict and u == 0):
                ends.add((a, a))
            else:
                cut = _mix(a, b, -u / (v - u))
                ends.add((cut, b if strict else cut))
    return ends


def _separate(a: Vertices, u: XY, b: Vertices, v: XY, strict: bool) -> bool:
    for n, gap in _planes(a, b):
        margin = _dot(v, n) - _dot(u, n) - gap
        if margin > 0 or (not strict and margin == 0):
            return True
    return False


def _on_edge(q: XY, domain: Vertices) -> bool:
    x, y = q
    return any(
        (x - a) * (d - b) == (y - b) * (c - a)
        and min(a, c) <= x <= max(a, c)
        and min(b, d) <= y <= max(b, d)
        for (a, b), (c, d) in _edges(domain)
    )


def two_centres(
    moving: Polygon,
    domains: tuple[Polygon, Polygon],
    offsets: tuple[Polygon, Polygon],
    *,
    strict: bool,
) -> dict:
    """Return a replayed witness or a separation impossibility certificate.

    Call only on validated simple polygons and convex footprints, on one
    shared floor with no unresolved dependencies or unmodelled interactions.
    """
    obstacle = _vertices(moving)
    a, b = map(_vertices, offsets)
    left, right = map(_vertices, domains)
    xs = sorted(_ends(left, a, obstacle, strict))
    ys = sorted(_ends(right, b, obstacle, strict))
    if not xs or not ys:
        return {"possible": False, "reason": "empty_centre_set"}
    for n, gap in _planes(a, b):
        x, x1 = min(xs, key=lambda z: _dot(z[0], n))
        y, y1 = max(ys, key=lambda z: _dot(z[0], n))
        span = _dot(y, n) - _dot(x, n)
        slack = span - gap
        if slack < 0 or (strict and slack == 0):
            continue
        if strict:
            # Move into both open domains, consuming at most half the slack.
            loss = span - (_dot(y1, n) - _dot(x1, n))
            t = min(Fraction(1), slack / (2 * loss)) if loss > 0 else Fraction(1)
            x, y = _mix(x, x1, t), _mix(y, y1, t)
        origin = Fraction(0), Fraction(0)
        require(
            _on_edge(x, left)
            and _on_edge(y, right)
            and _separate(obstacle, origin, a, x, strict)
            and _separate(obstacle, origin, b, y, strict)
            and _separate(a, x, b, y, strict),
            "invalid joint placement witness",
        )
        return {
            "possible": True,
            "reason": "separated",
            "centres": [[str(v) for v in q] for q in (x, y)],
            "axis": [str(v) for v in n],
        }
    return {"possible": False, "reason": "no_separating_axis"}
