"""Pre-registered role accounting and initial feasible-set compilation for the cold origin."""

from __future__ import annotations

import math
from pathlib import Path

from pydantic import Field

from control import d_prefix, d_prepare
from control import d_provider as dp
from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e
from scenesmith.scene_expert.slow_memory.opsd import fast_v2 as f
from scenesmith.scene_expert.slow_memory.opsd.schema import Key, check, digest


class Role(f.F1):
    """Interchangeable instances of one public duty, in a frozen room-space region."""

    name: Key
    count: int = Field(ge=1, le=32)
    assets: tuple[Key, ...] = Field(min_length=1)
    region: tuple[float, float, float, float]
    z: tuple[float, float]
    yaw: tuple[float, float]
    upright_deg: float = Field(ge=0, le=180)
    span: str = Field(min_length=1)

    def matches(self, pose):
        x, y, X, Y = self.region
        a, b = self.yaw
        angle = pose.yaw % 360
        return (
            x <= pose.x <= X
            and y <= pose.y <= Y
            and self.z[0] <= pose.z <= self.z[1]
            and ((angle - a) % 360 <= b - a)
            and abs(pose.roll) <= self.upright_deg
            and abs(pose.pitch) <= self.upright_deg
        )


def account(roles, poses):
    """Keep unique assignments; a misplaced or ambiguous instance cannot create a fresh duty."""
    used = {r.name: [] for r in roles}
    faults = []
    for obj, pose in sorted(poses.items()):
        possible = [r for r in roles if pose.asset_id in r.assets]
        if not possible:
            continue
        hits = [r.name for r in possible if r.matches(pose)]
        if len(hits) != 1:
            faults.append(
                {
                    "instance": obj,
                    "roles": hits or [r.name for r in possible],
                    "reason": "AMBIGUOUS" if hits else "NEEDS_REPAIR",
                }
            )
        else:
            used[hits[0]].append(obj)
    due = {r.name: r.count - len(used[r.name]) for r in roles}
    status = (
        faults[0]["reason"]
        if faults
        else "EXCESS"
        if min(due.values()) < 0
        else "OUTSTANDING"
        if any(due.values())
        else "FULFILLED"
    )
    return {"status": status, "satisfied": used, "remaining": due, "issues": faults}


def member(group):
    return f.joint_member(tuple(p.instance(i) for i, p in enumerate(group)))


def decide(universe, witnesses):
    """Require two total, independent dispositions of every complete member."""
    check(
        len(set(universe)) == len(universe)
        and len(witnesses) == 2
        and all(set(rows) == set(universe) for rows in witnesses),
        "incomplete dispositions",
    )
    kept = []
    for k in universe:
        statuses = []
        for rows in witnesses:
            flags = rows[k]
            check(
                set(flags) == {"support", "collision", "passage", "constraints"}
                and all(v is None or type(v) is bool for v in flags.values()),
                "invalid disposition",
            )
            statuses.append(None if None in flags.values() else all(flags.values()))
        check(
            statuses[0] is not None and statuses[0] == statuses[1],
            "unknown or conflicting feasibility",
        )
        if statuses[0]:
            kept.append(k)
    return kept


class Parent(d_prefix.Parent):
    """A signed original roster and menus indexed by outstanding role counts."""

    def __init__(self, draft: bytes, root: Path, seat: str, table: str):
        super().__init__(draft, root, seat, table)
        source = f._read_json(draft)
        self.roles = [Role.model_validate_json(e._wire(r)) for r in source["roster"]]
        check(
            self.roles and f.unique(tuple(r.name for r in self.roles)),
            "ambiguous roster",
        )
        for r in self.roles:
            check(
                r.span in self.text
                and f.unique(r.assets)
                and set(r.assets) <= set(self.site["visible"])
                and not {seat, table}.intersection(r.assets)
                and r.region[0] < r.region[2]
                and r.region[1] < r.region[3]
                and r.z[0] <= r.z[1]
                and 0 <= r.yaw[1] - r.yaw[0] <= 360
                and all(math.isfinite(v) for v in (*r.region, *r.z, *r.yaw)),
                "unbound role",
            )
        self.menus = source["menus"]
        full = ",".join(str(r.count) for r in self.roles)
        check(
            self.menus.get(full) == source["geometry"]["options"],
            "origin universe differs from registered complete menu",
        )
        self.seed = source["seed"]
        check(type(self.seed) is int and 0 <= self.seed < 2**31, "invalid service seed")

    def execution_role(self, before, call):
        """Attribute the proposed ADD using the registered selectors and the actual pre-call frame."""
        if call["function"]["name"] != f.ADD:
            return None
        args = f._read_json(call["function"]["arguments"].encode())
        asset = args.get("asset_id")
        if asset == self.seat:
            return (
                "second_sofa"
                if any(o.asset == asset for o in before.objects)
                else "first_sofa"
            )
        if asset == self.table:
            return "table"
        roles = [r.name for r in self.roles if asset in r.assets]
        return roles[0] if len(roles) == 1 else None

    def roster(self, record):
        scene = dp.restore_room(record["room"], self.root, record["matrices"])
        return account(
            self.roles, dp.poses(e.Snapshot.read(scene, 0, self.resolve).encode())
        )

    def local_draft(self, record, seat, table):
        data = f._read_json(super().local_draft(record, seat, table))
        for key in ("roster", "menus", "seed", "origin_review"):
            data.pop(key, None)
        counts = self.roster(record)["remaining"]
        menu = self.menus.get(",".join(str(counts[r.name]) for r in self.roles))
        check(
            isinstance(menu, list) and bool(menu), "missing registered outstanding menu"
        )
        slots = [r for r in self.roles for _ in range(counts[r.name])]
        for group in menu:
            for role, p in zip(slots, group, strict=True):
                check(
                    p["asset"] in role.assets
                    and role.matches(
                        f.Measured(
                            asset_id=p["asset"],
                            x=p["x"],
                            y=p["y"],
                            z=0.0,
                            yaw=p["yaw_deg"],
                            roll=0.0,
                            pitch=0.0,
                        )
                    ),
                    "candidate fails registered role",
                )
        # The existing D reader binds the same multiset of assets in every alternative.
        data["site"]["duty"]["remaining"] = [p["asset"] for p in menu[0]]
        data["geometry"]["options"] = menu
        return e._wire(data)

    def projected(self, record, result):
        data = f._read_json(
            self.local_draft(record, result["partner"], result["table"])
        )
        data["geometry"]["options"] = [
            group
            for k, group in zip(
                result["universe"], data["geometry"]["options"], strict=True
            )
            if k in result["options"]
        ]
        return e._wire(data)

    def assess(self, record, *, listed, viewed, missed):
        roles = self.roster(record)
        if missed:
            return {"status": "ALREADY_PLACED", "roles": roles}
        if roles["status"] != "OUTSTANDING":
            return {"status": roles["status"], "roles": roles}
        try:
            return self._evaluate(record, listed, viewed, roles)
        except (ValueError, KeyError) as error:
            return {"status": "UNKNOWN", "roles": roles, "reason": str(error)}

    def _evaluate(self, record, listed, viewed, roles):
        scene = dp.restore_room(record["room"], self.root, record["matrices"])
        snap = e.Snapshot.read(scene, 0, self.resolve)
        seats = [o.identity for o in snap.objects if o.asset == self.seat]
        tables = [o.identity for o in snap.objects if o.asset == self.table]
        result = {"roles": roles, "placed_seats": seats, "placed_tables": tables}
        if len(seats) > 1:
            return {**result, "status": "ALREADY_PLACED"}
        if len(tables) > 1:
            return {**result, "status": "AMBIGUOUS"}
        if not seats or not tables:
            return {**result, "status": "NO_OPPORTUNITY"}
        if not listed or not viewed:
            return {**result, "status": "NEEDS_OBSERVATION"}
        result.update(partner=seats[0], table=tables[0])
        draft = self.local_draft(record, seats[0], tables[0])
        data, programs, report = d_prepare.build(draft, self.root)
        check(report["files"] == self.files, "prefix dependency drift")
        site = dp.Site.model_validate_json(e._wire(f._read_json(data)["site"]))
        frame = snap.encode()
        geom = d_prepare.Geometry.model_validate_json(
            e._wire(f._read_json(draft)["geometry"])
        )
        universe = [member(group) for group in geom.options]
        readers = {
            k: dp.prepared_reader(self.root, site, k, src)
            for k, src in programs.items()
        }
        dispositions = {k: reader.dispositions(frame) for k, reader in readers.items()}
        rows = [reader(frame, "initial") for reader in readers.values()]
        result.update(
            draft=digest(draft),
            universe=universe,
            all_options=report["options"],
            dispositions=dispositions,
            readers=list(readers),
        )
        try:
            kept = decide(universe, list(dispositions.values()))
        except ValueError as error:
            return {**result, "status": "UNKNOWN", "reason": str(error)}
        if not all(
            row
            and row.state == snap.state
            and row.target is False
            and row.survivors == tuple(sorted(kept))
            for row in rows
        ):
            return {
                **result,
                "status": "UNKNOWN",
                "reason": "disposition differs from blind reading",
            }
        if rows[0].guards != rows[1].guards or rows[0].guards.safe is None:
            return {
                **result,
                "status": "UNKNOWN",
                "reason": "unconfirmed parent protection",
            }
        result["options"] = kept
        if not rows[0].guards.safe:
            return {**result, "status": "UNSAFE_PARENT"}
        result["status"] = "READY" if len(kept) >= 2 else "NO_SPACE"
        if result["status"] == "READY":
            projected = self.projected(record, result)
            strict, readers, effective = d_prepare.build(projected, self.root)
            bound = dp.Site.model_validate_json(e._wire(f._read_json(strict)["site"]))
            for key, code in readers.items():
                row = dp.prepared_reader(self.root, bound, key, code)(frame, "initial")
                check(
                    row
                    and row.guards.safe is True
                    and row.target is False
                    and row.survivors == bound.duty.candidates == tuple(sorted(kept)),
                    "strict initial view",
                )
            result.update(
                projected=digest(projected),
                effective_readers=list(readers),
                competition=effective["competition"],
            )
        return result
