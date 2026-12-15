"""Bounded offline fork over verified box continuations. No online or bank interface."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon, box

from . import shadow
from .bank import EMPTY
from .fork import Batch, reconstruct
from .geometry import GeometrySession
from .responses_wire import digest, parse, require
from .visible import coverage

VERSION = "fixture.common_support.v1"
BUDGET = {"near": [1, 1], "far": [1, 1]}
# One non-spatial duty for the only stationary peer. No destination,
# receiver ID, key derived from filenames, or future observation is accepted.
_PENDING = re.compile(r"The peer awaits placement for ([a-z]+)\.")
_SCOPE = re.compile(
    r"Place the ([a-z ]+) centered in front of the ([a-z ]+) with at least ([0-9.]+) m clearance\."
)


def _context(view: dict) -> str | None:
    """Reject any spatial clue outside the checked one-peer fixture grammar."""
    rules = view["rules"]
    obligations = rules["obligations"]
    texts = list(dict.fromkeys(r["text"] for r in obligations))
    require(
        1 <= len(texts) <= 2
        and not rules["blocked"]
        and rules["centered"]
        and not rules["locked"]
        and not rules["beside"]
        and {r["relation"] for r in obligations}
        <= {"in_front_of", "centered", "clearance_m", "description"}
        and len(view["relative"][2]) == 1
        and set(view["support"]) == {*view["bindings"].values(), "peer"}
        and view["access"] == {"robot_width": 0.3, "openings": []}
        and view["direction"] == [0.0, 1.0],
        "unsupported obligations",
    )
    clause = _SCOPE.fullmatch(texts[0])
    require(
        clause
        and clause[1] == view["roles"]["subject"]
        and clause[2] == view["roles"]["anchor"]
        and float(clause[3]) == rules["minimum"],
        "unsupported front",
    )
    if len(texts) == 1:
        return None
    pending = _PENDING.fullmatch(texts[1])
    require(pending, "unparsed obligation")
    return pending[1]


def _common_region(view: dict, source: dict) -> bool:
    """Require the declared rectangular history domain inside the current floor."""
    state = parse(source["initial"]["state"])
    objects = shadow.objects_of(state)
    ax, ay, _, _ = shadow._rect(objects["anchor"])
    dx, dy = view["anchor_origin"]
    left, low, right, high = source["contract"]["room"]
    region = box(left - ax + dx, low - ay + dy, right - ax + dx, high - ay + dy)
    return math.isclose(
        view["depth"], 2 * shadow._rect(objects["subject"])[3]
    ) and Polygon(view["bounds"]).covers(region)


def compare(view: dict, pool: list[dict], mode: str) -> dict:
    """Intersect action support and minimize gain first within, then across families.

    Each source row is a complete, fixed-budget paired witness. Repeated or
    conflicting witnesses in one family never get a vote or erase a loss.
    """
    require(mode in {"matched", "shuffled", "removed"}, "invalid comparison")
    base = shadow._floor_rank(view, None)
    p = base["program"]
    base.pop("shuffled")
    out = dict(
        base,
        mode=mode,
        scope=VERSION,
        pool=digest(pool),
        records=0,
        families=0,
        common=[],
        gain={},
        evidence=[],
        delivery=None,
    )
    if mode == "removed" or not pool or view["action"] != "move":
        return out
    try:
        key = _context(view)
        entries = {}
        for source in pool:
            contract = source["contract"]
            # Old pairs with no assignment cannot be post-hoc labelled as matches.
            pending = _PENDING.fullmatch(contract["pending"])
            require(
                pending and isinstance(source["family"], str) and source["family"],
                "missing assignment",
            )
            entries[digest(source)] = (pending[1], source)
        keys = sorted({value[0] for value in entries.values()})
        if mode == "shuffled" and key is not None:
            require(len(keys) > 1 and key in keys, "no permutation")
            key = keys[(keys.index(key) + 1) % len(keys)]
        families = {}
        for pin, (duty, src) in sorted(entries.items()):
            if key is not None and duty != key:
                continue
            # Gate on public compatibility, then rebuild both native paths.
            # Never drop a matched but unsupported comparison from the minimum.
            contract = src["contract"]
            require(
                digest(contract["budget"]) == digest(BUDGET)
                and contract["passage"] == 0.1
                and contract["gap"][0] == view["minimum_gap_m"]
                and contract["protected"] == ["peer"]
                and _common_region(view, src),
                "incompatible budget or obligations",
            )
            checked = shadow._floor_rank(view, src)
            require(checked["hit"], "unverified or unsupported pair")
            losses = checked["loss"]
            families.setdefault(src["family"], []).append(losses)
            out["evidence"].append(dict(history=pin, loss=losses))
        if not families:
            return dict(out, fallback="no_matching_obligation")
        support = set(view["choices"])
        for rows in families.values():
            for row in rows:
                support.intersection_update(row)
        out.update(
            records=len(out["evidence"]), families=len(families), common=sorted(support)
        )
        if p not in support or len(support) < 2:
            return dict(out, fallback="no_common_support")
        gain = {
            label: min(
                min(row[p] - row[label] for row in rows) for rows in families.values()
            )
            for label in sorted(support)
        }
        best = max(gain.values())
        winners = [k for k, g in gain.items() if g == best]
        change = best > 0 and len(winners) == 1
        selected = winners[0] if change else p
        return dict(
            out,
            hit=True,
            selected=selected,
            shadow=selected,
            gain=gain,
            advantage=gain[selected],
            fallback=None if change else "no_strict_winner",
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        ArithmeticError,
        AttributeError,
    ):
        return dict(out, fallback="incomplete_comparison", evidence=[])


def _ticket(
    view: dict, selected: str, rank: dict, arm: str, protocol: str, seq: int
) -> dict:
    choices = view["choices"]
    return dict(
        pre=view["pre"],
        constraints=view["constraints"],
        frozen=view["frozen"],
        version=VERSION,
        source_version=rank["pool"],
        program=choices[view["program"]]["id"],
        selected=choices[selected]["id"],
        args=digest(choices[selected]["args"]),
        mode="isolated_mock_only",
        condition=rank["mode"],
        arm=arm,
        protocol=protocol,
        serial=digest([protocol, seq, arm]),
    )


class BlindBatch(Batch):
    """Read-only mock triplet. Arm one checked action on each independent scene."""

    def __init__(
        self,
        data: dict,
        protocol: dict,
        approved_sha: str,
        pool: list[dict],
        root: Path,
        observer: GeometrySession,
    ) -> None:
        require(
            digest(protocol) == approved_sha
            and protocol["version"] == VERSION
            and protocol["pool"] == digest(pool)
            and type(protocol["sequence"]) is int
            and protocol["sequence"] >= 0,
            "unsealed trial",
        )
        manifest = protocol["manifest"]
        receiver = manifest["receiver"]
        require(
            manifest["record"] == EMPTY
            and all(
                h.get("fixture") is True
                and h.get("family")
                not in [None, receiver["family"], *manifest["excluded"]]
                and h.get("geometry") not in [None, receiver["geometry"]]
                for h in pool
            ),
            "overlap or non-fixture",
        )
        plan = shadow.prepare(
            data, manifest, digest(manifest), None, root, session=observer
        )
        observer.discard_selection()
        require(plan["reached"] and plan["view"]["action"] == "move", "no frozen move")
        super().__init__(plan, len, prefix=data)
        self.history = reconstruct(data, self.identity, self.pin)[-1]
        self.allowed = {
            t["name"]
            for t in parse(data["turns"][-1][0])["tools"]
            if t.get("type") == "function"
        }
        self.view = plan["view"]
        self.visible = plan["visible_input"]
        self.rank = compare(self.view, pool, protocol["mode"])
        self._protocol = approved_sha
        self._sequence = protocol["sequence"]
        self._claims = {}
        self._spent = set()
        self._observer = observer
        for k, arm in self.arms.items():
            arm["parent"] = approved_sha
            if k == "H":
                continue
            label = self._label(k)
            arm["selection"] = _ticket(
                self.view, label, self.rank, k, approved_sha, self._sequence
            )
            args = self.view["choices"][label]["args"]
            arm["slot"] = shadow.floor_slot(args)
            require(
                len(arm["slot"].encode()) <= manifest["slot_bytes"], "slot overflow"
            )
        self._seal = self._fingerprint()

    def _label(self, arm: str) -> str:
        require(arm in ("P", "M"), "no intervention")
        return self.rank["program" if arm == "P" else "selected"]

    def _fingerprint(self) -> str:
        return digest(
            [
                self.arms,
                self.view,
                self.rank,
                self.identity,
                self.pin,
                self._protocol,
                self._sequence,
                self.history,
                sorted(self.allowed),
            ]
        )

    def _check(self, arm: str) -> dict:
        require(self._fingerprint() == self._seal, "trial changed")
        expected = _ticket(
            self.view, self._label(arm), self.rank, arm, self._protocol, self._sequence
        )
        require(expected == self.arms[arm]["selection"], "selection changed")
        return expected

    def prepare_session(self, session: GeometrySession, arm: str) -> None:
        """Regenerate the whole candidate set from the sealed SDK prefix and current tool stamp."""
        self._check(arm)
        report = coverage(
            self.history,
            self.identity["terms"],
            self.allowed,
            session=session,
            issue=False,
        )
        require(report == self.view, "different scene or constraints")
        session.arm_fixture(self, arm)

    def claim(self, session: GeometrySession, arm: str, view: dict) -> tuple:
        """Consume an issuance slot. No second session may try the same arm."""
        receipt = self._check(arm)
        require(
            arm not in self._claims
            and not session.writes
            and all(
                s.scene is not session.scene
                for s in [self._observer, *self._claims.values()]
            )
            and view["frozen"] == digest(view["choices"]) == receipt["frozen"]
            and view["pre"] == receipt["pre"]
            and view["constraints"] == receipt["constraints"]
            and view["program"] == self.view["program"],
            "unissued or duplicate trial",
        )
        # Atomic, run-local serial reservation also survives executor recreation.
        path = Path(self.arms[arm]["directory"]).parent / (
            receipt["serial"] + ".ticket"
        )
        path.parent.mkdir(exist_ok=True, parents=True)
        try:
            with path.open("x", encoding="ascii") as f:
                f.write(digest(receipt))
        except FileExistsError as exc:
            raise ValueError("duplicate trial serial") from exc
        self._claims[arm] = session
        return self._label(arm), receipt

    def proposal_for(self, arm: str) -> str:
        """The follow-up must reference this exact arm's native arguments."""
        return self._check(arm)["args"]

    def consume(
        self, session: GeometrySession, runtime: Any, receipt: dict, selected: dict
    ) -> None:
        """Bind the one-shot native write to the exact waiting SDK request and context."""
        k = receipt["arm"]
        require(k not in self._spent, "spent selection")
        self._spent.add(k)
        require(
            receipt == self._check(k)
            and self._claims.get(k) is session
            and runtime
            and runtime.mock
            and runtime.batch is self
            and runtime.arm == k
            and runtime.repair == self.arms[k]
            and self.ready.is_set()
            and k in self.started
            and self.started[k][0] is runtime
            and receipt["selected"] == selected["id"]
            and receipt["args"] == digest(selected["args"]),
            "unissued fixture dispatch",
        )

    async def stage(self, runtime: Any, req: Any) -> None:
        """Check the same ticket before the first send and after a native write."""
        k = runtime.arm
        require(runtime.mock and self._fingerprint() == self._seal, "trial changed")
        if k != "H":
            receipt = self._check(k)
            require(
                k in self._claims
                and receipt == runtime.repair["selection"]
                and (k in self._spent) == runtime.repair_seen,
                "missing trial selection",
            )
        await super().stage(runtime, req)
