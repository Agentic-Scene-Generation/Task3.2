"""Namespace-aware source and closed-ancestry checks. No split allocation."""

from __future__ import annotations

import csv
import json
import re
import io
from pathlib import Path
from typing import Literal

from ...group_census import SOURCE, SOURCE_SHA, row_sha256
from ...prospective_sources import verified_bytes
from ...qwen4.cards import CSV_SHA, NAMESPACE
from .schema import Assignment, Hash, Plan, Record, check, read

EXT = Path(
    "tmp/sceneexpert_loop/task_scope_extended100_20261030/text_prompt_annotations.csv"
)
# Rebuilt from both copies of the 55-campaign index. Proposal only.
CANDIDATES = {
    "108": (
        "e9aebc6047ec85c6afa83cbe68667b980d91d71566f6252db42432b694f85597",
        "arrival_waiting_seating",
    ),
    "105": (
        "2fad323d7ee2c9b3aa2f81d3686cb60564e8438c845472c7a905b983f4d1cd5b",
        "electronics_display",
    ),
    "146": (
        "83e89090f6f539c13190e0de5ff844ea165db7cfc74af922b6aab5beff048ab8",
        "wine_storage_service",
    ),
}


def source(root: Path, namespace: str, case: str, pin: str) -> dict[str, str]:
    """Return all original columns for audit. Only Description is public."""
    extended = namespace == NAMESPACE
    check(extended or namespace == "sceneeval500", "unknown namespace")
    if extended:
        check(case in CANDIDATES and CANDIDATES[case][0] == pin, "extension identity")
    name, sha = (EXT, CSV_SHA) if extended else (SOURCE, SOURCE_SHA)
    rows = csv.DictReader(
        io.StringIO(verified_bytes(root / name, sha).decode("utf-8-sig"))
    )
    (row,) = [r for r in rows if r["ID"] == case]
    check(
        int(case) > 100
        and row_sha256(row) == pin
        and row["Difficulty"] == "hard"
        and (
            row["is_house"] == "FALSE"
            if extended
            else row["SceneScope"] == "single_room"
        )
        and (row["OORel"].strip() or row["OARel"].strip()),
        "source mismatch",
    )
    return row


HISTORY = Path("tmp/local_only/pi_evidence/20261216_joint_7f68e78")
PROTECT = "2a478f6e9404b1900f2b6101a4710aab79092b85e92ef76dc03b87cfb44346c4"
PARENTS = "fe561801bf187e26c9eafa699101045318d041851a2e7bbdc0b74fd897862b2d"


def exclusions(root: Path) -> tuple[set[str], set[int], set[str]]:
    """Use the original PI lists. Never infer completeness from cardinality."""
    shells = json.loads(verified_bytes(root / HISTORY / "protect.json", PROTECT))[
        "keys"
    ]
    prior = json.loads(verified_bytes(root / HISTORY / "parents.json", PARENTS))["rows"]
    return (
        set(shells),
        {r["parent_row_zero"] for r in prior},
        {r[k] for r in prior for k in ("structure", "parent") if r[k]},
    )


class Ancestor(Record):
    artifact: Hash
    provider: Literal["q8", "astra", "unknown"]
    parents: tuple[Hash, ...]


class Audit(Record):
    """PI-signed component and full provenance inventory, independent of importer."""

    version: Literal["opsd.source.v1"]
    assignments: tuple[Hash, ...]
    protected_components: tuple[Hash, ...]
    protected_shells: tuple[Hash, ...]
    component_review: Hash
    public_roles_verified: bool
    fresh_geometry: bool
    prior_ineligible: tuple[Hash, ...]
    graph: tuple[Ancestor, ...]

    def pure(self, roots: set[str]) -> None:
        """Parents must precede children. Reject missing ancestry and cycles."""
        clean = set()
        for n in self.graph:
            check(
                n.provider == "q8"
                and set(n.parents) <= clean
                and n.artifact not in clean,
                "unverified or closed ancestor",
            )
            clean.add(n.artifact)
        check(roots <= clean, "uncovered provenance")

    def intake(
        self, root: Path, roster: tuple[Assignment, ...], roots: set[str]
    ) -> dict[str, str]:
        """Stage-local admission. No D/C/R grant is derived from a dry intake."""
        check(
            roster
            and self.assignments == tuple(a.pin for a in roster)
            and self.public_roles_verified
            and self.fresh_geometry,
            "source audit",
        )
        self.pure(roots)
        shells, numbers, prior = exclusions(root)
        check(
            shells <= set(self.protected_shells) and self.protected_components,
            "incomplete exclusion inventory",
        )
        blocked = prior | set(self.protected_components) | set(self.protected_shells)
        check(not blocked.intersection(n.artifact for n in self.graph), "prior lineage")
        prompts = {}
        seen = set()
        roles = set()
        for a in roster:
            t = a.task
            for k in (
                t.family.casefold().strip(),
                t.parent.casefold(),
                t.shell,
                t.component,
                t.raw_row,
            ):
                check(
                    k not in seen and k not in blocked, "shared or protected geometry"
                )
                seen.add(k)
            check(
                not numbers.intersection(map(int, re.findall(r"[0-9]+", t.parent))),
                "prior parent",
            )
            if t.namespace == NAMESPACE:
                check(
                    a.role in ("D", "C") and a.role not in roles,
                    "extension role not released",
                )
                roles.add(a.role)
                check(CANDIDATES[t.case][1] == t.family, "family mismatch")
                expected = {"D": "108", "C": "105"}[a.role]
                if t.case == "146":
                    check(
                        CANDIDATES[expected][0] in self.prior_ineligible
                        and not any(
                            b.task.raw_row == CANDIDATES[expected][0] for b in roster
                        ),
                        "fallback not prequalified",
                    )
                else:
                    check(t.case == expected, "wrong role")
            row = source(root, t.namespace, t.case, t.raw_row)
            prompts[a.pin] = row["Description"]
        return prompts

    def verify(self, root: Path, plan: Plan) -> None:
        """Repeat the assignment and full ancestor audit before every score pass."""
        check(self.pin == plan.source_audit, "source pin")
        self.intake(
            root,
            plan.roster,
            {
                plan.policy.bank,
                plan.policy.parent_u,
                plan.card,
                plan.calibration,
                *(a.task.shell for a in plan.roster),
            },
        )


def verify_sources(root: Path, plan: Plan) -> None:
    """Audit a private immutable source mount relative to its own project root."""
    if plan.purpose == "opsd_rollout":
        read(root / "audit.json", plan.source_audit, Audit).verify(root, plan)
