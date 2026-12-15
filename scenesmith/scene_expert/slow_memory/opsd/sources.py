"""Namespace-aware source and closed-ancestry checks. No split allocation."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Literal

from ...group_census import SOURCE, SOURCE_SHA, row_sha256
from ...prospective_sources import verified_bytes
from ...qwen4.cards import CSV_SHA, NAMESPACE
from .schema import Hash, Plan, Record, check, read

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

    def verify(self, root: Path, plan: Plan) -> None:
        """Check real registered family membership and prior exclusions."""
        check(
            self.pin == plan.source_audit
            and self.assignments == tuple(a.pin for a in plan.roster)
            and self.public_roles_verified
            and self.fresh_geometry,
            "source audit",
        )
        check(
            len(set(self.protected_shells)) >= 46 and self.protected_components,
            "incomplete exclusion inventory",
        )
        for a in plan.roster:
            t = a.task
            check(
                t.component not in self.protected_components
                and t.shell not in self.protected_shells,
                "protected geometry",
            )
            source(root, t.namespace, t.case, t.raw_row)
            if t.namespace == NAMESPACE:
                check(CANDIDATES[t.case][1] == t.family, "family mismatch")
                if t.case == "146":
                    check(
                        self.prior_ineligible
                        and not any(
                            r.task.namespace == NAMESPACE
                            and r.task.case in ("105", "108")
                            and r.role == a.role
                            for r in plan.roster
                        ),
                        "fallback not prequalified",
                    )
        self.pure({plan.policy.bank, plan.policy.parent_u, plan.card})


def verify_sources(root: Path, plan: Plan) -> None:
    """Audit a private immutable source mount relative to its own project root."""
    if plan.purpose == "opsd_rollout":
        read(root / "audit.json", plan.source_audit, Audit).verify(root, plan)
