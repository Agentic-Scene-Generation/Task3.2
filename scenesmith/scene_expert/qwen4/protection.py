"""Reconstruct reviewed shell exclusions from immutable sources, never from the target."""

from pathlib import Path

from ..geometry_lineage import SHELL_VERSION, geometry_digest
from ..replay_provenance import bound_json
from .contract import digest, require

# Only the immutable frame is read. This does not authorize its historical attempt.
BASELINE = {
    "path": "tmp/sceneexpert_loop/pi_434_v4/PLAN.json",
    "sha256": "8b7b62844e608f4aadc3919b6156877b203aa187f42c966ae65b8a51fef99dba",
}
SCHEMA = "scenersi.q4.shell_sources.v1"


def reconstruct(root: Path, ref: dict) -> tuple[list[str], dict]:
    """Return the canonical set and the binding for independent review."""
    from ..natural_visit import historical_protection

    sources = bound_json(root, ref, "shell sources")
    require(
        set(sources) == {"schema", "baseline", "geometry_version", "additions"}
        and sources["schema"] == SCHEMA
        and sources["baseline"] == BASELINE
        and sources["geometry_version"] == SHELL_VERSION
        and isinstance(sources["additions"], list),
        "unknown protection sources or version",
    )
    baseline = bound_json(root, BASELINE, "historical protection frame")
    keys = set(historical_protection(root, baseline))
    seen = set()
    for row in sources["additions"]:
        require(
            set(row) == {"source_id", "house", "geometry_version", "shell_sha256"}
            and isinstance(row["source_id"], str)
            and row["source_id"].strip()
            and row["source_id"] not in seen
            and row["geometry_version"] == SHELL_VERSION,
            "unversioned or duplicate protected source",
        )
        seen.add(row["source_id"])
        key = geometry_digest(
            bound_json(root, row["house"], "additional protected house")
        )
        require(row["shell_sha256"] == key, "additional protected shell differs")
        keys.add(key)
    ordered = sorted(keys)
    return ordered, dict(
        sources_sha256=ref["sha256"],
        geometry_version=SHELL_VERSION,
        count=len(ordered),
        set_sha256=digest(ordered),
    )


def reviewed(root: Path, roster: dict) -> list[str]:
    """The independent roster review covers both source bytes and derived content."""
    require(
        "protection_sources" in roster and "protection_binding" in roster,
        "missing independently reviewed protection",
    )
    keys, binding = reconstruct(root, roster["protection_sources"])
    require(
        digest(roster["protection_binding"]) == digest(binding)
        and roster["protected_geometry_sha256"] == keys,
        "reviewed protection differs from frozen sources",
    )
    return keys


def check_delivery(root: Path, plan: dict, house: dict) -> str:
    """Repeat selection at delivery and reject even a correctly sealed reused shell."""
    from .use import development_target

    development_target(root, plan)
    key = geometry_digest(house)
    require(
        key not in plan["target"]["protected_geometry_sha256"],
        "development shell reuses a protected source",
    )
    return key
