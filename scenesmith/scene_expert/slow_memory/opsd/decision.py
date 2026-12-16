"""Read-only decision receipts. No route into the formal importer or training."""

from __future__ import annotations

from .schema import Hash, Job, Record, check, digest
from ..repair_wire import _read_json
from ...astra.campaign_budget import Prices


class DecisionPins(Record):
    """Out-of-band, sealed by the reviewer. Never take these from package fields."""

    export: Hash
    campaign: Hash
    prices: Prices
    allocation: tuple[Job, Job] | None = None
    worker: Hash | None = None


def inspect_decision(
    raw: bytes, pins: DecisionPins, worker: bytes | None = None
) -> dict:
    """Validate the exact exporter wire and reprice both calls. No side effects."""
    from ...astra.decision_audit import DecisionAudit

    check(len(raw) <= 1_048_576 and digest(raw) == pins.export, "decision export")
    data = _read_json(raw)
    check(
        data.get("training") is False and data.get("official_test") is False,
        "development only",
    )
    pair = DecisionAudit.model_validate_json(raw)
    check(
        pair.synthetic == (pins.allocation is None)
        and pair.campaign_sha256 == pins.campaign
        and pair.currency == pins.prices.currency
        and pair.units_per_currency == pins.prices.units_per_currency,
        "decision campaign or price",
    )
    costs = {}
    for i, label in enumerate(("M", "P")):
        arm = pair.arms[label]
        if pins.allocation is not None:
            job = pins.allocation[i]
            check(
                (arm.run_id, arm.job_id, arm.worker_id)
                == (job.run, job.job, job.worker),
                "decision job binding",
            )
        costs[label] = pins.prices.charge(
            arm.input_tokens, arm.output_tokens, arm.cached_tokens
        )
        check(costs[label] == arm.cost_units, "decision cost")
    check((worker is None) == (pins.worker is None), "missing replay")
    if worker is not None:
        check(
            len(worker) <= 1_048_576 and digest(worker) == pins.worker, "replay digest"
        )
        _check_replay(raw, worker)
    else:
        check(pair.synthetic, "unverified real replay")
    reviewed = {}
    for label, arm in pair.arms.items():
        status = "structure_only"
        if worker is not None:
            status = "replay_verified" if arm.executed else "selection_only"
        reviewed[label] = dict(
            status=status,
            missing_reason=arm.missing_reason,
            executed=arm.executed,
            post_sha256=arm.post_sha256 if status == "replay_verified" else None,
            receipt_sha256=arm.receipt_sha256 if status == "replay_verified" else None,
            physical_effect=None,
        )
    # A post-state digest distinguishes states but contains no measured outcome.
    both = all(a["status"] == "replay_verified" for a in reviewed.values())
    return dict(
        arms=reviewed,
        both_replayed=both,
        same_post=(
            reviewed["M"]["post_sha256"] == reviewed["P"]["post_sha256"]
            if both
            else None
        ),
        physical_difference=None,
        export=pins.export,
        status="structure_only" if worker is None else "audited",
        synthetic=pair.synthetic,
        terminal=None,
        cost_units=costs,
        imported=0,
        training_rows=0,
    )


def _check_replay(raw: bytes, worker: bytes) -> None:
    pair, proof = _read_json(raw), _read_json(worker)
    check(
        set(proof)
        == {"schema_version", "audit_sha256", "synthetic", "training", "arms"}
        and proof["schema_version"] == "scenersi.worker.decision_replay.v1"
        and proof["audit_sha256"] == digest(raw)
        and proof["synthetic"] is pair["synthetic"]
        and proof["training"] is False
        and isinstance(proof["arms"], dict)
        and set(proof["arms"]) == {"M", "P"},
        "replay scope",
    )
    for key, arm in pair["arms"].items():
        replay = proof["arms"][key]
        expected = {
            k: arm[k]
            for k in (
                "arm",
                "point_sha256",
                "baseline_sha256",
                "pre_sha256",
                "wire_sha256",
                "response_sha256",
                "post_sha256",
                "receipt_sha256",
                "executed",
            )
        }
        expected_status = "verified" if arm["executed"] else "unknown"
        check(
            replay == dict(expected, replay=expected_status)
            and replay["executed"] is arm["executed"],
            "unverified branch",
        )
