"""Pre-execution Q4 purpose binding. No credentials, scheduling or optimizer access."""

from pathlib import Path
import re

from .contract import digest, require
from ..group_census import SOURCE, SOURCE_SHA, official_rows, row_sha256
from ..replay_provenance import bound_json
from ..policy_pair import AssignedCase, _safe_id

DEVELOPMENT = "scenersi.q4.paired_development.v1"
DEV_SCOPE = "one_paired_development_visit"
NATURAL_SCOPE = "one_natural_train_first_visit"
# Each permitted reader receives evidence only. Even a collection is inference-only.
READERS = {
    "paired_engineering_only": ["engineering_audit"],
    "inference_only": ["inference_audit"],
    "cold_source": ["fast_review"],
    "receiver": ["receiver_audit"],
    "candidate_collection": ["qwen_reply_review"],
}
PROPOSAL = "5b53d1e4dba02042b3f9a2e1474b6081bbda529f3d7eb9794d9fdbdcb42a073d"


def development(plan: dict) -> bool:
    return plan.get("schema_version") == DEVELOPMENT


def scope(plan: dict) -> str:
    return DEV_SCOPE if development(plan) else NATURAL_SCOPE


def development_target(root: Path, plan: dict) -> tuple:
    """Verify the independent roster, then rerun the frozen historical collision check."""
    from .preview import preview

    roster = bound_json(root, plan["cohort_manifest"], "paired development roster")
    require(
        development(plan)
        and plan["purpose"] == "paired_engineering_only"
        and plan["arm_order"] == ["base"]
        and plan["dataset_namespace"] == "sceneeval500"
        and _safe_id(plan["pair_id"])
        and "q4_visit" in plan
        and roster.get("schema") == DEVELOPMENT
        and roster["approved"] is True
        and roster["reviewer"].strip()
        and roster["reviewer"].strip().casefold() != "a"
        and roster["phase"] == "development"
        and roster["execution_order"] == ["A", "B"]
        and roster["owner"] == "A"
        and roster["isolated"] is True
        and roster["assignment_id"] == plan["assignment_id"]
        and roster["attempt_id"] == plan["attempt_id"]
        and roster["proposal"]["sha256"] == PROPOSAL
        and roster["training"] is False
        and roster["official_test"] is False,
        "independent development roster required",
    )
    proposed = bound_json(root, roster["proposal"], "unsigned proposal")
    result = preview(root, proposed)
    (key,) = result["development"]
    entry = result["development"][key]
    require(
        plan["attempt_id"] != entry["attempt_id"]
        and roster["entry"] == entry
        and plan["inclusion_probability"] == entry["inclusion_probability"],
        "preview attempt or changed development exclusions",
    )
    rows = official_rows(root / SOURCE)
    index, row = next((i, r) for i, r in enumerate(rows) if r["ID"] == key)
    target = dict(
        case_id=key,
        namespace="sceneeval500",
        parent_sha256=None,
        family=entry["family"],
        geometry_source="fresh_text",
        prompt_sha256=entry["prompt_sha256"],
        raw_row_sha256=row_sha256(row),
        protected_geometry_sha256=roster["protected_geometry_sha256"],
    )
    require(
        target == plan["target"]
        and isinstance(target["protected_geometry_sha256"], list)
        and all(
            re.fullmatch("[0-9a-f]{64}", x) for x in target["protected_geometry_sha256"]
        ),
        "wrong development target",
    )
    return root / SOURCE, key, AssignedCase(index, row["Description"])


def reviewable(*records: dict) -> bool:
    """A restrictive declaration anywhere in the lineage vetoes reuse."""
    return all(
        r.get("fast_only", False) is False
        and r.get("teacher_authorized", True) is True
        and r.get("teacher_disabled", False) is False
        and r.get("purpose") not in {"fast_only", "teacher_disabled", "inference_only"}
        for r in records
    )


def binding(plan: dict) -> dict:
    """Bind the whole preregistration minus its detached PI use decision."""
    task = plan["target"]
    dev = development(plan)
    purpose = plan["use_purpose"]
    require(
        purpose != "candidate_collection"
        or reviewable(plan, plan["target"], plan["q4_visit"]),
        "restricted reader",
    )
    require(
        plan.get("training_authorized", False) is False,
        "training during a visit is forbidden",
    )
    require(
        plan.get("schema_version")
        in {DEVELOPMENT, "sceneexpert.natural_train_visit.v1"}
        and purpose in READERS
        and dev == (purpose == "paired_engineering_only")
        and plan["purpose"]
        == ("paired_engineering_only" if dev else "natural_first_visit")
        and plan["q4_visit"]["training"] is False
        and plan["allowed_consumers"] == READERS[purpose]
        and task["geometry_source"] == "fresh_text"
        and task["parent_sha256"] is None
        and task["namespace"] == plan["dataset_namespace"] == "sceneeval500"
        and task["family"].strip()
        and task["case_id"]
        and all(
            re.fullmatch("[0-9a-f]{64}", value)
            for value in (
                task["raw_row_sha256"],
                task["prompt_sha256"],
                plan["behavior_policy"]["sha256"],
                plan["policy_content_sha256"],
                plan["cohort_manifest"]["sha256"],
            )
        )
        and plan["budget"]
        and plan["memory_sha256"]
        and plan["q4_visit"]["mapping"],
        "invalid source or reader contract",
    )
    if purpose == "receiver":
        require(
            plan["fast_condition"] == "certified_history"
            and plan["readonly_parent_sha256"] == digest(plan["memory_sha256"]),
            "missing immutable receiver bank",
        )
    else:
        require(
            plan["fast_condition"] == "cold_empty"
            and plan.get("readonly_parent_sha256") is None,
            "cold source cannot receive history",
        )
    return dict(
        schema="scenersi.q4.use.v2",
        purpose=purpose,
        split="development" if dev else "train",
        source="development" if dev else "natural",
        namespace=task["namespace"],
        case_id=task["case_id"],
        family=task["family"],
        parent_sha256=task["parent_sha256"],
        csv_sha256=SOURCE_SHA,
        policy_sha256=plan["behavior_policy"]["sha256"],
        fast_condition=plan["fast_condition"],
        allowed_consumers=READERS[purpose],
        execution_training=False,
        training_authorized=False,
        preregistration_sha256=digest(
            {k: v for k, v in plan.items() if k != "use_review"}
        ),
    )


def fixture_fields(plan: dict) -> dict:
    """Domain-separated rehearsal with no approval, real allocation or eligible source."""
    require(
        plan["purpose"] == "engineering_control"
        and plan["fixture_use"] == "candidate_collection"
        and plan["target"]["case_id"] == "control"
        and plan["fast_condition"] == "cold_empty"
        and "use_review" not in plan
        and plan["q4_visit"]["training"] is False,
        "invalid offline rehearsal",
    )
    use = dict(
        schema="scenersi.q4.fixture_use.v1",
        source="fixture",
        purpose=plan["fixture_use"],
        split="train",
        allowed_consumers=["qwen_reply_review"],
        execution_training=False,
        training_authorized=False,
        fast_condition="cold_empty",
        preregistration_sha256=digest(plan),
    )
    return dict(use=use, use_sha256=digest(use))


def permission(plan: dict) -> dict:
    """An immutable PI decision inside the plan is independently pinned by the launch grant."""
    require("fixture_use" not in plan, "offline controls cannot be promoted")
    expected = binding(plan)
    review = plan["use_review"]
    require(
        set(review) == {"reviewer", "approved", "binding"}
        and review["approved"] is True
        and review["reviewer"].strip()
        and review["reviewer"].strip().casefold() != "a"
        and digest(review["binding"]) == digest(expected),
        "unreviewed or changed use",
    )
    return dict(use_sha256=digest(review), use=expected)


def fields(plan: dict) -> dict:
    """Leave historical receipts byte compatible. Reject partial upgrades."""
    if not (
        development(plan)
        or any(k in plan for k in ("use_review", "use_purpose", "allowed_consumers"))
    ):
        return {}
    require("q4_visit" in plan, "Q4 use requires Q4 execution")
    return permission(plan)
