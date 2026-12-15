"""Q8 natural-visit adapter. Keep service order independent of the SDK and sorted inventory."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import time

from .contract import (
    ALIAS,
    BUNDLE_SHA,
    SCHEMA,
    TEMPLATE_SHA,
    digest,
    file_sha,
    identity,
    profile,
    require,
    sha,
)
from .service import gateway, record
from .use import development, fields, scope
from ..slow_memory.repair_policy import target
from ..slow_memory.visit_receipts import (
    identity as visit_identity,
    checkpoint_evidence,
    SUFFIX,
    BLEND,
)

VERSION = "scenersi.q4.visit.v1"


def _json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def validate_binding(plan: dict, policy: dict) -> None:
    """A service calibration, an older model or an unsigned mapping cannot substitute for a visit."""
    spec = plan["q4_visit"]
    mapping = spec["mapping"]
    require(
        spec["schema"] == VERSION
        and spec["profile"] == profile()
        and spec["views"] == ["top", "side"]
        and spec["render"] == dict(engine="EEVEE", pixels=1536, samples=4)
        and spec["stage_budget"] == _budget()
        and type(spec["attempts"]) is int
        and spec["attempts"] == 1
        and spec["training"] is False
        and policy["condition"] == "base"
        and policy["base_model"] == ALIAS
        and policy["base_sha256"] == mapping["gguf_bundle_sha256"] == BUNDLE_SHA
        and policy["processor_sha256"] == mapping["processor_sha256"]
        and mapping["template_sha256"] == TEMPLATE_SHA
        and mapping["processor_template_sha256"]
        == plan["repair_observation"]["template_sha256"]
        and re.fullmatch("[a-f0-9]{64}", mapping["processor_template_sha256"])
        and re.fullmatch("[a-f0-9]{64}", mapping["base_source_sha256"])
        and plan["repair_observation"]["semantics"]
        and plan["repair_observation"]["prompt_sha256"]
        == plan["target"]["prompt_sha256"],
        "wrong Q4 visit binding",
    )


def _budget():
    from ..natural_visit import baseline_stage_budget

    return baseline_stage_budget()


def validate_roots(output: Path, env: dict) -> None:
    """Reject split observers, even before the model process starts."""
    require(
        all(
            env.get(key) and Path(env[key]).resolve() == output.resolve()
            for key in (
                "SCENEEXPERT_ROUTING_CAPTURE_ROOT",
                "SCENEEXPERT_NATURAL_VISIT_ROOT",
            )
        ),
        "missing or mismatched observation roots",
    )


def record_response(root: Path, dispatch: dict, response) -> None:
    """Record the actual SDK receive order independently of the gateway."""
    row = {
        key: dispatch[key]
        for key in (
            "decision_id",
            "request_id",
            "stage",
            "role",
            "event",
            "request_sha256",
        )
    }
    row.update(response_sha256=sha(response.content), call_ids=[])
    if response.status_code == 200:
        message = response.json()["choices"][0]["message"]
        row["call_ids"] = [item["id"] for item in message.get("tool_calls") or []]
    with (root / "q4_application.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(row) + "\n")


class _Ordered:
    """Observe downstream requests independently of the SDK, inside the gateway slot."""

    def __init__(self, client):
        self.client = client
        self.rows = []

    def post(self, path, *, content, headers):
        row = dict(ordinal=len(self.rows), request_sha256=sha(content))
        self.rows.append(row)
        response = self.client.post(path, content=content, headers=headers)
        row.update(
            response_sha256=sha(response.content),
            response_id=response.json()["id"],
            http_status=response.status_code,
        )
        return response


@contextmanager
def observe(output: Path, launch: dict, env: dict, client, verify):
    """Use the Worker gateway, plus an ordered service journal free of private messages."""
    validate_roots(output, env)
    case = launch["target"]["case_id"]
    session = launch["identity"]
    observed = _Ordered(client)
    try:
        with gateway(output, case, session, observed, verify) as endpoint:
            env["OPENAI_BASE_URL"] = launch["endpoint"] = endpoint
            record(output / "policy_run_receipt.json", launch)
            yield endpoint
    finally:
        record(
            output / "q4_order.json",
            dict(**visit_identity(launch), identity=session, requests=observed.rows),
        )


def seal_paths(output: Path) -> dict:
    """Seal Q4-specific originals alongside application dispatch and boundary receipts."""
    paths = [
        output / key
        for key in (
            "q4_order.json",
            "q4_application.jsonl",
            "q4_bank_before.json",
            "q4_bank_after.json",
            "q4_delivery.json",
            "policy_run_receipt.json",
            # These exist even when no repair boundary was entered.
            "worker_states/returned.json",
            "bank_admission.json",
            "worker_inventory.json",
            "worker_states/final.json",
            "q4_service/service.json",
            "allocation.json",
            "assigned_first_visit.json",
            "approval.json",
        )
    ]
    for sub in ("q8_private", "repair_wire", "q4_edits"):
        paths.extend(p for p in (output / sub).rglob("*") if p.is_file())
    seals = {}
    for path in paths:
        if path.exists() or path.is_symlink():
            require(
                path.is_file() and path.resolve() == path.absolute(),
                "redirected Q4 evidence",
            )
            seals[path.relative_to(output).as_posix()] = file_sha(path)
    return seals


def _ledger(run: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run / "q4_application.jsonl").read_bytes().splitlines()
    ]


def _feedback(rows: list, results: dict, *, outbound: list | None = None) -> None:
    """Verify continuous decision blocks and independently sealed SDK returns.

    Only old engineering controls lack frozen SDK intent. A genuine visit must
    supply one pre-dispatch record and the original request bytes for every turn.
    """
    from itertools import groupby
    from .designer_feedback import (
        FeedbackError,
        read_intent,
        verify_exchange,
        verify_followup,
    )

    if outbound is not None and len(outbound) != len(rows):
        raise FeedbackError("history", -1)
    seen = set()
    cursor = 0
    for decision, group in groupby(rows, key=lambda r: r["decision_id"]):
        if decision in seen:
            raise FeedbackError("history", cursor)
        seen.add(decision)
        block = list(group)
        returns = [
            {
                a["id"]: results[decision, a["id"]]
                for a in row["actions"]
                if (decision, a["id"]) in results
            }
            for row in block
        ]
        if outbound is not None:
            turns = outbound[cursor : cursor + len(block)]
            verify_exchange(
                [read_intent(entry[0]) for entry in turns],
                [entry[1] for entry in turns],
                [r["assistant"] for r in block],
                returns,
                slots=[entry[2] if len(entry) == 3 else None for entry in turns],
            )
        else:
            for i, row in enumerate(block[:-1]):
                verify_followup(
                    row["prompt"], row["assistant"], block[i + 1]["prompt"], returns[i]
                )
            if block[-1]["actions"] or block[-1]["assistant"].get("tool_calls"):
                raise FeedbackError("result", len(block[-1]["prompt"]) + 1)
        cursor += len(block)


def verify_dispatches(
    run: Path, rows: list, dispatches: list, results: dict, launch: dict
) -> None:
    """Rebind each dispatch to its attempt, prior raw reply and independent SDK returns."""
    from ..prospective_sources import verified_bytes
    from .designer_session import binding
    from .designer_feedback import FeedbackError, _ordered

    outbound = []
    previous = None
    positions = []
    ordinal = -1
    for row, dispatch in zip(rows, dispatches, strict=True):
        rid = row["request_id"]
        did = row["decision_id"]
        turn = 0
        outputs = {}
        prior_sha = None
        if previous and previous["decision_id"] == did:
            turn = ordinal + 1
            prior_sha = previous["response_sha256"]
            outputs = {
                a["id"]: results[did, a["id"]]
                for a in previous["actions"]
                if (did, a["id"]) in results
            }
            if "reasoning_content" in previous["assistant"]:
                positions.append(len(previous["prompt"]))
        else:
            positions = []
        ordinal = turn
        slot = None
        if "designer_context" in dispatch:
            from .observation import replay

            positions = sorted(replay(run, dispatch, row["prompt"]))
            slot = dispatch["designer_context"]["slot"]
        sealed = dispatch.get("designer_binding", {})
        restored = sealed.get("projected", [])
        if (
            not dispatch.get("designer_intent")
            or any(
                dispatch[k] != launch[k]
                for k in ("plan_sha256", "arm", "job_uid", "worker_uid")
            )
            or dispatch["case_id"] != launch["target"]["case_id"]
            or dispatch["decision_id"] != did
            or dispatch["request_id"] != rid
            or dispatch["request_sha256"] != row["request_sha256"]
            or restored != sorted(set(restored))
            or not set(restored).issubset(positions)
            or _ordered(sorted(sealed.items()))
            != _ordered(
                sorted(binding(dispatch, turn, prior_sha, outputs, restored).items())
            )
        ):
            raise FeedbackError("history", turn)
        wire = verified_bytes(
            run / dispatch["request_body"]["path"], row["request_sha256"]
        )
        outbound.append((dispatch["designer_intent"], wire, slot))
        previous = row
    _feedback(rows, results, outbound=outbound)


def reviewed_q4(
    run: Path, launch: dict, report: dict, assignment: dict, policy: dict
) -> list:
    """Independently join fresh Q4 request bytes, Worker receipts and original SDK results."""
    from ..slow_memory.repair_wire import read_call, native_tool_results
    from ..routing_dispatch import capture_files
    from ..slow_memory.repair_boundaries import asset_hashes

    terminal = _json(run / "policy_exit.json")
    case = assignment["case_id"]
    plan = _json(run / "visit_plan.json")
    validate_binding(plan, policy)
    session = launch["identity"]
    order = _json(run / "q4_order.json")
    ids = visit_identity(launch)
    require(
        terminal["process_exit_code"] == 0
        and "startup_error" not in terminal
        and all(terminal[k] == v for k, v in launch.items())
        and launch["schema_version"] == SCHEMA
        and launch["q4_visit"] == plan["q4_visit"]
        and launch["arm"] == "base"
        and launch["repair_policy"] == policy
        and launch["target"] == plan["target"]
        and launch["target"]["case_id"] == case
        and file_sha(run / "visit_plan.json")
        == launch["plan_sha256"]
        == assignment["launch_plan_sha256"]
        and session
        == report["identity"]
        == order["identity"]
        == identity(session["session"], launch["plan_sha256"])
        and ids == visit_identity(order)
        and not report["missing"]
        and all(
            assignment[k] == launch[k] == plan[k]
            for k in ("assignment_id", "attempt_id")
        )
        and assignment["policy_sha256"] == plan["behavior_policy"]["sha256"],
        "foreign or incomplete Q4 visit",
    )
    expected = capture_files(run, case, run / launch["native_scene"])
    require(
        expected == terminal["application_artifact_sha256"][case], "Q4 evidence changed"
    )
    if launch["source"] in {"natural", "development"}:
        require(
            file_sha(run / "approval.json") == launch["approval_sha256"]
            and file_sha(run / "allocation.json") == launch["allocation_receipt_sha256"]
            and _json(run / "assigned_first_visit.json")["split"] == ("development" if development(plan) else "train"),
            "unsigned Q4 source",
        )
        _check_grant(
            plan,
            launch,
            _json(run / "assigned_first_visit.json"),
            _json(run / "approval.json"),
            _json(run / "allocation.json"),
        )
    else:
        require(
            launch["source"] == "engineering_control"
            and plan["purpose"] == "engineering_control",
            "unassigned control",
        )
    states, blends = checkpoint_evidence(run.parent, run, launch)
    delivery = _json(run / "q4_delivery.json")
    require(
        states == delivery["states"] and blends == delivery["blends"],
        "inconsistent Q4 delivery",
    )
    if launch["source"] in {"natural", "development"}:
        require(set(blends) == set(SUFFIX), "missing native blends")
    for stage in SUFFIX:
        checkpoint = _json(run / f"worker_states/{stage}.json")
        path = run / checkpoint["path"]
        if stage in blends:
            require(
                file_sha(path.with_name(BLEND[stage])) == blends[stage], "changed blend"
            )
        require(
            path.resolve().is_relative_to(run.resolve())
            and file_sha(path) == checkpoint["sha256"]
            and visit_identity(checkpoint) == ids,
            "Q4 checkpoint changed",
        )
    room = (run / _json(run / "worker_states/returned.json")["path"]).parents[2]
    final = _json(run / _json(run / "worker_states/final.json")["path"])
    (state,) = final["rooms"].values()
    require(
        asset_hashes(room, state) == _json(run / "q4_delivery.json")["final_assets"],
        "changed final assets",
    )
    app = run / "application_dispatch" / case
    from .audit import read_ordered

    index = read_ordered(
        run,
        case,
        session,
        inventory_sha256=expected["worker_inventory.json"],
        ledger=_ledger(run),
        offline=launch["source"] == "engineering_control",
        service_receipt=run / "q4_service/service.json",
    )
    require(index == report["index"], "foreign Worker inventory")
    rows = []
    dispatches = []
    from ..slow_memory.repair_policy import designer_route

    continuous = any(
        r["path"].endswith("/qwen4/observation.py")
        for r in plan.get("source_files", [])
    )
    for entry in index:
        if target(entry["stage"], entry["role"], entry["event"]) or (
            continuous and designer_route(entry)
        ):
            rid = entry["request_id"]
            dispatch = _json(app / f"{rid}.dispatch.json")
            received = _json(app / f"{rid}.response.json")
            if continuous:
                require(
                    "designer_context" in dispatch
                    and all(
                        dispatch[k] == entry[k]
                        for k in ("stage", "role", "event", "decision_id")
                    ),
                    "missing Designer context",
                )
            row = read_call(
                run, dispatch, received, audit_attempts=True, q4_initial=continuous
            )
            require(
                row["response_sha256"] == entry["response_sha256"]
                and row["request_sha256"] == entry["request_sha256"]
                and [a["id"] for a in row["actions"]] == entry["call_ids"],
                "Q4 payload drift",
            )
            dispatches.append(dispatch)
            rows.append(row)
    from ..group_accounting import MUTATIONS
    from ..slow_memory.repair_edits import _digest

    writes = {
        f"q4_edits/{case}/{row['decision_id']}.{_digest(a['id'])}.edit.json"
        for row in rows
        for a in row["actions"]
        if not row.get("initial_audit_only") and a["name"] in MUTATIONS
    }
    require(
        writes == {path for path in expected if path.startswith("q4_edits/")},
        "missing or extra Q4 edit",
    )
    results = native_tool_results(rows, run, case, require_sdk=True)
    # The historical simulator had no send guard. Only its old source manifest
    # may omit both records. All real visits and all upgraded receipts are strict.
    legacy = launch["source"] == "engineering_control" and not any(
        r["path"].endswith("/designer_session.py") for r in plan.get("source_files", [])
    )
    if legacy and all(
        "designer_intent" not in d and "designer_binding" not in d for d in dispatches
    ):
        _feedback(rows, results)
    else:
        verify_dispatches(run, rows, dispatches, results, launch)
    return [row for row in rows if not row.get("initial_audit_only")]


def seal_bank(
    output: Path, launch: dict, bank: Path, expected: dict, phase: str
) -> None:
    """Record two independent reads of the five frozen files around execution."""
    from ..bank_admission import verify_bank_bytes
    from ..slow_memory.paired import digest as bank_digest

    require(phase in ("before", "after"), "invalid memory boundary")
    verify_bank_bytes(bank, expected)
    fingerprint = bank_digest(expected)
    require(
        fingerprint == launch["repair_policy"]["fast_sha256"], "bank policy mismatch"
    )
    record(
        output / f"q4_bank_{phase}.json",
        dict(
            **visit_identity(launch),
            phase=phase,
            fast_sha256=fingerprint,
            admission_sha256=file_sha(output / "bank_admission.json"),
        ),
    )


def finish(output: Path, launch: dict, *, root: Path | None = None) -> None:
    """Close the Worker index and pin the actual furniture and final room assets."""
    from .audit import reconcile
    from ..slow_memory.repair_boundaries import asset_hashes

    case = launch["target"]["case_id"]
    report = reconcile(output, case, launch["identity"])
    require(
        report["offline"] == (launch["source"] == "engineering_control"),
        "unexpected gateway mode",
    )
    states, blends = checkpoint_evidence(output.parent, output, launch)
    require(set(states) == set(SUFFIX), "incomplete delivery")
    if launch["source"] in {"natural", "development"}:
        require(set(blends) == set(SUFFIX), "missing native blend inputs")
    room = (output / _json(output / "worker_states/returned.json")["path"]).parents[2]
    house = _json(output / _json(output / "worker_states/final.json")["path"])
    if launch["source"] == "development":
        from .protection import check_delivery

        require(root is not None, "missing development source root")
        plan = _json(output / "visit_plan.json")
        require(file_sha(output / "visit_plan.json") == launch["plan_sha256"]
                and launch["target"] == plan["target"], "changed development plan")
        check_delivery(root, plan, house)
    (state,) = house["rooms"].values()
    record(
        output / "q4_delivery.json",
        dict(final_assets=asset_hashes(room, state), states=states, blends=blends),
    )


RESERVED = frozenset({"370", "434", "447", "464"})


def prepare(root: Path, plan: dict, policy: dict, output: Path, env: dict,
            *, step=lambda _: None) -> None:
    """Validate a new PI-bound TRAIN plan without starting a service."""
    from .launch import TREE, HSSD, BASE, source
    from ..policy_pair import _verified_file

    step("visit_binding")
    validate_roots(output, env)
    validate_binding(plan, policy)
    q = plan["q4_visit"]
    use = fields(plan)
    require(use, "new execution requires a precommitted purpose")
    receiver = use["use"]["purpose"] == "receiver"
    if receiver:
        from ..replay_provenance import inside
        from ..bank_admission import BANK_FILES
        parent = inside(root, plan["memory_dir"])
        require(all(not (parent/name).stat().st_mode & 0o222 for name in BANK_FILES)
                and not parent.stat().st_mode & 0o222,"receiver parent is writable")
    require(
        root.resolve() == TREE
        and (development(plan) or plan["purpose"] == "natural_first_visit")
        and not plan.get("prior_assignment")
        and plan["target"]["case_id"] not in RESERVED
        and plan["target"]["geometry_source"] == "fresh_text"
        and plan["fast_condition"] == ("certified_history" if receiver else "cold_empty")
        and plan["hard_limit_sec"] > 60
        and not Path(env["SCENEEXPERT_EVAL_COMPILED_INPUTS_DIR"]).exists()
        and digest(source()) == q["source_sha256"],
        "new cold Q4 TRAIN source required",
    )
    step("service_acceptance")
    acceptance = _json(_verified_file(root, q["service_acceptance"]))
    require(
        acceptance["scope"] == "q8_service_review"
        and acceptance["approved"] is True
        and acceptance["profile"] == profile()
        and acceptance["reviewer"]
        and all(
            acceptance[k] is True
            for k in ("dual_view", "long_history", "tools", "repair")
        ),
        "missing Q4 service acceptance",
    )
    step("mapping_review")
    mapping = _json(_verified_file(root, q["mapping_review"]))
    require(
        mapping["approved"] is True
        and mapping["reviewer"]
        and mapping["mapping"] == q["mapping"]
        and mapping["scope"] == "q4_inference_mapping",
        "unreviewed processor mapping",
    )
    from .processor import verify

    step("processor_inventory")
    actual = verify(root, plan["processor_path"])
    require(
        all(mapping["mapping"].get(k) == v for k, v in actual.items()),
        "unbound processor source, compatibility or GGUF",
    )
    require(
        not any(
            os.getenv(k) or env.get(k)
            for k in (
                "SCENEEXPERT_GROUP_DEPLOY",
                "SCENEEXPERT_CHOICE_FORK",
                "SCENEEXPERT_GROUP_OUTPUT",
            )
        ),
        "Q4 inherited an experimental intervention",
    )
    env.update(
        SCENEEXPERT_REASONING_PROVIDER="qwen",
        SCENEEXPERT_DATA_DIR=str(BASE / "data"),
        SCENEEXPERT_HSSD_DATA_DIR=str(HSSD),
        SCENEEXPERT_REQUIRE_LOCAL_OPENCLIP="1",
        SCENEEXPERT_OPENCLIP_CHECKPOINT=str(
            BASE / "data/openclip/DFN5B-CLIP-ViT-H-14-378/open_clip_pytorch_model.bin"
        ),
        HSSD_RETRIEVAL_BACKEND="clip",
        PYTHON_BIN=str(TREE / ".venv/bin/python"),
        SCENEEXPERT_MEMORY_EMBEDDING_MODEL_DIR="/mnt/afs/task3_2/share_model/Memory/bge-m3",
        OPENAI_API_KEY="local",
    )


def _check_grant(plan, launch, assignment, approval, allocation):
    """Check purpose, single-run approval and allocation against the same use digest."""
    use = fields(plan)
    dev = development(plan)
    if use:
        require(all(artifact["use_sha256"] == use["use_sha256"] for artifact in
                    (approval,allocation,launch,assignment))
                and launch["use"] == assignment["use"] == use["use"]
                and approval["reviewer"].strip().casefold() == plan["use_review"]["reviewer"].strip().casefold()
                and assignment["fast_condition"] == launch["fast_condition"] == plan["fast_condition"],
                "foreign pre-execution permission")
    require(
        approval.get("q4_scope") == VERSION
        and approval.get("reviewer")
        and approval.get("scope") == scope(plan)
        and approval.get("approved") is True
        and approval.get("authorized_arms") == ["base"]
        and plan["purpose"] == ("paired_engineering_only" if dev else "natural_first_visit")
        and launch["source"] == assignment["provenance"] == ("development" if dev else "natural")
        and assignment["split"] == ("development" if dev else "train")
        and assignment["policy_sha256"] == plan["behavior_policy"]["sha256"]
        and all(assignment[k] == v for k, v in plan["target"].items())
        and all(
            assignment[k] == plan[k] == launch[k]
            for k in ("assignment_id", "attempt_id")
        )
        and approval["plan_sha256"]
        == allocation["plan_sha256"]
        == launch["plan_sha256"]
        == assignment["launch_plan_sha256"]
        and allocation["arm"] == "base"
        and all(
            allocation[k] and allocation[k] == launch[k]
            for k in ("job_uid", "worker_uid")
        )
        and all(
            type(allocation[k]) is int and allocation[k] == v
            for k, v in dict(
                replicas=1,
                restarts=0,
                gpu_count=1,
                hard_limit_sec=plan["hard_limit_sec"],
            ).items()
        ),
        "missing Q4 execution grant or foreign allocation",
    )


def read_execution(args, plan: dict, launch: dict, assignment: dict, output: Path,
                   env: dict, *, step=lambda _: None) -> dict:
    """Read scoped permissions and actual volume capacity before any subprocess."""
    from .launch import _space

    step("scoped_grant")
    validate_roots(output, env)
    require(fields(plan), "missing Q4 execution use")
    approval = args.approval.read_bytes()
    allocation = args.allocation_receipt.read_bytes()
    _check_grant(plan, launch, assignment, json.loads(approval), json.loads(allocation))
    require(
        sha(args.plan.read_bytes()) == launch["plan_sha256"] and not output.exists(),
        "changed Q4 plan or reused attempt",
    )
    step("output_reservation")
    parent = next(p for p in output.parents if p.exists())
    _space(parent)
    require(parent.is_dir() and shutil.disk_usage(parent).free >= plan["minimum_free_bytes"],
            "output reservation")
    return dict(
        approval_sha256=sha(approval),
        allocation_receipt_sha256=sha(allocation),
    )


def execute(
    root, args, plan, launch, assignment, case, cmd, env, output, admission, bank
):
    """Start only after natural assignment checks and a separate scoped Q4 approval."""
    from .launch import check_deployment, owned_service, _scene, _space, source
    from ..policy_pair import _write_terminal

    launch.update(read_execution(args, plan, launch, assignment, output, env))
    check_deployment()
    output.parent.mkdir(parents=True, exist_ok=True)
    _space(output.parent)
    require(
        shutil.disk_usage(output.parent).free >= plan["minimum_free_bytes"],
        "output reservation",
    )
    output.mkdir(mode=0o700)
    log = output / "q4_service"
    log.mkdir()
    code = None
    error = "incomplete Q4 attempt"
    try:
        for path, name, pin in [
            (args.approval, "approval.json", launch["approval_sha256"]),
            (
                args.allocation_receipt,
                "allocation.json",
                launch["allocation_receipt_sha256"],
            ),
            (args.plan, "visit_plan.json", launch["plan_sha256"]),
        ]:
            data = path.read_bytes()
            require(sha(data) == pin, "input changed after approval")
            (output / name).write_bytes(data)
        record(output / "assigned_first_visit.json", assignment)
        (output / "bank_admission.json").write_bytes(admission)
        seal_bank(output, launch, bank, plan["memory_sha256"], "before")
        deadline = time.monotonic() + plan["hard_limit_sec"] - 60
        with owned_service(log, plan["service"]["port"], launch["identity"]) as (
            client,
            verify,
        ):
            with observe(output, launch, env, client, verify):
                _scene(cmd, env, log, deadline)
                code = 0
        seal_bank(output, launch, bank, plan["memory_sha256"], "after")
        from .processor import verify as verify_processor

        require(
            all(plan["q4_visit"]["mapping"].get(k) == v
                for k, v in verify_processor(root, plan["processor_path"]).items()),
            "processor changed during visit",
        )
        require(
            digest(source()) == plan["q4_visit"]["source_sha256"],
            "runtime source changed",
        )
        paths = case.artifacts(output)
        require(
            all(paths[k].is_file() for k in ("status", "trace", "render")),
            "incomplete final evidence",
        )
        finish(output, launch, root=root)
        error = None
    except Exception as exc:
        error = type(exc).__name__
        raise
    finally:
        _write_terminal(
            output,
            launch,
            code,
            assigned={launch["target"]["case_id"]: case},
            startup_error=error,
        )
    return code
