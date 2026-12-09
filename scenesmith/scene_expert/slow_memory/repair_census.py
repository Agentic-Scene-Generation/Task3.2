"""Account for historical SceneRSI allocations before selecting any training rows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean

from scenesmith.scene_expert.prospective_sources import training_sources, verified_bytes

CONTROL = Path("tmp/sceneexpert_loop")
METADATA = Path(
    "tmp/local_only/pi_evidence/20261209_independent_sources_v1/assignment_metadata.json"
)
H_STATES = ("yes", "no", "unknown")
S_STATES = ("success", "failure", "unknown")


def ref(path: Path) -> dict:
    """Return a project-relative reference without copying the original."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": path.as_posix(), "sha256": digest}


def cross_table(rows: list[dict]) -> dict:
    """Keep measured zero distinct from unobserved outcomes."""
    counts = Counter((row["reach"], row["delivery"]) for row in rows)
    return {h: {s: counts[h, s] for s in S_STATES} for h in H_STATES}


def reach_interval(rows: list[dict]) -> list[float] | None:
    """Finite-frame identification bounds with equal family weight."""
    groups = defaultdict(list)
    for row in rows:
        if (
            not row.get("family")
            or row["reach"] not in H_STATES
            or row["delivery"] not in S_STATES
        ):
            raise ValueError("invalid family, reach or outcome")
        groups[row["family"]].append(row)
    if not groups:
        return None
    return [
        mean(
            mean(r["reach"] == "yes" and r["delivery"] == "failure" for r in g)
            for g in groups.values()
        ),
        mean(
            mean(r["reach"] != "no" and r["delivery"] != "success" for r in g)
            for g in groups.values()
        ),
    ]


def archive_index() -> list[dict]:
    """Read all allocation metadata in the frozen index, never held-out outcomes."""
    index = json.loads(
        verified_bytes(
            METADATA, "a42e4d87b68a044c285681296a7f54aea105ce1d8c4f195a96e127ae9b363227"
        )
    )
    output = []
    for name, digest in sorted(index["metadata_files"].items()):
        path = Path(name)
        data = verified_bytes(path, digest)
        if path.suffix == ".csv":
            records = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
            kind = "assigned_csv"
        else:
            value = json.loads(data)
            kind = "registry" if path.name == "campaign.json" else "selected"
            records = value["tasks"] if kind == "registry" else value
        if not isinstance(records, list):
            raise ValueError(f"unexpected allocation format: {name}")
        # Registries describe available tasks, including sealed splits. They are
        # not a list of attempted runs. Keep selections separate from assignments.
        fields = (
            "task_id",
            "sceneeval_id",
            "dataset_task_id",
            "dataset_namespace",
            "split",
            "task_family",
            "raw_row_sha256",
            "case_id",
            "scene_index",
        )
        output.append(
            {
                "path": name,
                "sha256": digest,
                "kind": kind,
                "count": len(records),
                "records": (
                    [{k: r[k] for k in fields if k in r} for r in records]
                    if kind != "registry"
                    else []
                ),
            }
        )
    return output


def selected_archive_reach(index: list[dict]) -> dict:
    """Inspect only old official TRAIN selections with authorized medium/hard assignments.

    These are selected DPO-source runs. An answered repair is affirmative
    evidence of reach; a missing payload is not a witnessed absence. Keep the
    external controlled sources and serialized branch outcomes sealed.
    """
    rows = []
    for entry in index:
        if entry["kind"] != "selected":
            continue
        selected = Path(entry["path"])
        cases = selected.parent / "runs/assigned_cases.csv"
        case_rows = []
        if cases.is_file():
            with cases.open(encoding="utf-8-sig", newline="") as stream:
                case_rows = list(csv.DictReader(stream))
        for t in json.loads(verified_bytes(selected, entry["sha256"])):
            if (
                t["split"] != "train"
                or t.get("dataset_namespace", "sceneeval500") != "sceneeval500"
                or t["difficulty"] not in {"medium", "hard"}
                or int(t["sceneeval_id"]) <= 100
                or int(t["sceneeval_id"]) == 411
            ):
                continue
            matches = [
                c
                for c in case_rows
                if c["prompt"] == t["prompt"]
                and int(c["case_id"]) == int(t["sceneeval_id"])
            ]
            if len(matches) > 1:
                raise ValueError("ambiguous selected archive allocation")
            calls = []
            row = dict(
                selection=entry["path"],
                selection_sha256=entry["sha256"],
                task=t["sceneeval_id"],
                namespace="sceneeval500",
                split="train",
                difficulty=t["difficulty"],
                prompt_sha256=hashlib.sha256(t["prompt"].encode()).hexdigest(),
                reach="unknown",
                delivery="unknown",
                calls=calls,
            )
            rows.append(row)
            if not matches:
                row["reason"] = "no matching Worker assignment"
                continue
            case = matches[0]
            row["cases"] = ref(cases)
            if not re.fullmatch(r"batch_\d+", case["batch_id"]):
                raise ValueError("invalid archive batch")
            scene = (
                cases.parent
                / "critic_on"
                / case["batch_id"]
                / "hydra"
                / f"scene_{int(case['scene_index']):03d}"
            )
            row["complete_house_present"] = (
                scene / "combined_house/house_state.json"
            ).is_file()
            row["reason"] = (
                "no independently certified whole-room endpoint for this selection"
            )
            for f in sorted(
                (scene / "scene_expert/audit/llm_payloads").glob(
                    "*designer_request_design_change.json"
                )
            ):
                body = f.read_bytes()
                event = json.loads(body)
                if (
                    (event.get("stage"), event.get("agent_role"), event.get("event"))
                    != ("furniture", "designer", "request_design_change")
                    or event.get("error")
                    or not (event.get("output") or event.get("raw_response"))
                ):
                    continue
                row["reach"] = "yes"
                trace = event.get("agent_trace") or {}
                results = {
                    r["tool_call_id"]: r.get("output")
                    for r in trace.get("tool_results", [])
                    if r.get("tool_call_id")
                }
                moves = []
                for action in trace.get("tool_calls") or []:
                    fn = action.get("function", {})
                    if (
                        fn.get("name") != "move_furniture_tool"
                        or action.get("id") not in results
                    ):
                        continue
                    args = fn.get("arguments")
                    args = json.loads(args) if isinstance(args, str) else args
                    if (
                        not isinstance(args, dict)
                        or not {"object_id", "x", "y"} <= args.keys()
                    ):
                        continue
                    moves.append(
                        dict(
                            call_id=action["id"],
                            arguments=args,
                            returned=results[action["id"]],
                        )
                    )
                calls.append(
                    dict(
                        path=f.as_posix(),
                        sha256=hashlib.sha256(body).hexdigest(),
                        recorded_moves_with_returns=len(moves),
                        first_move=moves[0] if moves else None,
                        sdk_input_items=len(trace.get("run_input") or []),
                    )
                )
    return dict(
        selections=rows,
        attempted_selection_table=cross_table(rows),
        distinct_tasks=len({r["task"] for r in rows}),
        population_denominator=None,
    )


def session_shape(path: Path) -> dict | None:
    """Read a sealed SQLite original without materializing image or tool payloads."""
    if not path.is_file() or any(
        Path(str(path) + s).exists() and Path(str(path) + s).stat().st_size
        for s in ("-wal", "-journal")
    ):
        return None
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        sessions = db.execute(
            "SELECT count(distinct session_id) FROM agent_messages"
        ).fetchone()[0]
        if sessions != 1:
            return None
        rows = db.execute(
            """
            SELECT json_extract(message_data, '$.role'), json_extract(message_data, '$.type'),
                   json_extract(message_data, '$.name'), json_extract(message_data, '$.call_id'),
                   CASE WHEN json_extract(message_data, '$.role') = 'user'
                        THEN substr(json_extract(message_data, '$.content'), 1, 80) END
            FROM agent_messages ORDER BY id
        """
        ).fetchall()
        moves = []
        for cid, args, reply in db.execute(
            """
                SELECT json_extract(c.message_data,'$.call_id'), json_extract(c.message_data,'$.arguments'),
                       json_extract(r.message_data,'$.output')
                FROM agent_messages c JOIN agent_messages r ON c.session_id=r.session_id AND c.id<r.id
                AND json_extract(c.message_data,'$.call_id')=json_extract(r.message_data,'$.call_id')
                WHERE json_extract(c.message_data,'$.name')='move_furniture_tool'
                AND json_extract(r.message_data,'$.type')='function_call_output'
                ORDER BY c.id"""
        ):
            moves.append(
                {"call_id": cid, "arguments": json.loads(args), "tool_return": reply}
            )
    calls = [(name, cid) for _, kind, name, cid, _ in rows if kind == "function_call"]
    returns = [cid for _, kind, _, cid, _ in rows if kind == "function_call_output"]
    return {
        "source": ref(path),
        "native_move_receipts": moves,
        "users": [v for role, _, _, _, v in rows if role == "user"],
        "calls": [name for name, _ in calls],
        "closed": bool(calls)
        and len(set(cid for _, cid in calls)) == len(calls)
        and Counter(cid for _, cid in calls) == Counter(returns),
    }


def inspect_reach(scene: Path) -> tuple[str, dict]:
    payloads = []
    for f in sorted(
        (scene / "scene_expert/audit/llm_payloads").glob("*designer*.json")
    ):
        x = json.loads(f.read_bytes())
        if x.get("stage") == "furniture" and x.get("agent_role") == "designer":
            payloads.append(
                {
                    "event": x["event"],
                    "answered": bool(x.get("output") or x.get("raw_response")),
                    "source": ref(f),
                }
            )
    evidence = {"designer_events": payloads}
    if any(x["answered"] and x["event"] == "request_design_change" for x in payloads):
        return "yes", evidence
    rooms = list(scene.glob("room_*/*.db"))
    designers = [p for p in rooms if p.name == "designer.db"]
    if len(designers) == 1:
        d = session_shape(designers[0])
        p = session_shape(designers[0].with_name("planner.db"))
        evidence.update(designer_session=d, planner_session=p)
        if (
            d
            and p
            and d["closed"]
            and p["closed"]
            and len(d["users"]) == 1
            and str(d["users"][0]).startswith("Create the initial furniture layout")
            and "request_initial_design" in p["calls"]
            and "finish_stage" in p["calls"]
            and "request_design_change" not in p["calls"]
            and {x["event"] for x in payloads} == {"request_initial_design"}
        ):
            return "no", evidence
    return "unknown", evidence


def inspect_delivery(scene: Path, directory: Path, task: dict) -> tuple[str, dict]:
    status = scene / "scene_status.json"
    evidence = {}
    if status.is_file():
        value = json.loads(status.read_bytes())
        if value["prompt"] != task["prompt"]:
            raise ValueError("scene status belongs to a different task")
        evidence.update(
            status=ref(status),
            native_status=value["status"],
            run_id=value.get("run_id"),
        )
        if value["status"] == "failed" and value.get("failure") and value.get("error"):
            return "failure", dict(evidence, reason=value["error"])
    review = directory / "terminal_scientific_review_v1/review.json"
    if not review.is_file():
        return "unknown", evidence
    x = json.loads(review.read_bytes())
    admission = x.get("raw_input_admission") or x["scientific_admission"]
    if (
        admission["raw_row_sha256"] != task["raw_row_sha256"]
        or admission["dataset_namespace"] != task["dataset_namespace"]
    ):
        raise ValueError("terminal review belongs to a different task")
    originals = x.get("original_evidence") or x["full_original_evidence_read"]
    house = scene / "combined_house/house_state.json"
    href = ref(house)
    if href not in originals.values():
        raise ValueError("terminal review does not authenticate this returned house")
    evidence.update(
        house=href,
        review=ref(review),
        missing=admission.get("missing"),
        complete_settings=admission.get(
            "complete_settings", admission.get("complete_place_settings")
        ),
        required_settings=admission.get(
            "required_settings", admission.get("required_place_settings")
        ),
    )
    deficit = (
        evidence["required_settings"] is not None
        and evidence["complete_settings"] < evidence["required_settings"]
    )
    if evidence["missing"] or deficit:
        return "failure", evidence
    return "unknown", evidence


def historical_attempts() -> list[dict]:
    campaign = Path("outputs/slow_memory/qwen38_extended210_162/campaign.json")
    roster = json.loads(
        verified_bytes(
            campaign, "4ed67bf90659b377b868eb16c5f6b7efae7e8062f38742159216592f47aa2345"
        )
    )
    tasks = {r["dataset_task_id"]: r for r in roster["tasks"] if r["split"] == "train"}
    output = []
    for plan in sorted(CONTROL.glob("scene_native_readiness_extended210_*/plan.json")):
        if not re.fullmatch(
            r"scene_native_readiness_extended210_\d+", plan.parent.name
        ):
            continue  # Backup revisions do not allocate another visit.
        x = json.loads(plan.read_bytes())
        (task_id,) = x["assigned_dataset_task_ids"]
        task = tasks[task_id]
        protocol = x["method_protocol"]
        if (
            protocol["dataset_namespace"] != task["dataset_namespace"]
            or protocol["raw_row_sha256"] != task["raw_row_sha256"]
            or protocol["full_original_prompt"] != task["prompt"]
            or protocol["split"].lower() != "train"
        ):
            raise ValueError(f"unbound historical assignment: {plan}")
        scene = (
            Path(x["collection_root"])
            / "attempts/full_native/critic_on/batch_001/hydra/scene_000"
        )
        case = plan.parent / f"full_TRAIN{task_id}_native_case.csv"
        with case.open(encoding="utf-8-sig", newline="") as stream:
            (entry,) = csv.DictReader(stream)
        if (
            entry["Description"] != task["prompt"]
            or entry["SourceRowSHA256"] != task["raw_row_sha256"]
        ):
            raise ValueError("allocation CSV differs from the original")
        h, he = inspect_reach(scene)
        s, se = inspect_delivery(scene, plan.parent, task)
        terminal = Path(x["control_root"]) / "terminal.json"
        timing = {}
        if terminal.is_file():
            end = json.loads(terminal.read_bytes())
            if end["plan_sha256"] != ref(plan)["sha256"]:
                raise ValueError("terminal attempt differs from assigned plan")
            timing = {
                k: end.get(k)
                for k in (
                    "job_uid",
                    "worker_uid",
                    "native_exit_code",
                    "native_elapsed_seconds",
                    "elapsed_seconds",
                )
            }
            timing["source"] = ref(terminal)
            if (
                s == "unknown"
                and type(end.get("native_exit_code")) is int
                and end["native_exit_code"] != 0
                and end.get("canonical_full_stage_artifacts_and_invocations_present")
                is False
                and not (scene / "combined_house/house_state.json").exists()
            ):
                s, se = "failure", dict(
                    se, reason="sealed terminal: incomplete five-stage delivery"
                )
        output.append(
            dict(
                task=task_id,
                family=task["task_family"],
                namespace=task["dataset_namespace"],
                raw_row_sha256=task["raw_row_sha256"],
                attempt=x["attempt"],
                run=x["run_id"],
                arm=x["candidate_model_roles"],
                seed=x["fixed_seed"],
                limit_s=x["native_deadline_seconds"],
                plan=ref(plan),
                case=ref(case),
                protocol=x["method_protocol_sha256"],
                runtime_inputs=x["runtime_inputs_sha256"],
                reach=h,
                delivery=s,
                reach_evidence=he,
                delivery_evidence=se,
                execution=timing,
            )
        )
    if not output:
        raise ValueError("missing historical allocation frame")
    return output


def carrier_evidence() -> dict:
    source = CONTROL / "pi_v12_2325_20261209151928/context/carriers.json"
    carriers = json.loads(
        verified_bytes(
            source, "23de591d55ea7ebba21e0877b5e1117b32ef16f7be17b89a048da1918124e670"
        )
    )
    bindings = training_sources(Path.cwd())
    results = {}
    for key, c in carriers.items():
        binding = bindings[key]
        path = Path(c["historical_train_state"])
        state = json.loads(verified_bytes(path, c["state_file_sha256"]))
        geometry = state["room_geometry"]
        (door,) = [
            item for item in geometry["openings"] if item["opening_type"] == "door"
        ]
        if (
            door["opening_id"] != c["real_door_id"]
            or door["width"] != c["real_door_width"]
            or door["center_world"] != c["real_door_center"]
            or binding["original"]["Description"] != c["original_prompt"]
            or binding["task"]["family"] != c["family"]
        ):
            raise ValueError("carrier and protected source disagree")
        results[key] = dict(
            source=ref(path),
            door=door,
            original=binding["original"],
            prospective_addition=binding["addition"],
            parent=binding["task"]["parent_sha256"],
            object_ids=sorted(state["objects"]),
            delivery="unknown",
        )
    return results


def exposed_replay() -> dict:
    """Keep the fixed-response fork and its measured local endpoint out of the denominator."""
    path = CONTROL / "pi_v11_110a553_tnOEpfsJ/controls/fork/result.json"
    x = json.loads(
        verified_bytes(
            path, "6abb17df2fb4f62caba7ecd5055809d5abca9a92625f65c364e14d011cff137d"
        )
    )
    return {
        "source": ref(path),
        "provenance": "fixed_response_replay",
        "delivery": "unknown",
        "endpoint": "safety_returned.v1",
        "arms": x["checked_slots"],
        "checkpoint": x["checkpoint"],
        "worker_calls": x["worker_network"],
        "branch_calls": x["branch_network"],
        "natural_target_moves": 0,
    }


def census() -> dict:
    """Construct a bounded historical ledger and keep retries beneath their task."""
    archive = archive_index()
    rows = historical_attempts()
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
    # First assigned visit, chosen before reading any result. Later methods or
    # retries cannot retroactively replace its outcome.
    first = [min(visits, key=lambda r: r["attempt"]) for visits in by_task.values()]
    return dict(
        schema="sceneexpert.repair_census.v1",
        assignment_frame="extended210 full native readiness plans",
        archive_metadata=archive,
        selected_dpo_archive=selected_archive_reach(archive),
        task_visits={str(k): v for k, v in by_task.items()},
        first_visit_table=cross_table(first),
        attempt_table=cross_table(rows),
        unique_tasks=len(first),
        families=len({r["family"] for r in first}),
        descriptive_first_visit_bounds=reach_interval(first),
        population_upper_95=None,
        representative_natural_denominator=None,
        historical_reached_and_verified=sum(
            r["reach"] == "yes" and r["delivery"] == "success" for r in rows
        ),
        current_policy_success_rate=None,
        carriers=carrier_evidence(),
        exposed_407=exposed_replay(),
    )


def main() -> None:
    """Emit an in-place review snapshot without updating the source archives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = json.dumps(census(), indent=2, ensure_ascii=False).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(data)


if __name__ == "__main__":
    main()
