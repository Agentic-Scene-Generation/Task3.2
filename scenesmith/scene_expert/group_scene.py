"""Deploy a frozen decision in a fresh native scene only on an exact state/request match.

This estimates downstream transfer conditional on reproducing a registered prefix.
The original Qwen responses are executed by the real SDK and native tools again.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path

from scenesmith.scene_expert.group_capture import reference
from scenesmith.scene_expert.replay_provenance import bound_json
from scenesmith.scene_expert.slow_memory.paired import digest, read_json, write_json

_transport = ContextVar("group_replay_transport", default=None)


def transport():
    return _transport.get()


def validate_deployment(root, plan, arm):
    from scenesmith.scene_expert.group_trial import preflight, inspect, output_dir

    ref = plan["decision_plan"]
    decision = bound_json(root, ref, "source decision allocation")
    if (
        decision["kind"] != "decision"
        or decision["arm_order"] != ["verified", "resample"]
        or any(
            plan[k] != decision[k]
            for k in (
                "task",
                "backbone",
                "endpoint",
                "spec",
                "budget",
                "bank",
                "cohort",
                "source_files",
                "calibration",
            )
        )
        or decision["pair_id"] == plan["pair_id"]
    ):
        raise ValueError("scene assignment differs from its primary decision")
    preflight(root, decision, live=False)
    review = inspect(root, decision, ref["sha256"])
    if not review["ready"]:
        raise ValueError("paired native decisions are incomplete")
    result = review["arms"][arm]["decision"]
    delivery = result.get("delivery", {})
    if result.get("repair_grade") is not None:
        if not delivery.get("verified") or not delivery.get("returned_sha256"):
            raise ValueError("scene requires a verified safety-returned delivery")
        selected = delivery["slot"]
    else:
        selected = result["choice"]["index"]
    if type(selected) is not int or selected < 0:
        raise ValueError("scene has no dispatched delivery slot")
    output = output_dir(root, decision, arm)
    slot = output / f"slot_{selected:02}"
    return decision, slot, result


class Playback:
    """Replay the same model output only for its exact native messages and ordered tools."""

    def __init__(self, records, hint, seed, original):
        self.records, self.hint, self.seed, self.original = (
            records,
            hint,
            seed,
            original,
        )
        self.cursor = 0
        self.offset = None

    def reply(self, body):
        if self.cursor >= len(self.records):
            raise ValueError(
                "canonical Designer requested an unregistered continuation"
            )
        expected = self.records[self.cursor]["request"]
        message = {"role": "user", "content": self.hint}
        if self.cursor == 0:
            if body != self.original:
                return None
            self.offset = len(body["messages"])
        actual = dict(body, seed=self.seed)
        if self.hint:
            messages = actual["messages"]
            actual["messages"] = [
                *messages[: self.offset],
                message,
                *messages[self.offset :],
            ]
        if actual != expected:
            raise ValueError(
                "canonical follow-up differs from the selected candidate request"
            )
        response = self.records[self.cursor]["response"]
        self.cursor += 1
        return response


@contextmanager
def scene_transport(playback):
    import httpx

    class Delegate(httpx.AsyncBaseTransport):
        def __init__(self):
            self.native = httpx.AsyncHTTPTransport()

        async def handle_async_request(self, request):
            body = json.loads(request.content)
            reply = playback.reply(body)
            if reply is None:
                return await self.native.handle_async_request(request)
            return httpx.Response(200, json=reply, request=request)

        async def aclose(self):
            await self.native.aclose()

    token = _transport.set(Delegate)
    try:
        yield
    finally:
        _transport.reset(token)


async def deploy(invoke, owner, *, role, event, **kwargs):
    import os
    from scenesmith.scene_expert.slow_memory.paired_runtime import json_value

    out = Path(os.environ["SCENEEXPERT_GROUP_OUTPUT"])
    root = Path(os.environ["PROJECT_ROOT"]).resolve()
    plan, launch = read_json(out / "plan.json"), read_json(out / "launch.json")
    if (out / "deployment.json").exists():
        return await invoke(owner, role=role, event=event, **kwargs)
    decision = bound_json(root, plan["decision_plan"], "frozen decision")
    snapshot = bound_json(root, decision["snapshot"], "frozen prestate")
    if event != snapshot.get("group_designer_event", "request_initial_design"):
        return await invoke(owner, role=role, event=event, **kwargs)
    _, slot, _ = validate_deployment(root, plan, launch["arm"])
    records = read_json(slot / "http_bodies.json")
    if not records:
        raise ValueError("selected response stream is absent")
    wire = bound_json(root, decision["request"], "shared request")
    hint = read_json(slot.parent / "selection.json")["text"]
    replay = Playback(records, hint, read_json(slot / "reservation.json")["seed"], wire)
    original_reply = replay.reply

    def checked(body):
        if replay.cursor == 0 and digest(
            json_value(owner.scene.to_state_dict())
        ) != digest(snapshot["state"]):
            return None
        return original_reply(body)

    replay.reply = checked
    with scene_transport(replay):
        result = await invoke(owner, role=role, event=event, **kwargs)
    if replay.cursor:
        actual = digest(json_value(owner.scene.to_state_dict()))
        native = read_json(slot / "B/result.json")
        if replay.cursor != len(records) or actual != native["raw_state_hash"]:
            raise ValueError("live trajectory diverged from the selected raw endpoint")
        write_json(
            out / "deployment.json",
            dict(
                **launch,
                event=event,
                slot=slot.name,
                raw_state_sha256=actual,
                decision_plan=plan["decision_plan"],
                replay=reference(root, slot / "http_bodies.json"),
                calls=len(records),
            ),
        )
    return result


def measure_final_group(scene_dir, rooms, cfg_dict):
    """Measure the same living room used to assemble the canonical final house."""
    import os
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from scenesmith.scene_expert.group_capture import save_endpoint

    root = Path(os.environ["PROJECT_ROOT"]).resolve()
    out = Path(os.environ["SCENEEXPERT_GROUP_OUTPUT"]).resolve()
    if len(rooms) != 1 or not Path(scene_dir).resolve().is_relative_to(out):
        raise ValueError("group measurement requires its assigned single-room house")
    cfg = dict(
        cfg_dict["furniture_agent"],
        scenebenchmark_critic=cfg_dict["experiment"]["scenebenchmark_critic"],
    )
    owner = SimpleNamespace(scene=next(iter(rooms.values())), cfg=OmegaConf.create(cfg))
    path = Path(scene_dir) / "group_endpoint"
    refs = save_endpoint(root, path, "final", owner)
    write_json(
        path / "binding.json",
        dict(
            **read_json(out / "launch.json"),
            endpoint=refs,
            house=reference(root, Path(scene_dir) / "combined_house/house.blend"),
        ),
    )


def final_group(root, plan, out, terminal, ref):
    from scenesmith.scene_expert.group_evidence import endpoint

    binding = bound_json(root, ref, "final group binding")
    scene = assigned_scene(plan).artifacts(out)["status"].parent
    if any(
        binding[k] != terminal[k]
        for k in ("run_id", "arm", "plan_sha256", "job_uid", "worker_uid")
    ) or binding["house"] != reference(root, scene / "combined_house/house.blend"):
        raise ValueError("final measurement belongs to a different house or Worker")
    data = {}
    for name, original in binding["endpoint"].items():
        if (root / original["path"]).resolve() != (
            scene / "group_endpoint" / f"final_{name}.json"
        ).resolve():
            raise ValueError("unassigned final group measurement")
        data[name] = bound_json(root, original, "final group " + name)
    raw, report, proof = data["state"], data["report"], data["proof"]
    if (
        digest(raw) != proof["raw_state_sha256"]
        or digest(raw) != proof["evaluation_state_sha256"]
        or digest(report) != proof["report_sha256"]
        or digest(report["case_pack"]["physics_evidence"]) != proof["physics_sha256"]
    ):
        raise ValueError("final group state differs from native measurement")
    return endpoint(report, raw, plan["spec"])


def checkpoint_refs(root, output):
    directory = output / "decision_checkpoint"
    files = dict(
        snapshot="snapshot.json",
        request="A/first_request.json",
        observation="pre_report.json",
        boundary="decision_boundary.json",
        proof="pre_proof.json",
    )
    return {
        name: reference(root, directory / path)
        for name, path in files.items()
        if (directory / path).is_file()
    }


def assigned_scene(plan):
    from scenesmith.scene_expert.policy_pair import AssignedCase

    task = plan["task"]
    return AssignedCase(int(task["task_id"]), task["prompt"])


def scene_artifacts(root, plan, output):
    case = assigned_scene(plan)
    files = case.artifacts(output)
    files["group_endpoint"] = files["status"].parent / "group_endpoint/binding.json"
    files.update(
        registry=output / "assigned_cases.csv", deployment=output / "deployment.json"
    )
    return {
        k: reference(root, path)
        for k, path in files.items()
        if k != "selector" and path.is_file()
    }


def official_relation(root, plan, arm, terminal, ref):
    """Read the official OORel MetricResult data keyed by the exact original spec."""
    allocation = bound_json(root, ref, "official evaluator execution")
    if (
        allocation["scorer"] != plan["official_scorer"]
        or any(allocation[k] != terminal[k] for k in ("arm", "plan_sha256", "run_id"))
        or allocation["task_id"] != plan["task"]["task_id"]
    ):
        raise ValueError(
            "official result uses a different scorer, house assignment or task"
        )
    bound_json(root, allocation["scorer"], "frozen official scorer configuration")
    group = bound_json(
        root, terminal["artifacts"]["group_endpoint"], "native final measurement"
    )
    if allocation["house"] != group["house"]:
        raise ValueError("official evaluator input differs from the measured house")
    data = bound_json(
        root, allocation["raw_metric_result"], "official OORel MetricResult"
    )["data"]
    entries = [
        value
        for spec, value in data.items()
        if spec.strip() == plan["spec"]["official_group"].strip()
    ]
    if len(entries) > 1:
        raise ValueError("repeated official group requirement")
    if (
        not entries
        or not isinstance(entries[0], dict)
        or type(entries[0].get("satisfied")) is not bool
    ):
        return dict(state="skipped_or_unscored", value=None, source=ref)
    official = entries[0]["satisfied"]
    if entries[0].get("mapped_relationship_types") == "Skipped":
        return dict(
            state="mapping_skipped", official_value=official, value=None, source=ref
        )
    return dict(state="scored", official_value=official, value=official, source=ref)


def reviewed_scene(root, plan, sha, arms, blind):
    """Retain known native failures even if no intervention or blind verdict exists."""
    import csv
    from scenesmith.scene_expert.policy_pair import (
        NativeCase,
        _native_case,
        _reviewed_primary,
    )
    from scenesmith.scene_expert.group_trial import output_dir

    case = assigned_scene(plan)
    key = plan["task"]["task_id"]
    native, terminals, gaps = {}, {}, {}
    official = read_json(blind).get("official_oor", {}) if blind else {}
    if set(official) - set(arms):
        raise ValueError("official result names an unassigned arm")
    for arm, row in arms.items():
        out = output_dir(root, plan, arm)
        if "terminal" not in row:
            native[key, arm] = NativeCase(None, "missing_terminal", {})
            continue
        terminal = row["terminal"]
        refs = terminal["artifacts"]
        digests = {name: v["sha256"] for name, v in refs.items()}
        terminals[arm] = dict(terminal, case_artifact_sha256={key: digests})
        if "registry" in refs:
            with (out / "assigned_cases.csv").open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                registry = list(csv.DictReader(handle))
            if len(registry) != 1 or any(
                registry[0].get(k) != v
                for k, v in dict(
                    case_id=key,
                    scene_index=str(case.scene_index),
                    prompt=case.prompt,
                    batch_id=case.batch_id,
                ).items()
            ):
                raise ValueError(
                    "native full-scene roster differs from the registered case"
                )
            fact = _native_case(case, {}, out, digests)
        else:
            fact = NativeCase(None, "missing_native_assignment", {})
        native[key, arm] = fact
        row["deployed"] = "deployment" in refs
        if row["deployed"]:
            _, slot, _ = validate_deployment(root, plan, arm)
            dep = bound_json(root, refs["deployment"], "native scene deployment")
            if (
                any(
                    dep.get(k) != terminal[k]
                    for k in ("plan_sha256", "run_id", "arm", "worker_uid", "job_uid")
                )
                or dep["decision_plan"] != plan["decision_plan"]
                or dep["slot"] != slot.name
                or dep["replay"] != reference(root, slot / "http_bodies.json")
                or dep["raw_state_sha256"]
                != read_json(slot / "B/result.json")["raw_state_hash"]
            ):
                raise ValueError("scene received a different decision")
        if not row["deployed"] or terminal["exit_code"] != 0:
            gaps[arm] = "intervention_not_reached_or_worker_incomplete"
        if "group_endpoint" in refs:
            row["strict"] = final_group(
                root, plan, out, terminal, refs["group_endpoint"]
            )
        row["official_oor"] = (
            official_relation(root, plan, arm, terminal, official[arm])
            if (arm in official and fact.complete is True and "group_endpoint" in refs)
            else dict(state="unavailable", value=None)
        )
        row["native_reason"] = fact.reason
    reviewed = _reviewed_primary(
        root,
        blind,
        sha,
        dict(plan, cases=[{"id": key}]),
        ("resample", "verified"),
        {key: case},
        native,
        terminals,
        gaps,
    )
    from scenesmith.scene_expert.paired_inference import summarize_binary

    for arm, row in arms.items():
        result = reviewed["case_outcomes"][key][arm]
        if result["native_complete"] is False:
            continue
        measured = row.get("strict", {})
        guard = [
            measured.get("target", "unknown"),
            measured.get("physics", "unknown"),
            *measured.get("protected", {}).values(),
        ]
        if result["passed"] is not None:
            if "fail" in guard:
                result["passed"] = False
            elif "unknown" in guard and result["passed"] is True:
                result["passed"] = None
    values = reviewed["case_outcomes"][key]
    reviewed.update(
        summarize_binary([(values["resample"]["passed"], values["verified"]["passed"])])
    )
    reviewed["by_arm"] = {
        a: dict(
            passed=int(v["passed"] is True),
            failed=int(v["passed"] is False),
            unknown=int(v["passed"] is None),
        )
        for a, v in values.items()
    }
    # A version-1 or absent blind review can never certify a completed scene.
    ready = not reviewed["conflicts"] and all(
        native[key, arm].complete is False
        or reviewed["blind_identity_verified"]
        and reviewed["case_outcomes"][key][arm]["passed"] is not None
        for arm in arms
    )
    return dict(
        kind="scene",
        scope=plan["scope"],
        schema_version=plan["schema_version"],
        plan_sha256=sha,
        arm_order=plan["arm_order"],
        arms=arms,
        ready=ready,
        primary=reviewed,
    )
