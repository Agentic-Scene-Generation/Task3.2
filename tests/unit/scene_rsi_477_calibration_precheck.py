"""Replay the released CPU precheck with synthetic ratings and an archived native 477 start."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

from scenesmith.scene_expert import group_trial as trial
from scenesmith.scene_expert.group_accounting import ledger
from scenesmith.scene_expert.group_capture import reference
from scenesmith.scene_expert.slow_memory.paired import digest, read_json, write_json
from tests.unit.scene_rsi_calibration_fixture import build


def probe(root, archive, output):
    output.mkdir(parents=True, exist_ok=False)
    checks = {
        "touch": None,
        "alternate": None,
        "separated": "signed contact",
        "points_outside": "signed contact",
        "unclear": "unknown independent TRAIN calibration",
        "different_rating_source": "changed control",
        "custodian": "ineligible independent reader",
        "outsider": "ineligible independent reader",
    }
    results = []
    original = read_json(archive / "inputs/allocation_plan.json")
    # This probe runs only preallocation; the fixture namespace never owns a Worker.
    space = Path(mkdtemp(prefix="synthetic_control477_", dir=root / "outputs"))
    for case, error in checks.items():
        scratch = output / case

        def put(name, value):
            path = scratch / name
            write_json(path, value)
            return reference(root, path)

        p = dict(original)
        p["pair_id"] = Path(space).name + "_" + case
        cohort = dict(
            tasks=[p["task"]],
            assignments={p["pair_id"]: ["source", p["task"]["family"], ["collect"]]},
        )
        p["cohort"] = put("experiment_cohort.json", cohort)
        p["bank"] = put(
            "bank.json",
            dict(read_json(archive / original["bank"]["path"]), cohort=p["cohort"]),
        )
        rule = read_json(archive / p["spec"]["mesh_rubric"]["path"])
        roster, rubric, measurement = build(
            root,
            scratch,
            Path(space) / case / "hydra/scene_407/room_fixture",
            rule,
            case,
        )
        p["reader_roster"] = roster
        p["spec"] = dict(p["spec"], mesh_rubric=rubric)
        p["source_files"] = [
            reference(root, root / f)
            for f in sorted(trial.CODE | trial.EXECUTION_CODE | trial.COLLECTION_CODE)
        ]
        pre = read_json(archive / original["prestate_review"]["path"])
        pre.update(
            reader_roster=roster,
            rubric=rubric,
            spec_sha256=digest(p["spec"]),
            reviewer={
                "alternate": "fixture alternate",
                "custodian": "fixture custodian",
                "outsider": "fixture outsider",
            }.get(case, rule["reviewer"]),
        )
        observed = read_json(archive / "prepared/measurement.json")
        observed["rubric_sha256"] = rubric["sha256"]
        proof = put("signed_candidate_measurement.json", observed)
        for obs in pre["observations"].values():
            obs["evidence"] = proof
        p["prestate_review"] = put("pre.json", pre)
        plan = put("plan.json", p)
        batch = put(
            "batch.json",
            dict(
                schema_version=trial.BATCH,
                kind="source",
                plans=[plan],
                cohort=p["cohort"],
            ),
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "scenesmith.scene_expert.group_worker",
                "precheck",
                "--plan",
                str(root / plan["path"]),
                "--batch",
                str(root / batch["path"]),
                "--precheck-dir",
                str(scratch / "dry"),
            ],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=240,
        )
        (scratch / "process.log").write_text(proc.stdout + proc.stderr)
        dry = read_json(scratch / "dry/dry.json")
        result = dict(
            case=case,
            exit_code=proc.returncode,
            ready=dry["ready"],
            reason=dry.get("reason"),
            gap_m=measurement["min_gap_m"],
            outcome=measurement["outcome"],
            dry=reference(root, scratch / "dry/dry.json"),
            ledger_exists=ledger(trial.output_dir(root, p, "collect")).exists(),
        )
        results.append(result)
        write_json(output / "prechecks.json", results)
        if (
            result["ledger_exists"]
            or ((error is None) != dry["ready"])
            or proc.returncode != (0 if error is None else 2)
            or (error and error not in str(result["reason"]))
        ):
            raise AssertionError(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    opts = cli.parse_args()
    probe(Path.cwd().resolve(), opts.archive.resolve(), opts.output.resolve())
