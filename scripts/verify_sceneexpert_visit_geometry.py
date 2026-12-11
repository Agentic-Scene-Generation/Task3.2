"""Recompute input lineage on AFS from a reviewed selection index. Never read holdout outcomes."""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import runpy
import tempfile

import pytest

from scenesmith.scene_expert.geometry_lineage import (
    SHELL_VERSION, geometry_digest, historical_keys, verify_historical_inputs,
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def check_geometry(geometry):
    equal, distinct = 0, 0
    for record in geometry.values():
        raw = Path(record["raw"]["path"]).read_bytes()
        assert digest(raw) == record["raw"]["sha256"]
        house = json.loads(raw)
        key = geometry_digest(house)
        for i in range(len(house["layout"]["placed_rooms"][0]["walls"])):
            copy = deepcopy(house)
            wall = copy["layout"]["placed_rooms"][0]["walls"][i]
            a, b = wall["start_point"], wall["end_point"]
            wall.update(start_point=b, end_point=a)
            for opening in wall["openings"]:
                opening["position_along_wall"] = math.dist(a, b) - opening["position_along_wall"]
            assert geometry_digest(copy) == key
            equal += 1
        for field in ("width", "sill_height", "position_along_wall"):
            copy = deepcopy(house)
            op = next(op for wall in copy["layout"]["placed_rooms"][0]["walls"] for op in wall["openings"])
            op[field] += .01
            assert geometry_digest(copy) != key
            distinct += 1
    return dict(reversals=equal, centimeter_changes=distinct)


def audit(args):
    root = Path.cwd()
    groups = defaultdict(list)
    index = json.loads(args.history.read_bytes())
    for selection in index["selections"]:
        case = selection["case_id"]
        assert digest(Path(selection["selection"]).read_bytes()) == selection["selected_sha"]
        for arm in selection["arms"] or [{}]:
            row = dict(run_id=arm.get("config", selection["selection"]), status="missing", potential_overlaps=[])
            groups[case].append(row)
            if not arm:
                continue
            config = Path(arm["config"])
            assert digest(config.read_bytes()) == arm["config_sha"]
            if not arm.get("parent_path"):
                continue
            parent = Path(arm["parent_path"])
            copy = config.parents[1] / ("scene_" + case.zfill(3)) / "house_layout.json"
            row.update(path=str(parent), copy_path=str(copy))
            if not parent.is_file() or not copy.is_file():
                continue
            raw = parent.read_bytes()
            copy_sha = digest(copy.read_bytes())
            row.update(raw_sha256=digest(raw), copy_sha256=copy_sha)
            if (row["raw_sha256"] != arm["parent_file_sha"] or copy_sha != arm.get("consumed_copy_sha")
                    or copy_sha != row["raw_sha256"]):
                row["status"] = "mismatch"
                continue
            row.update(status="verified", shell_sha256=geometry_digest({"layout": json.loads(raw)}),
                       shell_version=SHELL_VERSION)
    for case, history in groups.items():
        groups[case] = verify_historical_inputs(root, {"historical_inputs": history})["historical_inputs"]
    history = groups["477"]
    protected = historical_keys({"historical_inputs": history})
    assert len(protected) == 5
    check = runpy.run_path("tests/unit/test_success_trajectory.py")["check_protected_original"]
    matched = set()
    for row in history:
        for source in ([row] if row["status"] == "verified" else row.get("possible_shells", [])):
            key = source["shell_sha256"]
            if key not in matched:
                with tempfile.TemporaryDirectory() as d, pytest.MonkeyPatch.context() as env:
                    check(Path(d), env, json.loads(Path(source["path"]).read_bytes()), protected)
                matched.add(key)
    assert matched == protected
    unrelated = next(row for row in groups["371"] if row["status"] == "verified"
                     and row["shell_sha256"] not in protected)
    with tempfile.TemporaryDirectory() as d, pytest.MonkeyPatch.context() as env:
        check(Path(d), env, json.loads(Path(unrelated["path"]).read_bytes()), protected, overlap=False)
    result = dict(version=SHELL_VERSION, historical_inputs=groups, protected_477_matches=len(matched),
                  **check_geometry(json.loads(args.geometry.read_bytes())))
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
    print({k: v for k, v in result.items() if k != "historical_inputs"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "geometry", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    audit(parser.parse_args())
