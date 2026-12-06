"""Build the anonymous TRAIN calibration packet separately from the sealed 477 candidate."""

from __future__ import annotations

import argparse
from pathlib import Path
import secrets
import shutil
from tempfile import TemporaryDirectory

from PIL import Image

from scenesmith.scene_expert.group_capture import reference
from scenesmith.scene_expert.group_census import (
    SOURCE,
    SOURCE_SHA,
    official_rows,
    row_sha256,
)
from scenesmith.scene_expert.replay_provenance import bound_file, bound_json
from scenesmith.scene_expert.slow_memory.paired import read_json, write_json


def screened_controls(root: Path, selection: Path) -> list:
    """Resolve the custodian's frozen, independently screened TRAIN originals."""
    selected = read_json(selection)
    roster = bound_json(root, selected["cohort"], "frozen TRAIN roster")
    official = {row["ID"]: row for row in official_rows(root / SOURCE)}
    supplement = {}
    if "supplement" in selected:
        supplement = bound_json(
            root, selected["supplement"], "PI-approved calibration supplement"
        )
        task = supplement["task"]
        grant = supplement["fields"]
        approval = bound_json(root, supplement["approval"], "PI calibration decision")
        from scenesmith.scene_expert.slow_memory.paired import digest

        if (
            approval.get("decision") != "approve_calibration_only"
            or not approval.get("pi")
            or approval.get("supplement_sha256")
            != digest({k: v for k, v in supplement.items() if k != "approval"})
            or supplement.get("frozen_before_inspection") is not True
            or supplement.get("source_sha256") != SOURCE_SHA
            or task.get("task_id") not in {"390", "431"}
            or task.get("split") != "train"
            or not task.get("family")
            or task.get("exposure") != "train"
            or not grant
            or set(grant) - {"altar", "use_region", "walkway"}
            or not all(
                supplement.get(k)
                for k in ("family_definition", "frame_order", "exclusions")
            )
        ):
            raise ValueError("invalid signed calibration-only supplement")
        exposure = bound_json(
            root, supplement["exposure_audit"], "calibration TRAIN exposure audit"
        )
        if (
            exposure.get("task_id") != task["task_id"]
            or exposure.get("split") != "train"
            or not exposure.get("sources")
        ):
            raise ValueError("missing historical TRAIN evidence")
        for ref in exposure["sources"]:
            history = bound_json(root, ref, "original TRAIN assignment")
            splits = {
                row.get("split")
                for row in history["tasks"]
                if row.get("prompt", "").strip() == task["prompt"].strip()
            }
            if splits != {"train"}:
                raise ValueError(
                    "historical source does not exclusively assign this task to TRAIN"
                )
    controls = selected["controls"]
    if not selected.get("custodian") or not controls:
        raise ValueError("missing calibration custodian or originals")
    rows = []
    for item in controls:
        task_id = item["task_id"]
        if task_id == supplement.get("task", {}).get("task_id"):
            task = supplement["task"]
            if (
                supplement["frame_order"] != [item["state"]["path"]]
                or supplement.get("approved_state") != item["state"]
            ):
                raise ValueError("unregistered supplemental frame")
            if any(t["task_id"] == task_id and t != task for t in roster["tasks"]):
                raise ValueError("supplement contradicts the frozen cohort")
        elif task_id in {"391", "407", "475", "492"}:
            (task,) = [t for t in roster["tasks"] if t["task_id"] == task_id]
        else:
            raise ValueError("control outside independent frozen TRAIN families")
        if (
            task["namespace"] != "sceneeval500"
            or task["split"] != "train"
            or task["raw_row_sha256"] != row_sha256(official[task_id])
            or task["prompt"] != official[task_id]["Description"]
            or item.get("pre_intervention") is not True
            or item.get("visually_anonymous") is not True
        ):
            raise ValueError(
                "control lacks TRAIN provenance or custodian prestate screening"
            )
        state = bound_file(root, item["state"], "control state")
        frame = state.parent
        if (
            not state.is_relative_to(root / "outputs")
            or state.name != "scene_state.json"
            or not frame.name.startswith("renders_")
            or not frame.name[8:].isdigit()
            or frame.parent.name != "furniture"
            or frame.parent.parent.name != "scene_renders"
            or frame.parents[3].name != "scene_" + task_id
            or read_json(state)["text_description"]
            .partition("=== SceneExpert")[0]
            .strip()
            != task["prompt"].strip()
        ):
            raise ValueError(
                "control frame does not match the original room and prompt"
            )
        views = {}
        for role, name in (
            ("top", "0_top.png"),
            ("side_1", "0_side.png"),
            ("side_2", "1_side.png"),
        ):
            image = bound_file(root, item["views"][role], "control view")
            if image != frame / name:
                raise ValueError("control view from another frame")
            with Image.open(image) as im:
                if im.format != "PNG" or im.text or im.getexif():
                    raise ValueError(
                        "control contains embedded metadata or unexpected format"
                    )
                im.load()
            views[role] = image
        rows.append((task, item, views))
    if len({row[0]["family"] for row in rows}) != len(rows):
        raise ValueError("repeated control family")
    return rows


def prepare_controls(root: Path, selection: Path, destination: Path) -> None:
    """Validate custodian-selected source frames and publish a reader-only image directory."""
    root = root.resolve()
    destination = destination.resolve()
    if destination.exists() or not destination.is_relative_to(root / "tmp"):
        raise ValueError("use a fresh in-project tmp directory")
    rows = screened_controls(root, selection)
    secrets.SystemRandom().shuffle(rows)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        packet = Path(scratch) / "packet"
        reader = packet / "reader"
        reader.mkdir(parents=True)
        private = []
        public = {}
        for number, (task, item, views) in enumerate(rows, 1):
            alias = f"control_{number:02}"
            public[alias] = {}
            for role, image in views.items():
                name = f"{alias}_{role}.png"
                shutil.copyfile(image, reader / name)
                public[alias][role] = dict(
                    file=name, sha256=item["views"][role]["sha256"]
                )
            private.append(dict(anonymous_id=alias, task=task, source=item))
        write_json(
            packet / "custodian_only.json",
            dict(selection=reference(root, selection), controls=private),
        )
        write_json(packet / "views.json", dict(version=1, controls=public))
        # The reader receives alias and pixel hashes only; the custodian joins sources later.
        write_json(
            packet / "reader_form.json",
            {
                "controls": [
                    {
                        "anonymous_id": alias,
                        "view_sha256": {
                            role: ref["sha256"] for role, ref in views.items()
                        },
                        "fields": {
                            name: None for name in ("use_region", "altar", "walkway")
                        },
                    }
                    for alias, views in public.items()
                ]
            },
        )
        if destination.exists():
            raise FileExistsError(destination)
        packet.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare_controls(Path.cwd(), args.selection, args.output)
