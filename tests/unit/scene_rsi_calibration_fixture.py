"""Synthetic TRAIN calibration originals for the unit and native precheck regressions."""

from PIL import Image

from scenesmith.scene_expert.group_blind_controls import prepare_controls
from scenesmith.scene_expert.group_calibration import THRESHOLDS, control_measurement
from scenesmith.scene_expert.group_capture import reference
from scenesmith.scene_expert.group_census import (
    SOURCE,
    SOURCE_SHA,
    official_rows,
    row_sha256,
)
from scenesmith.scene_expert.group_source import _asset_manifest
from scenesmith.scene_expert.slow_memory.paired import digest, write_json


def build(root, scratch, room, rule, case="touch", control_id="407"):
    def put(name, value):
        path = scratch / name
        write_json(path, value)
        return reference(root, path)

    official = next(
        row for row in official_rows(root / SOURCE) if row["ID"] == control_id
    )
    task = dict(
        task_id=control_id,
        namespace="sceneeval500",
        split="train",
        exposure="train",
        family="synthetic_control",
        prompt=official["Description"],
        raw_row_sha256=row_sha256(official),
    )
    frame = room / "scene_renders/furniture/renders_000"
    frame.mkdir(parents=True)
    objects, meshes = {}, {}
    for role in ["object", "support"]:
        mesh = room / (role + ".obj")
        mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 0 -1\nf 1 2 3\n")
        meshes[role] = mesh
        objects[role] = dict(
            geometry_path=mesh.name,
            bbox_min=[0, 0, 0],
            bbox_max=[1, 1, 0],
            transform=dict(rotation_wxyz=[1, 0, 0, 0], translation=[0, 0, 0]),
        )
    state = dict(text_description=task["prompt"], objects=objects)
    other = put("another_frame.json", dict(state, frame="other"))
    objects["object"]["transform"]["translation"] = {
        "separated": [0, 0, 0.2],
        "penetrating": [0, 0, -0.2],
        "off_support": [2, 0, 0],
        "positive_pose": [0, 0, 0.005],
    }.get(case, [0, 0, 0])
    state_ref = put(frame / "scene_state.json", state)
    views = {}
    for i, (role, filename) in enumerate(
        [("top", "0_top.png"), ("side_1", "0_side.png"), ("side_2", "1_side.png")]
    ):
        Image.new("RGB", (8, 8), (i, 30, 70)).save(frame / filename)
        views[role] = reference(root, frame / filename)
    item = dict(
        task_id=control_id,
        pre_intervention=True,
        visually_anonymous=True,
        state=state_ref,
        views=views,
    )
    reviewer = rule["reviewer"]
    roster = put(
        "readers.json",
        dict(
            custodian="fixture custodian",
            independent_readers=[reviewer, "fixture alternate"],
            frozen_before_candidate_disclosure=True,
        ),
    )
    selection = dict(
        controls=[item],
        custodian="fixture custodian",
        reader_roster=roster,
        cohort=put("controls.json", dict(tasks=[task] if control_id == "407" else [])),
    )
    if control_id in {"390", "431"} and case != "unsigned_supplement":
        supplement = dict(
            task=task,
            family_definition="synthetic distinct test family",
            source_sha256=SOURCE_SHA,
            frozen_before_inspection=True,
            fields=list(THRESHOLDS),
            frame_order=[state_ref["path"]],
            approved_state=state_ref,
            exclusions=["post-intervention"],
            exposure_audit=put(
                "exposure.json",
                dict(
                    task_id=control_id,
                    split="train",
                    sources=[put("train.json", dict(tasks=[task]))],
                ),
            ),
        )
        if case == "multiframe_supplement":
            supplement["frame_order"].append(other["path"])
        if case == "rebound_supplement":
            supplement["approved_state"] = dict(state_ref, sha256=other["sha256"])
        supplement["approval"] = put(
            "decision.json",
            dict(
                pi="synthetic PI",
                decision="approve_calibration_only",
                supplement_sha256=digest(supplement),
            ),
        )
        selection["supplement"] = put("supplement.json", supplement)
    select_ref = put("selection.json", selection)
    packet = scratch / "packet"
    prepare_controls(root, root / select_ref["path"], packet)
    cited = {k: v["sha256"] for k, v in views.items()}
    fields = {}
    for field, keys in THRESHOLDS.items():
        basis = dict(
            field=field,
            anonymous_id="control_01",
            views=cited,
            rationale="synthetic engineering fixture",
            thresholds={k: rule[k] for k in keys},
        )
        fields[field] = dict(
            status="applicable",
            views=cited,
            reason="synthetic fixture",
            threshold_source=put(field + ".json", basis),
        )
    contact = dict(
        state=state_ref,
        object_id="object",
        support_id="support",
        object_mesh=reference(root, meshes["object"]),
        support_mesh=reference(root, meshes["support"]),
        assets=_asset_manifest(root, set(meshes.values())),
        comparability_rationale="synthetic plane pair",
    )
    measurement = control_measurement(root, contact, rule)
    contact.update(
        outcome=measurement["outcome"], measurement=put("measurement.json", measurement)
    )
    if case in {"separated", "points_outside"}:
        contact["outcome"] = "contact"
        delta = 2 if case == "points_outside" else 0
        contact["contact_points"] = [
            [p["xyz"][0] + delta, p["xyz"][1] + delta, 0]
            for p in measurement["samples"]
        ]
    fields["altar"]["mesh_contact"] = put("contact.json", contact)
    if case == "unclear":
        fields["altar"]["status"] = "unclear"
    if case == "wrong_view":
        fields["walkway"]["views"] = {"top": "0" * 64}
    if case == "wrong_threshold":
        fields["use_region"]["threshold_source"] = fields["walkway"]["threshold_source"]
    rating = dict(
        anonymous_id="control_01",
        split="train",
        source=other if case == "different_rating_source" else state_ref,
        fields=fields,
    )
    calibration = dict(
        reader_roster=roster,
        reviewer=reviewer,
        outcomes_unseen=True,
        disagreement_rule="unresolved remains unknown",
        packet=reference(root, packet / "views.json"),
        custodian_key=reference(root, packet / "custodian_only.json"),
        controls=[rating],
    )
    if case == "no_packet":
        del calibration["packet"]
    rule = dict(rule, calibration=put("ratings.json", calibration))
    return roster, put("rubric.json", rule), measurement
