"""Unit and real-prompt regression tests for Engineer A's in-stage obligation gate.

Covers PI 08 Section 4.1:
- English number words ``seven..twelve`` across TaskCompiler, FurnitureSafety,
  and IntentContract.
- Quantitative in-stage required-asset & cardinality verification in
  ``StageVerifier`` (preventing Stage-Lock on cases 400 and 381 while keeping
  zero false positives on clean rooms 391 and 441).
- Non-false-matching of accessories/depictions (``guitar_stand`` / ``music_poster``
  must not satisfy ``electric_guitar``) and composite expansion (``stack_2`` /
  ``filled_wooden_tray``).
- End-to-end ``SceneExpertHookRunner`` ``post_stage -> local_repair -> retry ->
  pass`` in-stage closed loop.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scenesmith.agent_utils.furniture_safety import (
    FurnitureSafetyController,
    _infer_prompt_category_count,
    furniture_object_category_matches,
)
from scenesmith.scenebenchmark_critic.intent_contract import build_intent_contract
from scenesmith.scene_expert.harness import Harness
from scenesmith.scene_expert.repair_controller import RepairController
from scenesmith.scene_expert.schemas import SceneTaskSpec
from scenesmith.scene_expert.task_compiler import (
    _fallback_spec_from_prompt,
    _normalize_stage_ownership,
    extract_stage_prompt_obligations,
)
from scenesmith.scene_expert.verifier import (
    StageVerifier,
    _description_contains_object_label,
    _object_labels_match,
)

PROMPT_381 = (
    "Soft daylight streams through the window onto a sleek walnut desk positioned "
    "beneath it, where a silver laptop is open, a black MIDI keyboard sits to the "
    "left of the laptop, and a pair of studio headphones lie to the right. A white "
    "ergonomic chair faces the desk. Next to the desk, a black guitar stand has an "
    "electric guitar to the right of it. A low platform bed with a charcoal gray "
    "duvet rests against the opposite wall, and a wooden nightstand next to the bed "
    "supports a vintage analog clock and a small succulent plant. An open metal "
    "bookshelf stands beside the door, displaying a vinyl record on the middle shelf."
)

PROMPT_391 = (
    "An elegant living room features a circular marble coffee table surrounded by "
    "three velvet armchairs set on a large hexagonal rug. Directly beneath a wide "
    "picture window, a low media console supports a soundbar and two potted "
    "succulents on its top surface. A minimalist tripod floor lamp stands in the "
    "corner beside the door. A geometric metal side table sits next to one armchair, "
    "holding two magazines and a ceramic mug. On the opposite wall, a low-profile "
    "credenza beneath a hanging round mirror displays a decorative bowl and a photo "
    "album on its surface. A tall tripod plant stand stands beside another armchair, "
    "adding greenery."
)

PROMPT_400 = (
    "In a formal dining room, a long mahogany rectangular table rests at the center "
    "with eight navy velvet chairs—four on each long side. A crystal chandelier "
    "hangs overhead from the ceiling. Along the back wall, a buffet displays two "
    "silver candelabras, topped by a large gold-framed painting centered above. "
    "Sunlight filters through a tall window opposite the door. On the table, a "
    "porcelain fruit bowl sits beside a floral centerpiece in the middle. Two white "
    "porcelain plates are set with linen napkins to their right, and two wine "
    "glasses line nearby. A sideboard beside the door holds a crystal decanter and "
    "two cognac glasses."
)

PROMPT_441 = (
    "A rustic oak island with a white marble top anchors the room, flanked by two "
    "wicker stools on its short sides. On the marble surface, a glass container "
    "holds three green pears and one red apple, while two blue ceramic mugs sit "
    "beside a stainless steel French press. A copper tea kettle and a cast iron "
    "skillet rest next to a wooden chopping board on a table. A tray on the table "
    "holds four glass spice jars, one small potted basil, and one recipe book. "
    "Beneath a window, the farmhouse sink cabinet supports a towel with two plates "
    "and one wine glass on top. A white porcelain pitcher is placed on a wooden "
    "side table beside the door."
)


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("seven", 7),
        ("eight", 8),
        ("nine", 9),
        ("ten", 10),
        ("eleven", 11),
        ("twelve", 12),
    ],
)
def test_english_number_words_seven_through_twelve_supported_everywhere(
    word: str, expected: int
) -> None:
    prompt = f"A dining room with a long table and {word} navy velvet chairs."
    spec = _fallback_spec_from_prompt(prompt)
    assert spec.required_large_objects.count("chair") == expected
    assert extract_stage_prompt_obligations(prompt, "furniture")["chair"] == expected
    assert _infer_prompt_category_count(prompt, "chair") == expected

    contract = build_intent_contract(prompt, task_spec=spec)
    chair_counts = [
        c["subjects"]["count"]
        for c in contract.get("constraints", [])
        if c.get("relation") == "required_count"
        and c.get("subjects", {}).get("category") == "chair"
    ]
    assert chair_counts == [expected]


def test_false_positive_guards_on_floor_lamp_middle_shelf_and_glass_jars() -> None:
    assert "ceiling light" not in extract_stage_prompt_obligations(
        PROMPT_391, "ceiling_mounted"
    )
    assert "shelf" not in extract_stage_prompt_obligations(PROMPT_381, "wall_mounted")
    # 441 mentions "four glass spice jars" and "one wine glass" — must NOT count
    # the 4 material-adjective spice jars as drinking glasses.
    manipuland_441 = extract_stage_prompt_obligations(PROMPT_441, "manipuland")
    assert manipuland_441.get("spice_jar") == 4
    assert manipuland_441.get("glass", 0) == 1


def test_case_400_furniture_gate_catches_under_counted_chairs_and_passes_at_8(
    tmp_path: Path,
) -> None:
    # Simulate an LLM TaskCompiler that under-counted 8 chairs as 1 dining_chair.
    under_counted_spec = SceneTaskSpec(
        room_type="dining room",
        style="formal",
        required_large_objects=["dining_table", "buffet", "sideboard", "dining_chair"],
        required_wall_objects=["painting"],
        required_ceiling_objects=["chandelier"],
    )
    scene_1_chair = {
        "object_records": [
            {"name": "dining_table", "description": "long mahogany dining table", "object_type": "furniture"},
            {"name": "buffet", "description": "formal mahogany buffet", "object_type": "furniture"},
            {"name": "sideboard", "description": "compact mahogany sideboard", "object_type": "furniture"},
            {"name": "dining_chair", "description": "navy velvet dining chair", "object_type": "furniture"},
        ]
    }

    report_fail = StageVerifier().verify(
        stage="furniture",
        stage_output_dir=str(tmp_path),
        task_spec=under_counted_spec,
        scene_state_info=scene_1_chair,
        prompt=PROMPT_400,
    )

    assert not report_fail.pass_stage
    missing_chairs = [
        i for i in report_fail.issues if i.issue_type == "missing_object"
    ]
    assert len(missing_chairs) == 7
    assert missing_chairs[0].diagnostics["required_count"] == 8
    assert missing_chairs[0].diagnostics["present_count"] == 1
    assert missing_chairs[0].diagnostics["missing_count"] == 7
    # Deduplicated quantitative repair suggestion (1 line, not 7 duplicates).
    assert len(report_fail.repair_suggestions) == 1
    assert "7 of 8" in report_fail.repair_suggestions[0]

    repair = RepairController().repair(
        repair_type="local_repair",
        stage="furniture",
        verify_report=report_fail,
        scene_path=str(tmp_path),
    )
    assert repair.repair_action.count("Missing required assets in stage 'furniture'") == 1
    assert "requires 8 (missing 7)" in repair.repair_action

    # Adding 7 more chairs satisfies the furniture gate cleanly.
    scene_8_chairs = {
        "object_records": [
            {"name": "dining_table", "description": "long mahogany dining table", "object_type": "furniture"},
            {"name": "buffet", "description": "formal mahogany buffet", "object_type": "furniture"},
            {"name": "sideboard", "description": "compact mahogany sideboard", "object_type": "furniture"},
            *[
                {
                    "name": f"dining_chair_{i}",
                    "description": "navy velvet dining chair",
                    "object_type": "furniture",
                }
                for i in range(8)
            ],
        ]
    }
    report_pass = StageVerifier().verify(
        stage="furniture",
        stage_output_dir=str(tmp_path),
        task_spec=under_counted_spec,
        scene_state_info=scene_8_chairs,
        prompt=PROMPT_400,
    )
    assert report_pass.pass_stage
    assert not report_pass.issues


@pytest.mark.parametrize(
    ("prompt", "existing", "missing", "others"),
    [
        (PROMPT_400, "sideboard", "buffet", ["dining_table"] + ["dining_chair"] * 8),
        (PROMPT_400, "buffet", "sideboard", ["dining_table"] + ["dining_chair"] * 8),
        (PROMPT_441, "side_table", "table", ["island", "stool", "stool", "sink_cabinet"]),
    ],
    ids=["400-only-sideboard", "400-only-buffet", "441-only-side-table"],
)
def test_b2_single_instance_fails_until_distinct_role_is_added(
    tmp_path: Path, prompt: str, existing: str, missing: str, others: list[str]
) -> None:
    # Simulate an under-specified compiler response, including a misleading alias.
    spec = SceneTaskSpec(room_type="room", style="", required_large_objects=[existing])
    records = [{"name": label} for label in others]
    records.append(
        {
            "name": existing + "_0",
            "aliases": [missing],
            "description": f"{existing.replace('_', ' ')} next to a {missing}",
            "object_type": "furniture",
        }
    )
    verifier = StageVerifier()
    for count in (1, 2):
        report = verifier.verify(
            stage="furniture",
            stage_output_dir=str(tmp_path),
            task_spec=spec,
            prompt=prompt,
            scene_state_info={"object_records": records},
        )
        assert report.pass_stage == (count == 2)
        assert report.required_missing_objects == ([missing] if count == 1 else [])
        assert len(report.required_objects) == len(others) + 2
        if count == 1:
            assert report.issues[0].diagnostics["required_count"] == 1
            assert report.issues[0].diagnostics["present_count"] == 0
            assert missing in report.repair_suggestions[0]
            records.insert(0, {"name": "dining_table" if missing == "table" else missing})

    for inventory in (
        extract_stage_prompt_obligations(prompt, "furniture"),
        _fallback_spec_from_prompt(prompt).required_large_objects,
        _normalize_stage_ownership(spec, prompt=prompt).required_large_objects,
    ):
        assert existing in inventory and missing in inventory
    safety = FurnitureSafetyController({"enabled": True})
    safety.reset_for_scene(prompt)
    assert {existing, missing} <= safety.required_terms
    assert safety.required_counts[existing] == safety.required_counts[missing] == 1
    scene = SimpleNamespace(objects={existing + "_0": SimpleNamespace(name=existing)})
    assert safety._count_category_in_scene(scene, missing) == 0
    assert safety.record_add(scene, asset_text=missing)[0]
    assert not safety.record_add(scene, asset_text=existing)[0]


@pytest.mark.parametrize("required", ["table", "dining_table", "kitchen_table"])
@pytest.mark.parametrize(
    "special",
    [
        "side_table", "end_table", "coffee_table", "night_table", "nightstand",
        "console_table", "dressing_table", "vanity_table", "bedside_table",
    ],
)
def test_b2_auxiliary_tables_cannot_replace_main_table(
    required: str, special: str
) -> None:
    name = f"wooden_{special}_0"
    description = "Wooden " + special.replace("_", " ") + " next to a dining table"
    assert not _object_labels_match(required, name)
    assert not _description_contains_object_label(required, description)
    assert not furniture_object_category_matches(name, special, description, required)


def test_b2_shared_alias_and_specific_chair_consume_one_record_each(
    tmp_path: Path,
) -> None:
    spec = SceneTaskSpec(
        room_type="room", style="", required_large_objects=["chair", "office_chair", "desk"]
    )
    records = [{"name": "office_chair_0", "aliases": ["chair", "desk"]}, {"name": "chair"}]
    report = StageVerifier().verify(
        stage="furniture",
        stage_output_dir=str(tmp_path),
        task_spec=spec,
        scene_state_info={"object_records": records},
    )
    assert report.required_missing_objects == ["desk"]
    assert report.required_coverage == pytest.approx(2 / 3)


def test_b2_specific_tables_and_definite_references_are_not_extra_tables() -> None:
    for prompt in (
        PROMPT_391,
        "Two side tables beside a coffee table. A mug rests on the table.",
        "A bedside table supports a table lamp.",
    ):
        assert "table" not in extract_stage_prompt_obligations(prompt, "furniture")
        assert "table" not in _fallback_spec_from_prompt(prompt).required_large_objects
        safety = FurnitureSafetyController()
        safety.reset_for_scene(prompt)
        assert "table" not in safety.required_counts
    counts = extract_stage_prompt_obligations("Two side tables and a table.", "furniture")
    assert counts == {"side_table": 2, "table": 1}


def test_b2_collapsed_aliases_do_not_create_a_third_cabinet() -> None:
    raw = SceneTaskSpec(
        room_type="dining room", style="", required_large_objects=["sideboard"] * 2
    )
    spec = _normalize_stage_ownership(raw, prompt=PROMPT_400)
    assert sorted(spec.required_large_objects) == ["buffet", "sideboard"]
    contract = build_intent_contract(PROMPT_400, task_spec=spec)
    assert [
        row["subjects"]["count"]
        for row in contract["constraints"]
        if row["relation"] == "required_count"
        and row["subjects"]["category"] == "sideboard"
    ] == [2]
    alternative = _fallback_spec_from_prompt("A buffet or a sideboard.")
    assert len(alternative.required_large_objects) == 1


def test_b2_reassign_flexible_witness_to_avoid_false_missing(tmp_path: Path) -> None:
    # A flexible record should not starve a more constrained obligation.
    report = StageVerifier().verify(
        stage="furniture",
        stage_output_dir=str(tmp_path),
        task_spec=SceneTaskSpec(
            room_type="room", style="", required_large_objects=["desk", "chair"]
        ),
        scene_state_info={
            "object_records": [{"name": "desk", "aliases": ["chair"]}, {"name": "desk"}]
        },
    )
    assert report.pass_stage


def test_case_381_missing_electric_guitar_and_succulent_not_fooled_by_stand_or_poster(
    tmp_path: Path,
) -> None:
    spec_381 = _fallback_spec_from_prompt(PROMPT_381)
    # Exact frozen 381 objects: has guitar_stand ("for electric guitar"),
    # music_poster ("depicting a vintage electric guitar"), and guitar_pick_decor,
    # but NO physical electric_guitar and NO succulent_plant in manipuland.
    scene_381_missing = {
        "object_records": [
            {"name": "walnut_desk", "description": "sleek walnut desk", "object_type": "furniture"},
            {"name": "ergo_chair", "description": "white ergonomic office chair", "object_type": "furniture"},
            {"name": "guitar_stand", "description": "black metal guitar stand for electric guitar", "object_type": "furniture"},
            {"name": "platform_bed", "description": "low wooden platform bed", "object_type": "furniture"},
            {"name": "nightstand", "description": "small wooden nightstand", "object_type": "furniture"},
            {"name": "bookshelf", "description": "open black metal bookshelf", "object_type": "furniture"},
            {"name": "music_poster", "description": "black and white music poster depicting a vintage electric guitar", "object_type": "wall_mounted"},
            {"name": "laptop", "description": "silver laptop computer", "object_type": "manipuland"},
            {"name": "midi_keyboard", "description": "black MIDI keyboard controller", "object_type": "manipuland"},
            {"name": "headphones", "description": "black over-ear studio headphones", "object_type": "manipuland"},
            {"name": "guitar_pick_decor", "description": "small decorative metal guitar pick sculpture", "object_type": "manipuland"},
        ]
    }

    furn_report = StageVerifier().verify(
        stage="furniture",
        stage_output_dir=str(tmp_path),
        task_spec=spec_381,
        scene_state_info=scene_381_missing,
        prompt=PROMPT_381,
    )
    assert not furn_report.pass_stage
    assert [i.object_name for i in furn_report.issues] == ["electric_guitar"]

    manip_report = StageVerifier().verify(
        stage="manipuland",
        stage_output_dir=str(tmp_path),
        task_spec=spec_381,
        scene_state_info=scene_381_missing,
        prompt=PROMPT_381,
    )
    assert not manip_report.pass_stage
    assert [i.object_name for i in manip_report.issues] == ["succulent"]

    # Adding the missing electric_guitar and succulent passes both stages.
    scene_381_fixed = {
        "object_records": [
            *scene_381_missing["object_records"],
            {"name": "electric_guitar", "description": "solid-body electric guitar", "object_type": "furniture"},
            {"name": "succulent_plant", "description": "small potted succulent plant", "object_type": "manipuland"},
        ]
    }
    assert StageVerifier().verify(
        stage="furniture",
        stage_output_dir=str(tmp_path),
        task_spec=spec_381,
        scene_state_info=scene_381_fixed,
        prompt=PROMPT_381,
    ).pass_stage
    assert StageVerifier().verify(
        stage="manipuland",
        stage_output_dir=str(tmp_path),
        task_spec=spec_381,
        scene_state_info=scene_381_fixed,
        prompt=PROMPT_381,
    ).pass_stage


def test_case_391_clean_room_passes_all_four_stages_with_zero_false_positives(
    tmp_path: Path,
) -> None:
    from scenesmith.scene_expert.hooks import SceneExpertHookRunner

    spec_391 = _fallback_spec_from_prompt(PROMPT_391)

    def _obj(name: str, desc: str, obj_type: str, metadata: dict | None = None):
        return SimpleNamespace(
            name=name,
            description=desc,
            object_type=SimpleNamespace(value=obj_type),
            metadata=metadata or {},
        )

    scene = SimpleNamespace(
        text_description=PROMPT_391,
        scene_expert_original_description=PROMPT_391,
        objects={
            "hex_rug": _obj("hex_rug", "large hexagonal area rug", "furniture"),
            "marble_coffee_table": _obj("marble_coffee_table", "round circular marble coffee table", "furniture"),
            "velvet_armchair_0": _obj("velvet_armchair", "plush velvet armchair", "furniture"),
            "velvet_armchair_1": _obj("velvet_armchair", "plush velvet armchair", "furniture"),
            "velvet_armchair_2": _obj("velvet_armchair", "plush velvet armchair", "furniture"),
            "media_console": _obj("media_console", "low walnut media console", "furniture"),
            "credenza": _obj("credenza", "low-profile walnut credenza", "furniture"),
            "tripod_floor_lamp": _obj("tripod_floor_lamp", "minimalist tripod floor lamp", "furniture"),
            "metal_side_table": _obj("metal_side_table", "geometric gold metal side table", "furniture"),
            "tripod_plant_stand": _obj("tripod_plant_stand", "tall wooden tripod plant stand", "furniture"),
            "round_mirror": _obj("round_mirror_elegant", "Large round mirror", "wall_mounted"),
            "chandelier": _obj("chandelier_main", "Elegant crystal chandelier", "ceiling_mounted"),
            "ceramic_mug": _obj("ceramic_mug", "White ceramic coffee mug", "manipuland"),
            "stack_2": _obj(
                "stack_2",
                "Stack of 2 objects: magazine_fashion, magazine_design",
                "manipuland",
                metadata={
                    "composite_type": "stack",
                    "member_assets": [
                        {"name": "magazine_fashion", "description": "fashion magazine"},
                        {"name": "magazine_design", "description": "design magazine"},
                    ],
                },
            ),
            "photo_album": _obj("photo_album", "Hardcover photo album", "manipuland"),
            "decorative_bowl": _obj("decorative_bowl", "Elegant ceramic decorative bowl", "manipuland"),
            "succulent_white": _obj("succulent_white", "small potted succulent plant in white ceramic pot", "manipuland"),
            "succulent_terra": _obj("succulent_terra", "small potted succulent plant in terracotta pot", "manipuland"),
            "soundbar": _obj("soundbar", "long black soundbar speaker bar", "manipuland"),
        },
    )

    runner = SceneExpertHookRunner(
        prompt=PROMPT_391,
        scene_id=391,
        output_dir=tmp_path,
        mode="harness_only",
        component_flags={"trace": False, "verifier": True, "repair": True},
        task_spec=spec_391,
        harness=Harness(SimpleNamespace()),
        global_planner=Mock(),
        relation_projector=Mock(),
        retriever=None,
        stage_verifier=StageVerifier(),
        full_verifier=Mock(),
        repair_controller=RepairController(),
        trace_logger=None,
        memory_writer=None,
        memory_store=None,
        qwen_model="test",
    )
    info = runner._extract_scene_state_info_from_scene(scene)

    for stage in ("furniture", "wall_mounted", "ceiling_mounted", "manipuland"):
        report = StageVerifier().verify(
            stage=stage,
            stage_output_dir=str(tmp_path),
            task_spec=spec_391,
            scene_state_info=info,
            prompt=PROMPT_391,
        )
        assert report.pass_stage, f"391 {stage} unexpectedly failed: {report.issues}"


def test_case_441_composite_expansion_and_furniture_pass(tmp_path: Path) -> None:
    from scenesmith.scene_expert.hooks import SceneExpertHookRunner

    spec_441 = _fallback_spec_from_prompt(PROMPT_441)

    def _obj(name: str, desc: str, obj_type: str, metadata: dict | None = None):
        return SimpleNamespace(
            name=name,
            description=desc,
            object_type=SimpleNamespace(value=obj_type),
            metadata=metadata or {},
        )

    scene = SimpleNamespace(
        text_description=PROMPT_441,
        scene_expert_original_description=PROMPT_441,
        objects={
            "island": _obj("island", "rustic oak kitchen island", "furniture"),
            "stool_0": _obj("wicker_stool", "natural woven wicker stool", "furniture"),
            "stool_1": _obj("wicker_stool", "natural woven wicker stool", "furniture"),
            "sink_cabinet": _obj("sink_cabinet", "farmhouse sink cabinet", "furniture"),
            "dining_table": _obj("dining_table", "rustic oak farmhouse dining table", "furniture"),
            "side_table": _obj("side_table", "small rustic wooden side table", "furniture"),
            "filled_wooden_tray": _obj(
                "filled_wooden_tray",
                "wooden_tray with 4 spice jars",
                "manipuland",
                metadata={
                    "composite_type": "filled_container",
                    "container_asset": {"name": "wooden_tray", "description": "wooden serving tray"},
                    "fill_assets": [
                        {"name": "spice_jar", "description": "glass spice jar"},
                        {"name": "spice_jar", "description": "glass spice jar"},
                        {"name": "spice_jar", "description": "glass spice jar"},
                        {"name": "spice_jar", "description": "glass spice jar"},
                        {"name": "basil_plant", "description": "small potted basil"},
                        {"name": "recipe_book", "description": "hardcover recipe book"},
                    ],
                },
            ),
        },
    )

    runner = SceneExpertHookRunner(
        prompt=PROMPT_441,
        scene_id=441,
        output_dir=tmp_path,
        mode="harness_only",
        component_flags={"trace": False, "verifier": True, "repair": True},
        task_spec=spec_441,
        harness=Harness(SimpleNamespace()),
        global_planner=Mock(),
        relation_projector=Mock(),
        retriever=None,
        stage_verifier=StageVerifier(),
        full_verifier=Mock(),
        repair_controller=RepairController(),
        trace_logger=None,
        memory_writer=None,
        memory_store=None,
        qwen_model="test",
    )
    info = runner._extract_scene_state_info_from_scene(scene)
    assert sum(1 for r in info["object_records"] if r["name"] == "spice_jar") == 4

    for stage in ("furniture", "wall_mounted", "ceiling_mounted"):
        report = StageVerifier().verify(
            stage=stage,
            stage_output_dir=str(tmp_path),
            task_spec=spec_441,
            scene_state_info=info,
            prompt=PROMPT_441,
        )
        assert report.pass_stage, f"441 {stage} unexpectedly failed: {report.issues}"


def test_hook_runner_in_stage_retry_loop_on_case_400_furniture(tmp_path: Path) -> None:
    from scenesmith.scene_expert.hooks import SceneExpertHookRunner, StageCommitResult

    under_counted_spec = SceneTaskSpec(
        room_type="dining room",
        style="formal",
        required_large_objects=["dining_table", "buffet", "sideboard", "dining_chair"],
    )
    runner = SceneExpertHookRunner(
        prompt=PROMPT_400,
        scene_id=400,
        output_dir=tmp_path,
        mode="harness_only",
        component_flags={"trace": False, "verifier": True, "repair": True},
        task_spec=under_counted_spec,
        harness=Harness(SimpleNamespace()),
        global_planner=Mock(),
        relation_projector=Mock(),
        retriever=None,
        stage_verifier=StageVerifier(),
        full_verifier=Mock(),
        repair_controller=RepairController(),
        trace_logger=None,
        memory_writer=None,
        memory_store=None,
        qwen_model="test",
    )
    runner._memory_activity = Mock()
    runner._write_stage_policy_audit = Mock()
    runner._commit_stage_memory = Mock()
    runner._current_stage = "furniture"
    runner._original_text_descriptions = {"furniture": PROMPT_400}
    runner._stage_start_time = time.time()

    def _make_scene(n_chairs: int):
        objs = {
            "dining_table": SimpleNamespace(name="dining_table", description="dining table", object_type=SimpleNamespace(value="furniture"), metadata={}),
            "buffet": SimpleNamespace(name="buffet", description="buffet", object_type=SimpleNamespace(value="furniture"), metadata={}),
            "sideboard": SimpleNamespace(name="sideboard", description="sideboard", object_type=SimpleNamespace(value="furniture"), metadata={}),
        }
        for i in range(n_chairs):
            objs[f"dining_chair_{i}"] = SimpleNamespace(
                name=f"dining_chair_{i}",
                description="navy velvet dining chair",
                object_type=SimpleNamespace(value="furniture"),
                metadata={},
            )
        return SimpleNamespace(
            text_description=PROMPT_400,
            scene_expert_original_description=PROMPT_400,
            objects=objs,
        )

    first = runner.post_stage("furniture", _make_scene(1), tmp_path)
    assert first.passed is False
    assert first.retryable is True
    assert "furniture" in runner._pending_stage_repairs
    assert runner._completed_stages == []

    retry_scene = _make_scene(8)
    assert runner._inject_pending_stage_repair("furniture", retry_scene)
    assert "[REPAIR INSTRUCTION]" in retry_scene.text_description
    assert "requires 8 (missing 7)" in retry_scene.text_description

    second = runner.post_stage("furniture", retry_scene, tmp_path)
    assert second == StageCommitResult(stage="furniture", passed=True)
    assert runner._completed_stages == ["furniture"]
    assert runner._pending_stage_repairs == {}


def test_defect2_multi_seat_repair_handshakes_anchor_completion_tool(
    tmp_path: Path,
) -> None:
    spec_400 = SceneTaskSpec(
        room_type="dining room",
        style="formal",
        required_large_objects=["dining_table", "buffet", "sideboard", "dining_chair"],
    )
    scene_1_chair = {
        "object_records": [
            {"name": "dining_table", "description": "long mahogany dining table", "object_type": "furniture"},
            {"name": "buffet", "description": "formal mahogany buffet", "object_type": "furniture"},
            {"name": "sideboard", "description": "compact mahogany sideboard", "object_type": "furniture"},
            {"name": "dining_chair", "description": "navy velvet dining chair", "object_type": "furniture"},
        ]
    }
    report = StageVerifier().verify(
        stage="furniture",
        stage_output_dir=str(tmp_path),
        task_spec=spec_400,
        scene_state_info=scene_1_chair,
        prompt=PROMPT_400,
    )
    assert not report.pass_stage
    assert any(
        "complete_furniture_around_anchor_tool" in s and "target_total_count=8" in s
        for s in report.repair_suggestions
    )
    repair = RepairController().repair(
        repair_type="local_repair",
        stage="furniture",
        verify_report=report,
        scene_path=str(tmp_path),
    )
    assert "complete_furniture_around_anchor_tool" in repair.repair_action
    assert "target_total_count=8" in repair.repair_action


def test_defect3_non_furniture_repair_includes_full_inventory_and_monotonic_rollback(
    tmp_path: Path,
) -> None:
    from scenesmith.experiments import indoor_scene_generation as isg
    from scenesmith.scene_expert.hooks import StageCommitResult

    # 1. Non-furniture repair instruction includes full stage required inventory.
    spec_381 = _fallback_spec_from_prompt(PROMPT_381)
    scene_381_missing_succulent = {
        "object_records": [
            {"name": "laptop", "description": "silver laptop", "object_type": "manipuland"},
            {"name": "midi_keyboard", "description": "MIDI keyboard", "object_type": "manipuland"},
            {"name": "headphones", "description": "studio headphones", "object_type": "manipuland"},
        ]
    }
    report_attempt1 = StageVerifier().verify(
        stage="manipuland",
        stage_output_dir=str(tmp_path),
        task_spec=spec_381,
        scene_state_info=scene_381_missing_succulent,
        prompt=PROMPT_381,
    )
    assert not report_attempt1.pass_stage
    repair = RepairController().repair(
        repair_type="local_repair",
        stage="manipuland",
        verify_report=report_attempt1,
        scene_path=str(tmp_path),
    )
    assert "Full required inventory for stage 'manipuland'" in repair.repair_action
    assert "laptop" in repair.repair_action and "succulent" in repair.repair_action

    # 2. Non-furniture retry checkpoint resolver prefers pre-projection manipuland state.
    pre_proj = tmp_path / "scene_states" / "final_scene_pre_projection" / "scene_state.json"
    pre_proj.parent.mkdir(parents=True, exist_ok=True)
    pre_proj.write_text('{"objects": {"laptop_0": {}}}', encoding="utf-8")
    assert isg._resolve_non_furniture_retry_checkpoint(tmp_path, "manipuland") == pre_proj

    # 3. Monotonic best-candidate selection restores strictly better earlier attempt
    #    if a retry degrades and exhausts budget under allow_degraded_quality=True.
    report_attempt2_worse = StageVerifier().verify(
        stage="manipuland",
        stage_output_dir=str(tmp_path),
        task_spec=spec_381,
        scene_state_info={"object_records": []},
        prompt=PROMPT_381,
    )
    assert len(report_attempt1.required_satisfied_objects) > len(
        report_attempt2_worse.required_satisfied_objects
    )

    class _FakeScene:
        def __init__(self, state: dict) -> None:
            self._state = dict(state)
            self.text_description = PROMPT_381
            self.metadata = {}

        def to_state_dict(self) -> dict:
            return dict(self._state)

        def restore_from_state_dict(self, state: dict) -> None:
            self._state = dict(state)

    hooks = Mock()
    hooks.post_stage.side_effect = [
        StageCommitResult(
            stage="manipuland",
            passed=False,
            retryable=True,
            reason="Attempt 1/1",
            quality_failure=True,
        ),
        StageCommitResult(
            stage="manipuland",
            passed=False,
            retryable=False,
            reason="Repair budget exhausted",
            quality_failure=True,
        ),
    ]
    hooks.last_stage_verify_report.side_effect = [
        report_attempt1,
        report_attempt2_worse,
    ]
    logger = Mock()
    best_candidates: dict = {}

    scene1 = _FakeScene({"objects": {"laptop": 1, "midi_keyboard": 1, "headphones": 1}})
    with pytest.raises(isg.SceneExpertStageCommitError) as exc_info:
        isg._commit_scene_expert_stage(
            hooks=hooks,
            stage="manipuland",
            scene=scene1,
            room_dir=tmp_path,
            allow_degraded_quality=True,
            stage_best_candidates=best_candidates,
            logger=logger,
            room_prompt=PROMPT_381,
        )
    assert exc_info.value.retryable is True
    assert "manipuland" in best_candidates

    scene2 = _FakeScene({"objects": {}})
    isg._commit_scene_expert_stage(
        hooks=hooks,
        stage="manipuland",
        scene=scene2,
        room_dir=tmp_path,
        allow_degraded_quality=True,
        stage_best_candidates=best_candidates,
        logger=logger,
        room_prompt=PROMPT_381,
    )
    # Strictly better attempt-1 state was restored and re-logged!
    assert scene2.to_state_dict() == {"objects": {"laptop": 1, "midi_keyboard": 1, "headphones": 1}}
    logger.log_scene.assert_called_once_with(scene=scene2, name="final_scene")
    hooks.accept_degraded_stage.assert_called_once_with("manipuland")

