import shutil
import tempfile
import unittest

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import trimesh

from omegaconf import OmegaConf

from scenesmith.agent_utils.asset_manager import (
    AssetGenerationRequest,
    AssetGenerationResult,
    AssetManager,
    AssetPathConfig,
    FailedAsset,
    _normalize_independent_media_requests,
    _normalize_hssd_annotation_front_axis,
)
from scenesmith.agent_utils.asset_router.rendered_asset_choice import (
    RenderedAssetChoice,
)
from scenesmith.agent_utils.geometry_generation_server.dataclasses import (
    GeometryGenerationServerResponse,
)
from scenesmith.agent_utils.hssd_retrieval_server.dataclasses import (
    HssdRetrievalResult,
    HssdRetrievalServerResponse,
)
from scenesmith.agent_utils.image_generation import (
    AssetOperationType,
    OpenAIImageGenerator,
)
from scenesmith.agent_utils.mesh_frame import validate_uniform_dimension_fit
from scenesmith.agent_utils.mesh_physics_analyzer import MeshPhysicsAnalysis
from scenesmith.agent_utils.room import AgentType, ObjectType, SceneObject
from tests.unit.mock_utils import create_mock_logger


def create_mock_cfg():
    """Create mock configuration for AssetManager tests.

    Uses the config merge pattern to load actual config and override for testing.
    """
    # Load base configuration from actual config file.
    config_path = (
        Path(__file__).parent.parent.parent
        / "configurations/furniture_agent/base_furniture_agent.yaml"
    )
    base_config = OmegaConf.load(config_path)

    # Define test overrides for fast testing.
    test_overrides = {
        "paths": {
            # The SAM3D config uses ${paths.checkpoints_dir}; keep the unit
            # fixture self-contained instead of relying on the Hydra root.
            "checkpoints_dir": str(Path(tempfile.gettempdir()) / "checkpoints"),
            "hssd_data_dir": str(Path(tempfile.gettempdir()) / "hssd_data"),
        },
        "openai": {
            "model": "gpt-4o-mini",  # Cheaper model for testing
        },
        "asset_manager": {
            "general_asset_source": "generated",  # Avoid HSSD client initialization
            "reset_registry_based_on_style_change": True,  # Enable for testing
            "image_generation": {
                "parallel": False,  # Use sequential mode for tests
            },
            "router": {
                "enabled": False,  # Disable router for non-router tests
            },
        },
    }

    # Merge configurations (base config provides all other values).
    return OmegaConf.merge(base_config, test_overrides)


def test_separate_display_rewrites_composite_media_console_request() -> None:
    request = AssetGenerationRequest(
        object_descriptions=[
            "Modern TV stand cabinet with flat-screen television mounted on top"
        ],
        short_names=["tv_stand_with_tv"],
        object_type=ObjectType.FURNITURE,
        desired_dimensions=[[1.6, 0.45, 1.2]],
        scene_prompt_context=(
            "A living room with a sofa facing a TV stand and television on the "
            "opposite wall."
        ),
        semantic_name_candidates=[["tv_stand_with_tv", "television"]],
    )

    normalized = _normalize_independent_media_requests(request)

    assert normalized.short_names == ["tv_stand"]
    assert "without a television" in normalized.object_descriptions[0]
    assert normalized.desired_dimensions[0][2] <= 0.9
    assert normalized.semantic_name_candidates == [["tv_stand", "television"]]


def test_separate_display_preserves_standalone_television_with_style_details() -> None:
    request = AssetGenerationRequest(
        object_descriptions=["Large flat-screen television with slim black frame"],
        short_names=["television"],
        object_type=ObjectType.FURNITURE,
        desired_dimensions=[[1.2, 0.15, 0.7]],
        scene_prompt_context=(
            "A living room with a TV stand and television on the opposite wall."
        ),
        semantic_name_candidates=[["tv_stand", "television"]],
    )

    normalized = _normalize_independent_media_requests(request)

    assert normalized is request


def test_separate_display_rewrites_named_media_console_with_display() -> None:
    request = AssetGenerationRequest(
        object_descriptions=["Modern media console with a television mounted on top"],
        short_names=["media_console"],
        object_type=ObjectType.FURNITURE,
        desired_dimensions=[[1.6, 0.45, 1.1]],
        scene_prompt_context=(
            "A living room with a TV stand and television on the opposite wall."
        ),
    )

    normalized = _normalize_independent_media_requests(request)

    assert normalized.short_names == ["tv_stand"]
    assert "without a television" in normalized.object_descriptions[0]


def test_structured_component_exclusion_rewrites_without_prompt_pattern() -> None:
    request = AssetGenerationRequest(
        object_descriptions=["Media console with a television mounted on top"],
        short_names=["media_console"],
        object_type=ObjectType.FURNITURE,
        desired_dimensions=[[1.6, 0.45, 1.1]],
        scene_prompt_context="The TV is supported by a TV stand.",
        forbidden_semantic_components=[["television"]],
    )

    normalized = _normalize_independent_media_requests(request)

    assert normalized.short_names == ["tv_stand"]
    assert normalized.forbidden_semantic_components == [["television"]]


class TestAssetManager(unittest.TestCase):
    """Test AssetManager functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.output_dir = Path(self.temp_dir)
        self.mock_logger = create_mock_logger(self.output_dir)

        # Start persistent patches.
        self.patcher_image_gen = patch(
            "scenesmith.agent_utils.asset_manager.create_image_generator"
        )
        self.patcher_geo_client = patch(
            "scenesmith.agent_utils.asset_manager.GeometryGenerationClient"
        )
        # Patch the entire mesh-to-simulation pipeline to avoid complex file setup.
        self.patcher_mesh_conversion = patch.object(
            AssetManager, "_convert_mesh_to_simulation_asset"
        )

        self.patcher_image_gen.start()
        self.patcher_geo_client.start()
        mock_mesh_conversion = self.patcher_mesh_conversion.start()

        # Mock mesh conversion pipeline to return fake SDF path, bounding box, and scale.
        mock_mesh_conversion.return_value = (
            Path("/test/asset.sdf"),
            Path("/test/asset.gltf"),
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
            1.0,  # initial_scale
        )

        self.asset_manager = AssetManager(
            logger=self.mock_logger,
            vlm_service=MagicMock(),
            blender_server=MagicMock(),
            collision_client=MagicMock(),
            cfg=create_mock_cfg(),
            agent_type=AgentType.FURNITURE,
        )

        # Replace with proper mocks.
        self.mock_image_generator = MagicMock(spec=OpenAIImageGenerator)
        self.asset_manager.image_generator = self.mock_image_generator

        self.mock_geometry_client = MagicMock()
        self.asset_manager.geometry_client = self.mock_geometry_client

    def tearDown(self):
        """Clean up test fixtures."""
        # Stop all patchers.
        self.patcher_mesh_conversion.stop()
        self.patcher_geo_client.stop()
        self.patcher_image_gen.stop()

        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_asset_generation_request_creation(self):
        """Test creating AssetGenerationRequest instances."""
        request = AssetGenerationRequest(
            object_descriptions=["Modern sofa", "Coffee table"],
            short_names=["modern_sofa", "coffee_table"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[2.0, 0.9, 0.8], [1.2, 0.6, 0.45]],
            style_context="Modern minimalist living room",
            operation_type=AssetOperationType.INITIAL,
        )

        self.assertEqual(len(request.object_descriptions), 2)
        self.assertEqual(request.object_type, ObjectType.FURNITURE)
        self.assertEqual(request.style_context, "Modern minimalist living room")
        self.assertEqual(request.operation_type, AssetOperationType.INITIAL)

    def test_create_scene_object(self):
        """Test creating SceneObject from asset paths."""
        config = AssetPathConfig(
            description="A comfortable test chair",
            short_name="test_chair",
            image_path=Path("/test/image.png"),
            geometry_path=Path("/test/geometry.glb"),
            sdf_dir=Path("/test/sdf"),
        )
        sdf_path = Path("/test/asset.sdf")

        scene_obj = self.asset_manager._create_scene_object(
            config=config,
            object_type=ObjectType.FURNITURE,
            sdf_path=sdf_path,
            final_gltf_path=Path("/test/asset.gltf"),
        )

        self.assertIsInstance(scene_obj, SceneObject)
        self.assertEqual(scene_obj.name, "test_chair")
        self.assertEqual(scene_obj.description, "A comfortable test chair")
        self.assertEqual(scene_obj.object_type, ObjectType.FURNITURE)
        self.assertEqual(scene_obj.image_path, config.image_path)
        self.assertEqual(scene_obj.geometry_path, Path("/test/asset.gltf"))
        self.assertEqual(scene_obj.sdf_path, sdf_path)

    def test_semantic_name_changes_display_identity_not_registry_asset_id(self):
        config = AssetPathConfig(
            description="A compact classroom desk",
            short_name="desk",
            image_path=None,
            geometry_path=Path("/test/geometry.glb"),
            sdf_dir=Path("/test/sdf"),
        )
        first = self.asset_manager._create_scene_object(
            config=config,
            object_type=ObjectType.FURNITURE,
            sdf_path=Path("/test/asset.sdf"),
            final_gltf_path=Path("/test/asset.gltf"),
            semantic_name="student_desk",
            semantic_name_source="rendered_asset_choice",
        )
        second = self.asset_manager._create_scene_object(
            config=config,
            object_type=ObjectType.FURNITURE,
            sdf_path=Path("/test/asset_2.sdf"),
            final_gltf_path=Path("/test/asset_2.gltf"),
            semantic_name="student_desk",
            semantic_name_source="rendered_asset_choice",
        )

        self.assertEqual(first.name, "student_desk")
        self.assertEqual(first.metadata["semantic_name"], "student_desk")
        self.assertEqual(first.metadata["asset_short_name"], "desk")
        self.assertEqual(
            first.metadata["semantic_name_source"], "rendered_asset_choice"
        )
        self.assertEqual(str(first.object_id), "desk_0")
        self.assertEqual(str(second.object_id), "desk_1")

    def test_initialization(self):
        """Test AssetManager initialization."""
        self.assertEqual(self.asset_manager.output_dir, self.output_dir)
        self.assertEqual(self.asset_manager.logger, self.mock_logger)

    def test_upright_seating_requires_stricter_uniform_dimension_fit(self):
        self.assertEqual(
            self.asset_manager._hssd_uniform_fit_min_ratio(
                "Classic dining chair with upholstered seat"
            ),
            0.65,
        )
        self.assertEqual(
            self.asset_manager._hssd_uniform_fit_min_ratio("Wooden sideboard"),
            0.5,
        )

    def test_direct_hssd_requests_top_n_and_retries_failed_candidate(self):
        """Direct HSSD path should request and try rendered-choice candidates."""
        request = AssetGenerationRequest(
            object_descriptions=["Large indoor potted floor plant"],
            short_names=["plant"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[0.6, 0.6, 1.2]],
            scene_prompt_context="A bright living room with two floor plants.",
        )
        candidates = [
            HssdRetrievalResult(
                mesh_path=f"/tmp/plant_{index}.glb",
                hssd_id=f"plant_{index}",
                object_name=f"plant {index}",
                similarity_score=0.9 - index * 0.01,
                size=(0.6, 0.6, 1.2),
                category="plant",
            )
            for index in range(2)
        ]
        response = HssdRetrievalServerResponse(
            results=candidates,
            query_description=request.object_descriptions[0],
        )
        self.asset_manager.hssd_client = MagicMock()
        self.asset_manager.hssd_client.retrieve_objects.return_value = iter(
            [(0, response)]
        )
        recovered = SceneObject(
            object_id="plant_0",
            object_type=ObjectType.FURNITURE,
            name="plant",
            description=request.object_descriptions[0],
            transform=MagicMock(),
            metadata={"asset_source": "hssd"},
        )

        with (
            patch.dict(
                "os.environ",
                {
                    "HSSD_RENDERED_ASSET_CHOICE": "true",
                    "HSSD_RENDERED_ASSET_CHOICE_TOP_N": "5",
                    "HSSD_RENDERED_ASSETS_DIR": str(self.temp_dir),
                },
            ),
            patch.object(
                self.asset_manager,
                "_process_direct_hssd_candidate",
                side_effect=[ValueError("bad proportions"), recovered],
            ) as process_candidate,
        ):
            result = self.asset_manager._retrieve_hssd_assets(request)

        sent_requests = self.asset_manager.hssd_client.retrieve_objects.call_args.args[
            0
        ]
        self.assertEqual(sent_requests[0].num_candidates, 5)
        self.assertEqual(
            [
                call.kwargs["candidate"].hssd_id
                for call in process_candidate.call_args_list
            ],
            ["plant_0", "plant_1"],
        )
        self.assertEqual(result.successful_assets, [recovered])
        self.assertEqual(result.failed_assets, [])

    def test_direct_hssd_assesses_single_candidate_with_component_exclusion(self):
        request = AssetGenerationRequest(
            object_descriptions=["TV stand without a display"],
            short_names=["tv_stand"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[1.4, 0.45, 0.7]],
            forbidden_semantic_components=[["television"]],
        )
        candidate = HssdRetrievalResult(
            mesh_path="/tmp/stand.glb",
            hssd_id="stand",
            object_name="tv stand",
            similarity_score=0.91,
            size=(1.4, 0.45, 0.7),
            category="storage",
        )
        with patch(
            "scenesmith.agent_utils.asset_manager."
            "choose_hssd_candidate_from_iso_renders",
            return_value=RenderedAssetChoice(candidates=[]),
        ) as choice:
            ranked = self.asset_manager._rank_direct_hssd_candidates(
                request=request,
                index=0,
                candidates=[candidate],
                enabled=True,
                top_n=1,
                rendered_assets_dir=self.temp_dir,
            )

        self.assertEqual(ranked.candidates, [])
        self.assertEqual(
            choice.call_args.kwargs["forbidden_components"], ["television"]
        )

    def test_selected_hssd_beam_uses_procedural_fallback_without_retrying_rejects(self):
        """A rejected HSSD candidate cannot replace a failed selected beam."""
        request = AssetGenerationRequest(
            object_descriptions=["Long exposed wooden ceiling beam"],
            short_names=["wooden_beam"],
            object_type=ObjectType.CEILING_MOUNTED,
            desired_dimensions=[[4.5, 0.2, 0.15]],
        )
        candidates = [
            HssdRetrievalResult(
                mesh_path=f"/tmp/beam_{index}.glb",
                hssd_id=f"beam_{index}",
                object_name=f"beam candidate {index}",
                similarity_score=0.9 - index * 0.01,
                size=(1.2, 0.2, 0.15),
                category="beam",
            )
            for index in range(2)
        ]
        response = HssdRetrievalServerResponse(
            results=candidates,
            query_description=request.object_descriptions[0],
        )
        self.asset_manager.hssd_client = MagicMock()
        self.asset_manager.hssd_client.retrieve_objects.return_value = iter(
            [(0, response)]
        )

        procedural_beam = MagicMock(spec=SceneObject)
        with (
            patch.object(
                self.asset_manager,
                "_rank_direct_hssd_candidates",
                return_value=RenderedAssetChoice(
                    candidates=candidates,
                    selected_hssd_id="beam_0",
                    selected_index=1,
                ),
            ),
            patch.object(
                self.asset_manager,
                "_process_direct_hssd_candidate",
                side_effect=ValueError("selected beam cannot be fitted"),
            ) as process_candidate,
            patch.object(
                self.asset_manager,
                "_create_procedural_structural_ceiling_span",
                return_value=procedural_beam,
            ) as create_procedural_beam,
        ):
            result = self.asset_manager._retrieve_hssd_assets(request)

        self.assertEqual(
            [
                call.kwargs["candidate"].hssd_id
                for call in process_candidate.call_args_list
            ],
            ["beam_0"],
        )
        self.assertEqual(result.successful_assets, [procedural_beam])
        self.assertEqual(result.failed_assets, [])
        create_procedural_beam.assert_called_once()

    def test_unknown_rendered_choice_id_falls_back_to_retrieval_order(self):
        request = AssetGenerationRequest(
            object_descriptions=["A wooden desk"],
            short_names=["desk"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[1.2, 0.6, 0.75]],
        )
        candidates = [
            HssdRetrievalResult(
                mesh_path=f"/tmp/desk_{index}.glb",
                hssd_id=f"desk_{index}",
                object_name=f"desk candidate {index}",
                similarity_score=0.9 - index * 0.01,
                size=(1.2, 0.6, 0.75),
                category="desk",
            )
            for index in range(2)
        ]
        response = HssdRetrievalServerResponse(
            results=candidates,
            query_description=request.object_descriptions[0],
        )
        self.asset_manager.hssd_client = MagicMock()
        self.asset_manager.hssd_client.retrieve_objects.return_value = iter(
            [(0, response)]
        )
        recovered = MagicMock(spec=SceneObject)
        with (
            patch.object(
                self.asset_manager,
                "_rank_direct_hssd_candidates",
                return_value=RenderedAssetChoice(
                    candidates=candidates,
                    selected_hssd_id="not-in-retrieval",
                    selected_index=1,
                ),
            ),
            patch.object(
                self.asset_manager,
                "_process_direct_hssd_candidate",
                side_effect=[ValueError("first candidate invalid"), recovered],
            ) as process_candidate,
        ):
            result = self.asset_manager._retrieve_hssd_assets(request)

        self.assertEqual(
            [
                call.kwargs["candidate"].hssd_id
                for call in process_candidate.call_args_list
            ],
            ["desk_0", "desk_1"],
        )
        self.assertEqual(result.successful_assets, [recovered])

    def test_linear_ceiling_asset_can_fit_its_requested_span(self):
        canonical_path = self.temp_dir / "beam_canonical.gltf"
        final_path = self.temp_dir / "beam.gltf"
        # glTF Y-up extents map to SceneSmith [width, depth, height].
        trimesh.creation.box(extents=[1.2, 0.15, 0.2]).export(canonical_path)

        exact_axes = self.asset_manager._linear_ceiling_exact_fit_axes(
            canonical_path=canonical_path,
            desired_dimensions=[4.5, 0.2, 0.15],
        )
        _, bbox_min, bbox_max, _ = self.asset_manager._scale_and_measure_canonical_mesh(
            canonical_path=canonical_path,
            final_path=final_path,
            desired_dimensions=[4.5, 0.2, 0.15],
            exact_fit_axes=exact_axes,
        )

        self.assertEqual(exact_axes, (0,))
        np.testing.assert_allclose(
            bbox_max - bbox_min, [4.5, 0.2, 0.15], rtol=1e-5, atol=1e-5
        )

    def test_linear_cutlery_aligns_requested_horizontal_axis_to_candidate(self):
        canonical_path = self.temp_dir / "fork_canonical.gltf"
        # glTF Y-up extents map to SceneSmith [width, depth, height]. The
        # candidate's long horizontal axis is scene Y, unlike the request.
        trimesh.creation.box(extents=[0.055, 0.013, 0.273]).export(canonical_path)
        requested = [0.19, 0.025, 0.008]

        aligned = self.asset_manager._align_linear_cutlery_requested_dimensions(
            canonical_path=canonical_path,
            object_type=ObjectType.MANIPULAND,
            description="Stainless steel dinner fork",
            short_name="fork",
            desired_dimensions=requested,
        )

        self.assertEqual(aligned, [0.025, 0.19, 0.008])
        with self.assertRaisesRegex(ValueError, "does not fit requested proportions"):
            self.asset_manager._scale_and_measure_canonical_mesh(
                canonical_path=canonical_path,
                final_path=self.temp_dir / "unaligned_fork.gltf",
                desired_dimensions=requested,
            )
        _, bbox_min, bbox_max, _ = self.asset_manager._scale_and_measure_canonical_mesh(
            canonical_path=canonical_path,
            final_path=self.temp_dir / "aligned_fork.gltf",
            desired_dimensions=aligned,
        )
        actual_dimensions = bbox_max - bbox_min
        validate_uniform_dimension_fit(actual_dimensions, aligned)

    def test_linear_cutlery_alignment_skips_same_axis_and_non_cutlery_requests(self):
        canonical_path = self.temp_dir / "spoon_canonical.gltf"
        # This candidate's long horizontal axis is already scene X.
        trimesh.creation.box(extents=[0.273, 0.013, 0.055]).export(canonical_path)
        requested = [0.19, 0.025, 0.008]

        same_axis = self.asset_manager._align_linear_cutlery_requested_dimensions(
            canonical_path=canonical_path,
            object_type=ObjectType.MANIPULAND,
            description="Stainless steel dinner spoon",
            short_name="spoon",
            desired_dimensions=requested,
        )
        non_cutlery = self.asset_manager._align_linear_cutlery_requested_dimensions(
            canonical_path=canonical_path,
            object_type=ObjectType.MANIPULAND,
            description="Slim decorative vase",
            short_name="vase",
            desired_dimensions=requested,
        )
        furniture = self.asset_manager._align_linear_cutlery_requested_dimensions(
            canonical_path=canonical_path,
            object_type=ObjectType.FURNITURE,
            description="Long dining bench",
            short_name="bench",
            desired_dimensions=requested,
        )

        self.assertIs(same_axis, requested)
        self.assertIs(non_cutlery, requested)
        self.assertIs(furniture, requested)

    def test_linear_cutlery_widens_short_axis_only_to_uniform_fit_limit(self):
        canonical_path = self.temp_dir / "wide_fork_canonical.gltf"
        trimesh.creation.box(extents=[0.055, 0.013, 0.273]).export(canonical_path)
        requested = [0.24, 0.015, 0.015]

        aligned = self.asset_manager._align_linear_cutlery_requested_dimensions(
            canonical_path=canonical_path,
            object_type=ObjectType.MANIPULAND,
            description="Stainless steel dinner fork",
            short_name="fork",
            desired_dimensions=requested,
        )

        self.assertEqual(aligned[1], requested[0])
        self.assertEqual(aligned[2], requested[2])
        self.assertGreater(aligned[0], requested[1])
        _, bbox_min, bbox_max, _ = self.asset_manager._scale_and_measure_canonical_mesh(
            canonical_path=canonical_path,
            final_path=self.temp_dir / "wide_aligned_fork.gltf",
            desired_dimensions=aligned,
        )
        validate_uniform_dimension_fit(bbox_max - bbox_min, aligned)

    def test_linear_ceiling_fit_rejects_round_or_extreme_candidate(self):
        round_path = self.temp_dir / "round_fixture.gltf"
        extreme_path = self.temp_dir / "tiny_beam.gltf"
        trimesh.creation.box(extents=[0.8, 0.2, 0.8]).export(round_path)
        trimesh.creation.box(extents=[0.1, 0.15, 0.2]).export(extreme_path)

        self.assertEqual(
            self.asset_manager._linear_ceiling_exact_fit_axes(
                canonical_path=round_path,
                desired_dimensions=[4.5, 0.2, 0.15],
            ),
            (),
        )
        self.assertEqual(
            self.asset_manager._linear_ceiling_exact_fit_axes(
                canonical_path=extreme_path,
                desired_dimensions=[4.5, 0.2, 0.15],
            ),
            (),
        )

    def test_procedural_structural_span_requires_unambiguous_beam_request(self):
        self.assertTrue(
            self.asset_manager._is_structural_ceiling_span_request(
                description="Exposed reclaimed-wood ceiling beam",
                short_name="rustic_beam",
                desired_dimensions=[4.5, 0.2, 0.15],
            )
        )
        self.assertFalse(
            self.asset_manager._is_structural_ceiling_span_request(
                description="Round wooden stool used as a ceiling decoration",
                short_name="beam",
                desired_dimensions=[4.5, 0.2, 0.15],
            )
        )
        self.assertFalse(
            self.asset_manager._is_structural_ceiling_span_request(
                description="Rustic wooden beam",
                short_name="rustic_beam",
                desired_dimensions=[1.0, 0.5, 0.15],
            )
        )

    def test_procedural_structural_span_has_requested_beam_geometry(self):
        request = AssetGenerationRequest(
            object_descriptions=["Exposed reclaimed-wood ceiling beam"],
            short_names=["rustic_beam"],
            object_type=ObjectType.CEILING_MOUNTED,
            desired_dimensions=[[4.5, 0.2, 0.15]],
        )
        config = self.asset_manager._create_asset_paths(
            request.object_descriptions, request.short_names
        )[0]
        config.sdf_dir.mkdir(parents=True, exist_ok=True)
        sdf_path = config.sdf_dir / "rustic_beam.sdf"

        with (
            patch.object(
                self.asset_manager,
                "_generate_collision_geometry",
                return_value=[trimesh.creation.box(extents=[1.0, 1.0, 1.0])],
            ),
            patch(
                "scenesmith.agent_utils.asset_manager.generate_drake_sdf",
                return_value=sdf_path,
            ),
        ):
            beam = self.asset_manager._create_procedural_structural_ceiling_span(
                request=request,
                index=0,
                config=config,
                semantic_name="rustic_beam",
            )

        self.assertEqual(beam.metadata["asset_source"], "procedural_structural")
        self.assertEqual(beam.metadata["semantic_name"], "rustic_beam")
        np.testing.assert_allclose(
            beam.bbox_max - beam.bbox_min,
            [4.5, 0.2, 0.15],
            rtol=1e-5,
            atol=1e-5,
        )
        self.assertTrue(beam.geometry_path.exists())

    def test_direct_hssd_candidate_preserves_baked_scale_for_support_surfaces(self):
        """Direct retries must keep the scale used by HSSD surface annotations."""
        request = AssetGenerationRequest(
            object_descriptions=["Dining room sideboard"],
            requested_descriptions=["Mahogany sideboard with framed doors"],
            short_names=["sideboard"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[1.36, 0.53, 0.85]],
        )
        candidate = HssdRetrievalResult(
            mesh_path=str(self.temp_dir / "sideboard.gltf"),
            hssd_id="sideboard_mesh",
            object_name="sideboard",
            similarity_score=0.9,
            size=(1.2, 0.47, 0.75),
            category="sideboard",
        )
        config = self.asset_manager._create_asset_paths(
            request.object_descriptions, request.short_names
        )[0]
        physics = MeshPhysicsAnalysis(
            up_axis="+Y",
            front_axis="+Z",
            material="wood",
            mass_kg=20.0,
            mass_range_kg=[15.0, 25.0],
            friction_coefficient=0.4,
        )
        bbox_min = np.array([-0.68, -0.265, 0.0])
        bbox_max = np.array([0.68, 0.265, 0.85])
        applied_scale = 1.135
        created = SceneObject(
            object_id="sideboard_0",
            object_type=ObjectType.FURNITURE,
            name="sideboard",
            description="Dining room sideboard",
            transform=MagicMock(),
        )

        with (
            patch.object(
                self.asset_manager, "_analyze_mesh_physics", return_value=physics
            ),
            patch.object(
                self.asset_manager,
                "_override_hssd_asset_annotations",
                return_value=physics,
            ),
            patch("scenesmith.agent_utils.asset_manager.canonicalize_mesh"),
            patch.object(
                self.asset_manager,
                "_scale_and_measure_canonical_mesh",
                return_value=(
                    config.sdf_dir / "sideboard.gltf",
                    bbox_min,
                    bbox_max,
                    applied_scale,
                ),
            ),
            patch.object(
                self.asset_manager, "_generate_collision_geometry", return_value=[]
            ),
            patch("scenesmith.agent_utils.asset_manager.generate_drake_sdf"),
            patch.object(
                self.asset_manager, "_create_scene_object", return_value=created
            ) as create_scene_object,
        ):
            result = self.asset_manager._process_direct_hssd_candidate(
                request=request,
                index=0,
                config=config,
                candidate=candidate,
            )

        self.assertIs(result, created)
        kwargs = create_scene_object.call_args.kwargs
        self.assertEqual(kwargs["scale_factor"], applied_scale)
        self.assertEqual(kwargs["config"].description, "Dining room sideboard")
        self.assertEqual(
            kwargs["additional_metadata"]["requested_description"],
            "Mahogany sideboard with framed doors",
        )
        self.assertEqual(
            kwargs["additional_metadata"]["requested_dimensions"],
            request.desired_dimensions[0],
        )
        self.assertEqual(
            kwargs["additional_metadata"]["actual_dimensions"],
            [1.36, 0.53, 0.85],
        )

    def test_direct_hssd_candidate_can_preserve_native_dimensions(self):
        """The experiment switch must bypass local HSSD mesh fitting only."""
        self.asset_manager.cfg.asset_manager.hssd.scale_to_requested_dimensions = (
            False
        )
        request = AssetGenerationRequest(
            object_descriptions=["Dining room sideboard"],
            short_names=["sideboard"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[1.36, 0.53, 0.85]],
        )
        candidate = HssdRetrievalResult(
            mesh_path=str(self.temp_dir / "sideboard.gltf"),
            hssd_id="sideboard_mesh",
            object_name="sideboard",
            similarity_score=0.9,
            size=(1.2, 0.47, 0.75),
            category="sideboard",
        )
        config = self.asset_manager._create_asset_paths(
            request.object_descriptions, request.short_names
        )[0]
        physics = MeshPhysicsAnalysis(
            up_axis="+Y",
            front_axis="+Z",
            material="wood",
            mass_kg=20.0,
            mass_range_kg=[15.0, 25.0],
            friction_coefficient=0.4,
        )
        bbox_min = np.array([-0.6, -0.235, 0.0])
        bbox_max = np.array([0.6, 0.235, 0.75])
        created = MagicMock(spec=SceneObject)

        with (
            patch.object(
                self.asset_manager, "_analyze_mesh_physics", return_value=physics
            ),
            patch.object(
                self.asset_manager,
                "_override_hssd_asset_annotations",
                return_value=physics,
            ),
            patch("scenesmith.agent_utils.asset_manager.canonicalize_mesh"),
            patch.object(
                self.asset_manager,
                "_scale_and_measure_canonical_mesh",
                return_value=(
                    config.sdf_dir / "sideboard.gltf",
                    bbox_min,
                    bbox_max,
                    1.0,
                ),
            ) as scale_mesh,
            patch.object(
                self.asset_manager, "_generate_collision_geometry", return_value=[]
            ),
            patch("scenesmith.agent_utils.asset_manager.generate_drake_sdf"),
            patch.object(
                self.asset_manager, "_create_scene_object", return_value=created
            ) as create_scene_object,
        ):
            result = self.asset_manager._process_direct_hssd_candidate(
                request=request,
                index=0,
                config=config,
                candidate=candidate,
            )

        self.assertIs(result, created)
        self.assertIsNone(scale_mesh.call_args.kwargs["desired_dimensions"])
        kwargs = create_scene_object.call_args.kwargs
        self.assertEqual(kwargs["scale_factor"], 1.0)
        self.assertFalse(
            kwargs["additional_metadata"]["requested_dimension_fit_applied"]
        )

    def test_direct_hssd_rug_uses_planar_fit_and_static_covering_sdf(self):
        request = AssetGenerationRequest(
            object_descriptions=["Rectangular low-pile area rug"],
            short_names=["area_rug"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[2.4, 1.6, 0.02]],
        )
        candidate = HssdRetrievalResult(
            mesh_path=str(self.temp_dir / "rug.gltf"),
            hssd_id="rug_mesh",
            object_name="patterned rug",
            similarity_score=0.91,
            size=(2.0, 1.3, 0.006),
            category="rug",
        )
        config = self.asset_manager._create_asset_paths(
            request.object_descriptions, request.short_names
        )[0]
        physics = MeshPhysicsAnalysis(
            up_axis="+Y",
            front_axis="+Z",
            material="fabric",
            mass_kg=2.0,
            mass_range_kg=[1.0, 3.0],
            friction_coefficient=0.5,
        )
        bbox_min = np.array([-1.2, -0.8, 0.0])
        bbox_max = np.array([1.2, 0.8, 0.008])
        created = MagicMock(spec=SceneObject)

        with (
            patch.object(
                self.asset_manager, "_analyze_mesh_physics", return_value=physics
            ),
            patch.object(
                self.asset_manager,
                "_override_hssd_asset_annotations",
                return_value=physics,
            ),
            patch("scenesmith.agent_utils.asset_manager.canonicalize_mesh"),
            patch.object(
                self.asset_manager,
                "_scale_and_measure_canonical_mesh",
                return_value=(
                    config.sdf_dir / "area_rug.gltf",
                    bbox_min,
                    bbox_max,
                    1.2,
                ),
            ) as scale_mesh,
            patch.object(
                self.asset_manager, "_generate_collision_geometry"
            ) as collision,
            patch(
                "scenesmith.agent_utils.asset_manager.generate_thin_covering_sdf"
            ) as generate_covering,
            patch.object(
                self.asset_manager, "_create_scene_object", return_value=created
            ) as create_scene_object,
        ):
            result = self.asset_manager._process_direct_hssd_candidate(
                request=request,
                index=0,
                config=config,
                candidate=candidate,
            )

        self.assertIs(result, created)
        self.assertEqual(scale_mesh.call_args.kwargs["fit_axes"], (0, 1))
        collision.assert_not_called()
        generate_covering.assert_called_once()
        metadata = create_scene_object.call_args.kwargs["additional_metadata"]
        self.assertEqual(metadata["asset_source"], "thin_covering")
        self.assertEqual(metadata["retrieval_source"], "hssd")
        self.assertEqual(metadata["hssd_mesh_id"], "rug_mesh")

    def test_square_hssd_rug_is_exactly_fitted_on_both_planar_axes(self):
        canonical_path = self.temp_dir / "square_rug_canonical.gltf"
        final_path = self.temp_dir / "square_rug.gltf"
        trimesh.creation.box(extents=[3.0, 0.01, 2.0]).export(canonical_path)

        _, bbox_min, bbox_max, _ = self.asset_manager._scale_and_measure_canonical_mesh(
            canonical_path=canonical_path,
            final_path=final_path,
            desired_dimensions=[2.0, 2.0, 0.05],
            fit_axes=(0, 1),
            exact_fit_axes=(0, 1),
        )

        np.testing.assert_allclose(
            (bbox_max - bbox_min)[:2], [2.0, 2.0], rtol=1e-5, atol=1e-5
        )

    def test_empty_dimensions_preserve_canonical_asset_scale(self):
        canonical_path = self.temp_dir / "clock_canonical.gltf"
        final_path = self.temp_dir / "clock.gltf"
        trimesh.creation.box(extents=[0.3, 0.2, 0.4]).export(canonical_path)

        _, bbox_min, bbox_max, applied_scale = (
            self.asset_manager._scale_and_measure_canonical_mesh(
                canonical_path=canonical_path,
                final_path=final_path,
                desired_dimensions=[],
            )
        )

        self.assertEqual(applied_scale, 1.0)
        self.assertTrue(final_path.exists())
        np.testing.assert_allclose(
            bbox_max - bbox_min, [0.3, 0.4, 0.2], rtol=1e-5, atol=1e-5
        )

    def test_plant_uniform_fit_relaxation_is_targeted(self):
        """Plant envelopes may use 0.45; other assets retain the 0.50 floor."""
        actual = np.array([0.6, 0.754861, 0.556976])
        requested = np.array([0.6, 0.6, 1.2])

        plant_min_ratio = self.asset_manager._hssd_uniform_fit_min_ratio(
            "Large indoor potted floor plant"
        )
        self.assertEqual(plant_min_ratio, 0.45)
        validate_uniform_dimension_fit(actual, requested, min_ratio=plant_min_ratio)

        non_plant_min_ratio = self.asset_manager._hssd_uniform_fit_min_ratio(
            "Tall wooden bookcase"
        )
        self.assertEqual(non_plant_min_ratio, 0.5)
        with self.assertRaisesRegex(ValueError, "allowed=\\[0.5, 1.75\\]"):
            validate_uniform_dimension_fit(
                actual, requested, min_ratio=non_plant_min_ratio
            )

    def test_create_asset_paths_disambiguates_duplicate_short_names(self):
        """Duplicate requested objects must not share intermediate asset paths."""
        paths = self.asset_manager._create_asset_paths(
            object_descriptions=[
                "modern wooden nightstand with drawer",
                "modern wooden nightstand with drawer",
            ],
            short_names=["nightstand", "nightstand"],
        )

        self.assertEqual(len(paths), 2)
        self.assertNotEqual(paths[0].sdf_dir, paths[1].sdf_dir)
        self.assertNotEqual(paths[0].geometry_path, paths[1].geometry_path)
        self.assertNotEqual(paths[0].image_path, paths[1].image_path)
        self.assertIn("nightstand_000_", paths[0].sdf_dir.name)
        self.assertIn("nightstand_001_", paths[1].sdf_dir.name)

    @patch("scenesmith.agent_utils.asset_manager.scale_mesh_uniformly_to_dimensions")
    @patch("pathlib.Path.glob")
    @patch(
        "scenesmith.agent_utils.asset_manager.AssetManager._extract_bounds_from_visual_mesh"
    )
    def test_generate_assets_initial_operation(
        self, mock_extract_bounds, mock_glob, mock_scale_mesh
    ):
        """Test generate_assets with INITIAL operation type."""
        # Mock SDF file discovery - return one SDF file.
        mock_sdf_path = Path("/test/asset.sdf")
        mock_scale_mesh.return_value = (mock_sdf_path, 1.0)
        mock_glob.return_value = [mock_sdf_path]

        # Mock bounds extraction to return dummy bounds.
        mock_extract_bounds.return_value = (
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
        )

        # Mock asset client to return a valid response object.
        self.mock_geometry_client.generate_geometries.return_value = iter(
            [(0, GeometryGenerationServerResponse(geometry_path=str(mock_sdf_path)))]
        )

        request = AssetGenerationRequest(
            object_descriptions=["Modern sofa"],
            short_names=["modern_sofa"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[2.0, 0.9, 0.8]],
            style_context="Modern minimalist living room",
            operation_type=AssetOperationType.INITIAL,
        )

        result = self.asset_manager.generate_assets(request)

        # Verify image generation was called with correct contract.
        self.mock_image_generator.generate_images.assert_called_once()
        call_args = self.mock_image_generator.generate_images.call_args
        self.assertEqual(
            call_args.kwargs["style_prompt"], "Modern minimalist living room"
        )
        self.assertEqual(call_args.kwargs["object_descriptions"], ["Modern sofa"])
        self.assertEqual(len(call_args.kwargs["output_paths"]), 1)

        # Verify asset client was called.
        self.mock_geometry_client.generate_geometries.assert_called_once()

        # Verify result contract.
        self.assertIsInstance(result, AssetGenerationResult)
        self.assertTrue(result.all_succeeded)
        self.assertEqual(len(result.successful_assets), 1)
        self.assertIsInstance(result.successful_assets[0], SceneObject)
        self.assertEqual(result.successful_assets[0].name, "modern_sofa")
        self.assertEqual(result.successful_assets[0].object_type, ObjectType.FURNITURE)
        self.assertIn("generation_timestamp", result.successful_assets[0].metadata)

    @patch("scenesmith.agent_utils.asset_manager.scale_mesh_uniformly_to_dimensions")
    @patch("pathlib.Path.glob")
    @patch(
        "scenesmith.agent_utils.asset_manager.AssetManager._extract_bounds_from_visual_mesh"
    )
    def test_generate_assets_multiple_items(
        self, mock_extract_bounds, mock_glob, mock_scale_mesh
    ):
        """Test generate_assets with multiple items in a batch."""
        # Mock SDF file discovery - return one SDF file per call.
        mock_sdf_paths = [Path("/test/asset1.sdf"), Path("/test/asset2.sdf")]
        mock_glob.side_effect = [[path] for path in mock_sdf_paths]
        mock_scale_mesh.side_effect = [(path, 1.0) for path in mock_sdf_paths]

        # Mock bounds extraction to return dummy bounds.
        mock_extract_bounds.return_value = (
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
        )

        # Mock asset client to return valid response objects.
        self.mock_geometry_client.generate_geometries.return_value = iter(
            [
                (i, GeometryGenerationServerResponse(geometry_path=str(path)))
                for i, path in enumerate(mock_sdf_paths)
            ]
        )

        descriptions = ["Modern sofa", "Coffee table"]
        request = AssetGenerationRequest(
            object_descriptions=descriptions,
            short_names=["modern_sofa", "coffee_table"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[2.0, 0.9, 0.8], [1.2, 0.6, 0.45]],
            style_context="Modern style",
            operation_type=AssetOperationType.ADDITION,
        )

        result = self.asset_manager.generate_assets(request)

        # Verify batch processing contract.
        self.assertIsInstance(result, AssetGenerationResult)
        self.assertTrue(result.all_succeeded)
        self.assertEqual(len(result.successful_assets), 2)
        self.mock_geometry_client.generate_geometries.assert_called_once()

        # Verify all items were processed with correct names.
        result_names = {obj.name for obj in result.successful_assets}
        expected_names = {"modern_sofa", "coffee_table"}
        self.assertEqual(result_names, expected_names)

        # Verify all results are proper SceneObjects.
        for obj in result.successful_assets:
            self.assertIsInstance(obj, SceneObject)
            self.assertEqual(obj.object_type, ObjectType.FURNITURE)

    @patch("scenesmith.agent_utils.asset_manager.scale_mesh_uniformly_to_dimensions")
    @patch("pathlib.Path.glob")
    @patch(
        "scenesmith.agent_utils.asset_manager.AssetManager._extract_bounds_from_visual_mesh"
    )
    def test_generate_assets_different_operation_types(
        self, mock_extract_bounds, mock_glob, mock_scale_mesh
    ):
        """Test generate_assets with different operation types."""
        # Mock SDF file discovery.
        mock_glob.return_value = [Path("/test/asset.sdf")]
        mock_scale_mesh.return_value = (Path("/test/asset.sdf"), 1.0)

        # Mock bounds extraction to return dummy bounds.
        mock_extract_bounds.return_value = (
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
        )

        for op_type in [
            AssetOperationType.INITIAL,
            AssetOperationType.ADDITION,
            AssetOperationType.REPLACEMENT,
        ]:
            with self.subTest(operation_type=op_type):
                # Set up mock for this iteration.
                self.mock_geometry_client.generate_geometries.return_value = iter(
                    [
                        (
                            0,
                            GeometryGenerationServerResponse(
                                geometry_path="/test/asset.sdf"
                            ),
                        )
                    ]
                )

                request = AssetGenerationRequest(
                    object_descriptions=["Test item"],
                    short_names=["test_item"],
                    object_type=ObjectType.FURNITURE,
                    desired_dimensions=[[1.0, 1.0, 1.0]],
                    operation_type=op_type,
                )

                result = self.asset_manager.generate_assets(request)

                # Verify contract: returns AssetGenerationResult with successful assets.
                self.assertIsInstance(result, AssetGenerationResult)
                self.assertTrue(result.all_succeeded)
                self.assertEqual(len(result.successful_assets), 1)
                self.assertIsInstance(result.successful_assets[0], SceneObject)

                # Verify image generation was called.
                self.mock_image_generator.generate_images.assert_called()

                # Reset mocks for next iteration.
                self.mock_image_generator.reset_mock()
                self.mock_geometry_client.reset_mock()

    def test_generate_assets_error_handling(self):
        """Test error handling in generate_assets."""
        # Mock image generation to fail.
        self.mock_image_generator.generate_images.side_effect = Exception(
            "Image generation failed"
        )

        request = AssetGenerationRequest(
            object_descriptions=["Test item"],
            short_names=["test_item"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[1.0, 1.0, 1.0]],
        )

        with self.assertRaises(Exception) as context:
            self.asset_manager.generate_assets(request)

        # Verify original error message is preserved (not wrapped).
        self.assertIn("Image generation failed", str(context.exception))

    def test_no_sdf_file_error(self):
        """Test error when no SDF file is generated."""
        # Create empty directory.
        sdf_dir = self.temp_dir / "empty_sdf"
        sdf_dir.mkdir()

        with self.assertRaises(RuntimeError) as context:
            self.asset_manager._find_sdf_file(sdf_dir)

        self.assertIn("No SDF file generated", str(context.exception))

    def test_multiple_sdf_files_error(self):
        """Test error when multiple SDF files are found."""
        # Create directory with multiple SDF files.
        sdf_dir = self.temp_dir / "multi_sdf"
        sdf_dir.mkdir()
        (sdf_dir / "asset1.sdf").touch()
        (sdf_dir / "asset2.sdf").touch()

        with self.assertRaises(RuntimeError) as context:
            self.asset_manager._find_sdf_file(sdf_dir)

        self.assertIn("Multiple SDF files generated", str(context.exception))

    def test_3d_generation_failure(self):
        """Test handling of 3D geometry generation failures."""
        self.mock_geometry_client.generate_geometries.side_effect = RuntimeError(
            "3D generation failed"
        )

        request = AssetGenerationRequest(
            object_descriptions=["Test chair"],
            short_names=["test_chair"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[0.5, 0.5, 0.9]],
        )

        with self.assertRaises(RuntimeError) as context:
            self.asset_manager.generate_assets(request)

        # Verify original error message is preserved (not wrapped at top level).
        self.assertIn("3D generation failed", str(context.exception))

    def test_asset_registry_integration(self):
        """Test that AssetManager integrates with AssetRegistry."""
        # Verify registry is initialized.
        self.assertIsNotNone(self.asset_manager.registry)
        self.assertEqual(self.asset_manager.registry.size(), 0)

    @patch("scenesmith.agent_utils.asset_manager.scale_mesh_uniformly_to_dimensions")
    @patch("pathlib.Path.glob")
    @patch(
        "scenesmith.agent_utils.asset_manager.AssetManager._extract_bounds_from_visual_mesh"
    )
    def test_assets_registered_after_generation(
        self, mock_extract_bounds, mock_glob, mock_scale_mesh
    ):
        """Test that generated assets are automatically registered."""
        # Mock SDF file discovery.
        mock_sdf_path = Path("/test/asset.sdf")
        mock_scale_mesh.return_value = (mock_sdf_path, 1.0)
        mock_glob.return_value = [mock_sdf_path]

        # Mock bounds extraction to return dummy bounds.
        mock_extract_bounds.return_value = (
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
        )

        # Mock asset client to return a valid response object.
        self.mock_geometry_client.generate_geometries.return_value = iter(
            [(0, GeometryGenerationServerResponse(geometry_path=str(mock_sdf_path)))]
        )

        request = AssetGenerationRequest(
            object_descriptions=["Test chair"],
            short_names=["test_chair"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[0.5, 0.5, 0.9]],
        )

        result = self.asset_manager.generate_assets(request)

        # Verify asset was registered.
        self.assertEqual(self.asset_manager.registry.size(), 1)
        self.assertIsInstance(result, AssetGenerationResult)
        self.assertTrue(result.all_succeeded)
        self.assertEqual(len(result.successful_assets), 1)

        generated_asset = result.successful_assets[0]
        retrieved_asset = self.asset_manager.get_asset_by_id(generated_asset.object_id)
        self.assertEqual(retrieved_asset, generated_asset)

    @patch("trimesh.load")
    def test_extract_bounds_from_visual_mesh_success(self, mock_trimesh_load):
        """Test that bounds extraction returns correct values from GLTF mesh."""
        # Mock trimesh mesh with known bounds and make it look like real Trimesh.
        mock_mesh = MagicMock(spec=trimesh.Trimesh)
        mock_mesh.bounds = [[0.0, 0.0, 0.0], [1.0, 2.0, 0.5]]
        mock_trimesh_load.return_value = mock_mesh

        # Create required file structure.
        sdf_path = self.temp_dir / "test_asset" / "test_asset.sdf"
        sdf_path.parent.mkdir(parents=True, exist_ok=True)
        sdf_path.write_text("<sdf></sdf>")

        # GLTF file should be alongside the SDF file.
        gltf_path = sdf_path.with_suffix(".gltf")
        gltf_path.write_text("{}")

        # Test the contract: returns tuple of min/max bounds.
        bbox_min, bbox_max = self.asset_manager._extract_bounds_from_visual_mesh(
            sdf_path
        )

        # GLTF uses X-right/Y-up/Z-forward; the asset manager exposes
        # SceneSmith's X-right/Y-forward/Z-up bounds.
        np.testing.assert_array_equal(bbox_min, [0.0, -0.5, 0.0])
        np.testing.assert_array_equal(bbox_max, [1.0, 0.0, 2.0])

    @patch("scenesmith.agent_utils.asset_manager.scale_mesh_uniformly_to_dimensions")
    @patch("pathlib.Path.glob")
    @patch(
        "scenesmith.agent_utils.asset_manager.AssetManager._extract_bounds_from_visual_mesh"
    )
    def test_generate_assets_with_duplicates_same_dimensions(
        self, mock_extract_bounds, mock_glob, mock_scale_mesh
    ):
        """Test that duplicates with same dimensions are detected and removed."""
        # Mock SDF file discovery - return one SDF file per unique item (3 total).
        mock_sdf_paths = [
            Path("/test/desk.sdf"),
            Path("/test/chair.sdf"),
            Path("/test/printer.sdf"),
        ]
        mock_glob.side_effect = [[path] for path in mock_sdf_paths]
        mock_scale_mesh.side_effect = [(path, 1.0) for path in mock_sdf_paths]

        # Mock bounds extraction.
        mock_extract_bounds.return_value = (
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
        )

        # Mock geometry client to return only unique items (3).
        self.mock_geometry_client.generate_geometries.return_value = iter(
            [
                (i, GeometryGenerationServerResponse(geometry_path=str(path)))
                for i, path in enumerate(mock_sdf_paths)
            ]
        )

        # Create request with duplicates.
        descriptions = [
            "Modern office desk",
            "Modern office desk",  # Duplicate of index 0
            "Ergonomic office chair",
            "Ergonomic office chair",  # Duplicate of index 2
            "Commercial laser printer",
        ]
        dimensions = [
            [1.5, 0.75, 0.75],
            [1.5, 0.75, 0.75],  # Same as index 0
            [0.6, 0.6, 1.0],
            [0.6, 0.6, 1.0],  # Same as index 2
            [0.5, 0.5, 0.4],
        ]
        request = AssetGenerationRequest(
            object_descriptions=descriptions,
            short_names=[
                "office_desk",
                "office_desk_2",
                "office_chair",
                "office_chair_2",
                "laser_printer",
            ],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=dimensions,
            style_context="Modern office",
            operation_type=AssetOperationType.INITIAL,
        )

        result = self.asset_manager.generate_assets(request)

        # Verify only unique items were generated (3 instead of 5).
        self.assertIsInstance(result, AssetGenerationResult)
        self.assertTrue(result.all_succeeded)
        self.assertEqual(len(result.successful_assets), 3)

        # Verify duplicate info was stored.
        self.assertIsNotNone(self.asset_manager.last_duplicate_info)
        self.assertEqual(len(self.asset_manager.last_duplicate_info), 2)

        # Verify correct duplicates were detected.
        self.assertIn("Modern office desk", self.asset_manager.last_duplicate_info)
        self.assertIn("Ergonomic office chair", self.asset_manager.last_duplicate_info)
        self.assertEqual(
            self.asset_manager.last_duplicate_info["Modern office desk"], [1]
        )
        self.assertEqual(
            self.asset_manager.last_duplicate_info["Ergonomic office chair"], [3]
        )

        # Verify returned objects are correct.
        result_names = {obj.name for obj in result.successful_assets}
        expected_names = {"office_desk", "office_chair", "laser_printer"}
        self.assertEqual(result_names, expected_names)

    @patch("scenesmith.agent_utils.asset_manager.scale_mesh_uniformly_to_dimensions")
    @patch("pathlib.Path.glob")
    @patch(
        "scenesmith.agent_utils.asset_manager.AssetManager._extract_bounds_from_visual_mesh"
    )
    def test_generate_assets_with_duplicates_different_dimensions(
        self, mock_extract_bounds, mock_glob, mock_scale_mesh
    ):
        """Test that duplicates with different dimensions are NOT deduplicated."""
        # Mock SDF file discovery.
        mock_sdf_paths = [Path("/test/table1.sdf"), Path("/test/table2.sdf")]
        mock_glob.side_effect = [[path] for path in mock_sdf_paths]
        mock_scale_mesh.side_effect = [(path, 1.0) for path in mock_sdf_paths]

        # Mock bounds extraction.
        mock_extract_bounds.return_value = (
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
        )

        # Mock geometry client.
        self.mock_geometry_client.generate_geometries.return_value = iter(
            [
                (i, GeometryGenerationServerResponse(geometry_path=str(path)))
                for i, path in enumerate(mock_sdf_paths)
            ]
        )

        # Same description but different dimensions.
        descriptions = ["Dining table", "Dining table"]
        dimensions = [[1.8, 0.9, 0.75], [2.0, 1.0, 0.75]]  # Different widths
        request = AssetGenerationRequest(
            object_descriptions=descriptions,
            short_names=["dining_table_1", "dining_table_2"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=dimensions,
            style_context="Modern dining room",
            operation_type=AssetOperationType.INITIAL,
        )

        result = self.asset_manager.generate_assets(request)

        # Both should be generated (no deduplication).
        self.assertIsInstance(result, AssetGenerationResult)
        self.assertTrue(result.all_succeeded)
        self.assertEqual(len(result.successful_assets), 2)

        # No duplicates should be detected.
        self.assertIsNone(self.asset_manager.last_duplicate_info)

    @patch("scenesmith.agent_utils.asset_manager.scale_mesh_uniformly_to_dimensions")
    @patch("pathlib.Path.glob")
    @patch(
        "scenesmith.agent_utils.asset_manager.AssetManager._extract_bounds_from_visual_mesh"
    )
    def test_generate_assets_no_duplicates(
        self, mock_extract_bounds, mock_glob, mock_scale_mesh
    ):
        """Test that no duplicates are detected when all items are unique."""
        # Mock SDF file discovery.
        mock_sdf_paths = [Path("/test/sofa.sdf"), Path("/test/table.sdf")]
        mock_glob.side_effect = [[path] for path in mock_sdf_paths]
        mock_scale_mesh.side_effect = [(path, 1.0) for path in mock_sdf_paths]

        # Mock bounds extraction.
        mock_extract_bounds.return_value = (
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
        )

        # Mock geometry client.
        self.mock_geometry_client.generate_geometries.return_value = iter(
            [
                (i, GeometryGenerationServerResponse(geometry_path=str(path)))
                for i, path in enumerate(mock_sdf_paths)
            ]
        )

        descriptions = ["Modern sofa", "Coffee table"]
        request = AssetGenerationRequest(
            object_descriptions=descriptions,
            short_names=["modern_sofa", "coffee_table"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[2.0, 0.9, 0.8], [1.2, 0.6, 0.45]],
            style_context="Modern style",
            operation_type=AssetOperationType.INITIAL,
        )

        result = self.asset_manager.generate_assets(request)

        # All items should be generated.
        self.assertIsInstance(result, AssetGenerationResult)
        self.assertTrue(result.all_succeeded)
        self.assertEqual(len(result.successful_assets), 2)

        # No duplicates should be detected.
        self.assertIsNone(self.asset_manager.last_duplicate_info)

    @patch("scenesmith.agent_utils.asset_manager.scale_mesh_uniformly_to_dimensions")
    @patch("pathlib.Path.glob")
    @patch(
        "scenesmith.agent_utils.asset_manager.AssetManager._extract_bounds_from_visual_mesh"
    )
    def test_generate_assets_multiple_duplicates_of_same_item(
        self, mock_extract_bounds, mock_glob, mock_scale_mesh
    ):
        """Test detection of multiple duplicates of the same item."""
        # Mock SDF file discovery.
        mock_sdf_paths = [Path("/test/chair.sdf")]
        mock_glob.side_effect = [[path] for path in mock_sdf_paths]
        mock_scale_mesh.side_effect = [(path, 1.0) for path in mock_sdf_paths]

        # Mock bounds extraction.
        mock_extract_bounds.return_value = (
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
        )

        # Mock geometry client.
        self.mock_geometry_client.generate_geometries.return_value = iter(
            [
                (
                    0,
                    GeometryGenerationServerResponse(
                        geometry_path=str(mock_sdf_paths[0])
                    ),
                )
            ]
        )

        # Four identical chairs.
        descriptions = ["Dining chair"] * 4
        dimensions = [[0.5, 0.5, 0.9]] * 4
        request = AssetGenerationRequest(
            object_descriptions=descriptions,
            short_names=["chair_1", "chair_2", "chair_3", "chair_4"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=dimensions,
            style_context="Dining room",
            operation_type=AssetOperationType.INITIAL,
        )

        result = self.asset_manager.generate_assets(request)

        # Only one unique item should be generated.
        self.assertIsInstance(result, AssetGenerationResult)
        self.assertTrue(result.all_succeeded)
        self.assertEqual(len(result.successful_assets), 1)

        # Verify duplicate info.
        self.assertIsNotNone(self.asset_manager.last_duplicate_info)
        self.assertEqual(len(self.asset_manager.last_duplicate_info), 1)
        self.assertIn("Dining chair", self.asset_manager.last_duplicate_info)

        # Three duplicates should be detected (indices 1, 2, 3).
        self.assertEqual(
            self.asset_manager.last_duplicate_info["Dining chair"], [1, 2, 3]
        )

    @patch("scenesmith.agent_utils.asset_manager.scale_mesh_uniformly_to_dimensions")
    @patch("pathlib.Path.glob")
    @patch(
        "scenesmith.agent_utils.asset_manager.AssetManager._extract_bounds_from_visual_mesh"
    )
    def test_partial_success_continues_processing(
        self, mock_extract_bounds, mock_glob, mock_scale_mesh
    ):
        """Test that partial success is handled gracefully.

        When one asset fails during conversion, remaining assets should still be
        processed.
        """
        # Mock SDF file discovery for successful assets.
        mock_sdf_paths = [Path("/test/bed.sdf"), Path("/test/chair.sdf")]
        mock_glob.side_effect = [[path] for path in mock_sdf_paths]
        mock_scale_mesh.side_effect = [(path, 1.0) for path in mock_sdf_paths]

        # Mock bounds extraction.
        mock_extract_bounds.return_value = (
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
        )

        # Mock geometry client to return 3 geometries.
        all_geometry_paths = [
            Path("/test/bed.glb"),
            Path("/test/nightstand.glb"),
            Path("/test/chair.glb"),
        ]
        self.mock_geometry_client.generate_geometries.return_value = iter(
            [
                (i, GeometryGenerationServerResponse(geometry_path=str(path)))
                for i, path in enumerate(all_geometry_paths)
            ]
        )

        # Mock _convert_mesh_to_simulation_asset to fail for index 1 (nightstand).
        original_convert = self.asset_manager._convert_mesh_to_simulation_asset

        def mock_convert_with_failure(
            geometry_path, config, object_type, desired_dimensions
        ):
            if "nightstand" in str(geometry_path):
                raise RuntimeError(
                    "Degenerate mesh: Z dimension is too small (0.000028m)"
                )
            # For successful assets, use the original mock behavior from setUp.
            return original_convert(
                geometry_path, config, object_type, desired_dimensions
            )

        with patch.object(
            self.asset_manager,
            "_convert_mesh_to_simulation_asset",
            side_effect=mock_convert_with_failure,
        ):
            request = AssetGenerationRequest(
                object_descriptions=["King bed", "Nightstand", "Accent chair"],
                short_names=["king_bed", "nightstand", "accent_chair"],
                object_type=ObjectType.FURNITURE,
                desired_dimensions=[[2.0, 2.0, 1.0], [0.5, 0.5, 0.6], [0.7, 0.7, 0.9]],
                style_context="Bedroom furniture",
                operation_type=AssetOperationType.INITIAL,
            )

            result = self.asset_manager.generate_assets(request)

        # Verify partial success structure.
        self.assertIsInstance(result, AssetGenerationResult)
        self.assertFalse(result.all_succeeded)
        self.assertTrue(result.has_failures)

        # Verify 2 assets succeeded (bed and chair).
        self.assertEqual(len(result.successful_assets), 2)
        success_names = {obj.name for obj in result.successful_assets}
        self.assertEqual(success_names, {"king_bed", "accent_chair"})

        # Verify 1 asset failed (nightstand).
        self.assertEqual(len(result.failed_assets), 1)
        failed_asset = result.failed_assets[0]
        self.assertIsInstance(failed_asset, FailedAsset)
        self.assertEqual(failed_asset.index, 1)
        self.assertEqual(failed_asset.description, "Nightstand")
        self.assertIn("Degenerate mesh", failed_asset.error_message)

        # Verify ALL geometries were attempted (critical benefit of issue #86).
        # The geometry client should have streamed all 3 geometries.
        self.mock_geometry_client.generate_geometries.assert_called_once()

    @patch("scenesmith.agent_utils.asset_manager.scale_mesh_uniformly_to_dimensions")
    @patch("pathlib.Path.glob")
    @patch(
        "scenesmith.agent_utils.asset_manager.AssetManager._extract_bounds_from_visual_mesh"
    )
    def test_multiple_failures_collected(
        self, mock_extract_bounds, mock_glob, mock_scale_mesh
    ):
        """Test that multiple failures are collected and reported.

        Verifies that when multiple assets fail, all failures are collected and
        returned in the result.
        """
        # Mock SDF file discovery for the one successful asset.
        mock_sdf_path = Path("/test/table.sdf")
        mock_glob.side_effect = [[mock_sdf_path]]
        mock_scale_mesh.side_effect = [(mock_sdf_path, 1.0)]

        # Mock bounds extraction.
        mock_extract_bounds.return_value = (
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
        )

        # Mock geometry client to return 4 geometries.
        all_geometry_paths = [
            Path("/test/wardrobe.glb"),
            Path("/test/table.glb"),
            Path("/test/dresser.glb"),
            Path("/test/tv_stand.glb"),
        ]
        self.mock_geometry_client.generate_geometries.return_value = iter(
            [
                (i, GeometryGenerationServerResponse(geometry_path=str(path)))
                for i, path in enumerate(all_geometry_paths)
            ]
        )

        # Mock _convert_mesh_to_simulation_asset to fail for indices 0, 2, 3.
        original_convert = self.asset_manager._convert_mesh_to_simulation_asset

        def mock_convert_with_failures(
            geometry_path, config, object_type, desired_dimensions
        ):
            path_str = str(geometry_path)
            if "wardrobe" in path_str:
                raise RuntimeError("Mesh too thin in X dimension")
            elif "dresser" in path_str:
                raise RuntimeError("VLM analysis failed")
            elif "tv_stand" in path_str:
                raise RuntimeError("CoACD decomposition timeout")
            # Table succeeds.
            return original_convert(
                geometry_path, config, object_type, desired_dimensions
            )

        with patch.object(
            self.asset_manager,
            "_convert_mesh_to_simulation_asset",
            side_effect=mock_convert_with_failures,
        ):
            request = AssetGenerationRequest(
                object_descriptions=["Wardrobe", "Coffee table", "Dresser", "TV stand"],
                short_names=["wardrobe", "coffee_table", "dresser", "tv_stand"],
                object_type=ObjectType.FURNITURE,
                desired_dimensions=[
                    [2.0, 0.6, 2.0],
                    [1.2, 0.6, 0.45],
                    [1.5, 0.5, 1.0],
                    [1.8, 0.4, 0.6],
                ],
                style_context="Modern furniture",
                operation_type=AssetOperationType.INITIAL,
            )

            result = self.asset_manager.generate_assets(request)

        # Verify partial success structure.
        self.assertIsInstance(result, AssetGenerationResult)
        self.assertFalse(result.all_succeeded)
        self.assertTrue(result.has_failures)

        # Verify 1 asset succeeded (coffee table).
        self.assertEqual(len(result.successful_assets), 1)
        self.assertEqual(result.successful_assets[0].name, "coffee_table")

        # Verify 3 assets failed.
        self.assertEqual(len(result.failed_assets), 3)

        # Verify failure details for each failed asset.
        failed_by_index = {fa.index: fa for fa in result.failed_assets}
        self.assertEqual(set(failed_by_index.keys()), {0, 2, 3})

        # Check wardrobe failure (index 0).
        self.assertEqual(failed_by_index[0].description, "Wardrobe")
        self.assertIn("too thin", failed_by_index[0].error_message)

        # Check dresser failure (index 2).
        self.assertEqual(failed_by_index[2].description, "Dresser")
        self.assertIn("VLM analysis", failed_by_index[2].error_message)

        # Check TV stand failure (index 3).
        self.assertEqual(failed_by_index[3].description, "TV stand")
        self.assertIn("CoACD", failed_by_index[3].error_message)


class TestAssetManagerDimensionControl(unittest.TestCase):
    """Test AssetManager dimension control functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.output_dir = Path(self.temp_dir)
        self.mock_logger = create_mock_logger(self.output_dir)

    def tearDown(self):
        """Clean up test fixtures."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_asset_generation_request_with_dimensions(self):
        """Test AssetGenerationRequest with desired_dimensions."""
        request = AssetGenerationRequest(
            object_descriptions=["Modern sofa", "Coffee table"],
            short_names=["modern_sofa", "coffee_table"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[[2.0, 0.9, 0.85], [1.2, 0.6, 0.45]],
        )

        self.assertEqual(len(request.desired_dimensions), 2)
        self.assertEqual(request.desired_dimensions[0], [2.0, 0.9, 0.85])
        self.assertEqual(request.desired_dimensions[1], [1.2, 0.6, 0.45])

    def test_validate_dimensions_mismatch(self):
        """Test validation error when dimensions don't match descriptions."""
        with (
            patch("scenesmith.agent_utils.asset_manager.create_image_generator"),
            patch("scenesmith.agent_utils.asset_manager.GeometryGenerationClient"),
        ):
            asset_manager = AssetManager(
                logger=self.mock_logger,
                vlm_service=MagicMock(),
                blender_server=MagicMock(),
                collision_client=MagicMock(),
                cfg=create_mock_cfg(),
                agent_type=AgentType.FURNITURE,
            )

        # Create request with mismatched dimensions.
        request = AssetGenerationRequest(
            object_descriptions=["Sofa", "Table"],
            short_names=["sofa", "table"],
            object_type=ObjectType.FURNITURE,
            desired_dimensions=[
                (2.0, 0.9, 0.85)
            ],  # Only one dimension for two objects.
        )

        with self.assertRaises(ValueError) as context:
            asset_manager.generate_assets(request)

        self.assertIn("Mismatch between desired_dimensions", str(context.exception))

    @patch("scenesmith.agent_utils.asset_manager.generate_drake_sdf")
    @patch("scenesmith.agent_utils.asset_manager.canonicalize_mesh")
    @patch("scenesmith.agent_utils.asset_manager.analyze_mesh_orientation_and_material")
    @patch("scenesmith.agent_utils.asset_manager.scale_mesh_uniformly_to_dimensions")
    def test_mesh_scaling_when_dimensions_provided(
        self,
        mock_scale_mesh,
        mock_analyze,
        mock_canon,
        mock_sdf,
    ):
        """Test that mesh scaling is called when dimensions are provided."""
        # Mock VLM analysis.
        mock_analyze.return_value = MeshPhysicsAnalysis(
            up_axis="+Z",
            front_axis="+Y",
            material="wood",
            mass_kg=10.0,
            mass_range_kg=(8.0, 12.0),
        )

        with (
            patch("scenesmith.agent_utils.asset_manager.create_image_generator"),
            patch("scenesmith.agent_utils.asset_manager.GeometryGenerationClient"),
        ):
            asset_manager = AssetManager(
                logger=self.mock_logger,
                vlm_service=MagicMock(),
                blender_server=MagicMock(),
                collision_client=MagicMock(),
                cfg=create_mock_cfg(),
                agent_type=AgentType.FURNITURE,
            )

        # Mock geometry client to return a geometry path.
        mock_response = GeometryGenerationServerResponse(
            geometry_path=str(self.temp_dir / "test.glb")
        )
        asset_manager.geometry_client.generate_geometries = MagicMock(
            return_value=[(0, mock_response)]
        )

        # Mock image generator.
        asset_manager.image_generator.generate_images = MagicMock()

        # Create actual test geometry file.
        test_mesh = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
        test_geometry_path = Path(mock_response.geometry_path)
        test_geometry_path.parent.mkdir(parents=True, exist_ok=True)
        test_mesh.export(test_geometry_path)

        # Mock the SDF creation and mesh files.
        sdf_dir = self.temp_dir / "generated_assets" / "sdf" / "test_1234567890"
        sdf_dir.mkdir(parents=True, exist_ok=True)
        sdf_path = sdf_dir / "test.sdf"
        gltf_path = sdf_dir / "test.gltf"

        # Create dummy SDF and GLTF files.
        sdf_path.write_text("<sdf></sdf>")
        test_mesh.export(gltf_path)

        # Mock canonicalize_mesh to create canonical file.
        def mock_canon_side_effect(gltf_path, output_path, **kwargs):
            test_mesh.export(output_path)

        mock_canon.side_effect = mock_canon_side_effect

        # Mock scale_mesh_uniformly_to_dimensions to create scaled file.
        def mock_scale_side_effect(
            mesh_path, desired_dimensions, output_path, **kwargs
        ):
            test_mesh.export(output_path)
            return (output_path, 1.5)

        mock_scale_mesh.side_effect = mock_scale_side_effect

        # Mock blender_server.convert_glb_to_gltf to create GLTF file.
        def mock_convert_side_effect(input_path, output_path, export_yup=False):
            test_mesh.export(output_path)
            return output_path

        asset_manager.blender_server.convert_glb_to_gltf.side_effect = (
            mock_convert_side_effect
        )

        # collision_client is already mocked in AssetManager init.

        # Mock _find_sdf_file and _extract_bounds_from_visual_mesh.
        with (
            patch.object(asset_manager, "_find_sdf_file", return_value=sdf_path),
            patch.object(
                asset_manager,
                "_extract_bounds_from_visual_mesh",
                return_value=(
                    np.array([0, 0, 0]),
                    np.array([1, 1, 1]),
                ),
            ),
        ):
            # Create request with dimensions.
            request = AssetGenerationRequest(
                object_descriptions=["Test object"],
                short_names=["test"],
                object_type=ObjectType.FURNITURE,
                desired_dimensions=[[1.8, 0.9, 0.75]],
            )

            # Generate assets.
            asset_manager.generate_assets(request)

        # Verify scale_mesh_uniformly_to_dimensions was called.
        mock_scale_mesh.assert_called_once()
        call_args = mock_scale_mesh.call_args
        # Scaling operates on GLTF Y-up dimensions: width, height, depth.
        self.assertEqual(call_args[1]["desired_dimensions"], [1.8, 0.75, 0.9])


class TestHssdFrontAxisOverride(unittest.TestCase):
    """Tests for SceneBenchmark HSSD front-axis annotation handling."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.mock_logger = create_mock_logger(self.temp_dir)

    def tearDown(self):
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_hsm_front_vector_maps_to_blender_minus_y(self):
        """HSM +Z-forward becomes SceneSmith/Blender -Y."""
        self.assertEqual(_normalize_hssd_annotation_front_axis([0.0, 0.0, 1.0]), "-Y")

    @patch(
        "scenesmith.agent_utils.asset_manager._get_hssd_front_axis_annotation_record"
    )
    def test_annotation_replaces_only_front_axis(self, mock_annotation_record):
        """Curated front replaces VLM orientation without changing physics metadata."""
        mock_annotation_record.return_value = {
            "canonical_front": {
                "asset_local_front_axis": [0.0, 0.0, 1.0],
            }
        }
        asset_manager = object.__new__(AssetManager)
        asset_manager.cfg = create_mock_cfg()
        physics = MeshPhysicsAnalysis(
            up_axis="+Z",
            front_axis="+X",
            material="wood",
            mass_kg=10.0,
            mass_range_kg=(8.0, 12.0),
        )

        overridden = asset_manager._override_hssd_front_axis_from_annotations(
            physics_analysis=physics,
            hssd_id="hssd-chair",
        )

        self.assertEqual(overridden.front_axis, "-Y")
        self.assertEqual(overridden.up_axis, physics.up_axis)
        self.assertEqual(overridden.material, physics.material)
        self.assertEqual(overridden.mass_kg, physics.mass_kg)
        mock_annotation_record.assert_called_once_with("hssd-chair", None)

    @patch(
        "scenesmith.agent_utils.asset_manager._get_hssd_front_axis_annotation_record"
    )
    def test_unified_annotation_overrides_physics(self, mock_annotation_record):
        mock_annotation_record.return_value = {
            "canonical_front": {"asset_local_front_axis": [0.0, 0.0, 1.0]},
            "asset_physics": {
                "material": "steel",
                "mass_kg": 20.0,
                "mass_range_kg": [12.0, 30.0],
                "friction_coefficient": 0.73,
            },
            "asset_quality": {"overall_score": 0.9, "is_acceptable": True},
        }
        asset_manager = object.__new__(AssetManager)
        asset_manager.cfg = create_mock_cfg()
        physics = MeshPhysicsAnalysis("+Z", "+X", "wood", 10.0, (8.0, 12.0))

        overridden = asset_manager._override_hssd_asset_annotations(
            physics, "hssd-chair"
        )

        self.assertEqual(overridden.front_axis, "-Y")
        self.assertEqual(overridden.material, "steel")
        self.assertEqual(overridden.mass_kg, 20.0)
        self.assertEqual(overridden.mass_range_kg, (12.0, 30.0))
        self.assertEqual(overridden.friction_coefficient, 0.73)
        mock_annotation_record.assert_called_once_with("hssd-chair", None)

    @patch(
        "scenesmith.agent_utils.asset_manager._get_hssd_front_axis_annotation_record"
    )
    def test_invalid_physics_fields_fall_back_independently(
        self, mock_annotation_record
    ):
        mock_annotation_record.return_value = {
            "asset_physics": {
                "material": "metal",
                "mass_kg": -2,
                "mass_range_kg": [5, 1],
                "friction_coefficient": 3.0,
            }
        }
        asset_manager = object.__new__(AssetManager)
        asset_manager.cfg = create_mock_cfg()
        physics = MeshPhysicsAnalysis("+Z", "+X", "wood", 10.0, (8.0, 12.0))

        overridden = asset_manager._override_hssd_asset_annotations(physics, "bad")

        self.assertEqual(overridden, physics)


if __name__ == "__main__":
    unittest.main()
