"""Read-only validation of the published Blender camera and reference buffers."""

import cv2
import numpy as np

from examples.competition_demo import ASSETS, visible_floor_plane
from preserve.synthetic.loader import discover_scenes
from preserve.synthetic.spec import SceneStateId


def test_blender_buffers_share_camera_grid_and_floor_projection() -> None:
    scenes = discover_scenes(ASSETS)
    assert {scene.manifest.scene_state.state_id for scene in scenes} == set(SceneStateId)
    wall_b_pixels = {}
    slab_faces = 0
    for scene in scenes:
        manifest = scene.manifest
        assert manifest.render_backend == "blender"
        assert manifest.data_provenance == {
            "rgb_image": "synthetic_rendered_observation",
            "geometry": "ground_truth_parametric_spec",
            "depth_map": "ground_truth_raycast_z_depth",
            "segmentation_mask": "ground_truth_semantic_ids",
            "neural_predictions": "none",
        }
        intrinsics = manifest.camera_intrinsics
        assert (intrinsics.height_px, intrinsics.width_px) == (720, 1280)
        rgb = cv2.imread(str(scene.rgb_path))
        depth = cv2.imread(str(scene.depth_path), cv2.IMREAD_UNCHANGED)
        semantic = cv2.imread(str(scene.segmentation_path), cv2.IMREAD_GRAYSCALE)
        assert rgb.shape[:2] == depth.shape == semantic.shape == (720, 1280)
        assert depth.dtype == np.uint16
        assert np.array_equal(depth == 0, semantic == 0)
        assert set(np.unique(semantic)) <= set(manifest.artifacts.segmentation_legend.values())

        camera = manifest.camera_extrinsics
        w2c = np.asarray(camera.world_to_camera)
        c2w = np.asarray(camera.camera_to_world)
        np.testing.assert_allclose(w2c @ c2w, np.eye(4), atol=1e-7)
        k = np.asarray(intrinsics.matrix)
        homography = np.asarray(camera.pixel_to_floor_homography)
        identity = homography @ k @ w2c[:3, [0, 1, 3]]
        np.testing.assert_allclose(identity / identity[2, 2], np.eye(3), atol=1e-7)

        floor = visible_floor_plane(scene, semantic)
        floor_id = manifest.artifacts.segmentation_legend["floor"]
        slab_faces += np.count_nonzero(semantic == floor_id) - np.count_nonzero(floor)
        rows, cols = np.nonzero(floor)
        assert len(rows) > 1000
        rows, cols = rows[::101], cols[::101]
        pixels = np.column_stack((cols, rows, np.ones_like(rows)))
        camera_points = (pixels @ np.linalg.inv(k).T) * (
            depth[rows, cols, None] / manifest.artifacts.depth_units_per_m
        )
        world_points = camera_points @ c2w[:3, :3].T + c2w[:3, 3]
        mapped = pixels @ homography.T
        np.testing.assert_allclose(world_points[:, 2], 0, atol=0.001)
        np.testing.assert_allclose(world_points[:, :2], mapped[:, :2] / mapped[:, 2:], atol=0.003)

        wall_id = manifest.artifacts.segmentation_legend["wall_b"]
        wall_b_pixels[manifest.scene_state.state_id] = np.count_nonzero(semantic == wall_id)

    assert slab_faces > 0
    assert wall_b_pixels[SceneStateId.OCCLUDED_VIEW_UNKNOWN] == 0
    assert wall_b_pixels[SceneStateId.RESOLVED_ADDITIONAL_VIEW] > 1000


def test_blender_rgb_changes_align_with_each_wall_mask() -> None:
    scenes = {scene.manifest.scene_state.state_id: scene for scene in discover_scenes(ASSETS)}
    baseline = scenes[SceneStateId.BASELINE_ACCESSIBLE]
    baseline_rgb = cv2.imread(str(baseline.rgb_path)).astype(np.float32)
    for state, wall in ((SceneStateId.WALL_A_ONLY, "wall_a"), (SceneStateId.WALL_B_ONLY, "wall_b")):
        scene = scenes[state]
        assert scene.manifest.camera_intrinsics == baseline.manifest.camera_intrinsics
        assert scene.manifest.camera_extrinsics == baseline.manifest.camera_extrinsics
        rgb = cv2.imread(str(scene.rgb_path)).astype(np.float32)
        labels = cv2.imread(str(scene.segmentation_path), cv2.IMREAD_GRAYSCALE)
        wall_id = scene.manifest.artifacts.segmentation_legend[wall]
        wall_mask = (labels == wall_id).astype(np.uint8)
        interior = cv2.erode(wall_mask, np.ones((7, 7), dtype=np.uint8)) > 0
        exterior = cv2.dilate(wall_mask, np.ones((15, 15), dtype=np.uint8)) == 0
        # Skip the silhouette band, where antialiasing and artistic surface details differ.
        changed = np.abs(rgb - baseline_rgb).mean(axis=2) > 20
        assert changed[interior].mean() > 0.6
        assert changed[exterior].mean() < 0.1
