"""Analytic regression tests for rejection waterfall and camera/floor geometric conventions."""

import numpy as np
import pytest

from preserve.perception.waterfall import (
    RejectionWaterfall,
    align_camera_to_site_frame,
    apply_extrinsic,
    euclidean_range_to_optical_depth,
    orient_floor_normal_up,
    scale_intrinsics,
    unproject_depth_to_camera,
    w2c_to_c2w,
)


def test_optical_depth_vs_euclidean_range_defect() -> None:
    """Confusing Euclidean ray distance with optical-axis Z warps peripheral floor points."""
    k = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    h, w = 480, 640
    # Flat wall/plane at optical depth Z = 2.0 m in camera frame.
    z_true = np.full((h, w), 2.0, dtype=np.float64)
    pts_true = unproject_depth_to_camera(z_true, k, depth_type="optical_z")
    euclidean_r = np.linalg.norm(pts_true, axis=-1)

    # Converting Euclidean range back to optical Z recovers exact Z = 2.0 m.
    z_recovered = euclidean_range_to_optical_depth(euclidean_r, k)
    assert np.max(np.abs(z_recovered - z_true)) < 1e-12

    # Naive unprojection treating Euclidean r as optical Z introduces > 0.35 m error at corners.
    pts_wrong = unproject_depth_to_camera(euclidean_r, k, depth_type="optical_z")
    corner_err = float(np.linalg.norm(pts_wrong[0, 0] - pts_true[0, 0]))
    assert corner_err > 0.35


def test_w2c_vs_c2w_extrinsic_convention_defect() -> None:
    """DA3 outputs w2c [R|t]; treating w2c as c2w misaligns multi-view world coordinates."""
    # 90-degree yaw rotation + camera located at world (3, 1, 2).
    r_w2c = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam_pos_world = np.array([3.0, 1.0, 2.0], dtype=np.float64)
    t_w2c = -(r_w2c @ cam_pos_world)
    extrinsic_w2c = np.hstack((r_w2c, t_w2c[:, None]))

    p_world_true = np.array([[5.0, 2.0, 0.0], [1.0, -1.0, 0.5]], dtype=np.float64)
    p_cam = (p_world_true @ r_w2c.T) + t_w2c

    # Correct w2c -> c2w inversion recovers exact world points.
    p_world_recovered = apply_extrinsic(p_cam, extrinsic_w2c, convention="w2c")
    assert np.max(np.abs(p_world_recovered - p_world_true)) < 1e-12

    # Treating w2c directly as c2w fails badly.
    p_world_wrong = apply_extrinsic(p_cam, extrinsic_w2c, convention="c2w")
    assert np.max(np.abs(p_world_wrong - p_world_true)) > 2.0

    # Camera origin (0,0,0) in camera frame maps to cam_pos_world.
    c2w = w2c_to_c2w(extrinsic_w2c)
    assert np.allclose(c2w[:3, 3], cam_pos_world, atol=1e-12)


def test_resized_intrinsics_scaling() -> None:
    """Resizing images from 640x480 to 518x392 must scale fx, fy, cx, cy proportionally."""
    k_orig = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    k_resized = scale_intrinsics(k_orig, (480, 640), (392, 518))
    assert k_resized[0, 0] == pytest.approx(600.0 * (518.0 / 640.0))
    assert k_resized[1, 1] == pytest.approx(600.0 * (392.0 / 480.0))
    assert k_resized[0, 2] == pytest.approx(320.0 * (518.0 / 640.0))
    assert k_resized[1, 2] == pytest.approx(240.0 * (392.0 / 480.0))


def test_floor_normal_orientation_and_site_alignment() -> None:
    """Floor normal must orient toward camera -Y (up) so floor points land on z=0."""
    # Camera at height 1.5 m looking horizontally (+Z forward, +Y down -> floor at y = +1.5).
    floor_pts_cam = np.array([[0.0, 1.5, 2.0], [1.0, 1.5, 3.0], [-1.0, 1.5, 4.0]])
    # Downward normal (0, +1, 0) should be flipped to (0, -1, 0) so +Z_site is up.
    n_up = orient_floor_normal_up(np.array([0.0, 1.0, 0.0]))
    assert np.allclose(n_up, [0.0, -1.0, 0.0])

    # Floor equation: n_up . p + 1.5 = 0 -> floor_offset_m = 1.5.
    pts_site = align_camera_to_site_frame(floor_pts_cam, np.array([0.0, 1.0, 0.0]), 1.5)
    assert np.allclose(pts_site[:, 2], 0.0, atol=1e-12)

    # An obstacle 0.8 m above the floor (y = 0.7 in cam) lands at z_site = +0.8 m.
    obs_cam = np.array([[0.0, 0.7, 2.5]])
    obs_site = align_camera_to_site_frame(obs_cam, np.array([0.0, 1.0, 0.0]), 1.5)
    assert obs_site[0, 2] == pytest.approx(0.8)


def test_rejection_waterfall_accounting() -> None:
    wf = RejectionWaterfall.from_counts(
        total_pixels=1000,
        valid_depth_pixels=900,
        confidence_filtered=800,
        discontinuity_filtered=750,
        semantic_floor_filtered=400,
        surface_normal_filtered=350,
        ground_plane_support=300,
        scale_alignment_accepted=280,
        camera_pose_consistent=260,
        ray_traversal_supported=240,
        voxel_evidence_accepted=200,
    )
    assert len(wf.stages) == 10
    assert wf.stages[0].rejected_count == 100
    assert wf.stages[3].name == "semantic_floor_filtered"
    assert wf.stages[3].rejected_count == 350
    assert wf.voxel_evidence_accepted == 200
