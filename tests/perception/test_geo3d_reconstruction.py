"""Tests for 3-tier Geo3D reconstruction, overhang conflict gating, scale alignment, and caching."""

import numpy as np
import pytest

from preserve.perception.neural_models import compute_cache_key
from preserve.perception.reconstruction import (
    MeasuredObstacleFootprint,
    ReservedValidationMeasurement,
    ScaleAnchor,
    reconstruct_spatial_world,
    run_physical_capture_workflow,
)
from preserve.schemas import (
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    PoseSE2,
    ReachabilityVerdict,
)
from preserve.world_model.grid import GridSpec


def _box_poly(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        exterior=(
            MetricPoint(x_m=x0, y_m=y0),
            MetricPoint(x_m=x1, y_m=y0),
            MetricPoint(x_m=x1, y_m=y1),
            MetricPoint(x_m=x0, y_m=y1),
        )
    )


def _synthetic_room_depth(
    *,
    h: int = 48,
    w: int = 64,
    cam_height_m: float = 1.5,
    scale_div: float = 1.0,
    with_overhang: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a flat floor at y_cam = cam_height_m (site z = 0) with optional overhang."""
    k = np.array([[60.0, 0.0, w / 2.0], [0.0, 60.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    depth = np.full((h, w), 3.0 / scale_div, dtype=np.float64)
    # In OpenCV camera (+Y down), floor is at y_cam = cam_height_m:
    # z_cam = cam_height_m * fy / (v - cy).
    for v in range(h // 2 + 2, h):
        dy = (v - h / 2.0) / 60.0
        z_floor = cam_height_m / dy
        depth[v, :] = np.clip(z_floor, 0.5, 10.0) / scale_div
    if with_overhang:
        # Place an overhanging beam/desk edge at z_site = 0.7 m (y_cam = 0.8 m) in center columns.
        for v in range(h // 2 + 2, h - 4):
            dy = (v - h / 2.0) / 60.0
            depth[v, w // 2 - 4 : w // 2 + 4] = (0.8 / dy) / scale_div
    return depth[None, ...], k


def test_scale_anchor_alignment_and_three_tiers() -> None:
    """Scale anchors recover exact 2.0x metric scale and keep 3 evidence tiers distinct."""
    depth, k = _synthetic_room_depth(scale_div=2.0)
    # Two pixels on the floor at row 36: u=20 and u=44.
    # Unscaled depth at row 36: dy = (36 - 24)/60 = 0.2 -> z_unscaled = (1.5 / 0.2)/2 = 3.75 m.
    # dx_unscaled = (44 - 20)/60 * 3.75 = 1.5 m -> true distance = 3.0 m.
    anchor = ScaleAnchor(
        anchor_id="tape-01",
        view_index=0,
        pixel_a=(20.0, 36.0),
        pixel_b=(44.0, 36.0),
        measured_length_m=3.0,
    )
    bundle = reconstruct_spatial_world(
        world_id="room-a",
        revision=1,
        frame_id="site",
        depth_m=depth,
        intrinsics=k,
        floor_offset_m=1.5,
        anchors=(anchor,),
    )
    assert bundle.hypothesis_map.scale_alignment.method == "scale-anchors-median"
    assert bundle.hypothesis_map.scale_alignment.scale_factor == pytest.approx(2.0, rel=1e-4)
    assert bundle.hypothesis_map.scale_alignment.median_abs_error_m == pytest.approx(0.0, abs=1e-6)

    # Tier 1 & Tier 2 have neural FREE cells; Tier 3 (evidence_world) keeps them UNKNOWN.
    hyp_free = sum(c is OccupancyState.FREE for r in bundle.hypothesis_map.grid.cells for c in r)
    ev_free = sum(
        c is OccupancyState.FREE for r in bundle.evidence_world.world.occupancy.cells for c in r
    )
    assert hyp_free > 0
    assert ev_free == 0
    assert bundle.exploratory_world.provisional is True
    assert "EXPLORATORY_PROVISIONAL_NEURAL" in bundle.exploratory_world.assumption_label


def test_overhang_conflict_prevents_false_free_in_reviewed_floor() -> None:
    """Phase 5 correction: 2D reviewed floor with 3D elevated overhang must downgrade to UNKNOWN."""
    depth, k = _synthetic_room_depth(with_overhang=True)
    spec = GridSpec(
        frame_id="site",
        origin=MetricPoint(x_m=-2.0, y_m=0.0),
        resolution_m=0.5,
        width_cells=8,
        height_cells=8,
    )
    reviewed = np.ones((8, 8), dtype=bool)
    bundle = reconstruct_spatial_world(
        world_id="xyz-overhang",
        revision=1,
        frame_id="site",
        depth_m=depth,
        intrinsics=k,
        floor_offset_m=1.5,
        reviewed_floor_cells=reviewed,
        grid_spec=spec,
    )
    assert bundle.evidence_world.overhang_conflicts_flagged > 0
    ev_unknown = sum(
        c is OccupancyState.UNKNOWN for r in bundle.evidence_world.world.occupancy.cells for c in r
    )
    assert ev_unknown == bundle.evidence_world.overhang_conflicts_flagged


def test_physical_capture_workflow_end_to_end() -> None:
    """Phase 6 workflow: overlapping views + anchors + reserved validation + planning + NBV."""
    depth_1, k = _synthetic_room_depth()
    depth_2 = depth_1.copy()
    depth_2way = np.concatenate((depth_1, depth_2), axis=0)
    spec = GridSpec(
        frame_id="site",
        origin=MetricPoint(x_m=-2.0, y_m=0.0),
        resolution_m=0.5,
        width_cells=8,
        height_cells=8,
    )
    anchor = ScaleAnchor(
        anchor_id="a1",
        view_index=0,
        pixel_a=(20.0, 36.0),
        pixel_b=(44.0, 36.0),
        measured_length_m=3.0,
    )
    reserved = ReservedValidationMeasurement(
        measurement_id="r1",
        view_index=1,
        pixel_a=(22.0, 36.0),
        pixel_b=(42.0, 36.0),
        measured_length_m=2.5,
    )
    obs_fp = MeasuredObstacleFootprint(
        obstacle_id="pillar-1",
        footprint=_box_poly(1.5, 3.0, 2.0, 3.5),
        measured_height_m=2.0,
        evidence=EvidenceReference(
            evidence_id="tape-obs-1",
            source_uri="urn:preserve:field:tape-obs-1",
            description="Measured pillar footprint",
        ),
    )
    op = EquipmentOperation(
        operation_id="deliver-cart",
        activity_id="act-1",
        frame_id="site",
        equipment=EquipmentSpec(
            equipment_id="cart",
            footprint=_box_poly(-0.2, -0.2, 0.2, 0.2),
            height_m=1.2,
        ),
        start=PoseSE2(position=MetricPoint(x_m=-1.0, y_m=2.0), yaw_rad=0.0),
        goal=PoseSE2(position=MetricPoint(x_m=1.0, y_m=2.0), yaw_rad=0.0),
    )
    _, result = run_physical_capture_workflow(
        session_id="terrace-01",
        frame_id="site",
        depth_m=depth_2way,
        intrinsics=k,
        operation=op,
        anchors=(anchor,),
        measured_obstacles=(obs_fp,),
        reserved_measurements=(reserved,),
        grid_spec=spec,
    )
    assert result.view_count == 2
    assert result.reserved_validation_rmse_m == pytest.approx(0.0, abs=1e-6)
    assert result.evidence_reachability.verdict is ReachabilityVerdict.UNKNOWN
    assert len(result.evidence_requests) > 0
    assert len(result.point_cloud_sha256) == 64


def test_deterministic_cache_key_sensitivity() -> None:
    img_a = np.zeros((16, 16, 3), dtype=np.uint8)
    img_b = np.ones((16, 16, 3), dtype=np.uint8)
    k1 = compute_cache_key((img_a, img_b), "depth-anything/DA3-SMALL", "main", {"max_edge": 640})
    k2 = compute_cache_key((img_a, img_b), "depth-anything/DA3-SMALL", "main", {"max_edge": 640})
    k_order = compute_cache_key(
        (img_b, img_a), "depth-anything/DA3-SMALL", "main", {"max_edge": 640}
    )
    k_rev = compute_cache_key((img_a, img_b), "depth-anything/DA3-SMALL", "v1.0", {"max_edge": 640})
    assert k1 == k2
    assert k1 != k_order
    assert k1 != k_rev
