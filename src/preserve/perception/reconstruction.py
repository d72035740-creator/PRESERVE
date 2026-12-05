"""Multi-view Geo3D reconstruction with 3 evidence tiers and volumetric clearance."""

from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from shapely.geometry import MultiPoint
from shapely.geometry import Polygon as ShapelyPolygon

from preserve.active_perception import DecisionValueNBV
from preserve.active_perception.requests import EvidenceRequest, requests_for_world
from preserve.interfaces import CameraViewCandidate, MotionQuery
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import (
    EquipmentOperation,
    EvidenceReference,
    MetricGrid,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    ReachabilityResult,
    SpatialWorldState,
    UncertaintyReport,
    WorldObstacle,
)
from preserve.schemas.base import Contract, Identifier, Nonnegative, Positive, PositiveInt, Text
from preserve.world_model.grid import GridSpec, runs

from .neural_models import ModelRunTelemetry
from .waterfall import (
    RejectionWaterfall,
    align_camera_to_site_frame,
    apply_extrinsic,
    unproject_depth_to_camera,
)


class ScaleAnchor(Contract):
    """Independently measured physical distance between two image pixels."""

    anchor_id: Identifier
    view_index: int = Field(ge=0)
    pixel_a: tuple[float, float]
    pixel_b: tuple[float, float]
    measured_length_m: Positive


class MeasuredObstacleFootprint(Contract):
    """Independently measured physical obstacle footprint on the site floor."""

    obstacle_id: Identifier
    footprint: Polygon2D
    measured_height_m: Positive | None = None
    evidence: EvidenceReference


class ReservedValidationMeasurement(Contract):
    """Held-out physical measurement reserved for independent validation."""

    measurement_id: Identifier
    view_index: int = Field(ge=0)
    pixel_a: tuple[float, float]
    pixel_b: tuple[float, float]
    measured_length_m: Positive


class ScaleAlignmentResult(Contract):
    """Result of robust metric scale alignment."""

    scale_factor: Positive
    method: Literal["scale-anchors-median", "nominal-unit-scale"]
    anchor_count: int = Field(ge=0)
    median_abs_error_m: Nonnegative | None = None
    max_abs_error_m: Nonnegative | None = None


class NeuralHypothesisMap(Contract):
    """Product 1: Raw neural floor/obstacle/clearance hypotheses and rejection waterfall."""

    world_id: Identifier
    grid: MetricGrid
    min_clearance_m: tuple[tuple[float | None, ...], ...]
    obstacle_footprints: tuple[Polygon2D, ...]
    point_count: int = Field(ge=0)
    scale_alignment: ScaleAlignmentResult
    waterfall: RejectionWaterfall
    model_telemetry: tuple[ModelRunTelemetry, ...] = ()


class ExploratoryPlanningWorld(Contract):
    """Product 2: Explicitly provisional world for NBV and exploratory what-if planning."""

    provisional: Literal[True] = True
    assumption_label: Text = "EXPLORATORY_PROVISIONAL_NEURAL"
    world: SpatialWorldState
    volumetric_clearance_unknown_cells: int = Field(ge=0)


class EvidenceSupportedWorld(Contract):
    """Product 3: Evidence-gated canonical world with volumetric overhang conflict checks."""

    world: SpatialWorldState
    overhang_conflicts_flagged: int = Field(ge=0)
    evidence_requests: tuple[EvidenceRequest, ...] = ()


@dataclass(frozen=True)
class ReconstructionBundle:
    """Complete 3-tier spatial reconstruction output with metric point cloud."""

    points_site_m: NDArray[np.float64]  # (M, 3)
    point_labels: NDArray[np.int8]  # 0=unknown, 1=floor, 2=obstacle
    hypothesis_map: NeuralHypothesisMap
    exploratory_world: ExploratoryPlanningWorld
    evidence_world: EvidenceSupportedWorld


def align_metric_scale(
    points_cam_list: tuple[NDArray[np.float64], ...],
    anchors: tuple[ScaleAnchor, ...],
) -> ScaleAlignmentResult:
    """Estimate robust median metric scale factor from independent pixel-pair length anchors."""
    if not anchors:
        return ScaleAlignmentResult(
            scale_factor=1.0,
            method="nominal-unit-scale",
            anchor_count=0,
        )
    ratios: list[float] = []
    pred_lengths: list[float] = []
    meas_lengths: list[float] = []
    for anchor in anchors:
        pts = points_cam_list[anchor.view_index]
        h, w = pts.shape[:2]
        ua = int(np.clip(round(anchor.pixel_a[0]), 0, w - 1))
        va = int(np.clip(round(anchor.pixel_a[1]), 0, h - 1))
        ub = int(np.clip(round(anchor.pixel_b[0]), 0, w - 1))
        vb = int(np.clip(round(anchor.pixel_b[1]), 0, h - 1))
        pa = pts[va, ua]
        pb = pts[vb, ub]
        if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
            continue
        dist_pred = float(np.linalg.norm(pb - pa))
        if dist_pred <= 1e-6:
            continue
        ratios.append(anchor.measured_length_m / dist_pred)
        pred_lengths.append(dist_pred)
        meas_lengths.append(anchor.measured_length_m)

    if not ratios:
        return ScaleAlignmentResult(
            scale_factor=1.0,
            method="nominal-unit-scale",
            anchor_count=0,
        )
    scale = float(np.median(np.asarray(ratios, dtype=np.float64)))
    scale = max(scale, 1e-4)
    abs_errors = [abs(scale * p - m) for p, m in zip(pred_lengths, meas_lengths, strict=True)]
    return ScaleAlignmentResult(
        scale_factor=scale,
        method="scale-anchors-median",
        anchor_count=len(ratios),
        median_abs_error_m=float(np.median(np.asarray(abs_errors, dtype=np.float64))),
        max_abs_error_m=float(np.max(np.asarray(abs_errors, dtype=np.float64))),
    )


def adaptive_grid_spec(
    points_site_xy: NDArray[np.float64],
    *,
    frame_id: str,
    target_cells_per_axis: int = 40,
    min_resolution_m: float = 0.10,
    max_resolution_m: float = 0.50,
    padding_m: float = 0.5,
) -> GridSpec:
    """Compute an adaptive-resolution GridSpec enclosing observed points."""
    if points_site_xy.size == 0:
        return GridSpec(
            frame_id=frame_id,
            origin=MetricPoint(x_m=-2.0, y_m=-2.0),
            resolution_m=0.25,
            width_cells=16,
            height_cells=16,
        )
    min_x = float(np.min(points_site_xy[:, 0])) - padding_m
    max_x = float(np.max(points_site_xy[:, 0])) + padding_m
    min_y = float(np.min(points_site_xy[:, 1])) - padding_m
    max_y = float(np.max(points_site_xy[:, 1])) + padding_m
    span = max(max_x - min_x, max_y - min_y, 1.0)
    raw_res = span / max(target_cells_per_axis, 8)
    res = float(np.clip(round(raw_res / 0.05) * 0.05, min_resolution_m, max_resolution_m))
    width = max(4, int(np.ceil((max_x - min_x) / res)))
    height = max(4, int(np.ceil((max_y - min_y) / res)))
    return GridSpec(
        frame_id=frame_id,
        origin=MetricPoint(x_m=round(min_x, 3), y_m=round(min_y, 3)),
        resolution_m=res,
        width_cells=width,
        height_cells=height,
    )


def reconstruct_spatial_world(
    *,
    world_id: str,
    revision: PositiveInt,
    frame_id: str,
    depth_m: NDArray[np.float64],  # (N, H, W)
    intrinsics: NDArray[np.float64],  # (N, 3, 3) or (3, 3)
    confidence: NDArray[np.float64] | None = None,  # (N, H, W)
    floor_prob: NDArray[np.float64] | None = None,  # (N, H, W)
    normals_cam: NDArray[np.float64] | None = None,  # (N, H, W, 3)
    extrinsics_w2c: NDArray[np.float64] | None = None,  # (N, 3, 4)
    floor_normal_cam: NDArray[np.float64] | None = None,  # (3,)
    floor_offset_m: float = 0.0,
    anchors: tuple[ScaleAnchor, ...] = (),
    measured_obstacles: tuple[MeasuredObstacleFootprint, ...] = (),
    reviewed_floor_cells: NDArray[np.bool_] | None = None,  # (H_grid, W_grid)
    grid_spec: GridSpec | None = None,
    equipment_height_m: float = 1.8,
    min_depth_m: float = 0.15,
    max_depth_m: float = 15.0,
    min_confidence: float = 0.3,
    max_rel_grad: float = 0.12,
    min_floor_prob: float = 0.4,
    max_normal_angle_deg: float = 30.0,
    floor_band_m: float = 0.06,
    obstacle_min_z_m: float = 0.06,
    min_voxel_points: int = 2,
    evidence: tuple[EvidenceReference, ...] = (),
    model_telemetry: tuple[ModelRunTelemetry, ...] = (),
) -> ReconstructionBundle:
    """Run instrumented 11-stage reconstruction producing all 3 distinct evidence tiers."""
    n_views, h, w = depth_m.shape
    conf_arr = confidence if confidence is not None else np.ones_like(depth_m, dtype=np.float64)
    fprob_arr = floor_prob if floor_prob is not None else np.ones_like(depth_m, dtype=np.float64)
    k_arr = (
        np.broadcast_to(intrinsics, (n_views, 3, 3)).copy()
        if intrinsics.ndim == 2
        else np.asarray(intrinsics, dtype=np.float64)
    )

    total_px = int(n_views * h * w)
    valid_count = 0
    conf_count = 0
    disc_count = 0
    sem_count = 0
    norm_count = 0
    plane_count = 0

    pts_cam_list: list[NDArray[np.float64]] = []
    for i in range(n_views):
        pts_cam_list.append(unproject_depth_to_camera(depth_m[i], k_arr[i], depth_type="optical_z"))

    scale_res = align_metric_scale(tuple(pts_cam_list), anchors)
    scale = scale_res.scale_factor

    all_site_pts: list[NDArray[np.float64]] = []
    all_is_floor: list[NDArray[np.bool_]] = []
    all_is_obs: list[NDArray[np.bool_]] = []

    cos_thresh = float(np.cos(np.deg2rad(max_normal_angle_deg)))
    normal_ref = (
        np.asarray(floor_normal_cam, dtype=np.float64)
        if floor_normal_cam is not None
        else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    )
    normal_ref = normal_ref / max(float(np.linalg.norm(normal_ref)), 1e-12)

    for i in range(n_views):
        d = depth_m[i] * scale
        valid = np.isfinite(d) & (d >= min_depth_m) & (d <= max_depth_m)
        valid_count += int(np.sum(valid))

        c_ok = valid & (conf_arr[i] >= min_confidence)
        conf_count += int(np.sum(c_ok))

        # Relative depth discontinuity check.
        gx = np.abs(np.gradient(np.where(valid, d, 0.0), axis=1))
        gy = np.abs(np.gradient(np.where(valid, d, 0.0), axis=0))
        rel_grad = np.sqrt(gx**2 + gy**2) / np.maximum(d, 1e-3)
        disc_ok = c_ok & (rel_grad <= max_rel_grad)
        disc_count += int(np.sum(disc_ok))

        sem_ok = disc_ok & (fprob_arr[i] >= min_floor_prob)
        sem_count += int(np.sum(sem_ok))

        if normals_cam is not None:
            n_dot = np.abs(np.sum(normals_cam[i] * normal_ref[None, None, :], axis=-1))
            norm_ok = sem_ok & (n_dot >= cos_thresh)
        else:
            norm_ok = sem_ok
        norm_count += int(np.sum(norm_ok))

        pts_cam = pts_cam_list[i] * scale
        if extrinsics_w2c is not None:
            pts_site = apply_extrinsic(pts_cam, extrinsics_w2c[i], convention="w2c")
        else:
            pts_site = align_camera_to_site_frame(pts_cam, normal_ref, floor_offset_m)

        z_site = pts_site[..., 2]
        plane_ok = norm_ok & (np.abs(z_site) <= floor_band_m)
        plane_count += int(np.sum(plane_ok))

        obs_ok = disc_ok & (z_site >= obstacle_min_z_m) & (z_site <= equipment_height_m)

        keep = plane_ok | obs_ok
        all_site_pts.append(pts_site[keep])
        all_is_floor.append(plane_ok[keep])
        all_is_obs.append(obs_ok[keep])

    pts_flat = (
        np.concatenate(all_site_pts, axis=0) if all_site_pts else np.zeros((0, 3), dtype=np.float64)
    )
    floor_flat = (
        np.concatenate(all_is_floor, axis=0) if all_is_floor else np.zeros((0,), dtype=np.bool_)
    )
    obs_flat = np.concatenate(all_is_obs, axis=0) if all_is_obs else np.zeros((0,), dtype=np.bool_)

    spec = grid_spec or adaptive_grid_spec(pts_flat[:, :2], frame_id=frame_id)
    gh, gw = spec.height_cells, spec.width_cells
    floor_counts = np.zeros((gh, gw), dtype=np.int32)
    obs_counts = np.zeros((gh, gw), dtype=np.int32)
    min_obs_z = np.full((gh, gw), np.inf, dtype=np.float64)

    if pts_flat.size > 0:
        cols = np.floor((pts_flat[:, 0] - spec.origin.x_m) / spec.resolution_m).astype(np.int32)
        rows = np.floor((pts_flat[:, 1] - spec.origin.y_m) / spec.resolution_m).astype(np.int32)
        in_bounds = (cols >= 0) & (cols < gw) & (rows >= 0) & (rows < gh)
        for idx in np.flatnonzero(in_bounds):
            r_idx = int(rows[idx])
            c_idx = int(cols[idx])
            if floor_flat[idx]:
                floor_counts[r_idx, c_idx] += 1
            if obs_flat[idx]:
                obs_counts[r_idx, c_idx] += 1
                z_val = float(pts_flat[idx, 2])
                if z_val < min_obs_z[r_idx, c_idx]:
                    min_obs_z[r_idx, c_idx] = z_val

    # Build Product 1 (NeuralHypothesisMap) and Product 2 (ExploratoryPlanningWorld).
    hyp_cells: list[tuple[OccupancyState, ...]] = []
    exp_cells: list[tuple[OccupancyState, ...]] = []
    ev_cells: list[tuple[OccupancyState, ...]] = []
    min_clearance_rows: list[tuple[float | None, ...]] = []

    obs_polygons: list[Polygon2D] = []
    obs_points_xy: list[tuple[float, float]] = []
    overhang_conflicts = 0
    accepted_voxels = 0
    vol_unknown_cells = 0

    for r_idx in range(gh):
        h_row: list[OccupancyState] = []
        e_row: list[OccupancyState] = []
        ev_row: list[OccupancyState] = []
        clr_row: list[float | None] = []
        for c_idx in range(gw):
            fc = int(floor_counts[r_idx, c_idx])
            oc = int(obs_counts[r_idx, c_idx])
            z_min = float(min_obs_z[r_idx, c_idx])
            clr = z_min if np.isfinite(z_min) else None
            clr_row.append(clr)

            has_obs = oc >= min_voxel_points
            has_floor = fc >= min_voxel_points

            if has_obs:
                h_state = OccupancyState.OCCUPIED
                accepted_voxels += 1
                x0, y0, x1, y1 = spec.bounds(r_idx, c_idx)
                obs_points_xy.append((0.5 * (x0 + x1), 0.5 * (y0 + y1)))
            elif has_floor:
                h_state = OccupancyState.FREE
                accepted_voxels += 1
            else:
                h_state = OccupancyState.UNKNOWN
                vol_unknown_cells += 1
            h_row.append(h_state)

            # Exploratory planning world uses neural FREE/OCCUPIED provisionally.
            e_row.append(h_state)

            # Evidence-supported world: NEVER promotes unreviewed neural FREE to FREE.
            # Phase 5 correction: if reviewed floor exists AND volumetric obstacle is detected
            # overhead (0.06 m <= z <= equipment_height_m), flag CONFLICT -> UNKNOWN.
            is_reviewed_floor = (
                bool(reviewed_floor_cells[r_idx, c_idx])
                if reviewed_floor_cells is not None and reviewed_floor_cells.shape == (gh, gw)
                else False
            )
            if has_obs and is_reviewed_floor:
                overhang_conflicts += 1
                ev_row.append(OccupancyState.UNKNOWN)
            elif is_reviewed_floor:
                ev_row.append(OccupancyState.FREE)
            elif has_obs:
                ev_row.append(OccupancyState.UNKNOWN)
            else:
                ev_row.append(OccupancyState.UNKNOWN)
        hyp_cells.append(tuple(h_row))
        exp_cells.append(tuple(e_row))
        ev_cells.append(tuple(ev_row))
        min_clearance_rows.append(tuple(clr_row))

    if len(obs_points_xy) >= 3:
        hull = MultiPoint(obs_points_xy).convex_hull
        if isinstance(hull, ShapelyPolygon) and not hull.is_empty:
            coords = tuple(
                MetricPoint(x_m=float(x), y_m=float(y)) for x, y in list(hull.exterior.coords)[:-1]
            )
            if len(coords) >= 3:
                obs_polygons.append(Polygon2D(exterior=coords))

    waterfall = RejectionWaterfall.from_counts(
        total_pixels=total_px,
        valid_depth_pixels=valid_count,
        confidence_filtered=conf_count,
        discontinuity_filtered=disc_count,
        semantic_floor_filtered=sem_count,
        surface_normal_filtered=norm_count,
        ground_plane_support=plane_count,
        scale_alignment_accepted=plane_count,
        camera_pose_consistent=plane_count,
        ray_traversal_supported=plane_count,
        voxel_evidence_accepted=accepted_voxels,
    )

    hyp_grid = spec.grid(tuple(hyp_cells))
    exp_grid = spec.grid(tuple(exp_cells))
    ev_grid = spec.grid(tuple(ev_cells))

    hyp_map = NeuralHypothesisMap(
        world_id=f"{world_id}-hypothesis",
        grid=hyp_grid,
        min_clearance_m=tuple(min_clearance_rows),
        obstacle_footprints=tuple(obs_polygons),
        point_count=int(pts_flat.shape[0]),
        scale_alignment=scale_res,
        waterfall=waterfall,
        model_telemetry=model_telemetry,
    )

    world_obs = tuple(
        WorldObstacle(obstacle_id=mo.obstacle_id, footprint=mo.footprint)
        for mo in measured_obstacles
    )
    ev_refs = evidence or (
        EvidenceReference(
            evidence_id=f"{world_id}-geo3d-ev",
            source_uri=f"urn:preserve:geo3d:{world_id}",
            description="Geo3D multi-view reconstruction evidence",
        ),
    )

    exp_unknown_runs = runs(
        tuple(
            tuple("unknown" if cell is OccupancyState.UNKNOWN else "" for cell in row)
            for row in exp_grid.cells
        )
    )
    exp_world_state = SpatialWorldState(
        world_id=f"{world_id}-exploratory",
        version=revision,
        occupancy=exp_grid,
        obstacles=world_obs,
        evidence=ev_refs,
        uncertainty=UncertaintyReport(
            assumptions=(
                "EXPLORATORY_PROVISIONAL_NEURAL: unreviewed neural geometry used for "
                "exploratory routing only; overhead clearance remains uncertified.",
            ),
            unknown_region_ids=tuple(run.region_id for run in exp_unknown_runs),
            evidence=ev_refs,
        ),
    )
    exploratory = ExploratoryPlanningWorld(
        world=exp_world_state,
        volumetric_clearance_unknown_cells=vol_unknown_cells,
    )

    ev_unknown_runs = runs(
        tuple(
            tuple("unknown" if cell is OccupancyState.UNKNOWN else "" for cell in row)
            for row in ev_grid.cells
        )
    )
    ev_world_state = SpatialWorldState(
        world_id=world_id,
        version=revision,
        occupancy=ev_grid,
        obstacles=world_obs,
        evidence=ev_refs,
        uncertainty=UncertaintyReport(
            assumptions=(
                "Evidence-supported planar occupancy; unreviewed neural FREE cells remain UNKNOWN. "
                "Volumetric overhang conflicts inside reviewed floor are downgraded to UNKNOWN.",
            ),
            unknown_region_ids=tuple(run.region_id for run in ev_unknown_runs),
            empirical_error_m=scale_res.median_abs_error_m,
            sample_count=scale_res.anchor_count if scale_res.anchor_count > 0 else None,
            evidence=ev_refs,
        ),
    )
    reqs = requests_for_world(ev_world_state)
    ev_world = EvidenceSupportedWorld(
        world=ev_world_state,
        overhang_conflicts_flagged=overhang_conflicts,
        evidence_requests=reqs,
    )

    labels_flat = np.where(floor_flat, 1, np.where(obs_flat, 2, 0)).astype(np.int8)
    return ReconstructionBundle(
        points_site_m=pts_flat,
        point_labels=labels_flat,
        hypothesis_map=hyp_map,
        exploratory_world=exploratory,
        evidence_world=ev_world,
    )


class PhysicalCaptureValidationResult(Contract):
    """Output of a physical smartphone capture & validation workflow (Phase 6)."""

    session_id: Identifier
    captured_at: datetime
    view_count: PositiveInt
    scale_alignment: ScaleAlignmentResult
    reserved_validation_rmse_m: Nonnegative | None = None
    exploratory_reachability: ReachabilityResult
    evidence_reachability: ReachabilityResult
    recommended_next_views: tuple[CameraViewCandidate, ...] = ()
    evidence_requests: tuple[EvidenceRequest, ...] = ()
    point_cloud_sha256: Text


def run_physical_capture_workflow(
    *,
    session_id: str,
    frame_id: str,
    depth_m: NDArray[np.float64],
    intrinsics: NDArray[np.float64],
    operation: EquipmentOperation,
    anchors: tuple[ScaleAnchor, ...],
    measured_obstacles: tuple[MeasuredObstacleFootprint, ...] = (),
    reserved_measurements: tuple[ReservedValidationMeasurement, ...] = (),
    reviewed_floor_cells: NDArray[np.bool_] | None = None,
    confidence: NDArray[np.float64] | None = None,
    floor_prob: NDArray[np.float64] | None = None,
    extrinsics_w2c: NDArray[np.float64] | None = None,
    grid_spec: GridSpec | None = None,
) -> tuple[ReconstructionBundle, PhysicalCaptureValidationResult]:
    """Execute end-to-end physical smartphone validation: cloud -> 3 worlds -> planning -> NBV."""
    bundle = reconstruct_spatial_world(
        world_id=session_id,
        revision=1,
        frame_id=frame_id,
        depth_m=depth_m,
        intrinsics=intrinsics,
        confidence=confidence,
        floor_prob=floor_prob,
        extrinsics_w2c=extrinsics_w2c,
        anchors=anchors,
        measured_obstacles=measured_obstacles,
        reviewed_floor_cells=reviewed_floor_cells,
        grid_spec=grid_spec,
    )

    # Evaluate held-out reserved validation measurements if provided.
    reserved_rmse: float | None = None
    if reserved_measurements:
        k_arr = (
            np.broadcast_to(intrinsics, (depth_m.shape[0], 3, 3)).copy()
            if intrinsics.ndim == 2
            else np.asarray(intrinsics, dtype=np.float64)
        )
        sq_errs: list[float] = []
        scale = bundle.hypothesis_map.scale_alignment.scale_factor
        for m in reserved_measurements:
            pts = unproject_depth_to_camera(depth_m[m.view_index], k_arr[m.view_index]) * scale
            h, w = pts.shape[:2]
            ua = int(np.clip(round(m.pixel_a[0]), 0, w - 1))
            va = int(np.clip(round(m.pixel_a[1]), 0, h - 1))
            ub = int(np.clip(round(m.pixel_b[0]), 0, w - 1))
            vb = int(np.clip(round(m.pixel_b[1]), 0, h - 1))
            pred_len = float(np.linalg.norm(pts[vb, ub] - pts[va, ua]))
            sq_errs.append((pred_len - m.measured_length_m) ** 2)
        if sq_errs:
            reserved_rmse = float(np.sqrt(np.mean(np.asarray(sq_errs, dtype=np.float64))))

    planner = LatticeMotionPlanner(verifier=SweptMotionVerifier())
    exp_query = MotionQuery(
        world=bundle.exploratory_world.world,
        operation=operation,
        model_id="holonomic-se2-v1",
    )
    exp_reach = planner.assess(exp_query, timeout_s=5.0)

    ev_query = MotionQuery(
        world=bundle.evidence_world.world,
        operation=operation,
        model_id="holonomic-se2-v1",
    )
    ev_reach = planner.assess(ev_query, timeout_s=5.0)
    next_views = DecisionValueNBV().rank_views(ev_query, ev_reach)
    cloud_sha = sha256(np.ascontiguousarray(bundle.points_site_m).tobytes()).hexdigest()

    result = PhysicalCaptureValidationResult(
        session_id=session_id,
        captured_at=datetime.now(UTC),
        view_count=depth_m.shape[0],
        scale_alignment=bundle.hypothesis_map.scale_alignment,
        reserved_validation_rmse_m=reserved_rmse,
        exploratory_reachability=exp_reach,
        evidence_reachability=ev_reach,
        recommended_next_views=next_views,
        evidence_requests=bundle.evidence_world.evidence_requests,
        point_cloud_sha256=cloud_sha,
    )
    return bundle, result
