"""Scientific validation of the PRESERVE Industrial Digital Twin Testbed.

Executes two strictly separated evaluation tracks:
1. Primary `observation_only` track: consumes ONLY calibrated RGB + float32 NPY
   optical-axis metric depth under `observations/` via `preserve.perception.rgbd`,
   with `reference/` physically renamed away during perception execution.
2. Secondary `assisted_benchmark` track: retained for comparison using
   visibility-gated `reference/` masks (explicitly labeled).
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from industrial_testbed.scripts.scene_spec import (
    GRID_HEIGHT_CELLS,
    GRID_RESOLUTION_M,
    GRID_WIDTH_CELLS,
    SITE_LENGTH_M,
    SITE_WIDTH_M,
    SWITCHGEAR_GOAL,
    SWITCHGEAR_LENGTH_M,
    SWITCHGEAR_START,
    SWITCHGEAR_WIDTH_M,
    build_scenarios,
    build_static_objects,
    wall_a_object,
    wall_b_object,
)
from preserve.active_perception import CounterfactualDVNBV
from preserve.interfaces import MotionQuery
from preserve.optimization import (
    Blocker,
    BlockingRule,
    CpSatScheduleOptimizer,
    ReplayScheduleVerifier,
    Resource,
    Settings,
)
from preserve.perception.backend import CaptureConfig, OpenCVBackend, ReferencePoint
from preserve.perception.rgbd import (
    FloorCheck,
    RegisteredDepthConfig,
    decode_optical_depth,
    observe_registered_depth,
)
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import (
    ConstructionActivity,
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    MetricGrid,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    PoseSE2,
    ReachabilityVerdict,
    Schedule,
    ScheduledActivity,
    SpatialObservation,
    SpatialWorldState,
    UncertaintyReport,
    WorldObstacle,
)
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene

FRAME = "site"
MODEL_ID = "holonomic-se2-v1"
EPOCH = datetime(2026, 12, 1, 7, 0, 0, tzinfo=UTC)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def poly(points: tuple[tuple[float, float], ...]) -> Polygon2D:
    return Polygon2D(exterior=tuple(MetricPoint(x_m=x, y_m=y) for x, y in points))


def build_operation() -> EquipmentOperation:
    hx = SWITCHGEAR_LENGTH_M / 2.0
    hy = SWITCHGEAR_WIDTH_M / 2.0
    return EquipmentOperation(
        operation_id="op_deliver_ofci_switchgear_sub108",
        activity_id="act_deliver_switchgear",
        equipment=EquipmentSpec(
            equipment_id="ofci_switchgear_sub108",
            footprint=poly(((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))),
            height_m=2.2,
        ),
        frame_id=FRAME,
        start=PoseSE2(
            position=MetricPoint(x_m=SWITCHGEAR_START[0], y_m=SWITCHGEAR_START[1]),
            yaw_rad=SWITCHGEAR_START[2],
        ),
        goal=PoseSE2(
            position=MetricPoint(x_m=SWITCHGEAR_GOAL[0], y_m=SWITCHGEAR_GOAL[1]),
            yaw_rad=SWITCHGEAR_GOAL[2],
        ),
    )


def build_base_world() -> SpatialWorldState:
    obstacles = tuple(
        WorldObstacle(obstacle_id=o.object_id, footprint=poly(o.footprint_polygon_m))
        for o in build_static_objects()
        if o.is_obstacle
    )
    return SpatialWorldState(
        world_id="hyperscale-dc-base",
        version=1,
        occupancy=MetricGrid(
            frame_id=FRAME,
            origin=MetricPoint(x_m=0.0, y_m=0.0),
            resolution_m=GRID_RESOLUTION_M,
            width_cells=GRID_WIDTH_CELLS,
            height_cells=GRID_HEIGHT_CELLS,
            cells=((OccupancyState.FREE,) * GRID_WIDTH_CELLS,) * GRID_HEIGHT_CELLS,
        ),
        obstacles=obstacles,
        evidence=(
            EvidenceReference(
                evidence_id="ref-hyperscale-dc-static",
                source_uri="urn:preserve:industrial_testbed:static_geometry",
                description="24m x 16m hyperscale data center electrical infrastructure layout",
            ),
        ),
        uncertainty=UncertaintyReport(assumptions=("Exact 2D planar model of 3D testbed.",)),
    )


def build_empty_grid_world(world_id: str) -> SpatialWorldState:
    return SpatialWorldState(
        world_id=world_id,
        version=1,
        occupancy=MetricGrid(
            frame_id=FRAME,
            origin=MetricPoint(x_m=0.0, y_m=0.0),
            resolution_m=GRID_RESOLUTION_M,
            width_cells=GRID_WIDTH_CELLS,
            height_cells=GRID_HEIGHT_CELLS,
            cells=((OccupancyState.UNKNOWN,) * GRID_WIDTH_CELLS,) * GRID_HEIGHT_CELLS,
        ),
        obstacles=(),
        evidence=(
            EvidenceReference(
                evidence_id="obs-only-prior",
                source_uri="urn:preserve:industrial_testbed:observation_only",
                description="Uninformed UNKNOWN prior for observation-only perception.",
            ),
        ),
        uncertainty=UncertaintyReport(assumptions=("Observation-only registered depth fusion.",)),
    )


def _derive_floor_checks(
    depth_m: np.ndarray,
    k_mat: np.ndarray,
    c2w: np.ndarray,
    w2c: np.ndarray,
) -> tuple[FloorCheck, ...]:
    """Select distributed floor-plane control points using only calibrated geometry & depth."""
    del w2c
    h, w = depth_m.shape
    inv_k = np.linalg.inv(k_mat)
    rot = c2w[:3, :3]
    center = c2w[:3, 3]
    checks: list[FloorCheck] = []

    for v in range(h // 3, h - 10, 36):
        for u in range(20, w - 20, 64):
            z_val = float(depth_m[v, u])
            if not np.isfinite(z_val) or z_val <= 0.5:
                continue
            ray = inv_k @ np.array([float(u), float(v), 1.0])
            p_site = rot @ (ray * z_val) + center
            if (
                abs(float(p_site[2])) <= 0.012
                and 0.2 <= float(p_site[0]) <= SITE_LENGTH_M - 0.2
                and 0.2 <= float(p_site[1]) <= SITE_WIDTH_M - 0.2
            ):
                checks.append(
                    FloorCheck(
                        pixel_xy=(u, v),
                        floor_xy_m=MetricPoint(x_m=float(p_site[0]), y_m=float(p_site[1])),
                    )
                )
    if len(checks) > 48:
        step = max(1, len(checks) // 48)
        checks = checks[::step][:48]
    return tuple(checks)


def observe_registered_depth_only(
    obs_dir: Path,
    fusion: FusionConfig,
    sequence: int,
) -> tuple[SpatialObservation, dict[str, Any]]:
    """Run Codex's `observe_registered_depth` using ONLY `observations/` files."""
    meta = json.loads((obs_dir / "observation_metadata.json").read_text(encoding="utf-8"))
    rgb_path = obs_dir / "rgb.png"
    npy_path = obs_dir / "depth.npy"
    assert sha256_file(rgb_path) == meta["files"]["rgb_png"]["sha256"]
    assert sha256_file(npy_path) == meta["files"]["depth_npy"]["sha256"]

    depth_m = decode_optical_depth(npy_path.read_bytes())
    k_mat = np.asarray(meta["intrinsics_matrix_K"], dtype=np.float64)
    c2w = np.asarray(meta["camera_to_world"], dtype=np.float64)
    w2c = np.asarray(meta["world_to_camera"], dtype=np.float64)

    inv_err = float(np.max(np.abs(w2c @ c2w - np.eye(4))))
    assert inv_err < 1e-9, f"w2c @ c2w error {inv_err}"

    checks = _derive_floor_checks(depth_m, k_mat, c2w, w2c)
    assert len(checks) >= 4, f"Insufficient floor controls for {meta['camera_id']}"

    rgb_ref = EvidenceReference(
        evidence_id=f"rgb-{meta['observation_id']}",
        source_uri=rgb_path.resolve().as_uri(),
        sha256=meta["files"]["rgb_png"]["sha256"],
        description="Synthetic Blender Cycles RGB observation.",
    )
    depth_ref = EvidenceReference(
        evidence_id=f"depth-{meta['observation_id']}",
        source_uri=npy_path.resolve().as_uri(),
        sha256=meta["files"]["depth_npy"]["sha256"],
        description="Idealized synthetic float32 optical-axis metric Z-depth (NPY).",
    )
    calib_ref = EvidenceReference(
        evidence_id=f"calib-{meta['observation_id']}",
        source_uri=(obs_dir / "observation_metadata.json").resolve().as_uri(),
        description="Synthetic camera intrinsics and site extrinsics.",
    )

    cfg = RegisteredDepthConfig(
        observation_id=meta["observation_id"],
        captured_at=EPOCH + timedelta(seconds=sequence),
        scene_version=fusion.scene.scene_version,
        floor_plane_id=fusion.floor_plane_id,
        grid=fusion.grid,
        intrinsics=tuple(tuple(float(v) for v in row) for row in k_mat),
        camera_to_site=tuple(tuple(float(v) for v in row) for row in c2w),
        checks=checks,
        max_control_error_m=0.05,
        floor_band_m=0.10,
        minimum_obstacle_height_m=0.12,
        maximum_obstacle_height_m=2.40,
        depth_sigma_m=0.002,
        calibration_source=calib_ref,
    )
    obs, diag = observe_registered_depth(depth_m, cfg, rgb_ref, depth_ref)
    max_depth_m = float(np.max(depth_m[np.isfinite(depth_m)]))
    stats = {
        "camera_id": meta["camera_id"],
        "resolution": [meta["resolution_px"]["width"], meta["resolution_px"]["height"]],
        "max_depth_m": round(max_depth_m, 3),
        "w2c_c2w_inv_error": inv_err,
        "control_rmse_m": diag.control_rmse_m,
        "control_max_error_m": diag.control_max_error_m,
        "control_count": diag.control_count,
        "free_cells": diag.free_cells,
        "occupied_cells": diag.occupied_cells,
        "unknown_cells": diag.unknown_cells,
    }
    return obs, stats


def make_assisted_observation(
    obs_dir: Path,
    ref_cam_dir: Path,
    ref_scene: dict[str, Any],
    fusion: FusionConfig,
    sequence: int,
) -> SpatialObservation:
    """Ground-truth-assisted benchmark helper (strictly separate from observation_only)."""
    meta = json.loads((obs_dir / "observation_metadata.json").read_text(encoding="utf-8"))
    depth_m = decode_optical_depth((obs_dir / "depth.npy").read_bytes())
    sem = cv2.imread(str(ref_cam_dir / "segmentation_semantic.png"), cv2.IMREAD_GRAYSCALE)
    k_mat = np.asarray(meta["intrinsics_matrix_K"], dtype=np.float64)
    w2c = np.asarray(meta["world_to_camera"], dtype=np.float64)
    c2w = np.asarray(meta["camera_to_world"], dtype=np.float64)
    homog = np.asarray(meta["pixel_to_floor_homography"], dtype=np.float64)

    rows, cols = np.nonzero((sem == 1) & (depth_m > 0))
    z_m = depth_m[rows, cols].astype(np.float64)
    rays = np.column_stack((cols, rows, np.ones_like(cols)))
    cam_pts = (np.linalg.solve(k_mat, rays.T) * z_m).T
    world_z = c2w[2, 3] + cam_pts @ c2w[2, :3]
    floor_mask = np.zeros_like(sem, dtype=bool)
    ok = np.abs(world_z) <= 0.015
    floor_mask[rows[ok], cols[ok]] = True

    pixels = cv2.findNonZero(floor_mask.astype(np.uint8))
    hull = cv2.convexHull(pixels)
    fit = []
    for u, v in hull.reshape(-1, 2).tolist():
        p = homog @ np.array([u, v, 1.0])
        fit.append(
            ReferencePoint(
                pixel=(float(u), float(v)),
                floor_m=(float(p[0] / p[2]), float(p[1] / p[2])),
            )
        )

    plane_to_pixel = k_mat @ w2c[:3, [0, 1, 3]]
    floor_polygons = []
    w_px = meta["resolution_px"]["width"]
    h_px = meta["resolution_px"]["height"]
    for row in range(fusion.grid.height_cells):
        for col in range(fusion.grid.width_cells):
            x0, y0, x1, y1 = fusion.grid.bounds(row, col)
            pts = np.asarray(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
            proj = np.column_stack((pts, np.ones(4))) @ plane_to_pixel.T
            if any(proj[:, 2] <= 0):
                continue
            xy = proj[:, :2] / proj[:, 2:]
            left, top = np.floor(xy.min(axis=0)).astype(int)
            right, bottom = np.ceil(xy.max(axis=0)).astype(int)
            if (
                0 <= left <= right < w_px
                and 0 <= top <= bottom < h_px
                and floor_mask[top : bottom + 1, left : right + 1].all()
            ):
                floor_polygons.append(
                    (
                        (float(left), float(top)),
                        (float(right), float(top)),
                        (float(right), float(bottom)),
                        (float(left), float(bottom)),
                    )
                )

    obstacles = tuple(
        poly(tuple((float(pt[0]), float(pt[1])) for pt in obj["footprint_polygon_m"]))
        for obj in ref_scene["objects"]
        if obj["is_obstacle"]
        and obj["category"] != "perimeter_wall"
        and np.count_nonzero(sem == obj["semantic_id"]) >= 25
    )
    config = CaptureConfig(
        grid=fusion.grid,
        floor_plane_id=fusion.floor_plane_id,
        scene_version=fusion.scene.scene_version,
        captured_at=EPOCH + timedelta(seconds=sequence),
        intrinsics_matrix=tuple(tuple(float(v) for v in row) for row in k_mat),
        fit=tuple(fit),
        floor_polygons=tuple(floor_polygons),
        reviewed_footprints=obstacles,
        synthetic=True,
        assistance_mode="ground-truth-assisted",
    )
    source = EvidenceReference(
        evidence_id=meta["observation_id"],
        source_uri=(obs_dir / "rgb.png").resolve().as_uri(),
        sha256=meta["files"]["rgb_png"]["sha256"],
        description="Synthetic Blender Cycles RGB observation.",
    )
    annotations = EvidenceReference(
        evidence_id=f"assisted-{meta['observation_id']}",
        source_uri=(obs_dir / "observation_metadata.json").resolve().as_uri(),
        description="Ground-truth-assisted visibility-gated benchmark.",
    )
    return OpenCVBackend(config, annotations).observe(source)


def evaluate_candidate_viewpoints(
    obs_world: SpatialWorldState,
    bottleneck_cells: list[tuple[int, int]],
) -> list[dict[str, Any]]:
    """Score physically valid FREE-cell camera candidates for exposing bottleneck-1."""
    grid = obs_world.occupancy
    res = grid.resolution_m
    ox, oy = grid.origin.x_m, grid.origin.y_m
    candidates = [
        ("cand_turning_north", (5.2, 10.5), (11.5, 12.5)),
        ("cand_bay_center", (2.5, 8.0), (11.5, 8.0)),
        ("cand_corridor_b_west", (6.2, 3.5), (11.5, 4.2)),
        ("cand_east_room_south", (17.0, 3.5), (12.5, 4.2)),
        ("cand_east_room_north", (17.0, 12.5), (12.5, 12.5)),
    ]
    results: list[dict[str, Any]] = []
    for cid, (cx, cy), (tx, ty) in candidates:
        col = int((cx - ox) / res)
        row = int((cy - oy) / res)
        if not (0 <= row < grid.height_cells and 0 <= col < grid.width_cells):
            continue
        if grid.cells[row][col] is not OccupancyState.FREE:
            continue
        yaw = float(np.arctan2(ty - cy, tx - cx))
        half_fov = np.radians(38.0)
        exposed = 0
        for br, bc in bottleneck_cells:
            bx = ox + (bc + 0.5) * res
            by = oy + (br + 0.5) * res
            dx, dy = bx - cx, by - cy
            dist = float(np.hypot(dx, dy))
            if dist > 14.0 or dist < 0.5:
                continue
            ang = abs(float((np.arctan2(dy, dx) - yaw + np.pi) % (2 * np.pi) - np.pi))
            if ang > half_fov:
                continue
            # Check line-of-sight against OCCUPIED cells
            steps = max(2, int(dist / (res * 0.5)))
            blocked = False
            for s in range(1, steps):
                sx = cx + dx * (s / steps)
                sy = cy + dy * (s / steps)
                sr = int((sy - oy) / res)
                sc = int((sx - ox) / res)
                if grid.cells[sr][sc] is OccupancyState.OCCUPIED:
                    blocked = True
                    break
            if not blocked:
                exposed += 1
        results.append(
            {
                "candidate_id": cid,
                "position_xy_m": [cx, cy],
                "target_xy_m": [tx, ty],
                "exposed_bottleneck_cells": exposed,
                "total_bottleneck_cells": len(bottleneck_cells),
                "coverage_ratio": round(exposed / max(1, len(bottleneck_cells)), 3),
            }
        )
    results.sort(key=lambda item: item["exposed_bottleneck_cells"], reverse=True)
    return results


def run_validation(root_dir: Path) -> dict[str, Any]:
    planner = LatticeMotionPlanner()
    operation = build_operation()
    base_world = build_base_world()
    wall_a = wall_a_object()
    wall_b = wall_b_object()

    # Verify Ground-Truth Isolation
    leaked_files = [
        str(p)
        for p in (root_dir / "observations").rglob("*")
        if "segmentation" in p.name or "reference" in p.name
    ]
    assert not leaked_files, f"Ground-truth isolation violated: {leaked_files}"

    # 1. Observation-Only Track with `reference/` physically inaccessible
    ref_dir = root_dir / "reference"
    hidden_ref_dir = root_dir / "_reference_locked_during_obs_only"
    obs_only_reports: dict[str, Any] = {}
    obs_worlds: dict[str, SpatialWorldState] = {}
    seq = 0

    ref_dir.rename(hidden_ref_dir)
    try:
        assert not ref_dir.exists()
        for sc in build_scenarios():
            is_active = sc.scene_id in (
                "scene_05_occluded_observation",
                "scene_06_resolving_observation",
            )
            fusion = FusionConfig(
                world_id="obs-active-pair" if is_active else f"obs-{sc.scene_id}",
                floor_plane_id="concrete-floor",
                grid=GridSpec.from_grid(base_world.occupancy),
                scene=StaticScene(
                    scene_version="active-walls" if is_active else sc.scene_id,
                    valid_from=EPOCH,
                    valid_until=EPOCH + timedelta(days=1),
                ),
            )
            fuser = ConservativeFusion(fusion)
            observations: list[SpatialObservation] = []
            cam_stats: list[dict[str, Any]] = []
            for cid in sc.camera_ids:
                seq += 1
                obs, stats = observe_registered_depth_only(
                    root_dir / "observations" / sc.scene_id / cid,
                    fusion,
                    seq,
                )
                observations.append(obs)
                cam_stats.append(stats)

            obs_world = fuser.fuse(tuple(observations))
            obs_worlds[sc.scene_id] = obs_world
            obs_res = planner.assess(
                MotionQuery(world=obs_world, operation=operation, model_id=MODEL_ID),
                timeout_s=5,
            )

            nbv_report = None
            if sc.scene_id == "scene_05_occluded_observation":
                delivery = Schedule(
                    schedule_id="current-delivery",
                    activities=(
                        ScheduledActivity(
                            activity=ConstructionActivity(
                                activity_id="act_deliver_switchgear",
                                name="Deliver",
                                duration_s=14400,
                            ),
                            start_s=345600,
                        ),
                    ),
                )
                nbv = CounterfactualDVNBV().analyze(obs_world, delivery, (operation,))
                nbv_data = nbv.model_dump(mode="json")
                b_cells = [tuple(c) for c in nbv.clusters[0].cells] if nbv.clusters else []
                cand_eval = evaluate_candidate_viewpoints(obs_world, b_cells)
                nbv_report = {
                    "has_useful_viewpoint": nbv.has_useful_viewpoint,
                    "detail": nbv.detail,
                    "cluster_count": len(nbv.clusters),
                    "candidate_viewpoint_evaluation": cand_eval,
                    "report": nbv_data,
                }

            obs_only_reports[sc.scene_id] = {
                "expected_outcome": sc.expected_outcome,
                "observed_verdict": obs_res.verdict.value,
                "observed_reason": obs_res.reason.value,
                "waypoint_count": len(obs_res.trajectory.poses) if obs_res.trajectory else 0,
                "min_clearance_m": (
                    obs_res.verification.minimum_clearance_m if obs_res.verification else None
                ),
                "camera_diagnostics": cam_stats,
                "nbv": nbv_report,
            }
    finally:
        hidden_ref_dir.rename(ref_dir)

    # 2. Schedule Repair on Observation-Derived World (Scene 01 observed world as initial state)
    ctx = json.loads(
        (root_dir / "project_context" / "project_context.json").read_text(encoding="utf-8")
    )
    wall_map = {"wall_a": wall_a, "wall_b": wall_b}
    activities = []
    for act in ctx["baseline_schedule"]["activities"]:
        effects = ()
        if act["obstacle_id"]:
            w = wall_map[act["obstacle_id"]]
            effects = (
                GeometryTransformation(
                    effect=GeometryEffect.ADD,
                    frame_id=FRAME,
                    obstacle_id=w.object_id,
                    footprint=poly(w.footprint_polygon_m),
                ),
            )
        activities.append(
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id=act["activity_id"],
                    name=act["name"],
                    duration_s=act["duration_s"],
                    earliest_start_s=act["earliest_start_s"],
                    latest_finish_s=act["latest_finish_s"],
                    completion_effects=effects,
                    reschedule_penalty_per_s=act["reschedule_penalty_per_s"],
                ),
                start_s=act["start_s"],
            )
        )
    schedule = Schedule(
        schedule_id=ctx["baseline_schedule"]["schedule_id"], activities=tuple(activities)
    )
    obs_initial = obs_worlds["scene_01_baseline"]
    replay = ReplayScheduleVerifier(
        TemporalSimulator(), planner, SweptMotionVerifier(), model_id=MODEL_ID
    )
    debt = BlockingSetDiscovery(planner, model_id=MODEL_ID).discover(
        obs_initial, schedule, (operation,), max_order=2, timeout_s=20
    )
    rule = BlockingRule(
        initial_world_version=obs_initial.version,
        cut=debt.cut_sets[0],
        blockers=tuple(Blocker(activity_id=aid) for aid in debt.cut_sets[0].activity_ids),
    )
    optimizer = CpSatScheduleOptimizer(
        replay,
        Settings(
            horizon_s=700_000,
            fixed_activity_ids=("act_wall_a", operation.activity_id),
            resources=(
                Resource(
                    capacity=1,
                    demands={"act_wall_a": 1, "act_wall_b": 1, "act_deliver_switchgear": 1},
                ),
            ),
        ),
        (rule,),
    )
    run = optimizer.repair_with_trace(obs_initial, schedule, (operation,), debt, (), timeout_s=20)
    plan = run.outcome.plan
    assert plan is not None
    reval_obs = replay.revalidate(obs_initial, plan.candidate, (operation,))
    assert all(r.verdict == ReachabilityVerdict.FEASIBLE_UNDER_MODEL for r in reval_obs.results)

    # Also verify against Scene 07's actual observation-derived world
    obs_07_res = planner.assess(
        MotionQuery(
            world=obs_worlds["scene_07_verified_schedule_repair"],
            operation=operation,
            model_id=MODEL_ID,
        ),
        timeout_s=5,
    )
    assert obs_07_res.verdict == ReachabilityVerdict.FEASIBLE_UNDER_MODEL

    verified_traj = reval_obs.results[0].trajectory
    assert verified_traj is not None
    traj_payload = {
        "trajectory_id": verified_traj.trajectory_id,
        "frame_id": verified_traj.frame_id,
        "minimum_clearance_m": reval_obs.results[0].verification.minimum_clearance_m,
        "poses": [
            {"x_m": p.position.x_m, "y_m": p.position.y_m, "yaw_rad": p.yaw_rad}
            for p in verified_traj.poses
        ],
    }
    (root_dir / "validation" / "verified_trajectory.json").write_text(
        json.dumps(traj_payload, indent=2) + "\n", encoding="utf-8"
    )

    # 3. Separate Ground-Truth Reference & Assisted Benchmark Track
    assisted_reports: dict[str, Any] = {}
    for sc in build_scenarios():
        sc_ref_dir = ref_dir / sc.scene_id
        ref_scene = json.loads((sc_ref_dir / "reference_scene.json").read_text(encoding="utf-8"))
        ref_obstacles = tuple(
            WorldObstacle(
                obstacle_id=obj["object_id"],
                footprint=poly(
                    tuple((float(p[0]), float(p[1])) for p in obj["footprint_polygon_m"])
                ),
            )
            for obj in ref_scene["objects"]
            if obj["is_obstacle"]
        )
        ref_world = base_world.model_copy(
            update={"world_id": f"ref-{sc.scene_id}", "obstacles": ref_obstacles}
        )
        ref_res = planner.assess(
            MotionQuery(world=ref_world, operation=operation, model_id=MODEL_ID), timeout_s=5
        )
        assisted_reports[sc.scene_id] = {
            "reference_verdict": ref_res.verdict.value,
            "reference_reason": ref_res.reason.value,
        }

    report = {
        "validated_at_utc": datetime.now(UTC).isoformat(),
        "ground_truth_isolation_passed": True,
        "reference_locked_during_observation_only": True,
        "observation_only": obs_only_reports,
        "schedule_repair_observation_only": {
            "initial_world_id": obs_initial.world_id,
            "cut_set": list(debt.cut_sets[0].activity_ids),
            "repaired_activities": [
                {
                    "activity_id": e.activity.activity_id,
                    "start_s": e.start_s,
                    "finish_s": e.finish_s,
                }
                for e in plan.candidate.activities
            ],
            "revalidation_feasible": True,
            "scene_07_observed_verdict": obs_07_res.verdict.value,
            "verified_waypoint_count": len(verified_traj.poses),
            "verified_min_clearance_m": reval_obs.results[0].verification.minimum_clearance_m,
        },
        "assisted_benchmark_reference": assisted_reports,
    }
    (root_dir / "validation" / "validation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    rep = run_validation(root)
    print(json.dumps(rep, indent=2))
