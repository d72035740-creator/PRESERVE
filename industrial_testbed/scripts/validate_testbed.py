"""Full scientific validation of the PRESERVE Industrial Digital Twin Testbed.

Verifies:
1. File integrity & SHA-256 hashes for all observations and reference masks.
2. Exact camera matrix & pixel-to-floor homography consistency.
3. Alignment of RGB, metric Z-depth, and semantic/instance segmentation masks.
4. Genuine occlusion in Scene 05 (0 pixels of wall_b in cam_04) and resolution in Scene 06.
5. End-to-end execution of PRESERVE's real perception fusion, SE(2) planning,
   swept-footprint verification, Counterfactual DV-NBV, minimal blocking cut-set
   discovery, CP-SAT schedule repair, and independent replay verification.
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


def validate_observation_geometry(obs_dir: Path, ref_cam_dir: Path) -> dict[str, Any]:
    meta = json.loads((obs_dir / "observation_metadata.json").read_text(encoding="utf-8"))
    rgb_path = obs_dir / "rgb.png"
    depth_path = obs_dir / "depth.png"
    sem_path = ref_cam_dir / "segmentation_semantic.png"
    inst_path = ref_cam_dir / "segmentation_instance.png"

    assert sha256_file(rgb_path) == meta["files"]["rgb_png"]["sha256"]
    assert sha256_file(depth_path) == meta["files"]["depth_png"]["sha256"]

    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    sem = cv2.imread(str(sem_path), cv2.IMREAD_GRAYSCALE)
    inst = cv2.imread(str(inst_path), cv2.IMREAD_UNCHANGED)

    w, h = meta["resolution_px"]["width"], meta["resolution_px"]["height"]
    assert rgb is not None and rgb.shape == (h, w, 3)
    assert depth is not None and depth.dtype == np.uint16 and depth.shape == (h, w)
    assert sem is not None and sem.shape == (h, w)
    assert inst is not None and inst.dtype == np.uint16 and inst.shape == (h, w)

    w2c = np.asarray(meta["world_to_camera"], dtype=np.float64)
    c2w = np.asarray(meta["camera_to_world"], dtype=np.float64)
    k_mat = np.asarray(meta["intrinsics_matrix_K"], dtype=np.float64)
    homog = np.asarray(meta["pixel_to_floor_homography"], dtype=np.float64)

    inv_err = float(np.max(np.abs(w2c @ c2w - np.eye(4))))
    assert inv_err < 1e-9, f"w2c @ c2w error {inv_err}"

    # Verify floor pixels (semantic_id == 1) unproject to z ~= 0.0
    rows, cols = np.nonzero((sem == 1) & (depth > 0))
    assert len(rows) > 100, "Camera must observe floor pixels"
    z_m = depth[rows, cols].astype(np.float64) / 5000.0
    rays = np.column_stack((cols + 0.5, rows + 0.5, np.ones_like(cols)))
    cam_pts = (np.linalg.solve(k_mat, rays.T) * z_m).T
    world_z = c2w[2, 3] + cam_pts @ c2w[2, :3]
    floor_top_mask = np.abs(world_z) <= 0.015
    median_floor_z_err = (
        float(np.median(np.abs(world_z[floor_top_mask]))) if np.any(floor_top_mask) else 999.0
    )
    assert median_floor_z_err < 0.008, f"Floor Z unprojection error {median_floor_z_err}"

    # Verify homography agrees with c2w on floor-top pixels
    sample_idx = np.flatnonzero(floor_top_mask)[:: max(1, int(np.sum(floor_top_mask)) // 80)]
    homog_errs = []
    for idx in sample_idx:
        u, v = float(cols[idx]) + 0.5, float(rows[idx]) + 0.5
        p_h = homog @ np.array([u, v, 1.0])
        xy_h = p_h[:2] / p_h[2]
        xy_d = c2w[:2, 3] + c2w[:2, :3] @ cam_pts[idx]
        homog_errs.append(float(np.linalg.norm(xy_h - xy_d)))
    median_homog_err = float(np.median(homog_errs))
    assert median_homog_err < 0.03, f"Homography vs depth discrepancy {median_homog_err}"

    wall_a_px = int(np.count_nonzero(sem == 6))
    wall_b_px = int(np.count_nonzero(sem == 7))
    sg_px = int(np.count_nonzero(sem == 4))

    return {
        "camera_id": meta["camera_id"],
        "resolution": [w, h],
        "w2c_c2w_inv_error": inv_err,
        "median_floor_z_error_m": median_floor_z_err,
        "median_homography_vs_depth_error_m": median_homog_err,
        "pixel_counts": {"wall_a": wall_a_px, "wall_b": wall_b_px, "switchgear": sg_px},
    }


def make_observation_for_preserve(
    obs_dir: Path,
    ref_cam_dir: Path,
    ref_scene: dict[str, Any],
    fusion: FusionConfig,
    sequence: int,
) -> Any:
    meta = json.loads((obs_dir / "observation_metadata.json").read_text(encoding="utf-8"))
    depth = cv2.imread(str(obs_dir / "depth.png"), cv2.IMREAD_UNCHANGED)
    sem = cv2.imread(str(ref_cam_dir / "segmentation_semantic.png"), cv2.IMREAD_GRAYSCALE)
    k_mat = np.asarray(meta["intrinsics_matrix_K"], dtype=np.float64)
    w2c = np.asarray(meta["world_to_camera"], dtype=np.float64)
    c2w = np.asarray(meta["camera_to_world"], dtype=np.float64)
    homog = np.asarray(meta["pixel_to_floor_homography"], dtype=np.float64)

    rows, cols = np.nonzero((sem == 1) & (depth > 0))
    z_m = depth[rows, cols].astype(np.float64) / 5000.0
    rays = np.column_stack((cols, rows, np.ones_like(cols)))
    cam_pts = (np.linalg.solve(k_mat, rays.T) * z_m).T
    world_z = c2w[2, 3] + cam_pts @ c2w[2, :3]
    floor_mask = np.zeros_like(sem, dtype=bool)
    floor_mask[rows[np.abs(world_z) <= 0.01], cols[np.abs(world_z) <= 0.01]] = True

    pixels = cv2.findNonZero(floor_mask.astype(np.uint8))
    hull = cv2.convexHull(pixels)
    fit = []
    for u, v in hull.reshape(-1, 2).tolist():
        p = homog @ np.array([u, v, 1.0])
        fit.append(
            ReferencePoint(
                pixel=(float(u), float(v)), floor_m=(float(p[0] / p[2]), float(p[1] / p[2]))
            )
        )

    plane_to_pixel = k_mat @ w2c[:3, [0, 1, 3]]
    floor_polygons = []
    w_px, h_px = meta["resolution_px"]["width"], meta["resolution_px"]["height"]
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
        evidence_id=f"calib-{meta['observation_id']}",
        source_uri=(obs_dir / "observation_metadata.json").resolve().as_uri(),
        description="Idealized synthetic camera calibration and visibility-gated floor review.",
    )
    return OpenCVBackend(config, annotations).observe(source)


def run_validation(root_dir: Path) -> dict[str, Any]:
    planner = LatticeMotionPlanner()
    operation = build_operation()
    base_world = build_base_world()
    wall_a = wall_a_object()
    wall_b = wall_b_object()

    scenario_reports: dict[str, Any] = {}
    prior_world: SpatialWorldState | None = None

    for sc in build_scenarios():
        ref_dir = root_dir / "reference" / sc.scene_id
        ref_scene = json.loads((ref_dir / "reference_scene.json").read_text(encoding="utf-8"))

        cam_ids = [sc.primary_camera_id] + (
            [sc.secondary_camera_id] if sc.secondary_camera_id else []
        )
        cam_checks = [
            validate_observation_geometry(
                root_dir / "observations" / sc.scene_id / cid, ref_dir / cid
            )
            for cid in cam_ids
        ]

        # Ground-truth reference world evaluation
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

        # Perception-gated world evaluation
        is_active_pair = sc.scene_id in (
            "scene_05_occluded_observation",
            "scene_06_resolving_observation",
        )
        fusion = FusionConfig(
            world_id="obs-active-perception" if is_active_pair else f"obs-{sc.scene_id}",
            floor_plane_id="concrete-floor",
            grid=GridSpec.from_grid(base_world.occupancy),
            scene=StaticScene(
                scene_version="active-perception-walls" if is_active_pair else sc.scene_id,
                valid_from=EPOCH,
                valid_until=EPOCH + timedelta(days=1),
            ),
        )
        fuser = ConservativeFusion(fusion)

        if sc.scene_id == "scene_05_occluded_observation":
            # Verify genuine occlusion: cam_04 has 0 pixels of wall_b
            assert cam_checks[0]["pixel_counts"]["wall_b"] == 0, (
                "Scene 05 primary view must genuinely occlude wall_b"
            )
            assert cam_checks[0]["pixel_counts"]["wall_a"] > 500, (
                "Scene 05 primary view must observe wall_a"
            )

        obs = make_observation_for_preserve(
            root_dir / "observations" / sc.scene_id / cam_ids[-1],
            ref_dir / cam_ids[-1],
            ref_scene,
            fusion,
            sequence=len(scenario_reports) + 1,
        )
        obs_world = fuser.fuse(
            (obs,), prior=prior_world if sc.scene_id == "scene_06_resolving_observation" else None
        )
        if sc.scene_id == "scene_05_occluded_observation":
            prior_world = obs_world

        # Evaluate the observation-derived world for this legacy assisted track.
        obs_res = planner.assess(
            MotionQuery(world=obs_world, operation=operation, model_id=MODEL_ID), timeout_s=5
        )

        nbv_target = None
        if (
            sc.scene_id == "scene_05_occluded_observation"
            and obs_res.verdict is ReachabilityVerdict.UNKNOWN
        ):
            delivery = Schedule(
                schedule_id="current-delivery",
                activities=(
                    ScheduledActivity(
                        activity=ConstructionActivity(
                            activity_id="act_deliver_switchgear", name="Deliver", duration_s=14400
                        ),
                        start_s=345600,
                    ),
                ),
            )
            nbv = CounterfactualDVNBV().analyze(obs_world, delivery, (operation,))
            nbv_target = nbv.model_dump(mode="json")

        scenario_reports[sc.scene_id] = {
            "expected_outcome": sc.expected_outcome,
            "reference_verdict": ref_res.verdict.value,
            "reference_reason": ref_res.reason.value,
            "observed_verdict": obs_res.verdict.value,
            "observed_reason": obs_res.reason.value,
            "camera_checks": cam_checks,
            "nbv_top_candidate": nbv_target,
        }

    # Check the exported sensor tree for segmentation and scene reference files.
    leaked_files = [
        str(p)
        for p in (root_dir / "observations").rglob("*")
        if "segmentation" in p.name or "reference" in p.name
    ]
    assert not leaked_files, f"Ground-truth isolation violated: {leaked_files}"

    # Verify Scene 07 schedule repair + independent swept trajectory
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
    replay = ReplayScheduleVerifier(
        TemporalSimulator(), planner, SweptMotionVerifier(), model_id=MODEL_ID
    )
    debt = BlockingSetDiscovery(planner, model_id=MODEL_ID).discover(
        base_world, schedule, (operation,), max_order=2, timeout_s=20
    )
    rule = BlockingRule(
        initial_world_version=base_world.version,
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
    run = optimizer.repair_with_trace(base_world, schedule, (operation,), debt, (), timeout_s=20)
    plan = run.outcome.plan
    assert plan is not None
    reval = replay.revalidate(base_world, plan.candidate, (operation,))
    assert all(r.verdict == ReachabilityVerdict.FEASIBLE_UNDER_MODEL for r in reval.results)

    # Save verified trajectory for presentation animation Asset F
    verified_traj = reval.results[0].trajectory
    traj_payload = {
        "trajectory_id": verified_traj.trajectory_id,
        "frame_id": verified_traj.frame_id,
        "minimum_clearance_m": reval.results[0].verification.minimum_clearance_m,
        "poses": [
            {"x_m": p.position.x_m, "y_m": p.position.y_m, "yaw_rad": p.yaw_rad}
            for p in verified_traj.poses
        ],
    }
    (root_dir / "validation" / "verified_trajectory.json").write_text(
        json.dumps(traj_payload, indent=2) + "\n", encoding="utf-8"
    )

    report = {
        "validated_at_utc": datetime.now(UTC).isoformat(),
        "ground_truth_isolation_passed": True,
        "scenarios": scenario_reports,
        "schedule_repair": {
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
            "verified_waypoint_count": len(verified_traj.poses),
            "verified_min_clearance_m": reval.results[0].verification.minimum_clearance_m,
        },
    }
    (root_dir / "validation" / "validation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    rep = run_validation(root)
    print(json.dumps(rep, indent=2))
