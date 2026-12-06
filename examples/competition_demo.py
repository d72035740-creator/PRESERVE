"""Run the six-scene competition workflow with separated evidence tracks."""

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from examples.two_corridor_integration import MODEL_ID, WALLS, fixture
from preserve.active_perception import CounterfactualDVNBV, CounterfactualNBVReport
from preserve.active_perception.requests import EvidenceRequest, requests_for_world
from preserve.interfaces import AccessDebtAssessment, MotionQuery, RepairOutcome
from preserve.optimization import CpSatScheduleOptimizer, ReplayScheduleVerifier, Resource, Settings
from preserve.perception.backend import CaptureConfig, OpenCVBackend, ReferencePoint
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import (
    EvidenceReference,
    MetricPoint,
    Polygon2D,
    ReachabilityResult,
    ReachabilityVerdict,
    Schedule,
    ScheduleRevalidationReport,
    SpatialObservation,
    SpatialWorldState,
    WorldObstacle,
)
from preserve.schemas.base import Contract
from preserve.synthetic.loader import LoadedSyntheticScene, discover_scenes
from preserve.synthetic.spec import SceneStateId
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene

ASSETS = Path("assets/synthetic_scenes")
EPOCH = datetime(2026, 12, 6, tzinfo=UTC)
WALL_IDS = {"wall_a": WALLS[0], "wall_b": WALLS[1]}


class SceneReport(Contract):
    scene_id: str
    render_backend: str
    image_size_px: tuple[int, int]
    asset_provenance: dict[str, str]
    rgb_only_world: SpatialWorldState
    rgb_only: ReachabilityResult
    rgb_evidence_requests: tuple[EvidenceRequest, ...]
    assisted_observations: tuple[SpatialObservation, ...]
    assisted_world: SpatialWorldState
    assisted: ReachabilityResult
    evidence_requests: tuple[EvidenceRequest, ...]
    next_views: CounterfactualNBVReport | None = None
    reference_world: SpatialWorldState
    reference: ReachabilityResult
    runtime_s: float


class EngineeringReport(Contract):
    reference_initial: SpatialWorldState
    replayed_baseline: ReachabilityResult
    schedule: Schedule
    access_debt: AccessDebtAssessment
    repair: RepairOutcome
    verification: ScheduleRevalidationReport | None
    approval: str
    weighted_objective: int | None
    runtime_s: float


def footprint(points: tuple[tuple[float, float], ...]) -> Polygon2D:
    return Polygon2D(exterior=tuple(MetricPoint(x_m=x, y_m=y) for x, y in points))


def visible_floor_plane(scene: LoadedSyntheticScene, mask: np.ndarray) -> np.ndarray:
    """Select floor-top pixels using the published, camera-aligned reference Z-depth."""
    manifest = scene.manifest
    intrinsics = manifest.camera_intrinsics
    camera = manifest.camera_extrinsics
    depth = cv2.imread(str(scene.depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16 or depth.shape != mask.shape:
        raise ValueError("renderer reference Z-depth must be aligned 16-bit depth")
    rows, cols = np.nonzero(mask == manifest.artifacts.segmentation_legend["floor"])
    rays = np.column_stack((cols, rows, np.ones_like(cols)))
    vertical = np.linalg.solve(np.asarray(intrinsics.matrix).T, camera.camera_to_world[2][:3])
    height = camera.position_m[2] + (
        (rays @ vertical) * depth[rows, cols] / manifest.artifacts.depth_units_per_m
    )
    # The floor semantic ID includes vertical slab faces. Retain the z=0 top only,
    # allowing 1 mm for the published 0.2 mm optical-depth quantization.
    mask_on_plane = np.zeros_like(mask, dtype=bool)
    mask_on_plane[rows, cols] = np.abs(height) <= 0.001
    return mask_on_plane


def capture(
    scene: LoadedSyntheticScene, fusion: FusionConfig, *, assisted: bool, sequence: int
) -> SpatialObservation:
    manifest = scene.manifest
    camera = manifest.camera_extrinsics
    intrinsics = manifest.camera_intrinsics
    homography = np.asarray(camera.pixel_to_floor_homography)
    world_to_camera = np.asarray(camera.world_to_camera)
    plane_to_pixel = np.asarray(intrinsics.matrix) @ world_to_camera[:3, [0, 1, 3]]
    # Select synthetic point correspondences entirely on the visible floor plane.
    mask = cv2.imread(str(scene.segmentation_path), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != (intrinsics.height_px, intrinsics.width_px):
        raise ValueError("renderer segmentation dimensions must match camera calibration")
    floor_mask = visible_floor_plane(scene, mask)
    pixels = cv2.findNonZero(floor_mask.astype(np.uint8))
    if pixels is None:
        raise ValueError("synthetic view has no visible floor for calibration")
    hull = cv2.convexHull(pixels)
    hull_points = sorted(hull.reshape(-1, 2).tolist())
    # Approximate perimeter points plus the full hull give a spread of planar controls.
    fit = []
    for u, v in hull_points:
        p = homography @ (u, v, 1)
        fit.append(ReferencePoint(pixel=(float(u), float(v)), floor_m=tuple(p[:2] / p[2])))
    floor_polygons = []
    if assisted:
        for row in range(fusion.grid.height_cells):
            for col in range(fusion.grid.width_cells):
                x0, y0, x1, y1 = fusion.grid.bounds(row, col)
                points = np.asarray(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
                projected = np.column_stack((points, np.ones(4))) @ plane_to_pixel.T
                if any(projected[:, 2] <= 0):
                    continue
                xy = projected[:, :2] / projected[:, 2:]
                left, top = np.floor(xy.min(axis=0)).astype(int)
                right, bottom = np.ceil(xy.max(axis=0)).astype(int)
                if (
                    0 <= left <= right < intrinsics.width_px
                    and 0 <= top <= bottom < intrinsics.height_px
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
        footprint(obj.footprint_m)
        for obj in manifest.obstacles
        if assisted
        and obj.category != "perimeter_wall"
        and np.count_nonzero(mask == obj.semantic_id) >= 16
    )
    config = CaptureConfig(
        grid=fusion.grid,
        floor_plane_id=fusion.floor_plane_id,
        scene_version=fusion.scene.scene_version,
        captured_at=EPOCH + timedelta(seconds=sequence),
        intrinsics_matrix=intrinsics.matrix,
        fit=tuple(fit),
        floor_polygons=tuple(floor_polygons),
        reviewed_footprints=obstacles,
        synthetic=True,
        assistance_mode="ground-truth-assisted",
    )
    source = EvidenceReference(
        evidence_id=f"camera-{manifest.scene_state.state_id}",
        source_uri=scene.rgb_path.resolve().as_uri(),
        description="Synthetic rendered RGB.",
    )
    annotations = EvidenceReference(
        evidence_id=f"annotations-{manifest.scene_state.state_id}",
        source_uri=scene.manifest_path.resolve().as_uri(),
        description=(
            "Renderer calibration and visibility-gated synthetic review annotations."
            if assisted
            else "Renderer camera and reference floor-plane calibration controls only."
        ),
    )
    return OpenCVBackend(config, annotations).observe(source)


def run_scene(
    scene: LoadedSyntheticScene, previous: LoadedSyntheticScene | None = None
) -> SceneReport:
    started = perf_counter()
    initial, schedule, operation = fixture()
    state = scene.manifest.scene_state.state_id
    fusion = FusionConfig(
        world_id=f"competition-{state}",
        floor_plane_id="rendered-floor",
        grid=GridSpec.from_grid(initial.occupancy),
        scene=StaticScene(
            scene_version="installed-walls" if previous else state,
            valid_from=EPOCH,
            valid_until=EPOCH + timedelta(minutes=1),
        ),
    )
    fuser = ConservativeFusion(fusion)
    raw = fuser.fuse((capture(scene, fusion, assisted=False, sequence=1),))
    observations = tuple(
        capture(view, fusion, assisted=True, sequence=index)
        for index, view in enumerate((previous, scene) if previous else (scene,))
    )
    observed = fuser.fuse(observations[:1])
    if previous:
        observed = fuser.fuse(observations[1:], prior=observed)

    planner = LatticeMotionPlanner()

    def assess(world: SpatialWorldState) -> ReachabilityResult:
        query = MotionQuery(world=world, operation=operation, model_id=MODEL_ID)
        return planner.assess(query, timeout_s=3)

    result = assess(observed)
    delivery = Schedule(schedule_id="current-delivery", activities=(schedule.activities[-1],))
    next_views = None
    if result.verdict is ReachabilityVerdict.UNKNOWN:
        next_views = CounterfactualDVNBV().analyze(observed, delivery, (operation,))
    reference = initial.model_copy(
        update={
            "world_id": f"reference-{state}",
            "obstacles": tuple(
                WorldObstacle(obstacle_id=obj.object_id, footprint=footprint(obj.footprint_m))
                for obj in scene.manifest.obstacles
            ),
            "assumptions": ("Reference geometry from the renderer manifest.",),
        }
    )
    return SceneReport(
        scene_id=state,
        render_backend=scene.manifest.render_backend,
        image_size_px=(
            scene.manifest.camera_intrinsics.width_px,
            scene.manifest.camera_intrinsics.height_px,
        ),
        asset_provenance=scene.manifest.data_provenance,
        rgb_only_world=raw,
        rgb_only=assess(raw),
        rgb_evidence_requests=requests_for_world(raw),
        assisted_observations=observations,
        assisted_world=observed,
        assisted=result,
        evidence_requests=requests_for_world(observed),
        next_views=next_views,
        reference_world=reference,
        reference=assess(reference),
        runtime_s=perf_counter() - started,
    )


def run_engineering(scene: LoadedSyntheticScene) -> EngineeringReport:
    started = perf_counter()
    initial, schedule, operation = fixture()
    objects = {obj.object_id: obj for obj in scene.manifest.obstacles}
    reference = initial.model_copy(
        update={
            "obstacles": tuple(
                WorldObstacle(obstacle_id=obj.object_id, footprint=footprint(obj.footprint_m))
                for obj in objects.values()
                if obj.object_id not in WALL_IDS
            ),
            "assumptions": ("Reference geometry from the renderer manifest.",),
        }
    )
    for key, activity in zip(WALL_IDS, schedule.activities[:2], strict=True):
        if activity.activity.completion_effects[0].footprint != footprint(objects[key].footprint_m):
            raise ValueError("rendered wall does not match the reference schedule")
    planner = LatticeMotionPlanner()
    simulator = TemporalSimulator()
    swept = SweptMotionVerifier()
    replay = ReplayScheduleVerifier(simulator, planner, swept, model_id=MODEL_ID)
    debt = BlockingSetDiscovery(planner, model_id=MODEL_ID).discover(
        reference, schedule, (operation,), max_order=2, timeout_s=20
    )
    before = replay.revalidate(reference, schedule, (operation,)).results[0]
    optimizer = CpSatScheduleOptimizer(
        replay,
        Settings(
            horizon_s=40,
            fixed_activity_ids=(WALLS[0], operation.activity_id),
            resources=(Resource(capacity=1, demands={key: 1 for key in (*WALLS, "delivery")}),),
        ),
    )
    run = optimizer.repair_with_trace(reference, schedule, (operation,), debt, (), timeout_s=20)
    plan = run.outcome.plan
    verification = replay.revalidate(reference, plan.candidate, (operation,)) if plan else None
    objective = run.iterations[-1].objective if run.iterations else None
    return EngineeringReport(
        reference_initial=reference,
        replayed_baseline=before,
        schedule=schedule,
        access_debt=debt,
        repair=run.outcome,
        verification=verification,
        approval="pending" if plan else "not_requested",
        weighted_objective=objective.weighted_total if objective else None,
        runtime_s=perf_counter() - started,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scenes = {scene.manifest.scene_state.state_id: scene for scene in discover_scenes(args.assets)}
    if set(scenes) != set(SceneStateId):
        parser.error("the six scene manifests are required")
    reports = [
        run_scene(
            scenes[state],
            scenes[SceneStateId.OCCLUDED_VIEW_UNKNOWN]
            if state is SceneStateId.RESOLVED_ADDITIONAL_VIEW
            else None,
        )
        for state in SceneStateId
    ]
    engineering = run_engineering(scenes[SceneStateId.WALL_A_AND_B_BLOCKED])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "tracks": {
            "rgb_only": "Renderer-assisted camera calibration, RGB with no occupancy annotations.",
            "assisted": "Ground-truth-assisted geometric annotations gated by renderer visibility.",
            "reference": "Separate reference geometry from the renderer manifest.",
        },
        "scenes": [report.model_dump(mode="json") for report in reports],
        "engineering": engineering.model_dump(mode="json"),
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    for report in reports:
        print(
            report.scene_id,
            report.rgb_only.verdict,
            report.assisted.verdict,
            report.reference.verdict,
        )
    print(engineering.repair.status, engineering.approval)


if __name__ == "__main__":
    main()
