"""Regressions for staged isolation, calibrated visibility and slab-height evidence."""

import json
import subprocess
import sys
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from preserve.active_perception.visibility import CalibratedOffer, FloorVisibility
from preserve.industrial.isolation import stage_tree
from preserve.perception.rgbd import FloorCheck, RegisteredDepthConfig, observe_registered_depth
from preserve.schemas import (
    EvidenceReference,
    MetricPoint,
    OccupancyState,
    SpatialWorldState,
    UncertaintyReport,
)
from preserve.world_model.grid import GridSpec

ROOT = Path(__file__).resolve().parents[2] / "industrial_testbed"
SCENE = "scene_01_baseline"
CAM = "cam_01_delivery_entrance"


def test_staging_rejects_leakage_and_blocks_original_tree(tmp_path):
    source = tmp_path / "source"
    copytree(ROOT / "project_context", source / "project_context")
    camera = source / "observations" / SCENE / CAM
    copytree(ROOT / "observations" / SCENE / CAM, camera)
    (camera / "semantic_mask.png").write_bytes(b"renderer-only")
    (source / "reference").mkdir()
    (source / "reference" / "expected.json").write_text("label")
    staging = tmp_path / "staging"
    stage_tree(source, staging, [(SCENE, CAM)])
    assert sorted(p.name for p in (staging / "observations" / SCENE / CAM).iterdir()) == [
        "depth.npy",
        "observation_metadata.json",
        "rgb.png",
    ]
    assert not (staging / "reference").exists()
    program = """
from pathlib import Path
from preserve.industrial.boundary import guard_source_tree
import sys
source = Path(sys.argv[1])
guard_source_tree("test isolation", (source,))
assert Path("records/sensor_plan.json").is_file()
for access in ((source / "reference").iterdir, (source / "reference/expected.json").read_text):
    try:
        list(access())
    except PermissionError:
        pass
    else:
        raise AssertionError("unstaged source was accessible")
"""
    subprocess.run([sys.executable, "-c", program, str(source)], cwd=staging, check=True)


def test_camera_projection_distinguishes_clear_unknown_and_occupied_rays():
    spec = GridSpec(
        frame_id="site",
        origin=MetricPoint(x_m=0, y_m=0),
        resolution_m=1,
        width_cells=3,
        height_cells=1,
    )
    cam = CalibratedOffer(
        projection=((5, 0, 0, 2), (0, 5, 0, 2), (0, 0, 0, 1)),
        width_px=24,
        height_px=12,
    )
    for state, expected in (
        (OccupancyState.FREE, "confirmed"),
        (OccupancyState.UNKNOWN, "through_unknown"),
        (OccupancyState.OCCUPIED, "obstructed"),
    ):
        world = SpatialWorldState(
            world_id="known-floor",
            version=1,
            uncertainty=UncertaintyReport(assumptions=("Analytic test fixture.",)),
            occupancy=spec.grid(((OccupancyState.FREE, state, OccupancyState.UNKNOWN),)),
        )
        result = FloorVisibility.from_world(world).classify((0.5, 0.5), cam, ((0, 2),))
        assert getattr(result, expected) == ((0, 2),)
        assert world.occupancy.cells[0][2] is OccupancyState.UNKNOWN


@pytest.mark.parametrize(
    ("optical_depth", "expected"),
    [(0.92, "OCCUPIED"), (0.97, "UNKNOWN"), (0.0, "UNKNOWN"), (1.0, "FREE")],
)
def test_slab_policy_rejects_raised_support_low_obstacle_and_missing_support(
    optical_depth, expected
):
    ref = EvidenceReference(
        evidence_id="fixture", source_uri="urn:test:slab", description="Analytic"
    )
    cfg = RegisteredDepthConfig.model_validate_json(
        json.dumps(
            {
                "observation_id": "fixture",
                "captured_at": "2026-01-01T00:00:00Z",
                "scene_version": "fixture",
                "floor_plane_id": "slab",
                "grid": {
                    "frame_id": "site",
                    "origin": {"x_m": -0.05, "y_m": -0.05},
                    "resolution_m": 0.1,
                    "width_cells": 1,
                    "height_cells": 1,
                },
                "intrinsics": [[100, 0, 50], [0, 100, 50], [0, 0, 1]],
                "camera_to_site": [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1], [0, 0, 0, 1]],
                "checks": [
                    FloorCheck(
                        pixel_xy=(x, y),
                        floor_xy_m=MetricPoint(x_m=(x - 50) / 100, y_m=(50 - y) / 100),
                    ).model_dump(mode="json")
                    for x, y in [(15, 15), (15, 85), (85, 85), (85, 15)]
                ],
                "max_control_error_m": 0.01,
                "floor_band_m": 0.025,
                "minimum_obstacle_height_m": 0.055,
                "maximum_obstacle_height_m": 2.4,
                "calibration_source": ref.model_dump(mode="json"),
            }
        )
    )
    image = np.ones((100, 100))
    image[47:54, 47:54] = optical_depth
    observed, _ = observe_registered_depth(image, cfg, ref, ref)
    assert observed.floor_occupancy.cells[0][0].value == expected


def test_presentation_rejects_changed_verified_waypoint():
    from industrial_testbed.scripts.generate_presentation import verified_payload
    from preserve.interfaces import MotionQuery
    from preserve.planning import SweptMotionVerifier
    from preserve.schemas import (
        EquipmentOperation,
        EquipmentSpec,
        Polygon2D,
        PoseSE2,
        ReachabilityResult,
        Trajectory,
    )
    from preserve.schemas.planning import PlanningTerminationReason, ReachabilityVerdict

    spec = GridSpec(
        frame_id="site",
        origin=MetricPoint(x_m=0, y_m=0),
        resolution_m=1,
        width_cells=5,
        height_cells=5,
    )
    uncertainty = UncertaintyReport(assumptions=("Analytic test fixture.",))
    world = SpatialWorldState(
        world_id="known-floor",
        version=1,
        uncertainty=uncertainty,
        occupancy=spec.grid(((OccupancyState.FREE,) * 5,) * 5),
    )
    start = PoseSE2(position=MetricPoint(x_m=1.5, y_m=2.5), yaw_rad=0)
    goal = PoseSE2(position=MetricPoint(x_m=3.5, y_m=2.5), yaw_rad=0)
    operation = EquipmentOperation(
        operation_id="move",
        activity_id="delivery",
        frame_id="site",
        start=start,
        goal=goal,
        equipment=EquipmentSpec(
            equipment_id="box",
            footprint=Polygon2D(
                exterior=tuple(
                    MetricPoint(x_m=x, y_m=y)
                    for x, y in ((-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2))
                )
            ),
        ),
    )
    query = MotionQuery(world=world, operation=operation, model_id="holonomic-se2-v1")
    path = Trajectory(trajectory_id="path", frame_id="site", poses=(start, goal))
    proof = SweptMotionVerifier().verify(query, path)
    result = ReachabilityResult(
        context=proof.context,
        verdict=ReachabilityVerdict.FEASIBLE_UNDER_MODEL,
        reason=PlanningTerminationReason.VERIFIED_PATH,
        uncertainty=uncertainty,
        trajectory=path,
        verification=proof,
    )
    assert verified_payload(result)["minimum_clearance_m"] > 0
    moved = goal.model_copy(update={"yaw_rad": 0.5})
    with pytest.raises(ValueError, match="exact poses"):
        verified_payload(
            result.model_copy(
                update={"trajectory": path.model_copy(update={"poses": (start, moved)})}
            )
        )


def test_metadata_only_camera_offer_round_trip(tmp_path):
    from preserve.active_perception.acquisition import AcquisitionOption
    from preserve.industrial.observations import read_metadata
    from preserve.industrial.offers import offer

    source = ROOT / "observations" / SCENE / CAM / "observation_metadata.json"
    camera = tmp_path / SCENE / CAM
    camera.mkdir(parents=True)
    (camera / source.name).write_bytes(source.read_bytes())
    meta, _ = read_metadata(tmp_path, SCENE, CAM)
    option = offer(meta)
    assert AcquisitionOption.model_validate_json(option.model_dump_json()) == option
