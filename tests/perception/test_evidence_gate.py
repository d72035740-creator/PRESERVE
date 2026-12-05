import os
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pytest

from examples.two_corridor_integration import fixture
from preserve.active_perception import requests_for_world
from preserve.interfaces import MotionQuery
from preserve.perception.backend import (
    CalibrationRequired,
    CaptureConfig,
    CaptureReview,
    OpenCVBackend,
    ReferencePoint,
)
from preserve.perception.floor import CellEvidence
from preserve.planning import LatticeMotionPlanner, PlanarModel
from preserve.schemas import EvidenceReference, OccupancyState, PlanningTerminationReason
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene

STAMP = datetime(2026, 1, 1, tzinfo=UTC)
SOURCE = EvidenceReference(
    evidence_id="evidence-gate-fixture", source_uri="urn:synthetic:gate", description="Test fixture"
)


@pytest.fixture
def capture(tmp_path):
    world, _, operation = fixture()
    # The clean floor and the elevated obstruction have identical stored material.
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    image[10:73, 10:111] = (155, 168, 179)
    path = tmp_path / "same-material.png"
    assert cv2.imwrite(str(path), image)
    config = CaptureConfig(
        grid=GridSpec.from_grid(world.occupancy),
        floor_plane_id="floor",
        captured_at=STAMP,
        scene_version="review-epoch",
        fit=tuple(
            ReferencePoint(pixel=(10 * x + 10, 10 * y + 10), floor_m=(x, y))
            for x, y in ((0, 0), (8, 0), (8, 6), (0, 6))
        ),
        floor_seeds=((48.0, 35.0),),
        synthetic=True,
    )
    ref = SOURCE.model_copy(
        update={"source_uri": path.as_uri(), "evidence_id": "evidence-gate-image"}
    )
    fusion = ConservativeFusion(
        FusionConfig(
            world_id=world.world_id,
            floor_plane_id="floor",
            grid=config.grid,
            scene=StaticScene(
                scene_version=config.scene_version,
                valid_from=STAMP,
                valid_until=STAMP + timedelta(minutes=1),
            ),
        )
    )
    digest = sha256(path.read_bytes()).hexdigest()
    return config, ref, fusion, operation, digest


def test_same_material_proposals_never_unlock_a_path(capture):
    config, source, fusion, operation, _ = capture
    result = OpenCVBackend(config, SOURCE).analyze(source)
    assert result.floor.automated_accepted
    assert result.floor.labels[5][5] is CellEvidence.FLOOR_AUTOMATED
    assert result.floor.proposal_mask.any()
    assert not result.floor.reviewed_floor_mask.any()
    assert any(
        req.action == "review-floor" and req.bounds_xyxy_m for req in result.evidence_requests
    )
    world = fusion.fuse((result.observation,))
    assert all(cell is OccupancyState.UNKNOWN for row in world.occupancy.cells for cell in row)
    assert requests_for_world(world)
    query = MotionQuery(world=world, operation=operation, model_id=PlanarModel().model_id)
    assert LatticeMotionPlanner().assess(query, timeout_s=2).trajectory is None


def test_review_binds_capture_and_keeps_conflict_unknown(capture):
    config, source, fusion, _, digest = capture
    draft = config.model_copy(
        update={
            "floor_polygons": (((12.0, 12.0), (52.0, 12.0), (52.0, 51.0), (12.0, 51.0)),),
        }
    )
    unreviewed = OpenCVBackend(draft, SOURCE).analyze(source)
    assert unreviewed.floor.labels[3][3] is CellEvidence.FLOOR_UNREVIEWED
    review = CaptureReview(reviewer_id="fixture-reviewer", image_sha256=digest)
    reviewed = CaptureConfig.model_validate(
        {
            **dict(draft),
            "review": review,
            "reviewed_footprint_pixels": (
                ((29.0, 29.0), (34.0, 29.0), (34.0, 34.0), (29.0, 34.0)),
                ((63.0, 39.0), (69.0, 39.0), (69.0, 45.0), (63.0, 45.0)),
            ),
            "occluder_polygons": (((30.0, 43.0), (50.0, 43.0), (50.0, 52.0), (30.0, 52.0)),),
        }
    )
    outcome = OpenCVBackend(reviewed, SOURCE).analyze(source)
    grid = outcome.observation.floor_occupancy
    assert grid is not None
    assert grid.cells[1][1] is OccupancyState.FREE
    assert outcome.floor.labels[4][4] is CellEvidence.CONFLICT
    assert grid.cells[4][4] is OccupancyState.UNKNOWN
    assert grid.cells[6][11] is OccupancyState.OCCUPIED
    assert grid.cells[7][6] is OccupancyState.UNKNOWN
    assert fusion.fuse((outcome.observation,)).occupancy.cells[4][4] is OccupancyState.UNKNOWN
    assert any(req.action == "resolve-conflict" for req in outcome.evidence_requests)
    bad = reviewed.model_copy(
        update={"review": review.model_copy(update={"image_sha256": "0" * 64})}
    )
    with pytest.raises(ValueError, match="review does not match"):
        OpenCVBackend(bad, SOURCE).analyze(source)


def test_calibration_request_has_no_claimed_metric_bounds(capture):
    config, source, _, _, _ = capture
    with pytest.raises(CalibrationRequired) as error:
        OpenCVBackend(config.model_copy(update={"fit": ()}), SOURCE).analyze(source)
    assert error.value.request.action == "calibrate"
    assert error.value.request.bounds_xyxy_m is None


def test_pre_gate_observations_and_cached_world_fail_closed(capture):
    config, source, fusion, operation, _ = capture
    observation = OpenCVBackend(config, SOURCE).observe(source)
    stale = observation.model_copy(
        update={
            "uncertainty": observation.uncertainty.model_copy(
                update={
                    "assumptions": ("Perception assistance mode: human-assisted.",),
                }
            ),
        }
    )
    with pytest.raises(ValueError, match="legacy visual occupancy"):
        fusion.fuse((stale,))
    world = fusion.fuse((observation,))
    prior = world.model_copy(
        update={
            "uncertainty": stale.uncertainty,
            "occupancy": config.grid.grid(((OccupancyState.FREE,) * 16,) * 12),
        }
    )
    with pytest.raises(ValueError, match="legacy visual occupancy"):
        fusion.fuse((), prior)
    query = MotionQuery(world=prior, operation=operation, model_id=PlanarModel().model_id)
    assert LatticeMotionPlanner().assess(query, timeout_s=2).reason is (
        PlanningTerminationReason.MISSING_EVIDENCE
    )
    assert requests_for_world(prior)[0].action == "review-floor"


def test_tum_development_material_proposals_never_count_as_free():
    directory = os.environ.get("PRESERVE_TUM_FLOOR_RUN")
    if not directory:
        pytest.skip("Set PRESERVE_TUM_FLOOR_RUN to the validated development bundle")
    pytest.importorskip("PIL")
    from benchmarks.evidence_gating.run import evaluate

    report = evaluate(Path(directory), partition="development")
    summary = report["summary"]["depth-informed-seed-proposal"]
    candidate = summary["material_proposals_counterfactual"]
    production = summary["production_occupancy"]
    assert candidate["predicted_free"] > 0
    assert candidate["reference_occupied"] > 0
    assert production["predicted_free"] == production["false_free"] == 0
    assert production["unknown_coverage"] == 1
