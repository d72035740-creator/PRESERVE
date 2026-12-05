"""Exercise metric geometry and the local OpenCV perception entry point."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("cv2.aruco")

import cv2
import numpy as np

from preserve.interfaces import PerceptionBackend
from preserve.perception.backend import OpenCVBackend
from preserve.perception.calibration import (
    CameraIntrinsics,
    Correspondence,
    DistanceCheck,
    calibrate,
)
from preserve.perception.floor import (
    CellEvidence,
    FloorAnnotations,
    SegmentationConfig,
    floor_evidence,
    rectify,
)
from preserve.schemas import EvidenceReference, MetricPoint, Polygon2D, SpatialObservation
from preserve.world_model.grid import GridSpec

SOURCE = EvidenceReference(evidence_id="synthetic", source_uri="fixture", description="Synthetic.")


def test_manual_homography_with_distortion_and_distance():
    intrinsic = CameraIntrinsics(
        ((800.0, 0.0, 320.0), (0.0, 790.0, 240.0), (0.0, 0.0, 1.0)),
        (-0.22, 0.04, 0.001, -0.003, 0.0),
    )
    world = ((-1, -1), (1, -1), (1, 1), (-1, 1), (0.4, 0.2), (-0.4, 0.2))
    xyz = np.array([(*point, 0.0) for point in world])
    pixels, _ = cv2.projectPoints(
        xyz,
        np.array([2.7, 0.12, -0.1]),
        np.array([0.2, -0.1, 4.2]),
        np.asarray(intrinsic.matrix),
        np.asarray(intrinsic.distortion),
    )
    points = tuple(
        Correspondence(tuple(point), floor)
        for point, floor in zip(pixels.reshape(-1, 2), world, strict=True)
    )
    result = calibrate(
        points[:4],
        frame_id="site",
        floor_plane_id="floor",
        evidence=(SOURCE,),
        intrinsics=intrinsic,
        holdout=points[4:],
        distances=(DistanceCheck(points[4].pixel, points[5].pixel, 0.8),),
    )
    assert max(result.fit_errors_px) < 1e-8
    assert max(result.holdout_errors_m) < 1e-8
    assert result.distance_errors_m[0] < 1e-8
    assert result.camera_floor_m is not None
    assert result.calibration.uncertainty.sample_count == 2


@pytest.mark.parametrize(
    "world",
    [
        ((0, 0), (1, 0), (2, 0), (3, 0)),
        ((0, 0), (1, 1e-7), (2, -1e-7), (3, 0)),
        ((0, 0), (1, 0), (2, 0), (0, 1)),
        ((0, 0), (1, 0), (1, 0), (0, 1)),
    ],
)
def test_rejects_degenerate_references(world):
    pixels = ((15, 15), (40, 15), (40, 40), (15, 40))
    fit = tuple(Correspondence(p, m) for p, m in zip(pixels, world, strict=True))
    with pytest.raises(ValueError):
        calibrate(fit, frame_id="site", floor_plane_id="floor", evidence=(SOURCE,))


def test_rejects_correspondence_horizon_crossing():
    # Exact pairs can still straddle the homography's singular floor horizon.
    pixels = ((-2, -2), (2, -2), (2, 2), (-2, 2))
    fit = tuple(Correspondence((x, y), (1 / x, y / x)) for x, y in pixels)
    with pytest.raises(ValueError, match="horizon"):
        calibrate(fit, frame_id="site", floor_plane_id="floor", evidence=(SOURCE,))


def test_holdout_cannot_reuse_fit_and_no_fit_certainty():
    fit = tuple(
        Correspondence((x * 20, y * 20), (x, y)) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))
    )
    options = {"frame_id": "site", "floor_plane_id": "floor", "evidence": (SOURCE,)}
    result = calibrate(fit, **options)
    assert result.calibration.uncertainty.empirical_error_m is None
    with pytest.raises(ValueError, match="independent"):
        calibrate(fit, holdout=fit[:1], **options)
    with pytest.raises(ValueError, match="held-out"):
        calibrate(fit, distances=(DistanceCheck(fit[0].pixel, (5, 5), 0.4),), **options)


def test_holdout_threshold_rejects_large_error_and_missing_checks():
    fit = tuple(
        Correspondence((x * 20, y * 20), (x, y)) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))
    )
    with pytest.raises(ValueError, match="requires independent"):
        calibrate(
            fit,
            frame_id="site",
            floor_plane_id="floor",
            evidence=(SOURCE,),
            max_holdout_error_m=0.05,
        )
    with pytest.raises(ValueError, match="exceeded"):
        calibrate(
            fit,
            frame_id="site",
            floor_plane_id="floor",
            evidence=(SOURCE,),
            holdout=(Correspondence((10, 10), (0.3, 0.5)),),
            max_holdout_error_m=0.05,
        )


def test_fallback_does_not_fill_rays_or_project_elevated_surfaces():
    image = np.full((100, 100, 3), (155, 160, 170), dtype=np.uint8)
    image[35:65, 35:65] = (55, 110, 145)
    fit = tuple(
        Correspondence((x * 10, y * 10), (x, y)) for x, y in ((0, 0), (9, 0), (9, 9), (0, 9))
    )
    calibration = calibrate(fit, frame_id="site", floor_plane_id="floor", evidence=(SOURCE,))
    grid = GridSpec(
        frame_id="site",
        origin=MetricPoint(x_m=0, y_m=0),
        resolution_m=1,
        width_cells=10,
        height_cells=10,
    )
    footprint = Polygon2D(
        exterior=tuple(MetricPoint(x_m=x, y_m=y) for x, y in ((7.1, 4.1), (7.9, 4.1), (7.9, 4.9)))
    )
    fallback = FloorAnnotations(
        floor_polygons=(((2, 2), (33, 2), (33, 33), (2, 33)),),
        contact_segments=(((39, 65), (61, 65)),),
        occluder_polygons=(((35, 35), (64, 35), (64, 64), (35, 64)),),
        inferred_footprints=(footprint,),
    )
    floor = floor_evidence(
        image,
        calibration,
        grid,
        fallback,
        SegmentationConfig(floor_seeds=((15, 15),), max_floor_fraction=0.6),
    )
    assert not floor.automated_accepted
    assert floor.labels[1][1] is CellEvidence.FLOOR_MANUAL
    assert floor.labels[6][4] is CellEvidence.OBSTACLE_CONTACT
    assert floor.labels[4][4] is CellEvidence.OCCLUDED
    assert floor.labels[7][4] is CellEvidence.FLOOR_UNCONFIRMED
    assert floor.labels[4][7] is CellEvidence.FOOTPRINT_INFERRED
    assert floor.labels[9][9] is CellEvidence.OUT_OF_VIEW
    assert floor.contact_boundaries_m[0][0] == pytest.approx((3.9, 6.5))
    assert floor.floor_boundaries_m
    assert rectify(image, calibration, grid).shape == (10, 10, 3)


def _load_benchmark() -> ModuleType:
    path = Path(__file__).parents[2] / "benchmarks" / "perception" / "synthetic.py"
    spec = importlib.util.spec_from_file_location("synthetic_perception", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rendered_cpu_pipeline(tmp_path):
    metrics = _load_benchmark().run(tmp_path)
    assert metrics["synthetic"]
    assert metrics["verified_uncertainty_bound_m"] is None
    assert len(metrics["views"]) == 3
    for view in metrics["views"]:
        assert view["fit_corners"] >= 12
        assert view["fit_rmse_px"] < 1.5
        assert view["max_holdout_point_error_m"] < 0.015
        assert view["holdout_distance_error_m"] < 0.02
        assert view["wrong_elevated_projection_error_m"] > 0.9
        assert view["false_free_cells_overlapping_true_box"] == 0
        assert view["false_free_with_occluded_centres"] == 0
        assert view["occluded_cells"] > 200
        directory = tmp_path / view["view"]
        assert cv2.imread(str(directory / "rectified.png")) is not None
        assert cv2.imread(str(directory / "occupancy.png")) is not None
        observation = SpatialObservation.model_validate_json(
            (directory / "observation.json").read_bytes()
        )
        assert "Synthetic capture" in observation.image.description
        assert any(
            region.startswith("occluded:") for region in observation.uncertainty.unknown_region_ids
        )
    assert metrics["fused_unknown_area_m2"] < min(metrics["single_view_unknown_area_m2"].values())
    assert metrics["fused_conflict_cells"] == 0


def test_backend_is_structurally_compatible():
    backend_type: type[PerceptionBackend] = OpenCVBackend
    assert backend_type is OpenCVBackend
