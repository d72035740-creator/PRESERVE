"""Tests for Geo3D neural/monocular perception backend and evidence gating."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from examples.two_corridor_integration import fixture
from preserve.active_perception import requests_for_world
from preserve.interfaces import PerceptionBackend
from preserve.perception.backend import (
    CalibrationRequired,
    CaptureReview,
    ReferencePoint,
)
from preserve.perception.floor import CellEvidence
from preserve.perception.geo3d import (
    Geo3DCapabilities,
    Geo3DPerceptionBackend,
    Geo3DPerceptionConfig,
    geo3d_capabilities,
)
from preserve.schemas import EvidenceReference, OccupancyState, SpatialObservation
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene

STAMP = datetime(2026, 1, 1, tzinfo=UTC)
SOURCE = EvidenceReference(
    evidence_id="geo3d-test-fixture",
    source_uri="urn:synthetic:geo3d",
    description="Geo3D test fixture",
)


@pytest.fixture
def geo3d_capture(tmp_path):
    world, _, operation = fixture()
    # Synthetic floor (uniform warm gray) with a contrasting obstacle block inside the scene.
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    image[10:73, 10:111] = (155, 168, 179)
    # Contrasting obstacle patch in pixel space (maps to ~ (4..5, 2..3) m).
    image[30:44, 50:66] = (40, 45, 180)
    path = tmp_path / "geo3d-site.png"
    assert cv2.imwrite(str(path), image)

    config = Geo3DPerceptionConfig(
        grid=GridSpec.from_grid(world.occupancy),
        floor_plane_id="floor",
        captured_at=STAMP,
        scene_version="geo3d-epoch-1",
        fit=tuple(
            ReferencePoint(pixel=(10 * x + 10, 10 * y + 10), floor_m=(x, y))
            for x, y in ((0, 0), (8, 0), (8, 6), (0, 6))
        ),
        floor_seeds=((25.0, 25.0),),
        synthetic=True,
    )
    ref = SOURCE.model_copy(update={"source_uri": path.as_uri(), "evidence_id": "geo3d-site-image"})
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


def test_capability_detection_cpu_fallback_and_optional_torch(monkeypatch):
    def raise_import_error(name: str):
        raise ImportError(f"No module named '{name}'")

    monkeypatch.setattr("preserve.perception.geo3d.import_module", raise_import_error)
    cpu_caps = geo3d_capabilities()
    assert isinstance(cpu_caps, Geo3DCapabilities)
    assert not cpu_caps.torch_available
    assert not cpu_caps.cuda_available
    assert cpu_caps.active_device == "cpu"
    assert cpu_caps.fallback_mode == "cpu-deterministic"

    fake_torch = SimpleNamespace(
        __version__="2.5.0+cu124",
        cuda=SimpleNamespace(is_available=lambda: True),
    )

    def _fake_import(name: str) -> object:
        if name == "torch":
            return fake_torch
        raise ImportError(name)

    monkeypatch.setattr("preserve.perception.geo3d.import_module", _fake_import)
    monkeypatch.setattr("preserve.perception.geo3d.pretrained_checkpoint_cached", lambda _m: False)
    gpu_caps = geo3d_capabilities(prefer_gpu=True)
    assert gpu_caps.torch_available
    assert gpu_caps.cuda_available
    assert not gpu_caps.neural_depth_available
    assert not gpu_caps.neural_segmentation_available
    assert gpu_caps.active_device == "cuda"
    assert gpu_caps.fallback_mode == "torch-classical-cues"

    cpu_pref_caps = geo3d_capabilities(prefer_gpu=False)
    assert cpu_pref_caps.active_device == "cpu"


def test_calibrated_synthetic_observation_and_telemetry(geo3d_capture):
    config, source, fusion, _, _ = geo3d_capture
    backend: PerceptionBackend = Geo3DPerceptionBackend(config, SOURCE)
    assert callable(backend.observe)

    result = backend.analyze(source)
    obs = result.observation
    assert isinstance(obs, SpatialObservation)
    assert obs.frame_id == config.grid.frame_id
    assert obs.calibration is not None
    assert obs.floor_occupancy is not None
    assert result.device in ("cpu", "cuda")
    assert result.telemetry.tool_name == "geo3d_perception"
    assert result.telemetry.elapsed_s >= 0.0
    assert result.telemetry.model_id is not None
    assert result.telemetry.api_cost_usd is None
    assert backend.last_telemetry == result.telemetry

    # Compatible with ConservativeFusion
    world = fusion.fuse((obs,))
    assert world.occupancy.frame_id == config.grid.frame_id


def test_unreviewed_neural_hypotheses_never_become_free_or_occupied(geo3d_capture):
    config, source, fusion, _, _ = geo3d_capture
    # Even with floor_polygons supplied, without CaptureReview nothing becomes FREE,
    # and the contrasting obstacle patch produces inferred_footprints -> UNKNOWN.
    unreviewed_cfg = config.model_copy(
        update={
            "floor_polygons": (((12.0, 12.0), (70.0, 12.0), (70.0, 65.0), (12.0, 65.0)),),
        }
    )
    result = Geo3DPerceptionBackend(unreviewed_cfg, SOURCE).analyze(source)
    assert result.inferred_footprints, "expected monocular/edge obstacle hypothesis"
    assert result.observation.floor_occupancy is not None
    cells = result.observation.floor_occupancy.cells
    assert all(cell is OccupancyState.UNKNOWN for row in cells for cell in row)
    assert any(
        cell_label is CellEvidence.FOOTPRINT_INFERRED
        for row in result.floor.labels
        for cell_label in row
    )
    assert any(req.action == "verify-obstacle" for req in result.evidence_requests)
    assert result.observation.uncertainty.unknown_region_ids

    world = fusion.fuse((result.observation,))
    assert all(cell is OccupancyState.UNKNOWN for row in world.occupancy.cells for cell in row)
    assert requests_for_world(world)


def test_reviewed_floor_and_occluder_preserve_unknown_and_conflict(geo3d_capture):
    config, source, _, _, digest = geo3d_capture
    review = CaptureReview(reviewer_id="geo3d-reviewer", image_sha256=digest)
    reviewed_cfg = config.model_copy(
        update={
            "review": review,
            "floor_polygons": (((12.0, 12.0), (70.0, 12.0), (70.0, 65.0), (12.0, 65.0)),),
            "occluder_polygons": (((15.0, 45.0), (35.0, 45.0), (35.0, 60.0), (15.0, 60.0)),),
            "reviewed_footprint_pixels": (
                ((75.0, 18.0), (85.0, 18.0), (85.0, 28.0), (75.0, 28.0)),
            ),
        }
    )
    result = Geo3DPerceptionBackend(reviewed_cfg, SOURCE).analyze(source)
    grid = result.observation.floor_occupancy
    assert grid is not None
    # Reviewed floor outside occluder/footprints is FREE.
    assert grid.cells[1][1] is OccupancyState.FREE
    # Reviewed footprint is OCCUPIED.
    assert grid.cells[2][13] is OccupancyState.OCCUPIED
    # Occluded region stays UNKNOWN.
    assert result.floor.labels[8][3] is CellEvidence.OCCLUDED
    assert grid.cells[8][3] is OccupancyState.UNKNOWN
    # Unreviewed inferred hypothesis conflicting with reviewed floor stays UNKNOWN (CONFLICT).
    assert any(label is CellEvidence.CONFLICT for row in result.floor.labels for label in row)
    assert any(req.action == "resolve-conflict" for req in result.evidence_requests)


def test_missing_calibration_raises_calibration_required(geo3d_capture):
    config, source, _, _, _ = geo3d_capture
    uncalibrated = config.model_copy(update={"fit": ()})
    with pytest.raises(CalibrationRequired) as exc_info:
        Geo3DPerceptionBackend(uncalibrated, SOURCE).observe(source)
    assert exc_info.value.request.action == "calibrate"
    assert exc_info.value.request.bounds_xyxy_m is None


def test_explicit_cuda_without_gpu_fails_honestly(geo3d_capture, monkeypatch):
    config, source, _, _, _ = geo3d_capture
    monkeypatch.setattr(
        "preserve.perception.geo3d.geo3d_capabilities",
        lambda **_kwargs: Geo3DCapabilities(
            torch_available=False,
            cuda_available=False,
            active_device="cpu",
            fallback_mode="cpu-deterministic",
            detail="no cuda",
        ),
    )
    cuda_cfg = config.model_copy(update={"device": "cuda"})
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        Geo3DPerceptionBackend(cuda_cfg, SOURCE).observe(source)
