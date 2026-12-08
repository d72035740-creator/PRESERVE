"""Analytic sensor controls for the measured-evidence boundary."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest

from preserve.mcp.physical import PhysicalInput, ingest_registered_depth
from preserve.perception.depth_onnx import RelativeDepthReport
from preserve.perception.rgbd import FloorCheck, RegisteredDepthConfig, observe_registered_depth
from preserve.schemas import EvidenceReference, MetricPoint, OccupancyState
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene

EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
REF = EvidenceReference(
    evidence_id="fixture-source",
    source_uri="urn:synthetic:registered-depth",
    description="Analytically constructed RGB-D boundary test fixture.",
)


def config() -> RegisteredDepthConfig:
    # At Z=1, 100 px/m, with camera at (0,0,1) looking vertically down.
    return RegisteredDepthConfig(
        observation_id="analytic-view",
        captured_at=EPOCH,
        scene_version="test-epoch",
        floor_plane_id="z-zero",
        grid=GridSpec(
            frame_id="site",
            origin=MetricPoint(x_m=-0.25, y_m=-0.15),
            resolution_m=0.1,
            width_cells=5,
            height_cells=3,
        ),
        intrinsics=((100, 0, 50), (0, 100, 50), (0, 0, 1)),
        camera_to_site=((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 1), (0, 0, 0, 1)),
        checks=tuple(
            FloorCheck(
                pixel_xy=(x, y), floor_xy_m=MetricPoint(x_m=(x - 50) / 100, y_m=(50 - y) / 100)
            )
            for x, y in [(15, 15), (85, 15), (15, 85), (85, 85)]
        ),
        max_control_error_m=0.01,
        floor_band_m=0.01,
        minimum_obstacle_height_m=0.07,
        maximum_obstacle_height_m=0.4,
        calibration_source=REF,
    )


def solid_floor() -> np.ndarray:
    return np.ones((100, 100), dtype=np.float64)


def observe(depth: np.ndarray, settings: RegisteredDepthConfig | None = None):
    return observe_registered_depth(depth, settings or config(), REF, REF)[0]


def test_registered_depth_uses_full_projected_coverage() -> None:
    depth = solid_floor()
    depth[50, 50] = np.nan
    observation = observe(depth)
    assert observation.floor_occupancy is not None
    assert observation.floor_occupancy.cells[1][2] is OccupancyState.UNKNOWN
    assert observation.floor_occupancy.cells[0][0] is OccupancyState.FREE


def test_surplus_floor_cannot_override_an_elevated_return() -> None:
    depth = solid_floor()
    depth[48:53, 48:53] = 0.8
    observation = observe(depth)
    assert observation.floor_occupancy is not None
    assert observation.floor_occupancy.cells[1][2] is OccupancyState.OCCUPIED


def test_independent_controls_reject_camera_translation() -> None:
    bad = config().model_copy(
        update={"camera_to_site": ((1, 0, 0, 0.05), (0, -1, 0, 0), (0, 0, -1, 1), (0, 0, 0, 1))}
    )
    with pytest.raises(ValueError, match="controls failed"):
        observe(solid_floor(), bad)


def test_same_epoch_conflict_sticks_and_new_epoch_is_rejected() -> None:
    cfg = config()
    fusion = ConservativeFusion(
        FusionConfig(
            world_id="analytic-world",
            grid=cfg.grid,
            floor_plane_id=cfg.floor_plane_id,
            scene=StaticScene(
                scene_version=cfg.scene_version,
                valid_from=EPOCH,
                valid_until=EPOCH + timedelta(seconds=2),
            ),
        )
    )
    depth = solid_floor()
    first = fusion.fuse((observe(depth),))
    depth[48:53, 48:53] = 0.8
    contradictory = observe(depth, cfg.model_copy(update={"observation_id": "second"}))
    second = fusion.fuse((contradictory,), prior=first)
    assert second.version == 2
    assert second.occupancy.cells[1][2] is OccupancyState.UNKNOWN
    third = observe(solid_floor(), cfg.model_copy(update={"observation_id": "third"}))
    assert fusion.fuse((third,), prior=second).occupancy.cells[1][2] is OccupancyState.UNKNOWN
    stale = observe(
        depth,
        cfg.model_copy(
            update={
                "observation_id": "stale",
                "captured_at": EPOCH + timedelta(seconds=2),
            }
        ),
    )
    with pytest.raises(ValueError, match="outside"):
        fusion.fuse((stale,), prior=second)


def test_wrong_neural_output_cannot_change_measured_cells(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rgb = cv2.imencode(".png", np.zeros((100, 100, 3), dtype=np.uint8))[1].tobytes()
    raw = BytesIO()
    depth = solid_floor()
    depth[50, 50] = 0
    np.save(raw, depth)
    for name, blob in [("rgb.png", rgb), ("z.npy", raw.getvalue())]:
        (tmp_path / name).write_bytes(blob)
    req = PhysicalInput(
        rgb_path="rgb.png",
        rgb=REF.model_copy(
            update={
                "evidence_id": "fixture-rgb",
                "sha256": sha256(rgb).hexdigest(),
            }
        ),
        depth_path="z.npy",
        depth=REF.model_copy(
            update={
                "evidence_id": "metric-return",
                "sha256": sha256(raw.getvalue()).hexdigest(),
            }
        ),
        config=config(),
    )
    monkeypatch.setenv("PRESERVE_PHYSICAL_INPUT_ROOT", str(tmp_path))
    measured = ingest_registered_depth(req.model_dump_json())
    monkeypatch.setenv("PRESERVE_DEPTH_ONNX", str(tmp_path / "mock.onnx"))
    # Explicit fault injection. This test exercises isolation; the release trace uses the graph.
    monkeypatch.setattr(
        "preserve.mcp.physical.infer_relative_depth",
        lambda _image, _path: (
            np.full((56, 56), 1_000, dtype=np.float32),
            RelativeDepthReport(
                runtime="test fault injection",
                load_s=0,
                preprocess_s=0,
                inference_s=0,
                output_shape=(56, 56),
                output_sha256="a" * 64,
                output_quantiles=(1000.0, 1000.0, 1000.0),
            ),
        ),
    )
    contaminated = ingest_registered_depth(req.model_dump_json())
    assert contaminated.model_evidence is not None
    assert measured.observation == contaminated.observation
    assert contaminated.observation.floor_occupancy is not None
    assert contaminated.observation.floor_occupancy.cells[1][2] is OccupancyState.UNKNOWN


def test_missing_depth_dropout_tolerance_preserves_safety_invariants() -> None:
    # Default max_cell_dropout_fraction=0.0 rejects even a single dropout pixel
    depth = solid_floor()
    depth[50, 50] = 0.0
    strict = observe(depth)
    assert strict.floor_occupancy is not None
    assert strict.floor_occupancy.cells[1][2] is OccupancyState.UNKNOWN

    # With max_cell_dropout_fraction=0.05, a single dropout pixel (0.16% of cell) is tolerated
    tolerant_cfg = config().model_copy(update={"max_cell_dropout_fraction": 0.05})
    tolerant = observe(depth, tolerant_cfg)
    assert tolerant.floor_occupancy is not None
    assert tolerant.floor_occupancy.cells[1][2] is OccupancyState.FREE

    # Adversarial 1: a single valid non-floor obstacle pixel MUST still reject FREE
    obs_depth = solid_floor()
    obs_depth[50, 50] = 0.8
    obs_result = observe(obs_depth, tolerant_cfg)
    assert obs_result.floor_occupancy is not None
    assert obs_result.floor_occupancy.cells[1][2] is not OccupancyState.FREE

    # Adversarial 2: >5% missing depth MUST still preserve UNKNOWN
    sparse_depth = solid_floor()
    sparse_depth[44:56, 44:56] = 0.0
    sparse_result = observe(sparse_depth, tolerant_cfg)
    assert sparse_result.floor_occupancy is not None
    assert sparse_result.floor_occupancy.cells[1][2] is OccupancyState.UNKNOWN
