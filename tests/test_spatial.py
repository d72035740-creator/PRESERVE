import json
from datetime import UTC, datetime
from math import pi

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from preserve.schemas import (
    CalibrationEvidence,
    EquipmentSpec,
    EvidenceReference,
    MetricGrid,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    PoseSE2,
    SpatialObservation,
    SpatialWorldState,
    ToolTelemetry,
    UncertaintyReport,
)


@given(st.floats(allow_nan=False, allow_infinity=False), st.floats(-pi, pi, exclude_max=True))
def test_metric_pose_round_trip(x: float, yaw: float) -> None:
    pose = PoseSE2(position=MetricPoint(x_m=x, y_m=1.0), yaw_rad=yaw)
    assert PoseSE2.model_validate_json(pose.model_dump_json()) == pose


@pytest.mark.parametrize("x", [float("inf"), float("-inf"), float("nan"), True, "1"])
def test_invalid_position(x: object) -> None:
    with pytest.raises(ValidationError):
        MetricPoint.model_validate({"x_m": x, "y_m": 0})


@pytest.mark.parametrize("yaw", [pi, -4, float("nan")])
def test_noncanonical_angle(yaw: float) -> None:
    with pytest.raises(ValidationError):
        PoseSE2(position=MetricPoint(x_m=0, y_m=0), yaw_rad=yaw)


def test_invalid_geometry(square: Polygon2D) -> None:
    a, b, c, d = square.exterior
    with pytest.raises(ValidationError, match="simple"):
        Polygon2D(exterior=(a, c, b, d))
    with pytest.raises(ValidationError, match="implicit closure"):
        Polygon2D(exterior=(*square.exterior, a))
    with pytest.raises(ValidationError, match="valid holes"):
        Polygon2D(exterior=square.exterior, holes=(square.exterior,))
    with pytest.raises(ValidationError):
        EquipmentSpec(equipment_id="pump", footprint=square, height_m=0)


def test_grid_and_world_serialization() -> None:
    data = {
        "frame_id": "floor",
        "origin": {"x_m": 0, "y_m": 1},
        "resolution_m": 0.25,
        "width_cells": 2,
        "height_cells": 1,
        "cells": [["FREE", "UNKNOWN"]],
    }
    grid = MetricGrid.model_validate_json(json.dumps(data))
    assert grid.cells[0][1] is OccupancyState.UNKNOWN
    world = SpatialWorldState(
        world_id="site", version=1, occupancy=grid, uncertainty=UncertaintyReport()
    )
    assert SpatialWorldState.model_validate_json(world.model_dump_json()) == world
    data["width_cells"] = 3
    with pytest.raises(ValidationError, match="width_cells"):
        MetricGrid.model_validate_json(json.dumps(data))
    data["height_cells"] = 2
    with pytest.raises(ValidationError, match="row count"):
        MetricGrid.model_validate_json(json.dumps(data))


def test_calibration_and_observation(evidence: EvidenceReference) -> None:
    calibration = CalibrationEvidence(
        calibration_id="calibration",
        frame_id="floor",
        floor_plane_id="ground",
        pixel_to_floor_homography=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        evidence=(evidence,),
        uncertainty=UncertaintyReport(),
    )
    observation = SpatialObservation(
        observation_id="obs",
        captured_at=datetime.now(UTC),
        frame_id="floor",
        image=evidence,
        calibration=calibration,
        uncertainty=UncertaintyReport(),
    )
    data = observation.model_dump()
    assert SpatialObservation.model_validate_json(observation.model_dump_json()) == observation
    with pytest.raises(ValidationError, match="observation frame"):
        SpatialObservation.model_validate(data | {"frame_id": "different"})
    with pytest.raises(ValidationError, match="nonsingular"):
        CalibrationEvidence.model_validate(
            calibration.model_dump() | {"pixel_to_floor_homography": ((1, 0, 0),) * 3}
        )


def test_evidence_and_telemetry_require_context() -> None:
    with pytest.raises(ValidationError):
        EvidenceReference(evidence_id="bad id", source_uri="fixture://test", description="Fixture")
    with pytest.raises(ValidationError, match="extra"):
        MetricPoint.model_validate({"x_m": 0, "y_m": 0, "z_m": 0})
    with pytest.raises(ValidationError, match="requires evidence"):
        UncertaintyReport(empirical_error_m=0.2, sample_count=5)
    with pytest.raises(ValidationError, match="requires a model ID"):
        ToolTelemetry(
            tool_name="reason", elapsed_s=0.2, started_at=datetime.now(UTC), api_cost_usd=0
        )
