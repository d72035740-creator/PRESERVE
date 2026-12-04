"""Right-handed metric site geometry and observation provenance."""

from enum import StrEnum
from math import isfinite, pi
from typing import Annotated, Self

from pydantic import AwareDatetime, Field, FiniteFloat, field_validator, model_validator
from shapely.geometry import Polygon

from .base import Contract, Identifier, Positive, PositiveInt, Text
from .evidence import Evidence, EvidenceReference, UncertaintyReport


class MetricPoint(Contract):
    x_m: FiniteFloat
    y_m: FiniteFloat


class PoseSE2(Contract):
    position: MetricPoint
    yaw_rad: Annotated[FiniteFloat, Field(ge=-pi, lt=pi)]


Ring = Annotated[tuple[MetricPoint, ...], Field(min_length=3)]


def _coordinates(ring: Ring) -> list[tuple[float, float]]:
    vertices = [(point.x_m, point.y_m) for point in ring]
    if len(set(vertices)) != len(vertices):
        raise ValueError("polygon rings must have unique vertices and implicit closure")
    return vertices


class Polygon2D(Contract):
    exterior: Ring
    holes: tuple[Ring, ...] = ()

    @model_validator(mode="after")
    def validate_geometry(self) -> Self:
        polygon = Polygon(_coordinates(self.exterior), [_coordinates(ring) for ring in self.holes])
        if not polygon.is_valid or not isfinite(polygon.area) or polygon.area <= 0:
            raise ValueError("polygon must be simple with positive area and valid holes")
        return self


class EquipmentSpec(Contract):
    equipment_id: Identifier
    footprint: Polygon2D
    height_m: Positive | None = None
    min_turn_radius_m: Positive | None = None


class OccupancyState(StrEnum):
    FREE = "FREE"
    OCCUPIED = "OCCUPIED"
    UNKNOWN = "UNKNOWN"


class MetricGrid(Contract):
    frame_id: Identifier
    origin: MetricPoint
    resolution_m: Positive
    width_cells: PositiveInt
    height_cells: PositiveInt
    cells: tuple[tuple[OccupancyState, ...], ...]

    @model_validator(mode="after")
    def validate_shape(self) -> Self:
        if len(self.cells) != self.height_cells:
            raise ValueError("grid row count must equal height_cells")
        if any(len(row) != self.width_cells for row in self.cells):
            raise ValueError("every grid row must have width_cells entries")
        return self


Matrix3 = tuple[
    tuple[FiniteFloat, FiniteFloat, FiniteFloat],
    tuple[FiniteFloat, FiniteFloat, FiniteFloat],
    tuple[FiniteFloat, FiniteFloat, FiniteFloat],
]


class CalibrationEvidence(Contract):
    calibration_id: Identifier
    frame_id: Identifier
    floor_plane_id: Identifier
    pixel_to_floor_homography: Matrix3
    evidence: Evidence
    uncertainty: UncertaintyReport

    @field_validator("pixel_to_floor_homography")
    @classmethod
    def validate_homography(cls, matrix: Matrix3) -> Matrix3:
        scale = max(abs(value) for row in matrix for value in row)
        if scale == 0:
            raise ValueError("homography must be nonsingular")
        (a, b, c), (d, e, f), (g, h, i) = (tuple(value / scale for value in row) for row in matrix)
        determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
        if abs(determinant) <= 1e-15:
            raise ValueError("homography must be numerically nonsingular")
        return matrix


class SpatialObservation(Contract):
    observation_id: Identifier
    captured_at: AwareDatetime
    frame_id: Identifier
    image: EvidenceReference
    calibration: CalibrationEvidence | None = None
    floor_occupancy: MetricGrid | None = None
    uncertainty: UncertaintyReport

    @model_validator(mode="after")
    def validate_frame(self) -> Self:
        if self.calibration is not None and self.calibration.frame_id != self.frame_id:
            raise ValueError("calibration must use the observation frame")
        if self.floor_occupancy is not None:
            if self.calibration is None:
                raise ValueError("image-derived floor occupancy requires calibration")
            if self.floor_occupancy.frame_id != self.frame_id:
                raise ValueError("floor occupancy must use the observation frame")
        return self


class WorldObstacle(Contract):
    obstacle_id: Identifier
    footprint: Polygon2D


class SpatialWorldState(Contract):
    world_id: Identifier
    version: PositiveInt
    occupancy: MetricGrid
    obstacles: tuple[WorldObstacle, ...] = ()
    observation_ids: tuple[Identifier, ...] = ()
    evidence: tuple[EvidenceReference, ...] = ()
    uncertainty: UncertaintyReport
    assumptions: tuple[Text, ...] = ()

    @field_validator("observation_ids")
    @classmethod
    def validate_observation_ids(cls, ids: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(ids)) != len(ids):
            raise ValueError("observation IDs must be unique")
        return ids

    @field_validator("obstacles")
    @classmethod
    def validate_obstacles(cls, obstacles: tuple[WorldObstacle, ...]) -> tuple[WorldObstacle, ...]:
        if len({obstacle.obstacle_id for obstacle in obstacles}) != len(obstacles):
            raise ValueError("obstacle IDs must be unique")
        return obstacles
