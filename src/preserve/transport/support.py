"""Evidence and operating limits for an explicitly modeled ground transport."""

from math import hypot
from typing import Annotated, Literal, Self

from pydantic import Field, FiniteFloat, model_validator

from preserve.schemas import EvidenceReference, MetricPoint
from preserve.schemas.base import Contract, Identifier, Nonnegative, Positive
from preserve.world_model.grid import GridSpec

Source = Annotated[EvidenceReference, Field(description="Source with a content digest.")]


class Elevation(Contract):
    """An affine support patch over the entire cell, with certified uniform Z error."""

    center_z_m: FiniteFloat
    grade_x: FiniteFloat = 0
    grade_y: FiniteFloat = 0
    z_error_m: Nonnegative
    grade_error: Nonnegative = 0

    def at(self, dx: float, dy: float) -> tuple[float, float]:
        z = self.center_z_m + dx * self.grade_x + dy * self.grade_y
        return z - self.z_error_m, z + self.z_error_m

    def grade(self) -> tuple[float, float]:
        nominal = hypot(self.grade_x, self.grade_y)
        return max(0, nominal - self.grade_error), nominal + self.grade_error


class SupportCell(Contract):
    """Whole-cell registered support and vertical-column assertions.

    Void means absent support across the whole cell. The free column is open from
    the support upwards to the stated datum. The obstruction upper bound means
    every vertical ray through the cell has an overhead obstruction between the
    local support and that datum.
    """

    row: int
    column: int
    surface: Elevation | None = None
    confirmed_void: bool = False
    free_through_z_m: FiniteFloat | None = None
    obstruction_at_or_below_z_m: FiniteFloat | None = None
    evidence: tuple[Source, ...]

    @model_validator(mode="after")
    def validate_claims(self) -> Self:
        if self.surface is not None and self.confirmed_void:
            raise ValueError("conflicting support and void claims")
        low, high = self.free_through_z_m, self.obstruction_at_or_below_z_m
        if low is not None and high is not None and low >= high:
            raise ValueError("conflicting overhead claims")
        if not self.evidence or any(ref.sha256 is None for ref in self.evidence):
            raise ValueError("support observations require source digests")
        return self


class SupportSurvey(Contract):
    """Per-cell evidence in one registered site snapshot. Omitted cells are unknown."""

    world_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
    grid: GridSpec
    cells: Annotated[tuple[SupportCell, ...], Field(max_length=100_000)]

    @model_validator(mode="after")
    def validate_grid(self) -> Self:
        seen = set()
        for cell in self.cells:
            key = cell.row, cell.column
            if key in seen or not (
                0 <= cell.row < self.grid.height_cells and 0 <= cell.column < self.grid.width_cells
            ):
                raise ValueError("support cell is duplicate or outside the grid")
            seen.add(key)
        return self


class TransportSpec(Contract):
    """Limits for a stated transport configuration, including rig and payload."""

    equipment_id: Identifier
    model: Literal["upright-rigid-envelope-v1"] = "upright-rigid-envelope-v1"
    contacts: Annotated[tuple[MetricPoint, ...], Field(min_length=3, max_length=32)]
    envelope_height_m: Positive
    overhead_margin_m: Nonnegative
    max_grade: Nonnegative
    max_step_up_m: Nonnegative
    max_step_down_m: Nonnegative
    max_support_span_m: Nonnegative
    source: Source

    @model_validator(mode="after")
    def validate_source(self) -> Self:
        if self.source.sha256 is None or len(set((p.x_m, p.y_m) for p in self.contacts)) < 3:
            raise ValueError("transport requires a digested rating and distinct ground contacts")
        return self
