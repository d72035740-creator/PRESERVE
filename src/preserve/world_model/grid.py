"""Shared geometry for canonical metric grid producers and consumers."""

from dataclasses import dataclass
from itertools import groupby

from preserve.schemas import MetricGrid, MetricPoint, OccupancyState
from preserve.schemas.base import Contract, Identifier, Positive, PositiveInt


class GridSpec(Contract):
    frame_id: Identifier
    origin: MetricPoint
    resolution_m: Positive
    width_cells: PositiveInt
    height_cells: PositiveInt

    @classmethod
    def from_grid(cls, grid: MetricGrid) -> "GridSpec":
        return cls(
            frame_id=grid.frame_id,
            origin=grid.origin,
            resolution_m=grid.resolution_m,
            width_cells=grid.width_cells,
            height_cells=grid.height_cells,
        )

    def grid(self, cells: tuple[tuple[OccupancyState, ...], ...]) -> MetricGrid:
        return MetricGrid(
            frame_id=self.frame_id,
            origin=self.origin,
            resolution_m=self.resolution_m,
            width_cells=self.width_cells,
            height_cells=self.height_cells,
            cells=cells,
        )

    @property
    def cell_area_m2(self) -> float:
        return self.resolution_m**2

    def bounds(self, row: int, col: int) -> tuple[float, float, float, float]:
        x0 = self.origin.x_m + col * self.resolution_m
        y0 = self.origin.y_m + row * self.resolution_m
        x1 = self.origin.x_m + (col + 1) * self.resolution_m
        y1 = self.origin.y_m + (row + 1) * self.resolution_m
        return x0, y0, x1, y1


@dataclass(frozen=True)
class CellRun:
    row: int
    start_col: int
    stop_col: int
    reason: str

    @property
    def region_id(self) -> str:
        return f"{self.reason}:{self.row}:{self.start_col}:{self.stop_col}"


def runs(reasons: tuple[tuple[str, ...], ...]) -> tuple[CellRun, ...]:
    """Encode nonempty reasons as contiguous row spans."""
    spans = []
    for row, labels in enumerate(reasons):
        start = 0
        for reason, group in groupby(labels):
            stop = start + sum(1 for _ in group)
            if reason:
                spans.append(CellRun(row, start, stop, reason))
            start = stop
    return tuple(spans)
