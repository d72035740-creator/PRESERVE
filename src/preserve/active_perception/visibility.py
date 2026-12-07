"""Model-based visibility from calibration and the current occupancy snapshot."""

from dataclasses import dataclass

from pydantic import FiniteFloat
from shapely.geometry import LineString, box
from shapely.strtree import STRtree

from preserve.schemas import OccupancyState, SpatialWorldState
from preserve.schemas.base import Contract, PositiveInt
from preserve.world_model.grid import GridSpec

Cell = tuple[int, int]
Row = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]


class CalibratedOffer(Contract):
    """A projection and image dimensions. No candidate pixels or depth."""

    projection: tuple[Row, Row, Row]
    width_px: PositiveInt
    height_px: PositiveInt


class ViewCoverage(Contract):
    confirmed: tuple[Cell, ...]
    through_unknown: tuple[Cell, ...]
    obstructed: tuple[Cell, ...]
    outside_frame: tuple[Cell, ...]

    @property
    def weighted_fraction(self) -> float:
        total = (
            len(self.confirmed)
            + len(self.through_unknown)
            + len(self.obstructed)
            + len(self.outside_frame)
        )
        return (len(self.confirmed) + 0.5 * len(self.through_unknown)) / max(1, total)


@dataclass(frozen=True)
class FloorVisibility:
    """Planar ray classification. It does not certify a 3D optical line of sight."""

    grid: GridSpec
    indexed_cells: tuple[tuple[Cell, OccupancyState], ...]
    index: STRtree

    @classmethod
    def from_world(cls, world: SpatialWorldState) -> "FloorVisibility":
        grid = GridSpec.from_grid(world.occupancy)
        entries = tuple(
            ((r, c), state)
            for r, row in enumerate(world.occupancy.cells)
            for c, state in enumerate(row)
            if state is not OccupancyState.FREE
        )
        return cls(grid, entries, STRtree([box(*grid.bounds(*cell)) for cell, _ in entries]))

    def classify(
        self,
        position: tuple[float, float],
        camera: CalibratedOffer,
        cells: tuple[Cell, ...],
    ) -> ViewCoverage:
        confirmed, uncertain, blocked, outside = [], [], [], []
        for cell in cells:
            x0, y0, x1, y1 = self.grid.bounds(*cell)
            corners = ((x0, y0), (x0, y1), (x1, y0), (x1, y1))
            if not all(_in_frame(camera, x, y) for x, y in corners):
                outside.append(cell)
                continue
            ray = LineString([position, ((x0 + x1) / 2, (y0 + y1) / 2)])
            states = {
                self.indexed_cells[idx][1]
                for idx in self.index.query(ray, predicate="intersects")
                if self.indexed_cells[idx][0] != cell
                and not ray.touches(self.index.geometries[idx])
            }
            if OccupancyState.OCCUPIED in states:
                blocked.append(cell)
            elif OccupancyState.UNKNOWN in states:
                uncertain.append(cell)
            else:
                confirmed.append(cell)
        return ViewCoverage(
            confirmed=tuple(confirmed),
            through_unknown=tuple(uncertain),
            obstructed=tuple(blocked),
            outside_frame=tuple(outside),
        )


def _in_frame(camera: CalibratedOffer, x: float, y: float) -> bool:
    u, v, z = (row[0] * x + row[1] * y + row[3] for row in camera.projection)
    return z > 0 and 0 <= u < (camera.width_px - 1) * z and 0 <= v < (camera.height_px - 1) * z
