"""Metric geometry shared by the search and the independent verifier."""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import groupby, pairwise
from math import hypot, inf, isfinite, nextafter, pi, tau, ulp

from shapely import STRtree
from shapely.affinity import rotate, translate
from shapely.geometry import Polygon, box

from preserve.interfaces import MotionQuery
from preserve.schemas import (
    EvidenceReference,
    MetricGrid,
    MetricPoint,
    OccupancyState,
    PlanningContext,
    Polygon2D,
    PoseSE2,
)


@dataclass(frozen=True)
class PlanarModel:
    """Holonomic planar motion with optional in-place rotation and uniform clearance."""

    model_id: str = "holonomic-se2-v1"
    clearance_m: float = 0.0
    allow_rotation: bool = True

    def __post_init__(self) -> None:
        if not isfinite(self.clearance_m) or self.clearance_m < 0:
            raise ValueError("clearance must be finite and nonnegative")

    def supports(self, query: MotionQuery) -> bool:
        return (
            self.model_id == query.model_id and query.operation.equipment.min_turn_radius_m is None
        )


def context(query: MotionQuery) -> PlanningContext:
    return PlanningContext(
        world_id=query.world.world_id,
        world_version=query.world.version,
        operation_id=query.operation.operation_id,
        frame_id=query.operation.frame_id,
        model_id=query.model_id,
    )


def evidence(query: MotionQuery) -> tuple[EvidenceReference, ...]:
    world = query.world
    return (
        EvidenceReference(
            evidence_id="planning-world-input",
            source_uri=f"urn:preserve:world:{world.world_id}:{world.version}",
            description="Occupancy grid and polygon obstacles in the query world revision",
        ),
        *world.evidence,
    )


def polygon(spec: Polygon2D) -> Polygon:
    return Polygon(
        [(p.x_m, p.y_m) for p in spec.exterior],
        [[(p.x_m, p.y_m) for p in ring] for ring in spec.holes],
    )


def normalize(yaw: float) -> float:
    if -pi <= yaw < pi:
        return yaw
    return (yaw + pi) % tau - pi


def pose(x: float, y: float, yaw: float) -> PoseSE2:
    return PoseSE2(position=MetricPoint(x_m=x, y_m=y), yaw_rad=normalize(yaw))


def yaw_delta(a: PoseSE2, b: PoseSE2) -> float:
    delta = b.yaw_rad - a.yaw_rad
    if delta >= pi:
        return delta - tau
    if delta < -pi:
        return delta + tau
    return delta


def footprint_at(footprint: Polygon, q: PoseSE2) -> Polygon:
    return translate(
        rotate(footprint, q.yaw_rad, origin=(0, 0), use_radians=True),
        q.position.x_m,
        q.position.y_m,
    )


def _nonfree_rectangles(
    grid: MetricGrid,
) -> Iterator[tuple[OccupancyState, int, int, int, int]]:
    """Merge equal nonfree horizontal runs across consecutive rows."""
    active: dict[tuple[OccupancyState, int, int], int] = {}
    for row, cells in enumerate(grid.cells):
        current: dict[tuple[OccupancyState, int, int], int] = {}
        col = 0
        for state, run in groupby(cells):
            end = col + sum(1 for _ in run)
            if state != OccupancyState.FREE:
                key = state, col, end
                current[key] = active.pop(key, row)
            col = end
        for (state, left, right), start in active.items():
            yield state, left, start, right, row
        active = current
    for (state, left, right), start in active.items():
        yield state, left, start, right, grid.height_cells


class Scene:
    """Grid extent is the workspace. Polygon obstacles and occupied cells are closed."""

    def __init__(self, query: MotionQuery) -> None:
        grid = query.world.occupancy
        xs = [grid.origin.x_m + col * grid.resolution_m for col in range(grid.width_cells + 1)]
        ys = [grid.origin.y_m + row * grid.resolution_m for row in range(grid.height_cells + 1)]
        if any(not isfinite(v) for v in (*xs, *ys)) or any(
            b <= a for axis in (xs, ys) for a, b in pairwise(axis)
        ):
            raise ValueError("grid extent is not representable at its declared resolution")
        self.workspace = box(xs[0], ys[0], xs[-1], ys[-1])
        if not self.workspace.is_valid or not isfinite(self.workspace.area):
            raise ValueError("workspace extent is invalid")
        self.bounds = self.workspace.bounds
        self.footprint = polygon(query.operation.equipment.footprint)
        self.radius = nextafter(max(hypot(x, y) for x, y in self.footprint.exterior.coords), inf)
        self.known = [polygon(obstacle.footprint) for obstacle in query.world.obstacles]
        self.rectangles = [
            g.bounds
            for g in self.known
            if not g.interiors
            and len(g.exterior.coords) == 5
            and set(g.exterior.coords) == set(box(*g.bounds).exterior.coords)
        ]
        unknown: list[Polygon] = []
        for state, left, bottom, right, top in _nonfree_rectangles(grid):
            bounds = xs[left], ys[bottom], xs[right], ys[top]
            if state == OccupancyState.OCCUPIED:
                self.known.append(box(*bounds))
                self.rectangles.append(bounds)
            else:
                unknown.append(box(*bounds))
        self.unknown = tuple(unknown)
        self.known_index = STRtree(self.known)
        self.unknown_index = STRtree(self.unknown)
        scale = max(
            1.0,
            self.radius,
            *(abs(v) for v in self.bounds),
            *(abs(v) for g in self.known for v in g.bounds),
        )
        if not isfinite(scale) or scale > 1e12:
            raise ValueError("geometry exceeds the supported numeric scale")
        self.guard = max(1e-9, 64 * ulp(scale))

    def gap(self, body: Polygon, *, optimistic: bool = False) -> float:
        """Distance to the closest forbidden set, or zero for intersection or escape."""
        if body.is_empty or not body.is_valid:
            return 0.0
        x0, y0, x1, y1 = self.bounds
        left, bottom, right, top = body.bounds
        gap = min(left - x0, bottom - y0, x1 - right, y1 - top)
        if not isfinite(gap):
            raise ValueError("workspace distance is not finite")
        if gap <= 0:
            return 0.0
        indexed = ((self.known_index, self.known), (self.unknown_index, self.unknown))
        for index, shapes in indexed[:1] if optimistic else indexed:
            if shapes:
                nearest = index.nearest(body)
                if nearest is None:
                    raise ValueError("obstacle distance could not be evaluated")
                distance = shapes[int(nearest)].distance(body)
                if not isfinite(distance):
                    raise ValueError("obstacle distance is not finite")
                gap = min(gap, distance)
        return gap
