"""Analytic synthetic floor layouts in metres."""

from dataclasses import dataclass
from math import pi

from preserve.interfaces import MotionQuery
from preserve.schemas import (
    EquipmentOperation,
    EquipmentSpec,
    MetricGrid,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    PoseSE2,
    SpatialWorldState,
    Trajectory,
    UncertaintyReport,
    WorldObstacle,
)
from preserve.schemas import PlanningTerminationReason as Reason
from preserve.schemas import ReachabilityVerdict as Verdict

Box = tuple[float, float, float, float]


def point(x: float, y: float) -> MetricPoint:
    return MetricPoint(x_m=x, y_m=y)


def pose(x: float, y: float, yaw: float = 0.0) -> PoseSE2:
    return PoseSE2(position=point(x, y), yaw_rad=yaw)


def rectangle(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(exterior=(point(x0, y0), point(x1, y0), point(x1, y1), point(x0, y1)))


def query(
    start: PoseSE2,
    goal: PoseSE2,
    *,
    size: tuple[int, int] = (16, 12),
    footprint: Box = (-0.4, -0.3, 0.4, 0.3),
    obstacles: tuple[Box, ...] = (),
    unknown_column: int | None = None,
    occupied_column: int | None = None,
) -> MotionQuery:
    width, height = size
    row = tuple(
        OccupancyState.OCCUPIED
        if col == occupied_column
        else OccupancyState.UNKNOWN
        if col == unknown_column
        else OccupancyState.FREE
        for col in range(width)
    )
    return MotionQuery(
        model_id="holonomic-se2-v1",
        operation=EquipmentOperation(
            operation_id="delivery",
            activity_id="build",
            equipment=EquipmentSpec(equipment_id="equipment", footprint=rectangle(*footprint)),
            frame_id="site",
            start=start,
            goal=goal,
        ),
        world=SpatialWorldState(
            world_id="synthetic-floor",
            version=1,
            occupancy=MetricGrid(
                frame_id="site",
                origin=point(0, 0),
                resolution_m=0.5,
                width_cells=width,
                height_cells=height,
                cells=(row,) * height,
            ),
            obstacles=tuple(
                WorldObstacle(obstacle_id=f"wall-{i}", footprint=rectangle(*bounds))
                for i, bounds in enumerate(obstacles)
            ),
            uncertainty=UncertaintyReport(
                assumptions=("Synthetic surveyed floor except marked occlusion.",),
                unknown_region_ids=("occlusion",) if unknown_column is not None else (),
            ),
            assumptions=("World remains static during the move.",),
        ),
    )


def trajectory(motion: MotionQuery, *intermediate: PoseSE2) -> Trajectory:
    return Trajectory(
        trajectory_id="independent-witness",
        frame_id=motion.operation.frame_id,
        poses=(motion.operation.start, *intermediate, motion.operation.goal),
    )


@dataclass(frozen=True)
class Scenario:
    name: str
    motion: MotionQuery
    verdict: Verdict
    reason: Reason
    timeout_s: float = 10.0


def scenarios() -> tuple[Scenario, ...]:
    feasible = Verdict.FEASIBLE_UNDER_MODEL, Reason.VERIFIED_PATH
    blocked = Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL, Reason.VERIFIED_OBSTRUCTION
    return (
        Scenario("wide straight", query(pose(1, 1), pose(7, 1), size=(16, 4)), *feasible),
        Scenario(
            "narrow workspace",
            query(pose(1, 0.25), pose(7, 0.25), size=(16, 1)),
            *blocked,
        ),
        Scenario(
            "narrow polygon corridor",
            query(
                pose(1, 1), pose(7, 1), size=(16, 4), obstacles=((2, 0, 6, 0.75), (2, 1.25, 6, 2))
            ),
            *blocked,
        ),
        Scenario(
            "L-shaped turn",
            query(
                pose(1.25, 1.0),
                pose(4.25, 5.0, pi / 2),
                size=(12, 12),
                footprint=(-0.9, -0.27, 0.9, 0.27),
                obstacles=((0, 1.75, 3.25, 6), (5.25, 0, 6, 6), (3.25, 2.25, 3.5, 6)),
            ),
            *feasible,
        ),
        Scenario(
            "alternative routes",
            query(pose(1, 3), pose(7, 3), obstacles=((3, 1.5, 5, 4.5),)),
            *feasible,
        ),
        Scenario(
            "only lower alternative",
            query(pose(1, 3), pose(7, 3), obstacles=((3, 1.5, 5, 4.5), (3, 4.5, 5, 6))),
            *feasible,
        ),
        Scenario(
            "fully blocked",
            query(pose(1, 3), pose(7, 3), occupied_column=4),
            *blocked,
        ),
        Scenario(
            "occluded corridor",
            query(pose(1, 1), pose(7, 1), size=(16, 4), unknown_column=8),
            Verdict.UNKNOWN,
            Reason.MISSING_EVIDENCE,
        ),
        Scenario(
            "invalid start",
            query(pose(0.1, 1), pose(7, 1)),
            Verdict.UNKNOWN,
            Reason.VERIFICATION_FAILED,
        ),
        Scenario(
            "invalid goal",
            query(pose(1, 1), pose(7.9, 1)),
            Verdict.UNKNOWN,
            Reason.VERIFICATION_FAILED,
        ),
        Scenario(
            "timeout",
            query(pose(1, 3), pose(7, 3), obstacles=((3, 1.5, 5, 4.5),)),
            Verdict.UNKNOWN,
            Reason.TIMEOUT,
            timeout_s=0.0,
        ),
    )


def rotation_collision() -> MotionQuery:
    return query(
        pose(3, 3),
        pose(3, 3, pi / 2),
        footprint=(-1.5, -0.2, 1.5, 0.2),
        obstacles=((3.8, 3.8, 4.0, 4.0),),
    )


def tunneling() -> MotionQuery:
    return query(
        pose(1, 3),
        pose(7, 3),
        footprint=(-0.1, -0.1, 0.1, 0.1),
        obstacles=((2.49, 2.7, 2.51, 3.3),),
    )
