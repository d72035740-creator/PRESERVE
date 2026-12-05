"""Deterministic synthetic construction schedule on a surveyed floor patch."""

from itertools import accumulate
from math import ceil

from preserve.schemas import (
    ConstructionActivity,
    EquipmentOperation,
    EquipmentSpec,
    GeometryEffect,
    GeometryTransformation,
    MetricGrid,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    PoseSE2,
    Schedule,
    ScheduledActivity,
)


def rectangle(x: float, y: float, length: float, width: float) -> Polygon2D:
    return Polygon2D(
        exterior=tuple(
            MetricPoint(x_m=u, y_m=v)
            for u, v in [(x, y), (x + length, y), (x + length, y + width), (x, y + width)]
        )
    )


def generate(grid: MetricGrid) -> dict:
    # Look for enough evidenced space to place a staging pallet and model a cart delivery.
    resolution = grid.resolution_m
    cols = ceil(1.5 / resolution)
    rows = ceil(0.9 / resolution)
    for row in range(grid.height_cells - rows + 1):
        for col in range(grid.width_cells - cols + 1):
            if all(
                cell == OccupancyState.FREE
                for band in grid.cells[row : row + rows]
                for cell in band[col : col + cols]
            ):
                x = grid.origin.x_m + col * resolution
                y = grid.origin.y_m + row * resolution
                return scenario_at(grid.frame_id, x, y)
    return {"kind": "synthetic_project_scenario", "status": "insufficient_observed_floor"}


def scenario_at(frame: str, x: float, y: float) -> dict:
    stage = GeometryTransformation(
        effect=GeometryEffect.ADD,
        frame_id=frame,
        obstacle_id="synthetic-pallet",
        footprint=rectangle(x + 0.45, y + 0.10, 0.6, 0.7),
    )
    clear = GeometryTransformation(
        effect=GeometryEffect.REMOVE, frame_id=frame, obstacle_id=stage.obstacle_id
    )
    definitions = [
        ("stage", "Stage a half pallet of conduit fittings", 600, ()),
        ("deliver", "Roll compact tool trolley into work area", 300, ("stage",)),
        ("clear", "Move the half pallet to off-site storage", 480, ("stage",)),
        ("install", "Install conduit supports", 2700, ("deliver", "clear")),
    ]
    effects = {"stage": (stage,), "clear": (clear,)}
    activities = tuple(
        ConstructionActivity(
            activity_id=key,
            name=name,
            duration_s=duration,
            predecessor_ids=predecessors,
            completion_effects=effects.get(key, ()),
            latest_finish_s=8 * 3600,
            reschedule_penalty_per_s=1 if key == "deliver" else 0,
        )
        for key, name, duration, predecessors in definitions
    )
    starts = accumulate((activity.duration_s for activity in activities[:-1]), initial=0)
    schedule = Schedule(
        schedule_id=f"{frame}-synthetic-staging",
        activities=tuple(
            ScheduledActivity(activity=activity, start_s=start)
            for activity, start in zip(activities, starts, strict=True)
        ),
    )
    operation = EquipmentOperation(
        operation_id="synthetic-trolley-delivery",
        activity_id="deliver",
        equipment=EquipmentSpec(
            equipment_id="synthetic-compact-tool-trolley",
            footprint=rectangle(-0.2, -0.175, 0.4, 0.35),
            height_m=0.85,
        ),
        frame_id=frame,
        start=PoseSE2(position=MetricPoint(x_m=x + 0.22, y_m=y + 0.45), yaw_rad=0),
        goal=PoseSE2(position=MetricPoint(x_m=x + 1.28, y_m=y + 0.45), yaw_rad=0),
    )
    return {
        "kind": "synthetic_project_scenario",
        "status": "generated",
        "schedule": schedule.model_dump(mode="json"),
        "operation": operation.model_dump(mode="json"),
    }
