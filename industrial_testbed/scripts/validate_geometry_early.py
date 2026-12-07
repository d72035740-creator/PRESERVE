"""Early geometric, planning, cut-set, and CP-SAT schedule validation against PRESERVE."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from industrial_testbed.scripts.scene_spec import (
    GRID_HEIGHT_CELLS,
    GRID_RESOLUTION_M,
    GRID_WIDTH_CELLS,
    SWITCHGEAR_GOAL,
    SWITCHGEAR_LENGTH_M,
    SWITCHGEAR_START,
    SWITCHGEAR_WIDTH_M,
    build_scenarios,
    build_static_objects,
    wall_a_object,
    wall_b_object,
)
from preserve.interfaces import MotionQuery
from preserve.optimization import (
    Blocker,
    BlockingRule,
    CpSatScheduleOptimizer,
    ReplayScheduleVerifier,
    Resource,
    Settings,
)
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import (
    ConstructionActivity,
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    MetricGrid,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    PoseSE2,
    Schedule,
    ScheduledActivity,
    SpatialWorldState,
    UncertaintyReport,
    WorldObstacle,
)
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator

FRAME = "site"
MODEL_ID = "holonomic-se2-v1"


def poly(points: tuple[tuple[float, float], ...]) -> Polygon2D:
    return Polygon2D(exterior=tuple(MetricPoint(x_m=x, y_m=y) for x, y in points))


def build_operation() -> EquipmentOperation:
    hx = SWITCHGEAR_LENGTH_M / 2.0
    hy = SWITCHGEAR_WIDTH_M / 2.0
    return EquipmentOperation(
        operation_id="op_deliver_ofci_switchgear_sub108",
        activity_id="act_deliver_switchgear",
        equipment=EquipmentSpec(
            equipment_id="ofci_switchgear_sub108",
            footprint=poly(((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))),
            height_m=2.2,
        ),
        frame_id=FRAME,
        start=PoseSE2(
            position=MetricPoint(x_m=SWITCHGEAR_START[0], y_m=SWITCHGEAR_START[1]),
            yaw_rad=SWITCHGEAR_START[2],
        ),
        goal=PoseSE2(
            position=MetricPoint(x_m=SWITCHGEAR_GOAL[0], y_m=SWITCHGEAR_GOAL[1]),
            yaw_rad=SWITCHGEAR_GOAL[2],
        ),
    )


def build_base_world() -> SpatialWorldState:
    obstacles = tuple(
        WorldObstacle(obstacle_id=obj.object_id, footprint=poly(obj.footprint_polygon_m))
        for obj in build_static_objects()
        if obj.is_obstacle
    )
    return SpatialWorldState(
        world_id="hyperscale-dc-base",
        version=1,
        occupancy=MetricGrid(
            frame_id=FRAME,
            origin=MetricPoint(x_m=0.0, y_m=0.0),
            resolution_m=GRID_RESOLUTION_M,
            width_cells=GRID_WIDTH_CELLS,
            height_cells=GRID_HEIGHT_CELLS,
            cells=((OccupancyState.FREE,) * GRID_WIDTH_CELLS,) * GRID_HEIGHT_CELLS,
        ),
        obstacles=obstacles,
        evidence=(
            EvidenceReference(
                evidence_id="ref-hyperscale-dc-static",
                source_uri="urn:preserve:industrial_testbed:static_geometry",
                description="24m x 16m hyperscale data center electrical infrastructure layout",
            ),
        ),
        uncertainty=UncertaintyReport(assumptions=("Exact 2D planar model of 3D testbed.",)),
    )


def run_early_validation() -> dict[str, Any]:
    planner = LatticeMotionPlanner()
    operation = build_operation()
    base_world = build_base_world()
    wall_a = wall_a_object()
    wall_b = wall_b_object()

    scenario_results: dict[str, Any] = {}
    for sc in build_scenarios():
        if sc.scene_id == "scene_05_occluded_observation":
            # In Scene 05, Corridor B (x in [8.0, 15.5], y in [1.25, 5.25]) is UNKNOWN
            cells = [list(row) for row in base_world.occupancy.cells]
            for r in range(GRID_HEIGHT_CELLS):
                y_c = (r + 0.5) * GRID_RESOLUTION_M
                for c in range(GRID_WIDTH_CELLS):
                    x_c = (c + 0.5) * GRID_RESOLUTION_M
                    if 8.0 <= x_c <= 15.5 and 1.25 <= y_c <= 5.25:
                        cells[r][c] = OccupancyState.UNKNOWN
            obs_list = [o for o in base_world.obstacles]
            obs_list.append(
                WorldObstacle(obstacle_id="wall_a", footprint=poly(wall_a.footprint_polygon_m))
            )
            world = base_world.model_copy(
                update={
                    "world_id": sc.scene_id,
                    "obstacles": tuple(obs_list),
                    "occupancy": base_world.occupancy.model_copy(
                        update={"cells": tuple(tuple(r) for r in cells)}
                    ),
                }
            )
        else:
            obs_list = list(base_world.obstacles)
            if sc.wall_a_installed:
                obs_list.append(
                    WorldObstacle(obstacle_id="wall_a", footprint=poly(wall_a.footprint_polygon_m))
                )
            if sc.wall_b_installed:
                obs_list.append(
                    WorldObstacle(obstacle_id="wall_b", footprint=poly(wall_b.footprint_polygon_m))
                )
            world = base_world.model_copy(
                update={"world_id": sc.scene_id, "obstacles": tuple(obs_list)}
            )

        res = planner.assess(
            MotionQuery(world=world, operation=operation, model_id=MODEL_ID), timeout_s=5
        )
        assert res.verdict.value == sc.expected_outcome, (
            f"{sc.scene_id}: expected {sc.expected_outcome}, got {res.verdict.value} ({res.reason})"
        )
        scenario_results[sc.scene_id] = {
            "verdict": res.verdict.value,
            "reason": res.reason.value,
            "waypoint_count": len(res.trajectory.poses) if res.trajectory else 0,
            "min_clearance_m": res.verification.minimum_clearance_m if res.verification else None,
        }

    # Test schedule blocking cut-set discovery + CP-SAT repair + independent replay verification
    ctx_path = Path(__file__).resolve().parents[1] / "project_context" / "project_context.json"
    ctx = json.loads(ctx_path.read_text(encoding="utf-8"))
    wall_map = {"wall_a": wall_a, "wall_b": wall_b}
    activities = []
    for act in ctx["baseline_schedule"]["activities"]:
        effects = ()
        if act["obstacle_id"]:
            w = wall_map[act["obstacle_id"]]
            effects = (
                GeometryTransformation(
                    effect=GeometryEffect.ADD,
                    frame_id=FRAME,
                    obstacle_id=w.object_id,
                    footprint=poly(w.footprint_polygon_m),
                ),
            )
        activities.append(
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id=act["activity_id"],
                    name=act["name"],
                    duration_s=act["duration_s"],
                    earliest_start_s=act["earliest_start_s"],
                    latest_finish_s=act["latest_finish_s"],
                    completion_effects=effects,
                    reschedule_penalty_per_s=act["reschedule_penalty_per_s"],
                ),
                start_s=act["start_s"],
            )
        )
    schedule = Schedule(
        schedule_id=ctx["baseline_schedule"]["schedule_id"], activities=tuple(activities)
    )

    simulator = TemporalSimulator()
    swept = SweptMotionVerifier()
    replay = ReplayScheduleVerifier(simulator, planner, swept, model_id=MODEL_ID)
    debt = BlockingSetDiscovery(planner, model_id=MODEL_ID).discover(
        base_world, schedule, (operation,), max_order=2, timeout_s=20
    )
    assert len(debt.cut_sets) == 1
    cut_set = debt.cut_sets[0]
    assert set(cut_set.activity_ids) == {"act_wall_a", "act_wall_b"}

    rule = BlockingRule(
        initial_world_version=base_world.version,
        cut=cut_set,
        blockers=tuple(Blocker(activity_id=aid) for aid in cut_set.activity_ids),
    )
    optimizer = CpSatScheduleOptimizer(
        replay,
        Settings(
            horizon_s=700_000,
            fixed_activity_ids=("act_wall_a", operation.activity_id),
            resources=(
                Resource(
                    capacity=1,
                    demands={"act_wall_a": 1, "act_wall_b": 1, "act_deliver_switchgear": 1},
                ),
            ),
        ),
        (rule,),
    )
    run = optimizer.repair_with_trace(base_world, schedule, (operation,), debt, (), timeout_s=20)
    plan = run.outcome.plan
    assert plan is not None
    reval = replay.revalidate(base_world, plan.candidate, (operation,))
    all_ok = all(r.verdict.value == "FEASIBLE_UNDER_MODEL" for r in reval.results)
    assert all_ok

    return {
        "scenarios": scenario_results,
        "cut_set": list(cut_set.activity_ids),
        "repaired_schedule": [
            {"activity_id": e.activity.activity_id, "start_s": e.start_s, "finish_s": e.finish_s}
            for e in plan.candidate.activities
        ],
        "revalidated": all_ok,
    }


if __name__ == "__main__":
    summary = run_early_validation()
    print(json.dumps(summary, indent=2))
