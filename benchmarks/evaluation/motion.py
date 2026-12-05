"""Production planning and scheduling measured on reference-derived grids."""

import json
from dataclasses import asdict
from math import floor, hypot, pi
from time import perf_counter

from ortools.sat.python import cp_model

from examples.two_corridor_integration import fixture, rectangle
from preserve.interfaces import MotionQuery
from preserve.optimization import CpSatScheduleOptimizer, ReplayScheduleVerifier, Resource, Settings
from preserve.optimization.model import SchedulingModel
from preserve.planning import LatticeMotionPlanner, PlanarModel, SweptMotionVerifier
from preserve.schemas import (
    EquipmentOperation,
    MetricPoint,
    OccupancyState,
    Schedule,
    SpatialWorldState,
)
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator

from .perception import read_json

TIMEOUT_S = 3.0


def replace_body(operation, length, width):
    return operation.model_copy(
        update={
            "equipment": operation.equipment.model_copy(
                update={
                    "footprint": rectangle(-length / 2, -width / 2, length / 2, width / 2),
                }
            ),
        }
    )


def motion_cases(operation, grid):
    small = replace_body(operation, 0.4, 0.35)
    large = replace_body(operation, 0.9, 0.65)
    turn = small.model_copy(update={"goal": small.goal.model_copy(update={"yaw_rad": pi / 2})})
    cases = {"cart": small, "wide": large, "cart-quarter-turn": turn}
    candidates = []
    start_x, start_y = small.start.position.x_m, small.start.position.y_m
    step = grid.resolution_m
    x0, y0 = grid.origin.x_m, grid.origin.y_m
    for row, band in enumerate(grid.cells):
        for col, state in enumerate(band):
            if state is not OccupancyState.UNKNOWN:
                continue
            x, y = x0 + (col + 0.5) * step, y0 + (row + 0.5) * step
            distance = hypot(x - start_x, y - start_y)
            if not 0.35 <= distance <= 1.5:
                continue
            # Choose a probe whose entire axis-aligned swept bounding box has no
            # known obstacle. Unknown cells are deliberately admissible for selection.
            lo_col = floor((min(start_x, x) - 0.201 - x0) / step)
            hi_col = floor((max(start_x, x) + 0.201 - x0) / step)
            lo_row = floor((min(start_y, y) - 0.176 - y0) / step)
            hi_row = floor((max(start_y, y) + 0.176 - y0) / step)
            if not (
                0 <= lo_col <= hi_col < grid.width_cells
                and 0 <= lo_row <= hi_row < grid.height_cells
            ):
                continue
            if any(
                OccupancyState.OCCUPIED in line[lo_col : hi_col + 1]
                for line in grid.cells[lo_row : hi_row + 1]
            ):
                continue
            candidates.append((distance, x, y))
    if candidates:
        _, x, y = min(candidates)
        goal = small.goal.model_copy(update={"position": MetricPoint(x_m=x, y_m=y)})
        cases["cart-unknown-goal"] = small.model_copy(update={"goal": goal})
    return cases


def assess(world, operation, case, track):
    model = PlanarModel(
        model_id=f"evaluation-{track}",
        allow_rotation=track
        not in {
            "rotation-disabled",
            "point-proxy",
        },
    )
    input_world = world
    requested = operation
    if track == "point-proxy":
        requested = replace_body(operation, 1e-4, 1e-4).model_copy(
            update={
                "start": operation.start.model_copy(update={"yaw_rad": 0.0}),
                "goal": operation.goal.model_copy(update={"yaw_rad": 0.0}),
            }
        )
    if track == "unknown-as-free":
        grid = world.occupancy
        input_world = world.model_copy(
            update={
                "occupancy": grid.model_copy(
                    update={
                        "cells": tuple(
                            tuple(
                                OccupancyState.FREE if cell is OccupancyState.UNKNOWN else cell
                                for cell in row
                            )
                            for row in grid.cells
                        )
                    }
                ),
                "assumptions": (*world.assumptions, "Ablation treats unknown cells as free."),
            }
        )
    query = MotionQuery(world=input_world, operation=requested, model_id=model.model_id)
    started = perf_counter()
    assessment = LatticeMotionPlanner(model=model, cache_capacity=0).assess_detailed(
        query, timeout_s=TIMEOUT_S
    )
    elapsed = perf_counter() - started
    result = assessment.result
    audited, audit_elapsed, reason = None, None, None
    if result.trajectory is not None:
        audit_model = PlanarModel(model_id="evaluation-audit")
        audit_query = MotionQuery(world=world, operation=operation, model_id=audit_model.model_id)
        start_audit = perf_counter()
        verify = SweptMotionVerifier(model=audit_model).verify(audit_query, result.trajectory)
        audited, reason = verify.swept_motion_verified, verify.explanation
        audit_elapsed = perf_counter() - start_audit
    return {
        "case": case,
        "track": track,
        "verdict": result.verdict.value,
        "reason": result.reason.value,
        "runtime_s": elapsed,
        "audit_runtime_s": audit_elapsed,
        "full_body_audit": audited,
        "audit_explanation": reason,
        "poses": [p.model_dump(mode="json") for p in result.trajectory.poses]
        if result.trajectory is not None
        else [],
        "equipment_exterior_m": [
            [point.x_m, point.y_m] for point in operation.equipment.footprint.exterior
        ],
        "start": operation.start.model_dump(mode="json"),
        "goal": operation.goal.model_dump(mode="json"),
        "expanded": sum(s.expanded for s in (assessment.conservative, assessment.optimistic) if s),
    }


def schedule_case(world, schedule, operation, *, synthetic_control=False):
    started = perf_counter()
    planner = LatticeMotionPlanner(cache_capacity=0)
    discovery = BlockingSetDiscovery(planner, model_id=PlanarModel().model_id)
    debt = {}
    full = None
    for order in (1, 2):
        before = perf_counter()
        full = discovery.analyze(world, schedule, (operation,), max_order=order, timeout_s=12.0)
        measured = full.operations[0]
        debt[str(order)] = {
            "runtime_s": perf_counter() - before,
            "status": measured.status,
            "scheduled_world_version": measured.scheduled.snapshot.world.version
            if measured.scheduled.snapshot
            else None,
            "baseline": measured.baseline.result.verdict.value
            if measured.baseline.result
            else None,
            "scheduled": measured.scheduled.result.verdict.value
            if measured.scheduled.result
            else None,
            "scheduled_reason": (
                measured.scheduled.result.reason.value if measured.scheduled.result else None
            ),
            "unresolved": [
                item.model_dump(mode="json") for item in full.assessment.unresolved_cases
            ],
            "budget_exhausted": full.budget_exhausted,
            "candidate_visits": full.candidate_visits,
            "planner_calls": full.planner_calls,
            "cuts": [list(cut.activity_ids) for cut in full.assessment.cut_sets],
        }
    activities = tuple(entry.activity.activity_id for entry in schedule.activities)
    horizon = 40 if synthetic_control else 7200
    settings = Settings(
        horizon_s=horizon,
        fixed_activity_ids=("wall-A", "delivery") if synthetic_control else ("stage",),
        resources=(Resource(capacity=1, demands=dict.fromkeys(activities, 1)),),
    )
    simulator = TemporalSimulator()
    verifier = ReplayScheduleVerifier(
        simulator,
        LatticeMotionPlanner(cache_capacity=0),
        SweptMotionVerifier(),
        model_id=PlanarModel().model_id,
        operation_timeout_s=4.0,
    )
    csp = SchedulingModel(schedule, (operation,), (), settings)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = 5.0
    before = perf_counter()
    status = solver.solve(csp.model)
    comparison = {"solver_status": solver.status_name(status), "runtime_s": perf_counter() - before}
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        candidate, _, objective = csp.result(solver, "scheduling-only-baseline")
        audit = verifier.revalidate(world, candidate, (operation,))
        comparison.update(
            {
                "objective": asdict(objective),
                "starts": {
                    item.activity.activity_id: item.start_s for item in candidate.activities
                },
                "audit": audit.results[0].verdict.value,
                "audit_reason": audit.results[0].reason.value,
            }
        )
    run = CpSatScheduleOptimizer(verifier, settings).repair_with_trace(
        world, schedule, (operation,), full.assessment, (), timeout_s=12.0
    )
    plan = run.outcome.plan
    return {
        "debt": debt,
        "no_reachability_constraints": comparison,
        "revalidation_disabled": {
            "counterfactual": "same scheduling-only candidate accepted on CP-SAT status alone",
            "status_without_gate": comparison["solver_status"],
            "independent_audit": comparison.get("audit"),
        },
        "repair": {
            "status": run.outcome.status.value,
            "detail": run.outcome.detail,
            "iterations": len(run.iterations),
            "solver_s": run.solver_elapsed_s,
            "verification_s": sum(step.verification_s for step in run.iterations),
            "runtime_s": run.elapsed_s,
            "optimality": run.physical_optimality.value,
            "revalidation": plan.revalidation.results[0].verdict.value if plan else None,
            "starts": {
                entry.activity.activity_id: entry.start_s for entry in plan.candidate.activities
            }
            if plan
            else None,
        },
        "runtime_s": perf_counter() - started,
    }


def evaluate_reference(root):
    world = SpatialWorldState.model_validate_json((root / "evaluator/world.json").read_text())
    project = read_json(root / "project/scenario.json")
    if project["status"] != "generated":
        return world, [], {"status": project["status"]}
    operation = EquipmentOperation.model_validate_json(json.dumps(project["operation"]))
    schedule = Schedule.model_validate_json(json.dumps(project["schedule"]))
    records = [
        assess(world, case_operation, case, track)
        for case, case_operation in motion_cases(operation, world.occupancy).items()
        for track in ("production-se2", "point-proxy", "unknown-as-free", "rotation-disabled")
    ]
    result = schedule_case(world, schedule, operation)
    # Controlled failure: the same staged pallet occupies the required goal pose.
    entries = []
    for entry in schedule.activities:
        if entry.activity.activity_id == "stage":
            effect = entry.activity.completion_effects[0]
            x, y = operation.goal.position.x_m, operation.goal.position.y_m
            shifted = effect.model_copy(
                update={"footprint": rectangle(x - 0.3, y - 0.35, x + 0.3, y + 0.35)}
            )
            activity = entry.activity.model_copy(update={"completion_effects": (shifted,)})
            entry = entry.model_copy(update={"activity": activity})
        entries.append(entry)
    adverse = Schedule(
        schedule_id=f"{schedule.schedule_id}-blocked-goal", activities=tuple(entries)
    )
    result["adverse_pallet_at_goal"] = schedule_case(world, adverse, operation)
    return world, records, result


def synthetic():
    world, schedule, operation = fixture()
    return schedule_case(world, schedule, operation, synthetic_control=True)
