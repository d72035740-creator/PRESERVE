"""Compact analytic challenge cases reserved from the PreserveBench-30 release."""

import argparse
import json
from dataclasses import replace
from math import pi
from pathlib import Path
from time import perf_counter

from benchmarks.preservebench30.run import compute_summary, evaluate_scenario
from benchmarks.preservebench30.scenarios import (
    FRAME_ID,
    BenchmarkScenario,
    _make_operation,
    _make_world,
    rect,
)
from preserve.active_perception import CounterfactualDVNBV
from preserve.optimization import Settings
from preserve.schemas import (
    ConstructionActivity,
    GeometryEffect,
    GeometryTransformation,
    OccupancyState,
    ReachabilityVerdict,
    Schedule,
    ScheduledActivity,
)

VERDICT = ReachabilityVerdict


def activity(
    key: str, start: int, change: GeometryTransformation | None = None
) -> ScheduledActivity:
    return ScheduledActivity(
        activity=ConstructionActivity(
            activity_id=key,
            name=key,
            duration_s=2,
            reschedule_penalty_per_s=1,
            completion_effects=(change,) if change is not None else (),
        ),
        start_s=start,
    )


def gate_change(index: int, *, remove: bool = False) -> GeometryTransformation:
    y = 0.5 + 2 * index
    return GeometryTransformation(
        effect=GeometryEffect.REMOVE if remove else GeometryEffect.ADD,
        frame_id=FRAME_ID,
        obstacle_id=f"gate-{index}",
        footprint=None if remove else rect(4.0, y, 4.5, y + 1.5),
    )


def collective(order: int) -> BenchmarkScenario:
    name = f"offset-gates-order-{order}"
    # Vertical separator with staggered blocker slabs. Each 1.5 m aperture has a
    # straight positive-clearance route from the two open side chambers.
    fixed_walls = [(f"pier-{i}", 3.75, 2.0 * i, 4.75, 2.0 * i + 0.5) for i in range(order + 1)]
    world = _make_world(name, 9.0, 2.0 * order + 0.5, tuple(fixed_walls))
    gates = tuple(activity(f"install-{i}", 0, gate_change(i)) for i in range(order))
    delivery = activity("delivery", 5)
    op = _make_operation(f"op-{name}", 0.64, 0.42, (1.25, 1.25, 0.0), (7.75, 1.25, 0.0))
    ids = tuple(entry.activity.activity_id for entry in gates)
    return BenchmarkScenario(
        name,
        "collective_blocking",
        "A transverse crosscut exists exactly when every aperture is blocked.",
        world,
        op,
        VERDICT.CERTIFIED_INFEASIBLE_UNDER_MODEL,
        Schedule(schedule_id=name, activities=(*gates, delivery)),
        settings=Settings(horizon_s=12, fixed_activity_ids=(*ids[1:], "delivery")),
        max_order=order,
        expected_cut_sets=(ids,),
        expected_repair_valid=True,
    )


def reopening() -> BenchmarkScenario:
    case = collective(1)
    assert case.schedule is not None
    reopening_at = activity("remove-gate", 8, gate_change(0, remove=True))
    # Fixed installation finishes at 2. Removal must complete in [3, 5].
    late_restore = activity("restore-gate", 10, gate_change(0))
    return replace(
        case,
        scenario_id="temporary-gate-reopening",
        category="schedule_repair",
        description="An installed gate must be removed before transport and restored afterward.",
        schedule=Schedule(
            schedule_id="reopening",
            activities=(*case.schedule.activities, reopening_at, late_restore),
        ),
        settings=Settings(
            horizon_s=12, fixed_activity_ids=("install-0", "delivery", "restore-gate")
        ),
    )


def rotation_cases() -> tuple[BenchmarkScenario, BenchmarkScenario]:
    tight = _make_world(
        "diagonal-gates-closed",
        9.5,
        7.5,
        (
            ("west", 0.0, 0.0, 1.0, 7.5),
            ("north", 0.0, 5.0, 9.5, 7.5),
            ("inside", 2.05, 0.0, 9.5, 3.95),
        ),
    )
    closed_op = _make_operation("tight-turn", 2.2, 0.9, (1.525, 1.6, pi / 2), (5.25, 4.475, 0.0))
    pocket = _make_world(
        "pre-turn-pocket",
        6.0,
        5.5,
        (("lower", 2.5, 0.0, 6.0, 2.0), ("upper", 2.5, 3.0, 6.0, 5.5)),
    )
    open_op = _make_operation("pocket-turn", 1.4, 0.5, (1.25, 2.5, pi / 2), (5.25, 2.5, 0.0))
    return (
        BenchmarkScenario(
            tight.world_id,
            "swept_collision",
            "Both diagonal yaw sectors are sealed by footprint projection and known walls.",
            tight,
            closed_op,
            VERDICT.CERTIFIED_INFEASIBLE_UNDER_MODEL,
        ),
        BenchmarkScenario(
            pocket.world_id,
            "narrow_corridor_rotation",
            "Rotate within radius sqrt(0.7² + 0.25²) in the left pocket, then translate.",
            pocket,
            open_op,
            VERDICT.FEASIBLE_UNDER_MODEL,
        ),
    )


def partial_observation() -> BenchmarkScenario:
    world = _make_world(
        "uncertain-single-aperture",
        8.0,
        4.0,
        (("south", 3.5, 0.0, 4.0, 1.5), ("north", 3.5, 2.0, 4.0, 4.0)),
        unknown_rects=((3.5, 1.5, 4.0, 2.0),),
    )
    op = _make_operation("aperture-cart", 0.30, 0.24, (1.25, 1.75, 0.0), (6.25, 1.75, 0.0))
    return BenchmarkScenario(
        world.world_id,
        "unknown_occluded",
        "The single unknown cell either opens a straight witness or closes the crosscut.",
        world,
        op,
        VERDICT.UNKNOWN,
    )


def measure_observation(case: BenchmarkScenario, unobserved_verdict: str) -> dict:
    schedule = Schedule(schedule_id="observation-trial", activities=(activity("delivery", 1),))
    started = perf_counter()
    ranker = CounterfactualDVNBV()
    before = ranker.analyze(case.world, schedule, (case.operation,))
    states = {}
    for state, expected in (
        (OccupancyState.FREE, VERDICT.FEASIBLE_UNDER_MODEL),
        (OccupancyState.OCCUPIED, VERDICT.CERTIFIED_INFEASIBLE_UNDER_MODEL),
    ):
        # Simulate a perfect reading only of the nominated cell, leaving all other cells intact.
        top = before.ranked_requests[0] if before.ranked_requests else None
        observed = (
            set(next(c.cells for c in before.clusters if c.cluster_id == top.target_cluster_id))
            if top is not None and top.full_cluster_visibility
            else set()
        )
        cells = tuple(
            tuple(state if (r, c) in observed else value for c, value in enumerate(row))
            for r, row in enumerate(case.world.occupancy.cells)
        )
        world = case.world.model_copy(
            update={
                "version": 2,
                "occupancy": case.world.occupancy.model_copy(update={"cells": cells}),
            }
        )
        result = evaluate_scenario(replace(case, world=world, expected_verdict=expected))
        states[state.value] = result["motion"]["production"]
    return {
        "runtime_s": perf_counter() - started,
        "views_requested": len(before.ranked_requests),
        "top_view": before.ranked_requests[0].model_dump(mode="json")
        if before.ranked_requests
        else None,
        "assumptions": before.decision_model_assumptions,
        "states": states,
        "unobserved_verdict": unobserved_verdict,
        "correct_without_observation": sum(
            row["expected_verdict"] == unobserved_verdict for row in states.values()
        ),
        "correct_after_observation": sum(row["verdict_correct"] for row in states.values()),
        "labeled_outcomes": len(states),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    partial = partial_observation()
    records = [
        evaluate_scenario(case)
        for case in (collective(3), collective(4), reopening(), *rotation_cases(), partial)
    ]
    # Enumerate the sole movable activity. Installation may complete at/after the
    # end of delivery (7). Reopening must finish after installation (2) and by 5.
    oracle = {
        "offset-gates-order-3": min(max(0, s + 2 - 7) + s for s in range(10 + 1) if s + 2 >= 7),
        "offset-gates-order-4": min(max(0, s + 2 - 7) + s for s in range(10 + 1) if s + 2 >= 7),
        "temporary-gate-reopening": min(abs(s - 8) for s in range(10 + 1) if 2 < s + 2 <= 5),
    }
    for record in records:
        if record["scenario_id"] in oracle:
            cost = oracle[record["scenario_id"]]
            record["oracle_repair_objective"] = cost
            repair = record["repair"]["production_repair"]
            record["repair_objective_matches"] = repair["weighted_objective"] == cost
            starts = repair["starts_s"]
            if starts is None:
                record["oracle_repair_valid"] = False
            elif record["scenario_id"] == "temporary-gate-reopening":
                record["oracle_repair_valid"] = (
                    starts["install-0"] + 2 < starts["remove-gate"] + 2 <= starts["delivery"]
                    and starts["restore-gate"] + 2 >= starts["delivery"] + 2
                )
            else:
                record["oracle_repair_valid"] = starts["install-0"] + 2 >= starts["delivery"] + 2
    observation = measure_observation(partial, records[-1]["motion"]["production"]["verdict"])
    payload = {
        "benchmark": "PRESERVE scientific verification",
        "runtime_s": perf_counter() - started,
        "summary": compute_summary(records),
        "scenarios": records,
        "active_perception": observation,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
