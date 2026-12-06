"""CLI and evaluation runner for PreserveBench-30."""

import argparse
import csv
import json
import platform
from importlib.metadata import version
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any

from ortools.sat.python import cp_model

from preserve.interfaces import MotionQuery, RepairStatus
from preserve.optimization import CpSatScheduleOptimizer, ReplayScheduleVerifier
from preserve.optimization.model import SchedulingModel
from preserve.planning import LatticeMotionPlanner, PlanarModel, SweptMotionVerifier
from preserve.schemas import (
    EquipmentOperation,
    OccupancyState,
    ReachabilityVerdict,
    SpatialWorldState,
)
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator

from .scenarios import BenchmarkScenario, build_scenarios

PLANNING_TIMEOUT_S = 3.0
DISCOVERY_TIMEOUT_S = 10.0
REPAIR_TIMEOUT_S = 12.0


def _replace_body(
    operation: EquipmentOperation, length_m: float, width_m: float
) -> EquipmentOperation:
    from .scenarios import rect

    return operation.model_copy(
        update={
            "equipment": operation.equipment.model_copy(
                update={"footprint": rect(-length_m / 2, -width_m / 2, length_m / 2, width_m / 2)}
            )
        }
    )


def _motion_world(scenario: BenchmarkScenario) -> SpatialWorldState:
    if scenario.schedule is None:
        return scenario.world
    return TemporalSimulator().before_operation(
        scenario.world, scenario.schedule, scenario.operation
    )


def _run_motion_track(
    world: SpatialWorldState,
    operation: EquipmentOperation,
    expected_verdict: ReachabilityVerdict,
    track: str,
) -> dict[str, Any]:
    allow_rotation = track not in {"no_rotation", "point_proxy"}
    model = PlanarModel(model_id=f"preservebench30-{track}", allow_rotation=allow_rotation)
    input_world = world
    requested = operation

    if track == "point_proxy":
        requested = _replace_body(operation, 1e-4, 1e-4).model_copy(
            update={
                "start": operation.start.model_copy(update={"yaw_rad": 0.0}),
                "goal": operation.goal.model_copy(update={"yaw_rad": 0.0}),
            }
        )
    elif track == "unknown_as_free":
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
                "assumptions": (*world.assumptions, "Baseline treats UNKNOWN cells as FREE."),
            }
        )

    query = MotionQuery(world=input_world, operation=requested, model_id=model.model_id)
    planner = LatticeMotionPlanner(model=model, cache_capacity=0)
    started = perf_counter()
    assessment = planner.assess_detailed(query, timeout_s=PLANNING_TIMEOUT_S)
    elapsed_s = perf_counter() - started
    result = assessment.result

    audit_passed: bool | None = None
    audit_elapsed_s: float | None = None
    audit_explanation: str | None = None
    if result.trajectory is not None:
        audit_model = PlanarModel(model_id="preservebench30-audit", allow_rotation=True)
        audit_query = MotionQuery(world=world, operation=operation, model_id=audit_model.model_id)
        audit_start = perf_counter()
        verify = SweptMotionVerifier(model=audit_model).verify(audit_query, result.trajectory)
        audit_elapsed_s = perf_counter() - audit_start
        audit_passed = verify.swept_motion_verified
        audit_explanation = verify.explanation

    claimed_feasible = result.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL
    false_feasible = claimed_feasible and (
        audit_passed is False or expected_verdict is not ReachabilityVerdict.FEASIBLE_UNDER_MODEL
    )
    verdict_correct = result.verdict is expected_verdict

    return {
        "track": track,
        "verdict": result.verdict.value,
        "reason": result.reason.value,
        "expected_verdict": expected_verdict.value,
        "verdict_correct": verdict_correct,
        "audit_passed": audit_passed,
        "audit_explanation": audit_explanation,
        "false_feasible": false_feasible,
        "runtime_s": elapsed_s,
        "audit_runtime_s": audit_elapsed_s,
    }


def _run_discovery(
    scenario: BenchmarkScenario,
    *,
    max_order: int,
    track: str,
) -> dict[str, Any]:
    assert scenario.schedule is not None
    planner = LatticeMotionPlanner(cache_capacity=0)
    discovery = BlockingSetDiscovery(planner, model_id=PlanarModel().model_id)
    started = perf_counter()
    report = discovery.analyze(
        scenario.world,
        scenario.schedule,
        (scenario.operation,),
        max_order=max_order,
        timeout_s=DISCOVERY_TIMEOUT_S,
    )
    elapsed_s = perf_counter() - started
    discovered_cuts = {frozenset(cut.activity_ids) for cut in report.assessment.cut_sets}
    expected_cuts = [frozenset(cut) for cut in scenario.expected_cut_sets]
    matched = sum(1 for cut in expected_cuts if cut in discovered_cuts)
    recall = matched / len(expected_cuts) if expected_cuts else None
    return {
        "track": track,
        "max_order": max_order,
        "discovered_cuts": [sorted(cut.activity_ids) for cut in report.assessment.cut_sets],
        "expected_cuts": [sorted(cut) for cut in scenario.expected_cut_sets],
        "matched_cuts": matched,
        "total_expected_cuts": len(expected_cuts),
        "total_discovered_cuts": len(discovered_cuts),
        "cut_set_recall": recall,
        "planner_calls": report.planner_calls,
        "budget_exhausted": report.budget_exhausted,
        "runtime_s": elapsed_s,
        "assessment": report.assessment,
    }


def _run_schedule_repair(
    scenario: BenchmarkScenario,
    access_debt: Any,
) -> dict[str, Any]:
    assert scenario.schedule is not None and scenario.settings is not None
    simulator = TemporalSimulator()
    planner = LatticeMotionPlanner(cache_capacity=0)
    verifier = ReplayScheduleVerifier(
        simulator,
        planner,
        SweptMotionVerifier(),
        model_id=PlanarModel().model_id,
        operation_timeout_s=4.0,
    )

    # 1. Production CP-SAT + Independent Replay Verification
    optimizer = CpSatScheduleOptimizer(verifier, scenario.settings)
    repair_run = optimizer.repair_with_trace(
        scenario.world,
        scenario.schedule,
        (scenario.operation,),
        access_debt,
        scenario.mitigations,
        timeout_s=REPAIR_TIMEOUT_S,
    )
    plan = repair_run.outcome.plan
    prod_reval = plan.revalidation.results[0].verdict if plan else None
    prod_valid = (
        repair_run.outcome.status is RepairStatus.VERIFIED_REPAIR
        and prod_reval is ReachabilityVerdict.FEASIBLE_UNDER_MODEL
    )
    prod_false_feasible = (
        repair_run.outcome.status is RepairStatus.VERIFIED_REPAIR
        and prod_reval is not ReachabilityVerdict.FEASIBLE_UNDER_MODEL
    )

    # 2. Scheduling-only baseline (CP-SAT without physical cuts or revalidation gate)
    csp = SchedulingModel(
        scenario.schedule,
        (scenario.operation,),
        scenario.mitigations,
        scenario.settings,
    )
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = 5.0
    before = perf_counter()
    status = solver.solve(csp.model)
    sched_only_solve_s = perf_counter() - before
    solver_status = solver.status_name(status)
    sched_claimed_feasible = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    sched_audit_verdict: str | None = None
    sched_valid = False
    sched_false_feasible = False
    sched_objective = None
    if sched_claimed_feasible:
        candidate, _, sched_objective = csp.result(solver, "scheduling-only-baseline")
        audit = verifier.revalidate(scenario.world, candidate, (scenario.operation,))
        audit_verdict = audit.results[0].verdict
        sched_audit_verdict = audit_verdict.value
        sched_valid = audit_verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL
        sched_false_feasible = not sched_valid

    objective = next((i.objective for i in reversed(repair_run.iterations) if i.objective), None)
    return {
        "production_repair": {
            "status": repair_run.outcome.status.value,
            "revalidation_verdict": prod_reval.value if prod_reval else None,
            "repair_valid": prod_valid,
            "false_feasible": prod_false_feasible,
            "iterations": len(repair_run.iterations),
            "weighted_objective": objective.weighted_total if plan and objective else None,
            "physical_optimality": repair_run.physical_optimality.value,
            "starts_s": {
                entry.activity.activity_id: entry.start_s for entry in plan.candidate.activities
            }
            if plan
            else None,
            "runtime_s": repair_run.elapsed_s,
        },
        "scheduling_only": {
            "solver_status": solver_status,
            "claimed_feasible": sched_claimed_feasible,
            "revalidation_verdict": sched_audit_verdict,
            "repair_valid": sched_valid,
            "false_feasible": sched_false_feasible,
            "runtime_s": sched_only_solve_s,
            "weighted_objective": sched_objective.weighted_total if sched_objective else None,
        },
    }


def evaluate_scenario(scenario: BenchmarkScenario) -> dict[str, Any]:
    """Evaluate production PRESERVE and all applicable baselines on one scenario."""
    motion_world = _motion_world(scenario)
    motion_tracks = {}
    for track in ("production", "point_proxy", "unknown_as_free", "no_rotation"):
        motion_tracks[track] = _run_motion_track(
            motion_world, scenario.operation, scenario.expected_verdict, track
        )

    record: dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "category": scenario.category,
        "description": scenario.description,
        "expected_verdict": scenario.expected_verdict.value,
        "targeted_baselines": list(scenario.targeted_baselines),
        "motion": motion_tracks,
    }

    if scenario.schedule is not None:
        prod_disc = _run_discovery(scenario, max_order=scenario.max_order, track="production")
        single_disc = _run_discovery(scenario, max_order=1, track="single_activity_blocking")
        prod_assessment = prod_disc.pop("assessment")
        single_disc.pop("assessment")
        record["discovery"] = {
            "production": prod_disc,
            "single_activity_blocking": single_disc,
        }
        if scenario.settings is not None:
            record["repair"] = _run_schedule_repair(scenario, prod_assessment)

    return record


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def compute_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate actual metrics across all evaluated scenarios."""
    methods: dict[str, dict[str, Any]] = {}

    # Motion methods
    for track in ("production", "point_proxy", "unknown_as_free", "no_rotation"):
        rows = [rec["motion"][track] for rec in records]
        latencies = [row["runtime_s"] for row in rows]
        correct = sum(1 for row in rows if row["verdict_correct"])
        false_feas = sum(1 for row in rows if row["false_feasible"])
        feasible = ReachabilityVerdict.FEASIBLE_UNDER_MODEL.value
        obstructed = ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL.value
        expected_feasible = sum(row["expected_verdict"] == feasible for row in rows)
        expected_obstructed = sum(row["expected_verdict"] == obstructed for row in rows)
        false_obstructions = sum(
            row["verdict"] == obstructed and row["expected_verdict"] == feasible for row in rows
        )
        timeouts = sum(row["reason"] == "TIMEOUT" for row in rows)
        methods[track] = {
            "evaluated_scenarios": len(rows),
            "verdict_accuracy": correct / len(rows) if rows else None,
            "correct_verdicts": correct,
            "expected_feasible_count": expected_feasible,
            "expected_obstructed_count": expected_obstructed,
            "false_obstruction_count": false_obstructions,
            "false_obstruction_rate": (
                false_obstructions / expected_feasible if expected_feasible else None
            ),
            "timeout_count": timeouts,
            "timeout_rate": timeouts / len(rows) if rows else None,
            "false_feasibility_count": false_feas,
            "false_feasibility_rate": false_feas / len(rows) if rows else None,
            "cut_set_recall": None,
            "repair_validity_rate": None,
            "mean_latency_s": mean(latencies) if latencies else None,
            "median_latency_s": median(latencies) if latencies else None,
            "p95_latency_s": _percentile(latencies, 0.95),
            "total_latency_s": sum(latencies),
        }

    # Discovery metrics (production & single_activity_blocking)
    disc_records = [rec["discovery"] for rec in records if "discovery" in rec]
    if disc_records:
        for track in ("production", "single_activity_blocking"):
            rows = [d[track] for d in disc_records]
            matched = sum(r["matched_cuts"] for r in rows)
            total_exp = sum(r["total_expected_cuts"] for r in rows)
            total_found = sum(r["total_discovered_cuts"] for r in rows)
            cut_metrics = {
                "matched_cuts": matched,
                "expected_cuts": total_exp,
                "discovered_cuts": total_found,
                "cut_set_precision": matched / total_found if total_found else None,
                "cut_set_recall": matched / total_exp if total_exp else None,
                "discovery_budget_exhausted_count": sum(r["budget_exhausted"] for r in rows),
                "discovery_scenarios": len(rows),
            }
            latencies = [r["runtime_s"] for r in rows]
            if track == "production":
                methods["production"].update(cut_metrics)
                methods["production"]["discovery_mean_latency_s"] = mean(latencies)
                methods["production"]["discovery_total_latency_s"] = sum(latencies)
            else:
                methods[track] = {
                    "evaluated_scenarios": len(rows),
                    "verdict_accuracy": None,
                    "false_feasibility_count": None,
                    "false_feasibility_rate": None,
                    **cut_metrics,
                    "repair_validity_rate": None,
                    "mean_latency_s": mean(latencies),
                    "median_latency_s": median(latencies),
                    "p95_latency_s": _percentile(latencies, 0.95),
                    "total_latency_s": sum(latencies),
                }

    # Repair metrics (production & scheduling_only)
    repair_records = [rec["repair"] for rec in records if "repair" in rec]
    if repair_records:
        prod_rows = [r["production_repair"] for r in repair_records]
        prod_valid = sum(1 for r in prod_rows if r["repair_valid"])
        prod_ff = sum(1 for r in prod_rows if r["false_feasible"])
        prod_lat = [r["runtime_s"] for r in prod_rows]
        methods["production"]["repair_validity_rate"] = prod_valid / len(prod_rows)
        methods["production"]["repair_valid_count"] = prod_valid
        methods["production"]["repair_scenarios"] = len(prod_rows)
        methods["production"]["repair_timeout_count"] = sum(
            row["status"] == RepairStatus.TIMEOUT.value for row in prod_rows
        )
        methods["production"]["repair_false_feasibility_count"] = prod_ff
        methods["production"]["repair_mean_latency_s"] = mean(prod_lat)
        methods["production"]["repair_total_latency_s"] = sum(prod_lat)

        sched_rows = [r["scheduling_only"] for r in repair_records]
        sched_valid = sum(1 for r in sched_rows if r["repair_valid"])
        sched_ff = sum(1 for r in sched_rows if r["false_feasible"])
        sched_lat = [r["runtime_s"] for r in sched_rows]
        methods["scheduling_only"] = {
            "evaluated_scenarios": len(sched_rows),
            "verdict_accuracy": None,
            "false_feasibility_count": sched_ff,
            "false_feasibility_rate": sched_ff / len(sched_rows),
            "cut_set_recall": None,
            "repair_validity_rate": sched_valid / len(sched_rows),
            "mean_latency_s": mean(sched_lat),
            "median_latency_s": median(sched_lat),
            "p95_latency_s": _percentile(sched_lat, 0.95),
            "total_latency_s": sum(sched_lat),
        }

    return methods


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def _fmt_ms(val: float | None) -> str:
    return f"{val * 1000:.1f} ms" if val is not None else "—"


def write_outputs(output_dir: Path, payload: dict[str, Any]) -> None:
    """Write results.json, results.csv, and SUMMARY.md to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    csv_rows: list[dict[str, Any]] = []
    for rec in payload["scenarios"]:
        for track, m in rec["motion"].items():
            csv_rows.append(
                {
                    "scenario_id": rec["scenario_id"],
                    "category": rec["category"],
                    "stage": "motion",
                    "method": track,
                    "verdict": m["verdict"],
                    "expected_verdict": m["expected_verdict"],
                    "verdict_correct": m["verdict_correct"],
                    "false_feasible": m["false_feasible"],
                    "cut_set_recall": "",
                    "repair_valid": "",
                    "runtime_s": f"{m['runtime_s']:.6f}",
                }
            )
        if "discovery" in rec:
            for track, d in rec["discovery"].items():
                csv_rows.append(
                    {
                        "scenario_id": rec["scenario_id"],
                        "category": rec["category"],
                        "stage": "discovery",
                        "method": track,
                        "verdict": "",
                        "expected_verdict": "",
                        "verdict_correct": "",
                        "false_feasible": "",
                        "cut_set_recall": d["cut_set_recall"],
                        "repair_valid": "",
                        "runtime_s": f"{d['runtime_s']:.6f}",
                    }
                )
        if "repair" in rec:
            pr = rec["repair"]["production_repair"]
            so = rec["repair"]["scheduling_only"]
            csv_rows.append(
                {
                    "scenario_id": rec["scenario_id"],
                    "category": rec["category"],
                    "stage": "repair",
                    "method": "production",
                    "verdict": pr["revalidation_verdict"] or pr["status"],
                    "expected_verdict": "FEASIBLE_UNDER_MODEL",
                    "verdict_correct": pr["repair_valid"],
                    "false_feasible": pr["false_feasible"],
                    "cut_set_recall": "",
                    "repair_valid": pr["repair_valid"],
                    "runtime_s": f"{pr['runtime_s']:.6f}",
                }
            )
            csv_rows.append(
                {
                    "scenario_id": rec["scenario_id"],
                    "category": rec["category"],
                    "stage": "repair",
                    "method": "scheduling_only",
                    "verdict": so["revalidation_verdict"] or so["solver_status"],
                    "expected_verdict": "FEASIBLE_UNDER_MODEL",
                    "verdict_correct": so["repair_valid"],
                    "false_feasible": so["false_feasible"],
                    "cut_set_recall": "",
                    "repair_valid": so["repair_valid"],
                    "runtime_s": f"{so['runtime_s']:.6f}",
                }
            )

    columns = list(csv_rows[0].keys()) if csv_rows else []
    with (output_dir / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)

    summary = payload["summary"]
    env = payload["environment"]
    lines = [
        "# PreserveBench-30 Evaluation Summary",
        "",
        f"- **Scenarios evaluated**: {payload['scenario_count']}",
        f"- **Total wall-clock runtime**: {payload['total_runtime_s']:.2f} s (CPU)",
        f"- **Python / Platform**: {env['python']} / {env['platform']}",
        "",
        "## Method Comparison",
        "",
        (
            "| Method | Scenarios | Verdict Accuracy | False-Feasibility Rate "
            "| Cut-Set Recall | Repair Validity | Mean Latency | Median Latency |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    order = (
        "production",
        "point_proxy",
        "unknown_as_free",
        "no_rotation",
        "single_activity_blocking",
        "scheduling_only",
    )
    for name in order:
        if name not in summary:
            continue
        m = summary[name]
        lines.append(
            f"| `{name}` | {m['evaluated_scenarios']} | {_fmt_pct(m['verdict_accuracy'])} | "
            f"{_fmt_pct(m['false_feasibility_rate'])} | {_fmt_pct(m['cut_set_recall'])} | "
            f"{_fmt_pct(m['repair_validity_rate'])} | {_fmt_ms(m['mean_latency_s'])} | "
            f"{_fmt_ms(m['median_latency_s'])} |"
        )
    lines.extend(
        [
            "",
            "## Scope & Honest Disclosures",
            "",
            (
                "- All 30 scenarios are synthetic planar SE(2) construction layouts "
                "with SI meter/second conventions."
            ),
            (
                "- Overhead clearance, structural loading, and crane lifting dynamics "
                "are outside the planar model scope."
            ),
            (
                "- Timings reflect single-threaded CPU execution "
                "(`num_search_workers=1`, planning cache disabled)."
            ),
        ]
    )
    (output_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def run_benchmark(
    output_dir: Path,
    *,
    scenario_ids: set[str] | None = None,
    category: str | None = None,
) -> dict[str, Any]:
    """Execute PreserveBench-30 (or a filtered subset) and write outputs."""
    scenarios = list(build_scenarios())
    if scenario_ids is not None:
        scenarios = [s for s in scenarios if s.scenario_id in scenario_ids]
    if category is not None:
        scenarios = [s for s in scenarios if s.category == category]

    started = perf_counter()
    records = [evaluate_scenario(s) for s in scenarios]
    total_runtime_s = perf_counter() - started

    payload: dict[str, Any] = {
        "benchmark": "PreserveBench-30",
        "scenario_count": len(records),
        "total_runtime_s": total_runtime_s,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                pkg: version(pkg) for pkg in ("numpy", "scipy", "shapely", "ortools", "pydantic")
            },
        },
        "summary": compute_summary(records),
        "scenarios": records,
    }
    write_outputs(output_dir, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for output artifacts")
    parser.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help="Optional comma-separated scenario IDs to run a subset",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Optional category filter",
    )
    args = parser.parse_args()
    ids = set(args.scenarios.split(",")) if args.scenarios else None
    run_benchmark(args.output, scenario_ids=ids, category=args.category)


if __name__ == "__main__":
    main()
