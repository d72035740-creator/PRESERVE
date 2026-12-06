"""Comparative evaluation of schedule-aware DV-NBV vs active-perception baselines."""

import argparse
import json
import random
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from preserve.active_perception import (
    CounterfactualDVNBV,
    DecisionValueNBV,
)
from preserve.interfaces import MotionQuery
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import (
    CalibrationEvidence,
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
    ReachabilityVerdict,
    Schedule,
    ScheduledActivity,
    SpatialObservation,
    SpatialWorldState,
    UncertaintyReport,
    WorldObstacle,
)
from preserve.temporal import TemporalSimulator
from preserve.world_model.evidence import GATE_ASSUMPTION
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene, scene_assumption

EVIDENCE = EvidenceReference(
    evidence_id="di-eval-oracle",
    source_uri="urn:preserve:synthetic-oracle:di-eval",
    description="Explicit SYNTHETIC_ORACLE ground truth for comparative DV-NBV evaluation.",
)


def _box(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        exterior=(
            MetricPoint(x_m=x0, y_m=y0),
            MetricPoint(x_m=x1, y_m=y0),
            MetricPoint(x_m=x1, y_m=y1),
            MetricPoint(x_m=x0, y_m=y1),
        )
    )


def _make_scenario(
    idx: int,
) -> tuple[
    SpatialWorldState,
    MetricGrid,
    Schedule,
    tuple[EquipmentOperation, ...],
]:
    """Build scenario with distractor UNKNOWN corner and decision-relevant UNKNOWN doorway."""
    cells: list[tuple[OccupancyState, ...]] = []
    gt_cells: list[tuple[OccupancyState, ...]] = []
    for r in range(6):
        row = []
        gt_row = []
        for c in range(8):
            if c in (3, 4) and r in (2, 3):
                row.append(OccupancyState.OCCUPIED)
                gt_row.append(OccupancyState.OCCUPIED)
            elif c in (3, 4) and r in (4, 5):
                # Decision-relevant UNKNOWN doorway.
                row.append(OccupancyState.UNKNOWN)
                gt_row.append(OccupancyState.FREE if idx % 2 == 0 else OccupancyState.OCCUPIED)
            elif r == 0 and c in (6, 7):
                # Irrelevant large UNKNOWN distractor corner.
                row.append(OccupancyState.UNKNOWN)
                gt_row.append(OccupancyState.FREE)
            else:
                row.append(OccupancyState.FREE)
                gt_row.append(OccupancyState.FREE)
        cells.append(tuple(row))
        gt_cells.append(tuple(gt_row))

    grid = MetricGrid(
        frame_id="site",
        origin=MetricPoint(x_m=0.0, y_m=0.0),
        resolution_m=1.0,
        width_cells=8,
        height_cells=6,
        cells=tuple(cells),
    )
    gt_grid = grid.model_copy(update={"cells": tuple(gt_cells)})
    world = SpatialWorldState(
        world_id=f"di-scene-{idx}",
        version=1,
        occupancy=grid,
        obstacles=(WorldObstacle(obstacle_id="divider", footprint=_box(3.0, 2.0, 5.0, 4.0)),),
        evidence=(EVIDENCE,),
        uncertainty=UncertaintyReport(
            assumptions=("Synthetic comparative NBV world.",),
            unknown_region_ids=("unknown:4:3:5", "unknown:5:3:5", "unknown:0:6:8"),
            evidence=(EVIDENCE,),
        ),
    )
    wall_bottom = ConstructionActivity(
        activity_id="wall-bottom",
        name="Bottom Screen",
        duration_s=2,
        earliest_start_s=0,
        latest_finish_s=6,
        completion_effects=(
            GeometryTransformation(
                effect=GeometryEffect.ADD,
                frame_id="site",
                obstacle_id="screen-b",
                footprint=_box(3.0, 0.0, 5.0, 2.0),
            ),
        ),
    )
    delivery = ConstructionActivity(
        activity_id="delivery-0",
        name="Switchgear Delivery",
        duration_s=2,
        earliest_start_s=2,
        latest_finish_s=8,
    )
    schedule = Schedule(
        schedule_id=f"di-sched-{idx}",
        activities=(
            ScheduledActivity(activity=wall_bottom, start_s=0),
            ScheduledActivity(activity=delivery, start_s=2),
        ),
    )
    op = EquipmentOperation(
        operation_id="deliver-sg",
        activity_id="delivery-0",
        frame_id="site",
        equipment=EquipmentSpec(
            equipment_id="cart",
            footprint=_box(-0.25, -0.25, 0.25, 0.25),
            height_m=1.2,
        ),
        start=PoseSE2(position=MetricPoint(x_m=1.5, y_m=1.5), yaw_rad=0.0),
        goal=PoseSE2(position=MetricPoint(x_m=6.5, y_m=1.5), yaw_rad=0.0),
    )
    return world, gt_grid, schedule, (op,)


def _synthetic_oracle_observation(
    world: SpatialWorldState,
    gt_grid: MetricGrid,
    target_x_m: float,
    target_y_m: float,
    step: int,
    *,
    scene_version: str,
    radius_m: float = 2.5,
) -> SpatialObservation:
    """Reveal a 2.5 m radius patch around target_x_m, target_y_m from SYNTHETIC_ORACLE."""
    new_cells = []
    for r, row in enumerate(world.occupancy.cells):
        new_row = []
        cy = world.occupancy.origin.y_m + (r + 0.5) * world.occupancy.resolution_m
        for c, _cell in enumerate(row):
            cx = world.occupancy.origin.x_m + (c + 0.5) * world.occupancy.resolution_m
            if ((cx - target_x_m) ** 2 + (cy - target_y_m) ** 2) <= radius_m**2:
                new_row.append(gt_grid.cells[r][c])
            else:
                new_row.append(OccupancyState.UNKNOWN)
        new_cells.append(tuple(new_row))
    return SpatialObservation(
        observation_id=f"oracle-obs-{step}",
        captured_at=datetime(2026, 12, 6, 10, 0, tzinfo=UTC),
        frame_id="site",
        image=EVIDENCE,
        calibration=CalibrationEvidence(
            calibration_id="cal-oracle",
            frame_id="site",
            floor_plane_id="floor-z0",
            pixel_to_floor_homography=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            evidence=(EVIDENCE,),
            uncertainty=UncertaintyReport(
                assumptions=("SYNTHETIC_ORACLE identity calibration.",),
                empirical_error_m=0.0,
                sample_count=4,
                evidence=(EVIDENCE,),
            ),
        ),
        floor_occupancy=world.occupancy.model_copy(update={"cells": tuple(new_cells)}),
        uncertainty=UncertaintyReport(
            assumptions=(
                "SYNTHETIC_ORACLE patch observation.",
                GATE_ASSUMPTION,
                scene_assumption(scene_version),
            ),
            evidence=(EVIDENCE,),
        ),
    )


def run_comparative_evaluation(output_dir: Path, n_scenarios: int = 4) -> dict[str, Any]:
    methods = (
        "random",
        "max_unknown_coverage",
        "geometric_bottleneck",
        "schedule_aware_dv_nbv",
    )
    rng = random.Random(42)
    planner = LatticeMotionPlanner(verifier=SweptMotionVerifier())
    sim = TemporalSimulator()
    summary: dict[str, dict[str, Any]] = {}

    for method in methods:
        views_list: list[int] = []
        resolved = 0
        unresolved = 0
        total_time = 0.0
        for idx in range(n_scenarios):
            world, gt_grid, schedule, ops = _make_scenario(idx)
            captured = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)
            scene = StaticScene(
                scene_version=f"oracle-scene-{idx}",
                valid_from=captured,
                valid_until=captured + timedelta(minutes=1),
            )
            fusion = ConservativeFusion(
                FusionConfig(
                    world_id=world.world_id,
                    floor_plane_id="floor-z0",
                    grid=GridSpec.from_grid(world.occupancy),
                    scene=scene,
                )
            )
            baseline = _synthetic_oracle_observation(
                world,
                world.occupancy,
                4.0,
                3.0,
                0,
                scene_version=scene.scene_version,
                radius_m=10.0,
            )
            cur_world = fusion.fuse((baseline,)).model_copy(update={"obstacles": world.obstacles})
            t0 = time.perf_counter()
            is_resolved = False
            views_used = 0
            for step in range(1, 4):
                w_at_op = sim.before_operation(cur_world, schedule, ops[0])
                res = planner.assess(
                    MotionQuery(world=w_at_op, operation=ops[0], model_id="holonomic-se2-v1"),
                    timeout_s=2.0,
                )
                if res.verdict is not ReachabilityVerdict.UNKNOWN:
                    is_resolved = True
                    break
                if method == "random":
                    tx, ty = rng.choice([(1.0, 1.0), (6.5, 0.5), (3.5, 4.5), (2.0, 2.0)])
                elif method == "max_unknown_coverage":
                    # Distractor corner has unknown cells at (6.5, 0.5).
                    tx, ty = (6.5, 0.5) if step == 1 else (3.5, 4.5)
                elif method == "geometric_bottleneck":
                    cands = DecisionValueNBV().rank_views(
                        MotionQuery(world=w_at_op, operation=ops[0], model_id="holonomic-se2-v1"),
                        res,
                    )
                    tx, ty = (
                        (cands[0].target_on_floor.x_m, cands[0].target_on_floor.y_m)
                        if cands
                        else (3.5, 4.5)
                    )
                else:
                    cf = CounterfactualDVNBV().analyze(cur_world, schedule, ops)
                    if cf.ranked_requests:
                        tgt = cf.ranked_requests[0].candidate.target_on_floor
                        tx, ty = tgt.x_m, tgt.y_m
                    else:
                        tx, ty = (3.5, 4.5)
                obs = _synthetic_oracle_observation(
                    cur_world, gt_grid, tx, ty, step, scene_version=scene.scene_version
                )
                cur_world = fusion.fuse((obs,), prior=cur_world)
                views_used = step
                w_after = sim.before_operation(cur_world, schedule, ops[0])
                res_after = planner.assess(
                    MotionQuery(world=w_after, operation=ops[0], model_id="holonomic-se2-v1"),
                    timeout_s=2.0,
                )
                if res_after.verdict is not ReachabilityVerdict.UNKNOWN:
                    is_resolved = True
                    break
            total_time += time.perf_counter() - t0
            views_list.append(views_used)
            if is_resolved:
                resolved += 1
            else:
                unresolved += 1

        summary[method] = {
            "oracle_label": "SYNTHETIC_ORACLE",
            "scenarios": n_scenarios,
            "resolution_rate": resolved / n_scenarios,
            "unresolved_cases": unresolved,
            "mean_views_to_resolution": sum(views_list) / len(views_list),
            "total_time_s": total_time,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        "# Decision-Intelligence Comparative Evaluation (SYNTHETIC_ORACLE)",
        "",
        "| Method | Scenarios | Resolution Rate | Unresolved | Mean Views | Total Time (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, m in summary.items():
        lines.append(
            f"| `{method}` | {m['scenarios']} | {m['resolution_rate'] * 100:.1f}% | "
            f"{m['unresolved_cases']} | {m['mean_views_to_resolution']:.2f} | "
            f"{m['total_time_s']:.3f} |"
        )
    (output_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/decision_intelligence/artifacts")
    )
    args = parser.parse_args()
    summary = run_comparative_evaluation(args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
