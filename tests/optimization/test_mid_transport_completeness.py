"""Regression tests for mid-transport geometry-change completeness and optimality semantics."""

import pytest

pytest.importorskip("ortools")

from preserve.interfaces import AccessDebtAssessment, RepairStatus  # noqa: E402
from preserve.optimization import (  # noqa: E402
    CpSatScheduleOptimizer,
    PhysicalOptimality,
    ReplayScheduleVerifier,
    Settings,
)
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier  # noqa: E402
from preserve.schemas import (  # noqa: E402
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
)
from preserve.temporal import TemporalSimulator  # noqa: E402

EVIDENCE = EvidenceReference(
    evidence_id="mid-transport-test",
    source_uri="urn:test:mid-transport",
    description="Mid-transport geometry change regression fixture.",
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


def _world() -> SpatialWorldState:
    grid = MetricGrid(
        frame_id="site",
        origin=MetricPoint(x_m=0.0, y_m=0.0),
        resolution_m=1.0,
        width_cells=6,
        height_cells=4,
        cells=tuple(tuple(OccupancyState.FREE for _ in range(6)) for _ in range(4)),
    )
    return SpatialWorldState(
        world_id="mid-transport-world",
        version=1,
        occupancy=grid,
        obstacles=(),
        evidence=(EVIDENCE,),
        uncertainty=UncertaintyReport(assumptions=("Synthetic free grid.",), evidence=(EVIDENCE,)),
    )


def test_mid_transport_geometry_change_explores_later_verified_schedule() -> None:
    """Optimizer skips unresolved mid-transport candidate and finds verified later schedule."""
    initial = _world()
    # wall-side finishes at t=2 (non-blocking side obstacle).
    # Cheapest delivery starts at t=0, finish=4 -> t=2 is strictly inside (0, 4) -> UNKNOWN!
    # Delaying delivery to start_s >= 2 (e.g. [2, 6)) avoids mid-transport change -> VERIFIED!
    wall_side = ConstructionActivity(
        activity_id="wall-side",
        name="Side Partition",
        duration_s=2,
        earliest_start_s=0,
        latest_finish_s=2,
        completion_effects=(
            GeometryTransformation(
                effect=GeometryEffect.ADD,
                frame_id="site",
                obstacle_id="side-wall",
                footprint=_box(0.0, 3.0, 1.0, 4.0),
            ),
        ),
    )
    delivery = ConstructionActivity(
        activity_id="delivery-0",
        name="Switchgear Delivery",
        duration_s=4,
        earliest_start_s=0,
        latest_finish_s=8,
    )
    baseline = Schedule(
        schedule_id="baseline-mid",
        activities=(
            ScheduledActivity(activity=wall_side, start_s=0),
            ScheduledActivity(activity=delivery, start_s=0),
        ),
    )
    op = EquipmentOperation(
        operation_id="move-cart",
        activity_id="delivery-0",
        frame_id="site",
        equipment=EquipmentSpec(
            equipment_id="cart",
            footprint=_box(-0.25, -0.25, 0.25, 0.25),
            height_m=1.5,
        ),
        start=PoseSE2(position=MetricPoint(x_m=1.0, y_m=1.5), yaw_rad=0.0),
        goal=PoseSE2(position=MetricPoint(x_m=4.5, y_m=1.5), yaw_rad=0.0),
    )
    access_debt = AccessDebtAssessment(
        cut_sets=(),
        unresolved_cases=(),
        requested_max_order=2,
        completed=True,
    )
    swept = SweptMotionVerifier()
    planner = LatticeMotionPlanner(verifier=swept)
    verifier = ReplayScheduleVerifier(
        TemporalSimulator(),
        planner,
        swept,
        model_id="holonomic-se2-v1",
    )
    optimizer = CpSatScheduleOptimizer(
        verifier,
        Settings(horizon_s=8, fixed_activity_ids=("wall-side",), max_iterations=16),
    )
    run = optimizer.repair_with_trace(initial, baseline, (op,), access_debt, (), timeout_s=10.0)

    assert run.outcome.status is RepairStatus.VERIFIED_REPAIR
    assert run.outcome.plan is not None
    assert run.skipped_unresolved_candidates >= 1
    assert run.physical_optimality is PhysicalOptimality.BEST_VERIFIED_WITH_UNRESOLVED
    repaired_delivery = next(
        e for e in run.outcome.plan.candidate.activities if e.activity.activity_id == "delivery-0"
    )
    assert repaired_delivery.start_s >= 2

    # Exhaustive enumeration over delivery start_s in 0..4 confirms t=2 is the earliest verified.
    verified_starts = []
    for s in range(5):
        cand = Schedule(
            schedule_id=f"enum-{s}",
            activities=(
                ScheduledActivity(activity=wall_side, start_s=0),
                ScheduledActivity(activity=delivery, start_s=s),
            ),
        )
        rep = verifier.revalidate(initial, cand, (op,))
        if rep.results[0].verdict.value == "FEASIBLE_UNDER_MODEL":
            verified_starts.append(s)
    assert verified_starts == [2, 3, 4]
    assert repaired_delivery.start_s == min(verified_starts)


def test_skipped_unresolved_prevents_false_solver_infeasible_claim() -> None:
    """If all remaining candidates after an unresolved skip are infeasible, return UNRESOLVED."""
    initial = _world()
    wall_side = ConstructionActivity(
        activity_id="wall-side",
        name="Side Partition",
        duration_s=2,
        earliest_start_s=0,
        latest_finish_s=2,
        completion_effects=(
            GeometryTransformation(
                effect=GeometryEffect.ADD,
                frame_id="site",
                obstacle_id="side-wall",
                footprint=_box(0.0, 3.0, 1.0, 4.0),
            ),
        ),
    )
    # Delivery can only run [0, 4), so t=2 is always mid-transport -> skipped as UNKNOWN,
    # leaving 0 other candidates -> CP-SAT hits INFEASIBLE, which MUST map to UNRESOLVED.
    delivery = ConstructionActivity(
        activity_id="delivery-0",
        name="Switchgear Delivery",
        duration_s=4,
        earliest_start_s=0,
        latest_finish_s=4,
    )
    baseline = Schedule(
        schedule_id="baseline-only-mid",
        activities=(
            ScheduledActivity(activity=wall_side, start_s=0),
            ScheduledActivity(activity=delivery, start_s=0),
        ),
    )
    op = EquipmentOperation(
        operation_id="move-cart",
        activity_id="delivery-0",
        frame_id="site",
        equipment=EquipmentSpec(
            equipment_id="cart",
            footprint=_box(-0.25, -0.25, 0.25, 0.25),
            height_m=1.5,
        ),
        start=PoseSE2(position=MetricPoint(x_m=1.0, y_m=1.5), yaw_rad=0.0),
        goal=PoseSE2(position=MetricPoint(x_m=4.5, y_m=1.5), yaw_rad=0.0),
    )
    access_debt = AccessDebtAssessment(
        cut_sets=(), unresolved_cases=(), requested_max_order=1, completed=True
    )
    swept = SweptMotionVerifier()
    verifier = ReplayScheduleVerifier(
        TemporalSimulator(),
        LatticeMotionPlanner(verifier=swept),
        swept,
        model_id="holonomic-se2-v1",
    )
    run = CpSatScheduleOptimizer(
        verifier,
        Settings(horizon_s=4, fixed_activity_ids=("wall-side",), max_iterations=8),
    ).repair_with_trace(initial, baseline, (op,), access_debt, (), timeout_s=5.0)
    assert run.outcome.status is RepairStatus.UNRESOLVED
    assert run.skipped_unresolved_candidates == 1
    assert run.physical_optimality is PhysicalOptimality.NOT_ESTABLISHED
