"""Tests for Decision-Value Next-Best-View (DV-NBV) and schedule repair integration."""

from __future__ import annotations

import pytest

pytest.importorskip("ortools")

from preserve.active_perception import (  # noqa: E402
    DecisionValueNBV,
    NBVConfig,
    active_repair_cycle,
    select_next_best_view,
)
from preserve.interfaces import (  # noqa: E402
    CameraViewCandidate,
    MotionQuery,
    RepairStatus,
)
from preserve.optimization import (  # noqa: E402
    CPSATScheduleOptimizer,
    IndependentScheduleVerifier,
    Settings,
)
from preserve.planning import LatticeMotionPlanner, PlanarModel, SweptMotionVerifier  # noqa: E402
from preserve.schemas import (  # noqa: E402
    ConstructionActivity,
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    MetricGrid,
    MetricPoint,
    MitigationOption,
    OccupancyState,
    PlanningContext,
    PlanningTerminationReason,
    Polygon2D,
    PoseSE2,
    ReachabilityResult,
    ReachabilityVerdict,
    Schedule,
    ScheduledActivity,
    SpatialWorldState,
    Trajectory,
    TrajectoryVerificationReport,
    UncertaintyReport,
    WorldObstacle,
)
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator  # noqa: E402

FRAME = "site-floor"
MODEL_ID = "holonomic-se2-v1"
EVIDENCE = EvidenceReference(
    evidence_id="ev-dv-nbv",
    source_uri="urn:test:dv-nbv",
    description="Synthetic site occupancy and equipment test fixture.",
)
UNCERTAINTY = UncertaintyReport(
    assumptions=("Planar 2D floor grid.",),
    evidence=(EVIDENCE,),
)


def _pt(x: float, y: float) -> MetricPoint:
    return MetricPoint(x_m=x, y_m=y)


def _pose(x: float, y: float, yaw: float = 0.0) -> PoseSE2:
    return PoseSE2(position=_pt(x, y), yaw_rad=yaw)


def _rect(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(exterior=(_pt(x0, y0), _pt(x1, y0), _pt(x1, y1), _pt(x0, y1)))


def _make_grid(
    rows: list[str],
    *,
    resolution_m: float = 1.0,
    origin: MetricPoint | None = None,
) -> MetricGrid:
    mapping = {
        ".": OccupancyState.FREE,
        "#": OccupancyState.OCCUPIED,
        "?": OccupancyState.UNKNOWN,
    }
    cells = tuple(tuple(mapping[ch] for ch in row) for row in rows)
    return MetricGrid(
        frame_id=FRAME,
        origin=_pt(0.0, 0.0) if origin is None else origin,
        resolution_m=resolution_m,
        width_cells=len(rows[0]),
        height_cells=len(rows),
        cells=cells,
    )


def _make_operation(
    start_xy: tuple[float, float] = (1.5, 2.5),
    goal_xy: tuple[float, float] = (6.5, 2.5),
    *,
    op_id: str = "op-deliver",
    act_id: str = "act-deliver",
) -> EquipmentOperation:
    return EquipmentOperation(
        operation_id=op_id,
        activity_id=act_id,
        equipment=EquipmentSpec(
            equipment_id="forklift-1",
            footprint=_rect(-0.35, -0.35, 0.35, 0.35),
        ),
        frame_id=FRAME,
        start=_pose(*start_xy),
        goal=_pose(*goal_xy),
    )


def _unknown_result(query: MotionQuery, reason: PlanningTerminationReason) -> ReachabilityResult:
    return ReachabilityResult(
        context=PlanningContext(
            world_id=query.world.world_id,
            world_version=query.world.version,
            operation_id=query.operation.operation_id,
            model_id=query.model_id,
            frame_id=query.operation.frame_id,
        ),
        verdict=ReachabilityVerdict.UNKNOWN,
        reason=reason,
        uncertainty=query.world.uncertainty,
    )


def test_ranks_bottleneck_unknown_higher_than_irrelevant_corner() -> None:
    # 8x5 grid: corridor along y=2.5 (row 2) has a narrow bottleneck at col 4 with UNKNOWN cells,
    # while top-left corner (row 4, col 0) also has an isolated UNKNOWN cell far from the corridor.
    grid = _make_grid(
        [
            "........",  # row 0 (y=0..1)
            "....#...",  # row 1 (y=1..2) - wall below bottleneck
            "....?...",  # row 2 (y=2..3) - bottleneck UNKNOWN on corridor
            "....#...",  # row 3 (y=3..4) - wall above bottleneck
            "?.......",  # row 4 (y=4..5) - irrelevant corner UNKNOWN
        ]
    )
    world = SpatialWorldState(
        world_id="world-bottleneck",
        version=1,
        occupancy=grid,
        uncertainty=UNCERTAINTY,
        evidence=(EVIDENCE,),
    )
    op = _make_operation(start_xy=(1.5, 2.5), goal_xy=(6.5, 2.5))
    query = MotionQuery(world=world, operation=op, model_id=MODEL_ID)
    result = _unknown_result(query, PlanningTerminationReason.MISSING_EVIDENCE)

    nbv = DecisionValueNBV(NBVConfig(max_candidates=12))
    candidates = nbv.rank_views(query, result)

    assert len(candidates) > 0
    top = candidates[0]
    # Top candidate should target the bottleneck at (4.5, 2.5), not the corner at (0.5, 4.5)
    assert abs(top.target_on_floor.x_m - 4.5) < 1e-6
    assert abs(top.target_on_floor.y_m - 2.5) < 1e-6
    assert top.information_gain_bits > 0.0
    assert "bottleneck" in top.rationale.lower()
    assert op.operation_id in top.rationale

    corner_views = [
        c
        for c in candidates
        if abs(c.target_on_floor.x_m - 0.5) < 1e-6 and abs(c.target_on_floor.y_m - 4.5) < 1e-6
    ]
    if corner_views:
        assert top.information_gain_bits > corner_views[0].information_gain_bits


def test_no_candidate_views_placed_inside_occupied_obstacles() -> None:
    grid = _make_grid(
        [
            "###...",
            "###?..",
            "......",
            "......",
        ]
    )
    poly_obstacle = WorldObstacle(
        obstacle_id="staging-pallet",
        footprint=_rect(4.0, 2.0, 6.0, 4.0),
    )
    world = SpatialWorldState(
        world_id="world-occ",
        version=1,
        occupancy=grid,
        obstacles=(poly_obstacle,),
        uncertainty=UNCERTAINTY,
        evidence=(EVIDENCE,),
    )
    op = _make_operation(start_xy=(0.5, 2.5), goal_xy=(3.5, 1.5))
    query = MotionQuery(world=world, operation=op, model_id=MODEL_ID)
    result = _unknown_result(query, PlanningTerminationReason.MISSING_EVIDENCE)

    candidates = DecisionValueNBV(NBVConfig(max_candidates=20)).rank_views(query, result)
    assert len(candidates) > 0

    for cand in candidates:
        col = int(cand.floor_position.x_m / grid.resolution_m)
        row = int(cand.floor_position.y_m / grid.resolution_m)
        assert grid.cells[row][col] is not OccupancyState.OCCUPIED
        # Must not lie inside the polygon obstacle [4, 6] x [2, 4]
        assert not (4.0 <= cand.floor_position.x_m <= 6.0 and 2.0 <= cand.floor_position.y_m <= 4.0)


def test_feasible_and_no_unknown_return_empty_without_fabricating_gain() -> None:
    grid = _make_grid(
        [
            "......",
            "..?...",
            "......",
        ]
    )
    world = SpatialWorldState(
        world_id="world-feasible",
        version=1,
        occupancy=grid,
        uncertainty=UNCERTAINTY,
        evidence=(EVIDENCE,),
    )
    op = _make_operation(start_xy=(0.5, 0.5), goal_xy=(5.5, 0.5))
    query = MotionQuery(world=world, operation=op, model_id=MODEL_ID)

    # Construct a valid FEASIBLE_UNDER_MODEL ReachabilityResult
    ctx = PlanningContext(
        world_id=world.world_id,
        world_version=world.version,
        operation_id=op.operation_id,
        model_id=MODEL_ID,
        frame_id=FRAME,
    )
    traj = Trajectory(
        trajectory_id="traj-1",
        frame_id=FRAME,
        poses=(op.start, op.goal),
    )
    report = TrajectoryVerificationReport(
        context=ctx,
        trajectory_id=traj.trajectory_id,
        verifier_id="test-verifier",
        swept_motion_verified=True,
        minimum_clearance_m=0.1,
        evidence=(EVIDENCE,),
        explanation="Verified clear.",
    )
    feasible_result = ReachabilityResult(
        context=ctx,
        verdict=ReachabilityVerdict.FEASIBLE_UNDER_MODEL,
        reason=PlanningTerminationReason.VERIFIED_PATH,
        uncertainty=UNCERTAINTY,
        trajectory=traj,
        verification=report,
    )

    nbv = DecisionValueNBV()
    assert nbv.rank_views(query, feasible_result) == ()
    assert select_next_best_view(query, feasible_result, nbv=nbv) is None

    # Also test UNKNOWN verdict when there are NO UNKNOWN cells at all
    clear_world = world.model_copy(
        update={
            "occupancy": _make_grid(["......", "......", "......"]),
        }
    )
    clear_query = MotionQuery(world=clear_world, operation=op, model_id=MODEL_ID)
    unknown_result = _unknown_result(clear_query, PlanningTerminationReason.SEARCH_EXHAUSTED)
    assert nbv.rank_views(clear_query, unknown_result) == ()


def test_active_repair_cycle_resolves_unknown_and_reaches_feasible() -> None:
    grid = _make_grid(
        [
            "...#...",
            "...#...",
            "...?...",
            "...#...",
            "...#...",
        ]
    )
    initial_world = SpatialWorldState(
        world_id="world-cycle",
        version=1,
        occupancy=grid,
        uncertainty=UNCERTAINTY,
        evidence=(EVIDENCE,),
    )
    op = _make_operation(start_xy=(1.5, 2.5), goal_xy=(5.5, 2.5))
    planner = LatticeMotionPlanner(PlanarModel(model_id=MODEL_ID))

    def acquire_view(world: SpatialWorldState, candidate: CameraViewCandidate) -> SpatialWorldState:
        # Reveal the targeted cell (and any adjacent UNKNOWN cell) as FREE
        col = int(candidate.target_on_floor.x_m / world.occupancy.resolution_m)
        row = int(candidate.target_on_floor.y_m / world.occupancy.resolution_m)
        new_rows = [list(r) for r in world.occupancy.cells]
        new_rows[row][col] = OccupancyState.FREE
        return world.model_copy(
            update={
                "version": world.version + 1,
                "occupancy": world.occupancy.model_copy(
                    update={"cells": tuple(tuple(r) for r in new_rows)}
                ),
            }
        )

    cycle = active_repair_cycle(
        initial_world,
        op,
        MODEL_ID,
        planner,
        acquire_view,
        max_views=3,
        timeout_s=5.0,
    )
    assert len(cycle.selected_views) == 1
    assert cycle.assessments[0].verdict is ReachabilityVerdict.UNKNOWN
    assert cycle.final_result.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL
    assert cycle.final_world.version == 2


def test_integration_dv_nbv_with_cpsat_optimizer_and_independent_verifier() -> None:
    # Scenario:
    # 1. Corridor along y=2.5 has an UNKNOWN cell at (3, 2).
    # 2. Baseline schedule has "act-stage" (0..5s) placing a temporary barrier "staging-crate"
    #    across x=4..5 before "act-deliver" (5..15s).
    # 3. Initial reachability on initial_world is UNKNOWN (missing evidence on (3, 2)).
    # 4. active_schedule_repair acquires the DV-NBV view to reveal (3, 2) as FREE,
    #    runs BlockingSetDiscovery, then runs CPSATScheduleOptimizer + IndependentScheduleVerifier
    #    to produce a VERIFIED_REPAIR schedule!
    grid = _make_grid(
        [
            "...#....",
            "...#....",
            "...?....",
            "...#....",
            "...#....",
        ]
    )
    barrier_footprint = _rect(4.0, 0.0, 5.0, 5.0)
    initial_world = SpatialWorldState(
        world_id="world-repair-int",
        version=1,
        occupancy=grid,
        obstacles=(),
        uncertainty=UNCERTAINTY,
        evidence=(EVIDENCE,),
    )
    op = _make_operation(start_xy=(1.5, 2.5), goal_xy=(6.5, 2.5))
    baseline = Schedule(
        schedule_id="sched-baseline",
        activities=(
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="act-stage",
                    name="Stage temporary barrier",
                    duration_s=5,
                    completion_effects=(
                        GeometryTransformation(
                            obstacle_id="staging-crate",
                            frame_id=FRAME,
                            effect=GeometryEffect.ADD,
                            footprint=barrier_footprint,
                        ),
                    ),
                ),
                start_s=0,
            ),
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="act-deliver",
                    name="Deliver equipment",
                    duration_s=10,
                ),
                start_s=5,
            ),
        ),
    )
    mitigation = MitigationOption(
        mitigation_id="mit-clear-crate",
        description="Remove staging crate before delivery",
        addresses_activity_ids=("act-deliver",),
        activity=ConstructionActivity(
            activity_id="act-clear-crate",
            name="Clear staging crate",
            duration_s=5,
            predecessor_ids=("act-stage",),
            completion_effects=(
                GeometryTransformation(
                    obstacle_id="staging-crate",
                    frame_id=FRAME,
                    effect=GeometryEffect.REMOVE,
                ),
            ),
        ),
    )

    model = PlanarModel(model_id=MODEL_ID)
    planner = LatticeMotionPlanner(model)
    traj_verifier = SweptMotionVerifier(model)
    simulator = TemporalSimulator()
    discovery = BlockingSetDiscovery(planner, model_id=MODEL_ID)
    verifier = IndependentScheduleVerifier(simulator, planner, traj_verifier, model_id=MODEL_ID)

    def acquire_view(world: SpatialWorldState, candidate: CameraViewCandidate) -> SpatialWorldState:
        col = int(candidate.target_on_floor.x_m / world.occupancy.resolution_m)
        row = int(candidate.target_on_floor.y_m / world.occupancy.resolution_m)
        new_rows = [list(r) for r in world.occupancy.cells]
        new_rows[row][col] = OccupancyState.FREE
        return world.model_copy(
            update={
                "version": world.version + 1,
                "occupancy": world.occupancy.model_copy(
                    update={"cells": tuple(tuple(r) for r in new_rows)}
                ),
            }
        )

    cycle = active_repair_cycle(
        initial_world,
        op,
        MODEL_ID,
        planner,
        acquire_view,
        max_views=3,
        timeout_s=5.0,
    )
    assert len(cycle.selected_views) == 1
    assert cycle.final_world.version == 2
    assert cycle.final_result.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL

    access_debt = discovery.discover(cycle.final_world, baseline, (op,), max_order=1, timeout_s=5.0)
    assert len(access_debt.cut_sets) == 1
    optimizer = CPSATScheduleOptimizer(
        verifier,
        Settings(
            horizon_s=20,
            fixed_activity_ids=("act-stage",),
            equipment_windows={"op-deliver": ((10, 20),)},
            mitigation_costs={"mit-clear-crate": 1},
        ),
    )
    outcome = optimizer.repair(
        cycle.final_world,
        baseline,
        (op,),
        access_debt,
        (mitigation,),
        timeout_s=10.0,
    )

    assert outcome.status is RepairStatus.VERIFIED_REPAIR
    assert outcome.plan is not None
    assert outcome.plan.revalidation.results[0].verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL
    assert any(m.mitigation_id == "mit-clear-crate" for m in outcome.plan.mitigations)
