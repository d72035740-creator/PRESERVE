"""Synthetic corridor-network integration and exhaustive small-case comparisons."""

from dataclasses import dataclass
from itertools import combinations, product
from random import Random

import pytest
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

pytest.importorskip("ortools")

from preserve.interfaces import AccessDebtAssessment, MotionQuery, RepairStatus  # noqa: E402
from preserve.optimization import (  # noqa: E402
    AlternateRoute,
    Blocker,
    BlockingRule,
    CpSatScheduleOptimizer,
    PhysicalOptimality,
    ReplayScheduleVerifier,
    Resource,
    Settings,
    TemporaryOpening,
)
from preserve.schemas import (  # noqa: E402
    BlockingCutSet,
    BlockingSubsetCheck,
    ConstructionActivity,
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    MetricGrid,
    MetricPoint,
    MitigationOption,
    ObstructionCertificate,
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

EVIDENCE = EvidenceReference(
    evidence_id="corridor-network",
    source_uri="urn:test:corridor-network",
    description="Synthetic axis-aligned corridor network and swept rectangles.",
)


def point(x: float, y: float) -> MetricPoint:
    return MetricPoint(x_m=x, y_m=y)


def pose(x: float, y: float) -> PoseSE2:
    return PoseSE2(position=point(x, y), yaw_rad=0)


def polygon(left: float, bottom: float, right: float, top: float) -> Polygon2D:
    return Polygon2D(
        exterior=(point(left, bottom), point(right, bottom), point(right, top), point(left, top))
    )


class TestReplay:
    __test__ = False

    def __init__(self) -> None:
        self.revisions = 1
        self.calls: list[tuple[str, str]] = []

    def before_operation(
        self, initial: SpatialWorldState, schedule: Schedule, operation: EquipmentOperation
    ) -> SpatialWorldState:
        self.calls.append((schedule.schedule_id, operation.operation_id))
        start = next(
            e.start_s
            for e in schedule.activities
            if e.activity.activity_id == operation.activity_id
        )
        obstacles = {obstacle.obstacle_id: obstacle for obstacle in initial.obstacles}
        for entry in sorted(schedule.activities, key=lambda entry: entry.finish_s):
            if entry.finish_s > start:
                break
            for effect in entry.activity.completion_effects:
                if effect.effect is GeometryEffect.REMOVE:
                    if effect.obstacle_id not in obstacles:
                        raise ValueError("removal requires an existing obstacle")
                    del obstacles[effect.obstacle_id]
                else:
                    assert effect.footprint is not None
                    obstacles[effect.obstacle_id] = WorldObstacle(
                        obstacle_id=effect.obstacle_id, footprint=effect.footprint
                    )
        self.revisions += 1
        return initial.model_copy(
            update={"version": self.revisions, "obstacles": tuple(obstacles.values())}
        )


def context(query: MotionQuery) -> PlanningContext:
    return PlanningContext(
        world_id=query.world.world_id,
        world_version=query.world.version,
        operation_id=query.operation.operation_id,
        model_id=query.model_id,
        frame_id=query.operation.frame_id,
    )


def obstacle_shapes(world: SpatialWorldState) -> list[BaseGeometry]:
    from shapely.geometry import Polygon

    return [
        Polygon([(p.x_m, p.y_m) for p in obstacle.footprint.exterior])
        for obstacle in world.obstacles
    ]


class CorridorSweep:
    def __init__(self, *, reject: bool = False) -> None:
        self.reject = reject
        self.calls: list[PlanningContext] = []

    def verify(self, query: MotionQuery, trajectory: Trajectory) -> TrajectoryVerificationReport:
        obstacles = obstacle_shapes(query.world)
        result = True
        self.calls.append(context(query))
        for first, last in zip(trajectory.poses, trajectory.poses[1:], strict=False):
            x, y = first.position.x_m, first.position.y_m
            a, b = last.position.x_m, last.position.y_m
            assert x == a or y == b
            swept = box(min(x, a) - 0.1, min(y, b) - 0.1, max(x, a) + 0.1, max(y, b) + 0.1)
            result &= not any(swept.intersects(obstacle) for obstacle in obstacles)
        return TrajectoryVerificationReport(
            context=context(query),
            trajectory_id=trajectory.trajectory_id,
            verifier_id="rectangular-sweep",
            swept_motion_verified=result and not self.reject,
            evidence=(EVIDENCE,),
            explanation="Checked continuous axis-aligned translation.",
        )


class CorridorPlanner:
    def __init__(self, lanes: int, *, unknown: bool = False) -> None:
        self.lanes = lanes
        self.unknown = unknown

    def assess(self, query: MotionQuery, *, timeout_s: float) -> ReachabilityResult:
        assert timeout_s > 0
        ctx = context(query)
        uncertainty = UncertaintyReport()
        if self.unknown:
            return ReachabilityResult(
                context=ctx,
                verdict=ReachabilityVerdict.UNKNOWN,
                reason=PlanningTerminationReason.SEARCH_EXHAUSTED,
                uncertainty=uncertainty,
            )
        obstacles = obstacle_shapes(query.world)
        for lane in range(1, self.lanes + 1):
            # A lane is disconnected if a wall spans its interior cross-section.
            if any(
                obstacle.covers(box(4.9, lane - 0.25, 5.1, lane + 0.25)) for obstacle in obstacles
            ):
                continue
            route = Trajectory(
                trajectory_id=f"lane-{lane}",
                frame_id="floor",
                poses=(query.operation.start, pose(0, lane), pose(10, lane), query.operation.goal),
            )
            check = CorridorSweep().verify(query, route)
            if check.swept_motion_verified:
                return ReachabilityResult(
                    context=ctx,
                    verdict=ReachabilityVerdict.FEASIBLE_UNDER_MODEL,
                    reason=PlanningTerminationReason.VERIFIED_PATH,
                    trajectory=route,
                    uncertainty=uncertainty,
                    verification=check,
                )
            return ReachabilityResult(
                context=ctx,
                verdict=ReachabilityVerdict.UNKNOWN,
                reason=PlanningTerminationReason.VERIFICATION_FAILED,
                uncertainty=uncertainty,
            )
        return ReachabilityResult(
            context=ctx,
            verdict=ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
            reason=PlanningTerminationReason.VERIFIED_OBSTRUCTION,
            uncertainty=uncertainty,
            obstruction=ObstructionCertificate(
                certificate_id=f"blocked-{ctx.world_version}",
                context=ctx,
                method="cross-section",
                assumptions=("Only the declared synthetic corridor network connects endpoints.",),
                evidence=(EVIDENCE,),
                proof_summary="Every corridor cross-section is blocked.",
            ),
        )


@dataclass
class Scenario:
    initial: SpatialWorldState
    schedule: Schedule
    operations: tuple[EquipmentOperation, ...]
    access: AccessDebtAssessment
    rule: BlockingRule
    replay: TestReplay
    sweep: CorridorSweep
    planner: CorridorPlanner

    def verifier(self) -> ReplayScheduleVerifier:
        return ReplayScheduleVerifier(self.replay, self.planner, self.sweep, model_id="corridors")


def scenario(order: int, *, deliveries: int = 1) -> Scenario:
    walls = tuple(
        ConstructionActivity(
            activity_id=f"wall-{i}",
            name=f"Wall {i}",
            duration_s=1,
            reschedule_penalty_per_s=i + 1,
            latest_finish_s=9,
            completion_effects=(
                GeometryTransformation(
                    effect=GeometryEffect.ADD,
                    frame_id="floor",
                    obstacle_id=f"wall-{i}",
                    footprint=polygon(4.8, i - 0.3, 5.2, i + 0.3),
                ),
            ),
        )
        for i in range(1, order + 1)
    )
    operations = tuple(
        EquipmentOperation(
            operation_id=f"delivery-{i}",
            activity_id=f"delivery-{i}",
            equipment=EquipmentSpec(equipment_id="cart", footprint=polygon(-0.1, -0.1, 0.1, 0.1)),
            frame_id="floor",
            start=pose(0, 0),
            goal=pose(10, 0),
        )
        for i in range(deliveries)
    )
    entries = tuple(ScheduledActivity(activity=wall, start_s=0) for wall in walls)
    transport = tuple(
        ScheduledActivity(
            activity=ConstructionActivity(
                activity_id=op.activity_id, name="Delivery", duration_s=2
            ),
            start_s=3 + 2 * i,
        )
        for i, op in enumerate(operations)
    )
    initial = SpatialWorldState(
        world_id="synthetic-site",
        version=1,
        evidence=(EVIDENCE,),
        occupancy=MetricGrid(
            frame_id="floor",
            origin=point(0, 0),
            resolution_m=1,
            width_cells=1,
            height_cells=1,
            cells=((OccupancyState.FREE,),),
        ),
        uncertainty=UncertaintyReport(),
    )
    replay, planner = TestReplay(), CorridorPlanner(order)
    baseline = Schedule(schedule_id="baseline", activities=entries + transport)

    def assess(subset: tuple[ScheduledActivity, ...]) -> ReachabilityResult:
        schedule = Schedule(schedule_id="counterfactual", activities=subset + transport)
        op = operations[0]
        world = replay.before_operation(initial, schedule, op)
        return planner.assess(
            MotionQuery(world=world, operation=op, model_id="corridors"), timeout_s=1
        )

    full = assess(entries)
    assert full.obstruction is not None
    ids = tuple(wall.activity_id for wall in walls)
    cut = BlockingCutSet(
        activity_ids=ids,
        obstruction=full.obstruction,
        proper_subset_checks=tuple(
            BlockingSubsetCheck(
                applied_activity_ids=tuple(entry.activity.activity_id for entry in subset),
                result=assess(subset),
            )
            for size in range(order)
            for subset in combinations(entries, size)
        ),
    )
    return Scenario(
        initial,
        baseline,
        operations,
        AccessDebtAssessment(
            cut_sets=(cut,), unresolved_cases=(), requested_max_order=order, completed=True
        ),
        BlockingRule(
            initial_world_version=initial.version,
            cut=cut,
            blockers=tuple(Blocker(activity_id=key, active_from_start=True) for key in ids),
        ),
        replay,
        CorridorSweep(),
        planner,
    )


@pytest.mark.parametrize("order", [1, 2, 3])
def test_disjunction_matches_exhaustive_search(order: int) -> None:
    case = scenario(order)
    settings = Settings(horizon_s=9, fixed_activity_ids=("delivery-0",))
    run = CpSatScheduleOptimizer(case.verifier(), settings, (case.rule,)).repair_with_trace(
        case.initial,
        case.schedule,
        case.operations,
        case.access,
        (),
        timeout_s=2,
    )
    exhaustive = min(
        sum((i + 2) * start for i, start in enumerate(starts)) + max(0, max(starts) + 1 - 5)
        for starts in product(range(9), repeat=order)
        if any(start >= 5 for start in starts)
    )
    assert run.outcome.status is RepairStatus.VERIFIED_REPAIR
    assert run.requires_human_approval
    assert run.physical_optimality is PhysicalOptimality.PROVEN_OPTIMAL_UNDER_MODEL
    assert run.iterations[-1].solver_status == "OPTIMAL"
    assert run.iterations[-1].objective is not None
    assert run.iterations[-1].objective.weighted_total == exhaustive
    assert run.iterations[0].added_cuts[0].kind == "blocking_interval_disjunction"
    assert run.outcome.plan is not None
    starts = {e.activity.activity_id: e.start_s for e in run.outcome.plan.candidate.activities}
    assert starts["wall-1"] == 5
    assert all(starts[f"wall-{i}"] == 0 for i in range(2, order + 1))


@pytest.mark.parametrize(
    ("declared_route", "restoration_deadline"), [(False, None), (True, None), (False, 6)]
)
def test_cheaper_opening_and_two_required_deliveries(
    declared_route: bool, restoration_deadline: int | None
) -> None:
    case = scenario(2, deliveries=2)
    option = MitigationOption(
        mitigation_id="opening",
        description="Maintain an opening over both deliveries.",
        addresses_activity_ids=("wall-1",),
        activity=ConstructionActivity(
            activity_id="open",
            name="Open corridor",
            duration_s=1,
            predecessor_ids=("wall-1",),
            latest_finish_s=3,
            completion_effects=(
                GeometryTransformation(
                    effect=GeometryEffect.REMOVE,
                    frame_id="floor",
                    obstacle_id="wall-1",
                ),
            ),
        ),
    )
    restore = MitigationOption(
        mitigation_id="restore",
        description="Restore the wall after both deliveries.",
        addresses_activity_ids=("wall-1",),
        activity=ConstructionActivity(
            activity_id="restore",
            name="Restore wall",
            duration_s=1,
            predecessor_ids=("open",),
            latest_finish_s=restoration_deadline,
            completion_effects=case.schedule.activities[0].activity.completion_effects,
        ),
    )
    options = (option, restore)
    costs = {"opening": 2, "restore": 0}
    dependencies = ("restore",)
    routes: tuple[AlternateRoute, ...] = ()
    if declared_route:
        op = case.operations[0]
        routes = (
            AlternateRoute(
                activity_id="route-setup",
                operation_id=op.operation_id,
                trajectory=Trajectory(
                    trajectory_id="prepared-lane",
                    frame_id="floor",
                    poses=(op.start, pose(0, 1), pose(10, 1), op.goal),
                ),
            ),
        )
        options += (
            MitigationOption(
                mitigation_id="route",
                description="Prepare and verify the declared delivery lane.",
                addresses_activity_ids=("wall-1",),
                activity=ConstructionActivity(
                    activity_id="route-setup",
                    name="Prepare alternate route",
                    duration_s=1,
                    predecessor_ids=("open",),
                ),
            ),
        )
        costs["route"] = 0
        dependencies += ("route",)
    settings = Settings(
        horizon_s=9,
        fixed_activity_ids=(
            ("wall-1", "wall-2", "delivery-0", "delivery-1")
            if restoration_deadline is not None
            else ("delivery-0", "delivery-1")
        ),
        mitigation_costs=costs,
        mitigation_dependencies={"opening": dependencies},
        temporary_openings=(
            TemporaryOpening(
                opening_mitigation_id="opening",
                restoration_mitigation_id="restore",
                obstacle_id="wall-1",
                operation_ids=("delivery-0", "delivery-1"),
            ),
        ),
    )
    verifier = ReplayScheduleVerifier(
        case.replay,
        case.planner,
        case.sweep,
        model_id="corridors",
        alternate_routes=routes,
    )
    run = CpSatScheduleOptimizer(verifier, settings, (case.rule,)).repair_with_trace(
        case.initial,
        case.schedule,
        case.operations,
        case.access,
        options,
        timeout_s=2,
    )
    if restoration_deadline is not None:
        assert run.outcome.status is RepairStatus.SOLVER_INFEASIBLE
        return
    plan = run.outcome.plan
    assert plan is not None
    assert plan.mitigations == options
    placed = {entry.activity.activity_id: entry for entry in plan.candidate.activities}
    assert placed["open"].finish_s <= placed["delivery-0"].start_s
    assert placed["restore"].finish_s == placed["delivery-1"].finish_s
    if declared_route:
        assert plan.revalidation.results[0].trajectory == routes[0].trajectory
    assert plan.candidate == plan.revalidation.schedule
    assert plan.operation_ids == ("delivery-0", "delivery-1")
    assert len({result.context.world_version for result in plan.revalidation.results}) == 2
    assert case.replay.calls[-2:] == [
        (plan.candidate.schedule_id, key) for key in plan.operation_ids
    ]
    assert len(case.sweep.calls) == 2
    assert run.iterations[-1].objective is not None
    exhaustive = min(
        2 * a + 3 * b + (opening is not None) * 2 + max(0, max(a + 1, b + 1, 7) - 7)
        for a, b, opening in product(range(9), range(9), (None, 1, 2))
        if (opening is not None and a + 1 <= opening and (not declared_route or opening <= 1))
        or (opening is None and max(a, b) >= 7)
    )
    assert run.iterations[-1].objective.weighted_total == exhaustive == 2


@pytest.mark.parametrize("failure", ["unknown", "independent-rejection", "timeout", "fixed"])
def test_unresolved_and_infeasible_remain_distinct(failure: str) -> None:
    case = scenario(2)
    if failure == "independent-rejection":
        case.sweep.reject = True
    case.planner.unknown = failure == "unknown"
    fixed = ("delivery-0",) if failure != "fixed" else ("delivery-0", "wall-1", "wall-2")
    optimizer = CpSatScheduleOptimizer(
        case.verifier(),
        Settings(horizon_s=9, fixed_activity_ids=fixed),
        (case.rule,),
    )
    run = optimizer.repair_with_trace(
        case.initial,
        case.schedule,
        case.operations,
        case.access,
        (),
        timeout_s=0 if failure == "timeout" else 2,
    )
    expected = {
        "unknown": RepairStatus.UNRESOLVED,
        "independent-rejection": RepairStatus.UNRESOLVED,
        "timeout": RepairStatus.TIMEOUT,
        "fixed": RepairStatus.SOLVER_INFEASIBLE,
    }
    assert run.outcome.status is expected[failure]
    assert run.outcome.plan is None
    if failure in {"unknown", "independent-rejection"}:
        assert not run.iterations[-1].added_cuts


def test_conflicting_equipment_and_precedence() -> None:
    case = scenario(2)
    *walls, delivery = case.schedule.activities
    task = delivery.activity.model_copy(update={"predecessor_ids": ("wall-1",)})
    schedule = Schedule(
        schedule_id="precedence",
        activities=(
            *walls,
            ScheduledActivity(activity=task, start_s=3),
        ),
    )
    settings = Settings(horizon_s=9, equipment_windows={"delivery-0": ((0, 2),)})
    outcome = CpSatScheduleOptimizer(case.verifier(), settings).repair(
        case.initial,
        schedule,
        case.operations,
        case.access,
        (),
        timeout_s=2,
    )
    assert outcome.status is RepairStatus.SOLVER_INFEASIBLE


def test_conflicting_fixed_resource_demand() -> None:
    case = scenario(2)
    settings = Settings(
        horizon_s=9,
        fixed_activity_ids=("wall-1", "wall-2"),
        resources=(Resource(capacity=1, demands={"wall-1": 1, "wall-2": 1}),),
    )
    outcome = CpSatScheduleOptimizer(case.verifier(), settings).repair(
        case.initial,
        case.schedule,
        case.operations,
        case.access,
        (),
        timeout_s=2,
    )
    assert outcome.status is RepairStatus.SOLVER_INFEASIBLE


def test_temporary_blocker_can_be_removed_before_transport() -> None:
    case = scenario(1)
    wall, delivery = case.schedule.activities
    removal = ConstructionActivity(
        activity_id="remove",
        name="Remove temporary blocker",
        duration_s=1,
        predecessor_ids=("wall-1",),
        reschedule_penalty_per_s=1,
        completion_effects=(
            GeometryTransformation(
                effect=GeometryEffect.REMOVE,
                frame_id="floor",
                obstacle_id="wall-1",
            ),
        ),
    )
    baseline = Schedule(
        schedule_id="temporary-baseline",
        activities=(
            wall,
            delivery,
            ScheduledActivity(activity=removal, start_s=6),
        ),
    )
    rule = BlockingRule(
        initial_world_version=case.initial.version,
        cut=case.rule.cut,
        blockers=(Blocker(activity_id="wall-1", removal_activity_id="remove"),),
    )
    run = CpSatScheduleOptimizer(
        case.verifier(),
        Settings(horizon_s=9, fixed_activity_ids=("wall-1", "delivery-0")),
        (rule,),
    ).repair_with_trace(case.initial, baseline, case.operations, case.access, (), timeout_s=2)
    assert run.outcome.plan is not None
    assert run.outcome.plan.candidate.activities[-1].finish_s == 3
    assert run.iterations[-1].objective is not None
    assert run.iterations[-1].objective.weighted_total == 4


def test_replay_rejects_invalid_transition_after_last_operation() -> None:
    case = scenario(1)
    wall, delivery = case.schedule.activities
    invalid = ConstructionActivity(
        activity_id="invalid",
        name="Remove missing obstacle",
        duration_s=1,
        completion_effects=(
            GeometryTransformation(
                effect=GeometryEffect.REMOVE,
                frame_id="floor",
                obstacle_id="missing",
            ),
        ),
    )
    candidate = Schedule(
        schedule_id="invalid-final-event",
        activities=(
            wall.model_copy(update={"start_s": 5}),
            delivery,
            ScheduledActivity(activity=invalid, start_s=7),
        ),
    )
    report = case.verifier().revalidate(case.initial, candidate, case.operations)
    assert report.results[0].verdict is ReachabilityVerdict.UNKNOWN
    assert not case.sweep.calls


def test_selected_alternate_route_is_independently_swept() -> None:
    case = scenario(2)
    wall_1, wall_2, delivery = case.schedule.activities
    op = case.operations[0]
    route = AlternateRoute(
        activity_id="route-setup",
        operation_id=op.operation_id,
        trajectory=Trajectory(
            trajectory_id="declared-lane",
            frame_id="floor",
            poses=(op.start, pose(0, 1), pose(10, 1), op.goal),
        ),
    )
    setup = ConstructionActivity(activity_id="route-setup", name="Prepare route", duration_s=1)
    candidate = Schedule(
        schedule_id="with-alternate-route",
        activities=(
            wall_1.model_copy(update={"start_s": 5}),
            wall_2,
            delivery,
            ScheduledActivity(activity=setup, start_s=0),
        ),
    )
    verifier = ReplayScheduleVerifier(
        case.replay,
        case.planner,
        case.sweep,
        model_id="corridors",
        alternate_routes=(route,),
    )
    case.planner.unknown = True
    report = verifier.revalidate(case.initial, candidate, case.operations)
    assert report.results[0].trajectory == route.trajectory
    assert case.sweep.calls == [report.results[0].context]
    obstructed = Schedule(
        schedule_id="blocked-alternate-route",
        activities=(wall_1, *candidate.activities[1:]),
    )
    report = verifier.revalidate(case.initial, obstructed, case.operations)
    assert report.results[0].verdict is ReachabilityVerdict.UNKNOWN


def test_exact_counterexamples_when_generalization_has_no_scope() -> None:
    case = scenario(1)
    wall, delivery = case.schedule.activities
    wall = ScheduledActivity(
        activity=wall.activity.model_copy(update={"latest_finish_s": 2}),
        start_s=0,
    )
    baseline = Schedule(schedule_id="bounded-wall", activities=(wall, delivery))
    run = CpSatScheduleOptimizer(
        case.verifier(),
        Settings(horizon_s=9, fixed_activity_ids=("delivery-0",)),
    ).repair_with_trace(case.initial, baseline, case.operations, case.access, (), timeout_s=2)
    assert run.outcome.status is RepairStatus.SOLVER_INFEASIBLE
    assert len(run.iterations) == 3
    assert [step.added_cuts[0].kind for step in run.iterations[:-1]] == [
        "exact_candidate_exclusion",
        "exact_candidate_exclusion",
    ]


def test_cp_sat_search_timeout_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    from ortools.sat.python import cp_model

    solve = cp_model.CpSolver.solve

    def no_search_time(
        solver: cp_model.CpSolver, model: cp_model.CpModel
    ) -> cp_model.CpSolverStatus:
        assert solver.parameters.max_time_in_seconds > 0
        solver.parameters.max_time_in_seconds = 0
        return solve(solver, model)

    monkeypatch.setattr(cp_model.CpSolver, "solve", no_search_time)
    case = scenario(1)
    run = CpSatScheduleOptimizer(case.verifier(), Settings(horizon_s=9)).repair_with_trace(
        case.initial,
        case.schedule,
        case.operations,
        case.access,
        (),
        timeout_s=2,
    )
    assert run.outcome.status is RepairStatus.TIMEOUT
    assert run.iterations[0].solver_status == "UNKNOWN"
    assert run.iterations[0].candidate is None


@pytest.mark.parametrize(
    ("effect", "event_time", "verdict"),
    [
        (GeometryEffect.ADD, 3, ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL),
        (GeometryEffect.ADD, 4, ReachabilityVerdict.UNKNOWN),
        (GeometryEffect.ADD, 5, ReachabilityVerdict.FEASIBLE_UNDER_MODEL),
        (GeometryEffect.REMOVE, 3, ReachabilityVerdict.FEASIBLE_UNDER_MODEL),
        (GeometryEffect.REMOVE, 4, ReachabilityVerdict.UNKNOWN),
        (GeometryEffect.REMOVE, 5, ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL),
    ],
)
def test_geometry_completion_at_transport_boundaries(
    effect: GeometryEffect, event_time: int, verdict: ReachabilityVerdict
) -> None:
    case = scenario(1)
    wall, delivery = case.schedule.activities
    if effect is GeometryEffect.ADD:
        event = ScheduledActivity(activity=wall.activity, start_s=event_time - 1)
        entries = (event, delivery)
    else:
        removal = ConstructionActivity(
            activity_id="remove",
            name="Remove wall",
            duration_s=1,
            completion_effects=(
                GeometryTransformation(
                    effect=effect,
                    frame_id="floor",
                    obstacle_id="wall-1",
                ),
            ),
        )
        entries = (wall, ScheduledActivity(activity=removal, start_s=event_time - 1), delivery)
    candidate = Schedule(schedule_id="boundary", activities=entries)
    report = case.verifier().revalidate(case.initial, candidate, case.operations)
    assert report.results[0].verdict is verdict
    if verdict is ReachabilityVerdict.UNKNOWN:
        assert report.results[0].reason is PlanningTerminationReason.UNSUPPORTED_GEOMETRY


def test_simultaneous_removal_and_addition_of_same_obstacle_is_unknown() -> None:
    case = scenario(1)
    wall, delivery = case.schedule.activities
    removal = ConstructionActivity(
        activity_id="remove",
        name="Remove wall",
        duration_s=1,
        completion_effects=(
            GeometryTransformation(
                effect=GeometryEffect.REMOVE,
                frame_id="floor",
                obstacle_id="wall-1",
            ),
        ),
    )
    candidate = Schedule(
        schedule_id="noncommuting",
        activities=(
            ScheduledActivity(activity=wall.activity, start_s=2),
            ScheduledActivity(activity=removal, start_s=2),
            delivery,
        ),
    )
    report = case.verifier().revalidate(case.initial, candidate, case.operations)
    assert report.results[0].verdict is ReachabilityVerdict.UNKNOWN
    assert not case.sweep.calls


def test_permanent_rule_rejects_undeclared_removal() -> None:
    case = scenario(1)
    removal = ConstructionActivity(
        activity_id="remove",
        name="Remove wall",
        duration_s=1,
        completion_effects=(
            GeometryTransformation(
                effect=GeometryEffect.REMOVE,
                frame_id="floor",
                obstacle_id="wall-1",
            ),
        ),
    )
    baseline = Schedule(
        schedule_id="reopened",
        activities=(
            *case.schedule.activities,
            ScheduledActivity(activity=removal, start_s=6),
        ),
    )
    optimizer = CpSatScheduleOptimizer(
        case.verifier(),
        Settings(horizon_s=9),
        (case.rule,),
    )
    with pytest.raises(ValueError, match="undeclared original geometry transition"):
        optimizer.repair(case.initial, baseline, case.operations, case.access, (), timeout_s=2)


def test_declared_start_of_work_is_stricter_than_completion_only_replay() -> None:
    case = scenario(1)
    wall, delivery = case.schedule.activities
    # A two-second construction activity starts with transport and ends with it.
    wall = ScheduledActivity(activity=wall.activity.model_copy(update={"duration_s": 2}), start_s=3)
    baseline = Schedule(schedule_id="work-zone", activities=(wall, delivery))
    run = CpSatScheduleOptimizer(
        case.verifier(),
        Settings(horizon_s=9, fixed_activity_ids=("wall-1", "delivery-0")),
        (case.rule,),
    ).repair_with_trace(case.initial, baseline, case.operations, case.access, (), timeout_s=2)
    assert run.outcome.status is RepairStatus.UNRESOLVED
    assert run.physical_optimality is PhysicalOptimality.NOT_ESTABLISHED


@pytest.mark.parametrize("seed", range(12))
def test_seeded_disjunction_against_exhaustive_enumeration(seed: int) -> None:
    from ortools.sat.python import cp_model

    from preserve.optimization.model import SchedulingModel

    rng = Random(seed)
    order = rng.randint(1, 3)
    case = scenario(order)
    horizon = 7
    blockers = tuple(
        Blocker(
            activity_id=f"wall-{i}",
            active_from_start=rng.choice((True, False)),
            removal_activity_id="remove" if seed % 2 and i == 1 else None,
        )
        for i in range(1, order + 1)
    )
    entries = tuple(
        ScheduledActivity(
            activity=wall.activity.model_copy(
                update={
                    "duration_s": rng.randint(1, 2),
                    "reschedule_penalty_per_s": rng.randint(1, 7),
                    "latest_finish_s": rng.randint(4, horizon),
                }
            ),
            start_s=0,
        )
        for wall in case.schedule.activities[:-1]
    )
    delivery = case.schedule.activities[-1]
    entries += (
        ScheduledActivity(
            activity=delivery.activity.model_copy(
                update={
                    "duration_s": rng.randint(1, 3),
                    "earliest_start_s": 1,
                    "reschedule_penalty_per_s": 5,
                }
            ),
            start_s=3,
        ),
    )
    if seed % 2:
        entries += (
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="remove",
                    name="Remove first wall",
                    duration_s=1,
                    predecessor_ids=("wall-1",),
                    reschedule_penalty_per_s=3,
                    completion_effects=(
                        GeometryTransformation(
                            effect=GeometryEffect.REMOVE,
                            frame_id="floor",
                            obstacle_id="wall-1",
                        ),
                    ),
                ),
                start_s=6,
            ),
        )
    baseline = Schedule(schedule_id="seeded", activities=entries)
    rule = BlockingRule(initial_world_version=1, cut=case.rule.cut, blockers=blockers)
    model = SchedulingModel(baseline, case.operations, (), Settings(horizon_s=horizon))
    model.validate_rule(rule)
    assert model.add_rule(rule, baseline)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    assert solver.solve(model.model) == cp_model.OPTIMAL
    _, _, objective = model.result(solver, "seeded-result")

    baseline_end = max(entry.finish_s for entry in entries)
    scores = []
    for starts in product(
        *(
            range(
                entry.activity.earliest_start_s,
                min(horizon, entry.activity.latest_finish_s or horizon)
                - entry.activity.duration_s
                + 1,
            )
            for entry in entries
        )
    ):
        ends = tuple(
            start + entry.activity.duration_s for start, entry in zip(starts, entries, strict=True)
        )
        if seed % 2 and starts[-1] < ends[0]:
            continue
        simultaneous = any(
            all(
                (starts[i] if blocker.active_from_start else ends[i]) <= tick
                and (not blocker.removal_activity_id or tick < ends[-1])
                for i, blocker in enumerate(blockers)
            )
            for tick in range(starts[order], ends[order])
        )
        if simultaneous:
            continue
        movement = sum(
            abs(start - entry.start_s) * entry.activity.reschedule_penalty_per_s
            for start, entry in zip(starts, entries, strict=True)
        )
        scores.append(movement + max(0, max(ends) - baseline_end))
    assert objective.weighted_total == min(scores)


def test_solver_optimal_before_iteration_limit_does_not_prove_physical_optimality() -> None:
    case = scenario(2)
    run = CpSatScheduleOptimizer(
        case.verifier(),
        Settings(horizon_s=9, max_iterations=1),
        (case.rule,),
    ).repair_with_trace(case.initial, case.schedule, case.operations, case.access, (), timeout_s=2)
    assert run.iterations[0].solver_status == "OPTIMAL"
    assert run.outcome.status is RepairStatus.UNRESOLVED
    assert run.physical_optimality is PhysicalOptimality.NOT_ESTABLISHED


def test_verified_feasible_solver_incumbent_does_not_prove_optimality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ortools.sat.python import cp_model

    solve = cp_model.CpSolver.solve

    def feasible_status(
        solver: cp_model.CpSolver, model: cp_model.CpModel
    ) -> cp_model.CpSolverStatus:
        assert solve(solver, model) == cp_model.OPTIMAL
        return cp_model.FEASIBLE

    monkeypatch.setattr(cp_model.CpSolver, "solve", feasible_status)
    case = scenario(1)
    run = CpSatScheduleOptimizer(
        case.verifier(),
        Settings(horizon_s=9, fixed_activity_ids=("delivery-0",)),
        (case.rule,),
    ).repair_with_trace(case.initial, case.schedule, case.operations, case.access, (), timeout_s=2)
    assert run.outcome.status is RepairStatus.VERIFIED_REPAIR
    assert run.physical_optimality is PhysicalOptimality.VERIFIED_FEASIBLE
