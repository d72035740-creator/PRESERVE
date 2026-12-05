"""Unit tests for temporal reasoning with injected assessors."""

from collections.abc import Callable

import pytest
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from preserve.interfaces import MotionQuery
from preserve.schemas import (
    ConstructionActivity,
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    MetricGrid,
    MetricPoint,
    ObstructionCertificate,
    OccupancyState,
    PlanningContext,
    Polygon2D,
    PoseSE2,
    ReachabilityResult,
    Schedule,
    ScheduledActivity,
    SpatialWorldState,
    Trajectory,
    TrajectoryVerificationReport,
    UncertaintyReport,
    WorldObstacle,
)
from preserve.schemas import (
    PlanningTerminationReason as Reason,
)
from preserve.schemas import (
    ReachabilityVerdict as Verdict,
)
from preserve.temporal import BlockingSetDiscovery, DiscoveryReport, ReplayError, TemporalSimulator

EVIDENCE = (
    EvidenceReference(
        evidence_id="synthetic", source_uri="urn:preserve:test", description="Synthetic test input"
    ),
)
CLOSED = "Closed rectangular workspace with planar motion."


def rect(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        exterior=tuple(
            MetricPoint(x_m=x, y_m=y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        )
    )


def pose(x: float, y: float) -> PoseSE2:
    return PoseSE2(position=MetricPoint(x_m=x, y_m=y), yaw_rad=0.0)


def operation(activity: str = "delivery") -> EquipmentOperation:
    return EquipmentOperation(
        operation_id=f"move-{activity}",
        activity_id=activity,
        frame_id="site",
        equipment=EquipmentSpec(equipment_id="unit", footprint=rect(-0.6, -0.4, 0.6, 0.4)),
        start=pose(1.5, 3.0),
        goal=pose(8.5, 3.0),
    )


def world(*obstacles: WorldObstacle) -> SpatialWorldState:
    return SpatialWorldState(
        world_id="site",
        version=1,
        occupancy=MetricGrid(
            frame_id="site",
            origin=MetricPoint(x_m=0.0, y_m=0.0),
            resolution_m=1.0,
            width_cells=10,
            height_cells=6,
            cells=((OccupancyState.FREE,) * 10,) * 6,
        ),
        obstacles=obstacles,
        assumptions=(CLOSED,),
        uncertainty=UncertaintyReport(),
    )


def entry(name: str, start: int, effect: GeometryTransformation | None = None) -> ScheduledActivity:
    return ScheduledActivity(
        start_s=start,
        activity=ConstructionActivity(
            activity_id=name,
            name=name,
            duration_s=2,
            completion_effects=(effect,) if effect else (),
        ),
    )


def add(name: str, footprint: Polygon2D | None = None, start: int = 0) -> ScheduledActivity:
    return entry(
        name,
        start,
        GeometryTransformation(
            effect=GeometryEffect.ADD,
            frame_id="site",
            obstacle_id=name,
            footprint=footprint or rect(4.0, 0.0, 5.0, 6.0),
        ),
    )


def remove(name: str, target: str, start: int) -> ScheduledActivity:
    return entry(
        name,
        start,
        GeometryTransformation(
            effect=GeometryEffect.REMOVE,
            frame_id="site",
            obstacle_id=target,
        ),
    )


def schedule(*activities: ScheduledActivity) -> Schedule:
    return Schedule(schedule_id="schedule", activities=(*activities, entry("delivery", 10)))


def result(
    query: MotionQuery,
    verdict: Verdict,
    *,
    poses: tuple[PoseSE2, ...] = (),
    proof: str = "Scripted test verdict.",
) -> ReachabilityResult:
    context = PlanningContext(
        world_id=query.world.world_id,
        world_version=query.world.version,
        operation_id=query.operation.operation_id,
        model_id=query.model_id,
        frame_id=query.operation.frame_id,
    )
    uncertainty = UncertaintyReport()
    if verdict is Verdict.UNKNOWN:
        return ReachabilityResult(
            context=context, uncertainty=uncertainty, verdict=verdict, reason=Reason.TIMEOUT
        )
    if verdict is Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL:
        return ReachabilityResult(
            context=context,
            uncertainty=uncertainty,
            verdict=verdict,
            reason=Reason.VERIFIED_OBSTRUCTION,
            obstruction=ObstructionCertificate(
                certificate_id="test-cut",
                context=context,
                method="test-model",
                assumptions=(CLOSED,),
                evidence=EVIDENCE,
                proof_summary=proof,
            ),
        )
    return ReachabilityResult(
        context=context,
        uncertainty=uncertainty,
        verdict=verdict,
        reason=Reason.VERIFIED_PATH,
        trajectory=Trajectory(
            trajectory_id="route",
            frame_id=context.frame_id,
            poses=poses or (query.operation.start, query.operation.goal),
        ),
        verification=TrajectoryVerificationReport(
            context=context,
            trajectory_id="route",
            verifier_id="test-verifier",
            swept_motion_verified=True,
            evidence=EVIDENCE,
            explanation=proof,
        ),
    )


class ScriptedPlanner:
    def __init__(self, rule: Callable[[frozenset[str]], Verdict]) -> None:
        self.rule = rule
        self.calls: list[frozenset[str]] = []

    def assess(self, query: MotionQuery, *, timeout_s: float) -> ReachabilityResult:
        assert timeout_s > 0
        ids = frozenset(obstacle.obstacle_id for obstacle in query.world.obstacles)
        self.calls.append(ids)
        return result(query, self.rule(ids))


def blocker_rule(*cuts: str) -> Callable[[frozenset[str]], Verdict]:
    return lambda ids: (
        Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL
        if any(set(cut) <= ids for cut in cuts)
        else Verdict.FEASIBLE_UNDER_MODEL
    )


class CorridorGeometryAssessor:
    """Limited geometric assessor for the planar fixture, used only in this unit test."""

    def assess(self, query: MotionQuery, *, timeout_s: float) -> ReachabilityResult:
        assert timeout_s > 0
        grid = query.world.occupancy
        width = grid.width_cells * grid.resolution_m
        height = grid.height_cells * grid.resolution_m
        boundary = box(0, 0, width, height)
        occupied = unary_union(
            [
                Polygon([(p.x_m, p.y_m) for p in obstacle.footprint.exterior])
                for obstacle in query.world.obstacles
            ]
        )
        start, goal = query.operation.start, query.operation.goal
        # A fully occupied vertical cross-section disconnects even point motion.
        for x in sorted({obstacle.footprint.exterior[0].x_m for obstacle in query.world.obstacles}):
            if start.position.x_m < x < goal.position.x_m and occupied.covers(
                LineString(((x, 0), (x, height)))
            ):
                return result(
                    query,
                    Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
                    proof=f"Occupied geometry covers x={x} across the closed workspace.",
                )
        footprint = query.operation.equipment.footprint
        xs = [p.x_m for p in footprint.exterior]
        ys = [p.y_m for p in footprint.exterior]
        for y in (start.position.y_m, *(i + 0.5 for i in range(grid.height_cells))):
            path = (start, pose(start.position.x_m, y), pose(goal.position.x_m, y), goal)
            # The swept volume of each axis-aligned translation is exactly this rectangle.
            sweeps = (
                box(
                    min(a.position.x_m, b.position.x_m) + min(xs),
                    min(a.position.y_m, b.position.y_m) + min(ys),
                    max(a.position.x_m, b.position.x_m) + max(xs),
                    max(a.position.y_m, b.position.y_m) + max(ys),
                )
                for a, b in zip(path, path[1:], strict=False)
            )
            if all(boundary.covers(sweep) and occupied.disjoint(sweep) for sweep in sweeps):
                return result(
                    query,
                    Verdict.FEASIBLE_UNDER_MODEL,
                    poses=path,
                    proof="Each exact rectangular sweep stays within bounds and clears obstacles.",
                )
        return result(query, Verdict.UNKNOWN)


def corridor_fixture() -> tuple[SpatialWorldState, Schedule, EquipmentOperation]:
    initial = world(WorldObstacle(obstacle_id="central", footprint=rect(3, 2, 7, 4)))
    plan = schedule(add("A", rect(4.8, 0, 5.2, 2)), add("B", rect(4.8, 4, 5.2, 6)))
    return initial, plan, operation()


def test_common_corridors_from_geometry() -> None:
    initial, plan, move = corridor_fixture()
    engine = BlockingSetDiscovery(CorridorGeometryAssessor(), model_id="closed-planar")
    report = engine.analyze(initial, plan, (move,), timeout_s=2)
    assert [debt.status for debt in report.operations] == ["confirmed"]
    (evidence,) = report.evidence
    assert evidence.cut_set.activity_ids == ("A", "B")
    assert evidence.candidate_deferrals == ("A", "B")
    checks = {
        check.applied_activity_ids: check.result for check in evidence.cut_set.proper_subset_checks
    }
    assert set(checks) == {(), ("A",), ("B",)}
    assert checks[("A",)].trajectory.poses[1].position.y_m > 4
    assert checks[("B",)].trajectory.poses[1].position.y_m < 2
    assert DiscoveryReport.model_validate_json(report.model_dump_json()) == report
    assert report.planner_calls == 4
    assert report.assessment.completed and not report.assessment.unresolved_cases


@pytest.mark.parametrize("monotone", [False, True])
def test_independent_and_collective_minimal_sets(monotone: bool) -> None:
    planner = ScriptedPlanner(blocker_rule("A", "B", "CD"))
    engine = BlockingSetDiscovery(planner, model_id="test", assume_monotone=monotone)
    report = engine.analyze(
        world(),
        schedule(*(add(name) for name in "ABCD")),
        (operation(),),
        max_order=4,
        timeout_s=2,
    )
    assert [cut.activity_ids for cut in report.assessment.cut_sets] == [("A",), ("B",), ("C", "D")]
    assert report.planner_calls == (7 if monotone else 16)
    assert len(planner.calls) == len(set(planner.calls))


def test_third_order_has_every_proper_subset() -> None:
    engine = BlockingSetDiscovery(ScriptedPlanner(blocker_rule("ABC")), model_id="test")
    report = engine.analyze(
        world(),
        schedule(*(add(name) for name in "ABC")),
        (operation(),),
        max_order=3,
        timeout_s=2,
    )
    (cut,) = report.assessment.cut_sets
    assert cut.activity_ids == ("A", "B", "C")
    assert {check.applied_activity_ids for check in cut.proper_subset_checks} == {
        (),
        ("A",),
        ("B",),
        ("C",),
        ("A", "B"),
        ("A", "C"),
        ("B", "C"),
    }


def test_removal_restores_access_and_disables_pruning() -> None:
    initial = world()
    plan = schedule(add("A"), remove("clear", "A", 2), add("B"))
    planner = ScriptedPlanner(blocker_rule("A"))
    engine = BlockingSetDiscovery(planner, model_id="test", assume_monotone=True)
    report = engine.analyze(initial, plan, (operation(),), timeout_s=2)
    assert report.operations[0].status == "no_loss"
    assert report.operations[0].scheduled.result.verdict is Verdict.FEASIBLE_UNDER_MODEL
    assert [event.activity_id for event in report.operations[0].scheduled.snapshot.events] == [
        "A",
        "B",
        "clear",
    ]
    assert [cut.activity_ids for cut in report.assessment.cut_sets] == [("A",)]
    assert planner.calls.count(frozenset()) == 2
    assert any("invalid removal" in case.detail for case in report.assessment.unresolved_cases)
    assert initial.obstacles == ()


def test_unknown_immediate_subset_precludes_certifying_minimality() -> None:
    planner = ScriptedPlanner(
        lambda ids: Verdict.UNKNOWN if ids == {"A"} else blocker_rule("AB")(ids)
    )
    report = BlockingSetDiscovery(planner, model_id="test").analyze(
        world(), schedule(add("A"), add("B")), (operation(),), timeout_s=2
    )
    assert report.operations[0].status == "confirmed"
    assert report.assessment.cut_sets == ()
    assert {case.activity_ids for case in report.assessment.unresolved_cases} == {
        ("A",),
        ("A", "B"),
    }


@pytest.mark.parametrize("unknown_baseline", [True, False])
def test_unknown_scheduled_or_baseline_is_possible(unknown_baseline: bool) -> None:
    planner = ScriptedPlanner(
        lambda ids: Verdict.UNKNOWN if bool(ids) != unknown_baseline else blocker_rule("A")(ids)
    )
    report = BlockingSetDiscovery(planner, model_id="test").analyze(
        world(), schedule(add("A")), (operation(),), timeout_s=2
    )
    assert report.operations[0].status == "possible"
    assert report.assessment.cut_sets == ()
    assert report.assessment.unresolved_cases


def test_candidate_budget_preserves_completed_evidence() -> None:
    report = BlockingSetDiscovery(
        ScriptedPlanner(blocker_rule("A", "B")), model_id="test", max_candidates=1
    ).analyze(world(), schedule(add("A"), add("B")), (operation(),), timeout_s=2)
    assert report.candidate_visits == 1
    assert report.planner_calls == 3
    assert report.budget_exhausted and not report.assessment.completed
    assert [cut.activity_ids for cut in report.assessment.cut_sets] == [("A",)]
    assert report.assessment.unresolved_cases[0].activity_ids == ("B",)


def test_completion_boundary_multiple_operations_and_late_activities() -> None:
    initial = world()
    plan = schedule(add("A", start=8), add("late", start=12), entry("early", 5))
    report = BlockingSetDiscovery(ScriptedPlanner(blocker_rule("A")), model_id="test").analyze(
        initial, plan, (operation("early"), operation()), timeout_s=2
    )
    assert [debt.status for debt in report.operations] == ["no_loss", "confirmed"]
    early, late = report.operations
    assert early.scheduled.snapshot.world is initial
    assert late.scheduled.snapshot.at_s == 10
    assert [item.obstacle_id for item in late.scheduled.snapshot.world.obstacles] == ["A"]
    assert initial.obstacles == ()


def test_simultaneous_noncommuting_effects_report_unknown() -> None:
    plan = schedule(add("A"), remove("clear", "A", 0))
    initial = world()
    with pytest.raises(ReplayError, match="simultaneous"):
        TemporalSimulator().before_operation(initial, plan, operation())
    report = BlockingSetDiscovery(ScriptedPlanner(blocker_rule("A")), model_id="test").analyze(
        initial, plan, (operation(),), timeout_s=2
    )
    assert report.operations[0].status == "possible"


def test_during_transport_is_unresolved() -> None:
    plan = schedule(add("A"), remove("clear", "A", 9))
    report = BlockingSetDiscovery(ScriptedPlanner(blocker_rule("A")), model_id="test").analyze(
        world(),
        plan,
        (operation(),),
        timeout_s=2,
    )
    assert report.operations[0].changes_during_operation == ("clear",)
    assert report.operations[0].status == "possible"
    assert report.assessment.cut_sets == ()


def test_simultaneous_independent_effects_are_deterministic() -> None:
    initial = world()
    simulator = TemporalSimulator()
    first = simulator.snapshot(initial, schedule(add("B"), add("A")), operation())
    second = simulator.snapshot(initial, schedule(add("A"), add("B")), operation())
    assert first == second
    assert [event.activity_id for event in first.events] == ["A", "B"]
    assert first.world.version != initial.version


def test_nonmonotone_minimality_checks_smaller_than_immediate_subsets() -> None:
    initial = world(WorldObstacle(obstacle_id="X", footprint=rect(3, 2, 7, 4)))
    plan = schedule(add("A"), add("B"), remove("clear", "X", 2))
    blocked_states = {frozenset({"A", "X"}), frozenset({"A", "B"})}
    planner = ScriptedPlanner(
        lambda ids: (
            Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL
            if ids in blocked_states
            else Verdict.FEASIBLE_UNDER_MODEL
        )
    )
    report = BlockingSetDiscovery(planner, model_id="test", assume_monotone=True).analyze(
        initial, plan, (operation(),), max_order=3, timeout_s=2
    )
    assert report.operations[0].status == "confirmed"
    assert [cut.activity_ids for cut in report.assessment.cut_sets] == [("A",)]
    assert report.planner_calls == 8


def test_wrong_planner_revision_remains_unresolved() -> None:
    class WrongRevisionPlanner(ScriptedPlanner):
        def assess(self, query: MotionQuery, *, timeout_s: float) -> ReachabilityResult:
            wrong_world = query.world.model_copy(update={"version": query.world.version + 1})
            wrong_query = query.model_copy(update={"world": wrong_world})
            return super().assess(wrong_query, timeout_s=timeout_s)

    report = BlockingSetDiscovery(WrongRevisionPlanner(blocker_rule("A")), model_id="test").analyze(
        world(), schedule(add("A")), (operation(),), timeout_s=2
    )
    assert report.operations[0].status == "possible"
    assert report.assessment.cut_sets == ()
    assert all("mismatched context" in case.detail for case in report.assessment.unresolved_cases)


def test_deadline_bounds_new_planner_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 0.0

    class SlowPlanner(ScriptedPlanner):
        def assess(self, query: MotionQuery, *, timeout_s: float) -> ReachabilityResult:
            nonlocal now
            now += timeout_s + 1
            return super().assess(query, timeout_s=timeout_s)

    monkeypatch.setattr("preserve.temporal.debt.monotonic", lambda: now)
    report = BlockingSetDiscovery(SlowPlanner(blocker_rule("A")), model_id="test").analyze(
        world(), schedule(add("A")), (operation(),), timeout_s=2
    )
    assert report.planner_calls == 1
    assert report.operations[0].status == "possible"
    assert not report.assessment.completed and report.budget_exhausted
