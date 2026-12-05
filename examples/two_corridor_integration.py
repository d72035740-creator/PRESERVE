"""Run with python -m examples.two_corridor_integration from the repository root."""

from dataclasses import dataclass

from preserve.interfaces import MotionQuery
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import (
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
    OccupancyState,
    Polygon2D,
    PoseSE2,
    ReachabilityResult,
    Schedule,
    ScheduledActivity,
    ScheduleRepairPlan,
    ScheduleRevalidationReport,
    SpatialWorldState,
    UncertaintyReport,
    WorldObstacle,
)

MODEL_ID = "holonomic-se2-v1"
FRAME = "site"
WALLS = ("wall-A", "wall-B")


def rectangle(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        exterior=tuple(
            MetricPoint(x_m=x, y_m=y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        ),
    )


def fixture() -> tuple[SpatialWorldState, Schedule, EquipmentOperation]:
    """Build a synthetic producer snapshot. The two wall additions are staggered."""
    ref = EvidenceReference(
        evidence_id="two-corridor-layout",
        source_uri="urn:preserve:example:two-corridor",
        description="Synthetic 8 by 6 metre floor with independent upper and lower routes",
    )
    world = SpatialWorldState(
        world_id="two-corridor",
        version=1,
        occupancy=MetricGrid(
            frame_id=FRAME,
            origin=MetricPoint(x_m=0, y_m=0),
            resolution_m=0.5,
            width_cells=16,
            height_cells=12,
            cells=((OccupancyState.FREE,) * 16,) * 12,
        ),
        obstacles=(WorldObstacle(obstacle_id="divider", footprint=rectangle(3, 1.5, 5, 4.5)),),
        evidence=(ref,),
        uncertainty=UncertaintyReport(assumptions=("Synthetic floor geometry.",)),
    )
    wall_entries = tuple(
        ScheduledActivity(
            activity=ConstructionActivity(
                activity_id=wall,
                name=f"Install {wall}",
                duration_s=10,
                completion_effects=(
                    GeometryTransformation(
                        effect=GeometryEffect.ADD,
                        frame_id=FRAME,
                        obstacle_id=wall,
                        footprint=body,
                    ),
                ),
            ),
            start_s=start,
        )
        for wall, body, start in zip(
            WALLS,
            (rectangle(3, 4.5, 3.5, 6), rectangle(4.5, 0, 5, 1.5)),
            (0, 10),
            strict=True,
        )
    )
    delivery = ScheduledActivity(
        activity=ConstructionActivity(
            activity_id="delivery", name="Deliver equipment", duration_s=5
        ),
        start_s=20,
    )
    operation = EquipmentOperation(
        operation_id="move-equipment",
        activity_id="delivery",
        equipment=EquipmentSpec(
            equipment_id="crated-equipment",
            footprint=rectangle(-0.4, -0.3, 0.4, 0.3),
        ),
        frame_id=FRAME,
        start=PoseSE2(position=MetricPoint(x_m=1, y_m=3), yaw_rad=0),
        goal=PoseSE2(position=MetricPoint(x_m=7, y_m=3), yaw_rad=0),
    )
    schedule = Schedule(schedule_id="both-walls-first", activities=(*wall_entries, delivery))
    return world, schedule, operation


def snapshot(
    initial: SpatialWorldState, entries: tuple[ScheduledActivity, ...], version: int
) -> SpatialWorldState:
    """Replay distinct additions in this fixture. Sprint 1C supplies general replay."""
    additions = []
    for entry in entries:
        for effect in entry.activity.completion_effects:
            if effect.effect != GeometryEffect.ADD or effect.footprint is None:
                raise ValueError("this example replays only obstacle additions")
            if effect.frame_id != initial.occupancy.frame_id:
                raise ValueError("effect frame must match the producer snapshot")
            additions.append(
                WorldObstacle(obstacle_id=effect.obstacle_id, footprint=effect.footprint)
            )
    return SpatialWorldState(
        world_id=initial.world_id,
        version=version,
        occupancy=initial.occupancy,
        obstacles=(*initial.obstacles, *additions),
        observation_ids=initial.observation_ids,
        evidence=initial.evidence,
        uncertainty=initial.uncertainty,
        assumptions=initial.assumptions,
    )


@dataclass(frozen=True)
class Example:
    assessments: dict[tuple[str, ...], tuple[MotionQuery, ReachabilityResult]]
    cut_set: BlockingCutSet
    repairs: tuple[ScheduleRepairPlan, ...]


def run() -> Example:
    initial, original, operation = fixture()
    # Exercise the same strict wire boundary a Sprint 1A producer can use.
    initial = SpatialWorldState.model_validate_json(initial.model_dump_json())
    planner = LatticeMotionPlanner()
    subsets = ((), (WALLS[0],), (WALLS[1],), WALLS)
    assessments = {}
    for version, subset in enumerate(subsets, start=1):
        completed = tuple(e for e in original.activities if e.activity.activity_id in subset)
        current = snapshot(initial, completed, version)
        query = MotionQuery(world=current, operation=operation, model_id=MODEL_ID)
        assessments[subset] = query, planner.assess(query, timeout_s=10)

    obstruction = assessments[WALLS][1].obstruction
    if obstruction is None:
        raise RuntimeError("expected the complete blocking set to have an obstruction")
    cut_set = BlockingCutSet(
        activity_ids=WALLS,
        obstruction=obstruction,
        proper_subset_checks=tuple(
            BlockingSubsetCheck(applied_activity_ids=subset, result=assessments[subset][1])
            for subset in subsets[:-1]
        ),
    )

    # These are two proposed schedules for Sprint 1D, each replayed at delivery start.
    verifier = SweptMotionVerifier()
    repairs = []
    for delayed in WALLS:
        # Both activities share the original definitions. Delivery stays at t=20.
        candidate = Schedule(
            schedule_id=f"delay-{delayed}",
            activities=tuple(
                ScheduledActivity(activity=e.activity, start_s=25)
                if e.activity.activity_id == delayed
                else e
                for e in original.activities
            ),
        )
        delivery = next(e for e in candidate.activities if e.activity.activity_id == "delivery")
        completed = tuple(e for e in candidate.activities if e.finish_s <= delivery.start_s)
        remaining = tuple(e.activity.activity_id for e in completed)
        previous_query, _ = assessments[remaining]
        replay = snapshot(initial, completed, previous_query.world.version)
        query = MotionQuery(world=replay, operation=operation, model_id=MODEL_ID)
        result = planner.assess(query, timeout_s=10)
        if result.trajectory is None:
            raise RuntimeError("a proposed schedule needs an independently verified trajectory")
        report = verifier.verify(query, result.trajectory)
        if not report.swept_motion_verified:
            raise RuntimeError(report.explanation)
        verified = ReachabilityResult.model_validate(
            {
                **dict(result),
                "verification": report,
            }
        )
        repairs.append(
            ScheduleRepairPlan(
                original=original,
                candidate=candidate,
                operation_ids=(operation.operation_id,),
                revalidation=ScheduleRevalidationReport(
                    schedule=candidate,
                    verifier_id="two-corridor-replay",
                    results=(verified,),
                    evidence=report.evidence,
                ),
            )
        )
    return Example(assessments, cut_set, tuple(repairs))


if __name__ == "__main__":
    example = run()
    for subset, (_, assessment) in example.assessments.items():
        print(subset or "baseline", assessment.verdict.value)
    for repair in example.repairs:
        print(repair.candidate.schedule_id, repair.revalidation.results[0].verdict.value)
