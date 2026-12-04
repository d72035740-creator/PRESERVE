import pytest
from pydantic import ValidationError

from preserve.interfaces import RepairOutcome, RepairStatus
from preserve.schemas import (
    BlockingCutSet,
    BlockingSubsetCheck,
    ConstructionActivity,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    ObstructionCertificate,
    PlanningTerminationReason,
    ReachabilityResult,
    ReachabilityVerdict,
    Schedule,
    ScheduledActivity,
    ScheduleRepairPlan,
    ScheduleRevalidationReport,
)


@pytest.fixture
def certificate(
    verified: ReachabilityResult, evidence: EvidenceReference
) -> ObstructionCertificate:
    return ObstructionCertificate(
        certificate_id="blocked",
        context=verified.context.model_copy(update={"world_version": 4}),
        method="fixture-proof",
        assumptions=("Synthetic planar setup",),
        evidence=(evidence,),
        proof_summary="Synthetic obstruction contract fixture",
    )


def test_verified_result_requires_independent_report(verified: ReachabilityResult) -> None:
    assert ReachabilityResult.model_validate_json(verified.model_dump_json()) == verified
    data = verified.model_dump()
    with pytest.raises(ValidationError, match="independent swept-path"):
        ReachabilityResult.model_validate(data | {"verification": None})
    report = data["verification"] | {"trajectory_id": "unrelated"}
    with pytest.raises(ValidationError, match="independent swept-path"):
        ReachabilityResult.model_validate(data | {"verification": report})


@pytest.mark.parametrize(
    "reason",
    (
        PlanningTerminationReason.TIMEOUT,
        PlanningTerminationReason.SEARCH_EXHAUSTED,
        PlanningTerminationReason.DISCRETIZATION_LIMIT,
        PlanningTerminationReason.MISSING_EVIDENCE,
        PlanningTerminationReason.UNSUPPORTED_GEOMETRY,
    ),
)
def test_unresolved_reasons_cannot_claim_infeasibility(
    verified: ReachabilityResult, reason: PlanningTerminationReason
) -> None:
    unknown = ReachabilityResult(
        context=verified.context,
        verdict=ReachabilityVerdict.UNKNOWN,
        reason=reason,
        uncertainty=verified.uncertainty,
    )
    with pytest.raises(ValidationError, match="requires a matching obstruction"):
        ReachabilityResult.model_validate(
            unknown.model_dump() | {"verdict": ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL}
        )


def test_certified_obstruction(
    verified: ReachabilityResult, certificate: ObstructionCertificate
) -> None:
    result = ReachabilityResult(
        context=certificate.context,
        verdict=ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
        reason=PlanningTerminationReason.VERIFIED_OBSTRUCTION,
        obstruction=certificate,
        uncertainty=verified.uncertainty,
    )
    assert ReachabilityResult.model_validate_json(result.model_dump_json()) == result


def test_collective_blocking_requires_all_proper_subsets(
    verified: ReachabilityResult, certificate: ObstructionCertificate
) -> None:
    witnesses = tuple(
        BlockingSubsetCheck(
            applied_activity_ids=subset,
            result=ReachabilityResult.model_validate(
                verified.model_dump()
                | {
                    "context": verified.context.model_dump() | {"world_version": version},
                    "verification": verified.model_dump()["verification"]
                    | {"context": verified.context.model_dump() | {"world_version": version}},
                }
            ),
        )
        for version, subset in enumerate(((), ("wall-a",), ("wall-b",)), start=1)
    )
    cut = BlockingCutSet(
        activity_ids=("wall-a", "wall-b"), obstruction=certificate, proper_subset_checks=witnesses
    )
    assert BlockingCutSet.model_validate_json(cut.model_dump_json()) == cut
    with pytest.raises(ValidationError, match="every proper subset"):
        BlockingCutSet(
            activity_ids=cut.activity_ids,
            obstruction=certificate,
            proper_subset_checks=witnesses[1:],
        )


def test_invalid_temporal_and_geometry_references() -> None:
    first = ConstructionActivity(activity_id="delivery", name="Deliver", duration_s=10)
    second = ConstructionActivity(
        activity_id="wall", name="Wall", duration_s=3, predecessor_ids=("delivery",)
    )
    deliver = ScheduledActivity(activity=first, start_s=0)
    wall = ScheduledActivity(activity=second, start_s=9)
    with pytest.raises(ValidationError, match="precedence violated"):
        Schedule(schedule_id="project", activities=(deliver, wall))
    with pytest.raises(ValidationError, match="unknown predecessor"):
        Schedule(schedule_id="project", activities=(wall,))
    with pytest.raises(ValidationError, match="unique"):
        Schedule(schedule_id="project", activities=(deliver, deliver))
    with pytest.raises(ValidationError, match="availability"):
        ConstructionActivity(
            activity_id="late", name="Late", duration_s=5, earliest_start_s=2, latest_finish_s=6
        )
    with pytest.raises(ValidationError, match="add requires"):
        GeometryTransformation(effect=GeometryEffect.ADD, frame_id="floor", obstacle_id="wall")


def test_repair_binds_revalidation_to_candidate(
    verified: ReachabilityResult, evidence: EvidenceReference
) -> None:
    activity = ConstructionActivity(activity_id="deliver", name="Deliver", duration_s=10)
    schedule = Schedule(
        schedule_id="original", activities=(ScheduledActivity(activity=activity, start_s=1),)
    )
    candidate = Schedule(
        schedule_id="candidate", activities=(ScheduledActivity(activity=activity, start_s=20),)
    )
    report = ScheduleRevalidationReport(
        schedule=candidate, results=(verified,), verifier_id="replay", evidence=(evidence,)
    )
    repair = ScheduleRepairPlan(
        original=schedule, candidate=candidate, operation_ids=("delivery",), revalidation=report
    )
    assert ScheduleRepairPlan.model_validate_json(repair.model_dump_json()) == repair
    with pytest.raises(ValidationError, match="exact candidate"):
        ScheduleRepairPlan(
            original=schedule, candidate=schedule, operation_ids=("delivery",), revalidation=report
        )
    with pytest.raises(ValidationError, match="declared required"):
        ScheduleRepairPlan(
            original=schedule, candidate=candidate, operation_ids=("other",), revalidation=report
        )
    with pytest.raises(ValidationError, match="only a verified repair"):
        RepairOutcome(status=RepairStatus.TIMEOUT, plan=repair, detail="Synthetic timeout")
