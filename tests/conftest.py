"""Small synthetic contract fixtures, independent of application algorithms."""

import pytest

from preserve.schemas import (
    EvidenceReference,
    MetricPoint,
    PlanningContext,
    PlanningTerminationReason,
    Polygon2D,
    PoseSE2,
    ReachabilityResult,
    ReachabilityVerdict,
    Trajectory,
    TrajectoryVerificationReport,
    UncertaintyReport,
)


@pytest.fixture
def square() -> Polygon2D:
    return Polygon2D(
        exterior=tuple(MetricPoint(x_m=x, y_m=y) for x, y in ((0, 0), (2, 0), (2, 2), (0, 2)))
    )


@pytest.fixture
def evidence() -> EvidenceReference:
    return EvidenceReference(
        evidence_id="fixture", source_uri="fixture://test", description="Synthetic fixture"
    )


@pytest.fixture
def verified(evidence: EvidenceReference) -> ReachabilityResult:
    context = PlanningContext(
        world_id="site",
        world_version=1,
        operation_id="delivery",
        model_id="planar",
        frame_id="floor",
    )
    trajectory = Trajectory(
        trajectory_id="path",
        frame_id="floor",
        poses=(PoseSE2(position=MetricPoint(x_m=0, y_m=0), yaw_rad=0),),
    )
    report = TrajectoryVerificationReport(
        context=context,
        trajectory_id=trajectory.trajectory_id,
        verifier_id="fixture-verifier",
        swept_motion_verified=True,
        minimum_clearance_m=0.2,
        evidence=(evidence,),
        explanation="Synthetic verification contract fixture",
    )
    return ReachabilityResult(
        context=context,
        verdict=ReachabilityVerdict.FEASIBLE_UNDER_MODEL,
        reason=PlanningTerminationReason.VERIFIED_PATH,
        trajectory=trajectory,
        verification=report,
        uncertainty=UncertaintyReport(),
    )
