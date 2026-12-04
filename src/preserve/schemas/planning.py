"""Planning outcomes and separately produced verification and obstruction evidence."""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, model_validator

from .base import Contract, Identifier, Nonnegative, PositiveInt, Text
from .evidence import Evidence, UncertaintyReport
from .spatial import EquipmentSpec, PoseSE2


class ReachabilityVerdict(StrEnum):
    FEASIBLE_UNDER_MODEL = "FEASIBLE_UNDER_MODEL"
    CERTIFIED_INFEASIBLE_UNDER_MODEL = "CERTIFIED_INFEASIBLE_UNDER_MODEL"
    UNKNOWN = "UNKNOWN"


class PlanningTerminationReason(StrEnum):
    VERIFIED_PATH = "VERIFIED_PATH"
    VERIFIED_OBSTRUCTION = "VERIFIED_OBSTRUCTION"
    SEARCH_EXHAUSTED = "SEARCH_EXHAUSTED"
    TIMEOUT = "TIMEOUT"
    DISCRETIZATION_LIMIT = "DISCRETIZATION_LIMIT"
    MISSING_EVIDENCE = "MISSING_EVIDENCE"
    UNSUPPORTED_GEOMETRY = "UNSUPPORTED_GEOMETRY"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"


class EquipmentOperation(Contract):
    operation_id: Identifier
    activity_id: Identifier
    equipment: EquipmentSpec
    frame_id: Identifier
    start: PoseSE2
    goal: PoseSE2


class Trajectory(Contract):
    trajectory_id: Identifier
    frame_id: Identifier
    poses: Annotated[tuple[PoseSE2, ...], Field(min_length=1)]


class PlanningContext(Contract):
    world_id: Identifier
    world_version: PositiveInt
    operation_id: Identifier
    model_id: Identifier
    frame_id: Identifier


class TrajectoryVerificationReport(Contract):
    context: PlanningContext
    trajectory_id: Identifier
    verifier_id: Identifier
    swept_motion_verified: bool
    minimum_clearance_m: Nonnegative | None = None
    evidence: Evidence
    explanation: Text

    @model_validator(mode="after")
    def validate_clearance(self) -> Self:
        if not self.swept_motion_verified and self.minimum_clearance_m is not None:
            raise ValueError("clearance is only reported for a verified sweep")
        return self


class ObstructionCertificate(Contract):
    certificate_id: Identifier
    context: PlanningContext
    method: Identifier
    assumptions: Annotated[tuple[Text, ...], Field(min_length=1)]
    evidence: Evidence
    proof_summary: Text


class ReachabilityResult(Contract):
    context: PlanningContext
    verdict: ReachabilityVerdict
    reason: PlanningTerminationReason
    uncertainty: UncertaintyReport
    trajectory: Trajectory | None = None
    verification: TrajectoryVerificationReport | None = None
    obstruction: ObstructionCertificate | None = None

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        if self.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL:
            trajectory, report = self.trajectory, self.verification
            if (
                self.reason is not PlanningTerminationReason.VERIFIED_PATH
                or trajectory is None
                or report is None
                or not report.swept_motion_verified
                or trajectory.frame_id != self.context.frame_id
                or trajectory.trajectory_id != report.trajectory_id
                or report.context != self.context
                or self.obstruction is not None
            ):
                raise ValueError("feasibility requires a matching independent swept-path report")
        elif self.verdict is ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL:
            if (
                self.reason is not PlanningTerminationReason.VERIFIED_OBSTRUCTION
                or self.obstruction is None
                or self.obstruction.context != self.context
                or self.trajectory is not None
                or self.verification is not None
            ):
                raise ValueError("infeasibility requires a matching obstruction certificate")
        elif (
            self.reason
            in (
                PlanningTerminationReason.VERIFIED_PATH,
                PlanningTerminationReason.VERIFIED_OBSTRUCTION,
            )
            or self.trajectory is not None
            or self.verification is not None
            or self.obstruction is not None
        ):
            raise ValueError("unknown outcomes require an unresolved reason and no success proof")
        return self
