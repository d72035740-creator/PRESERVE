"""Structural interfaces for independent Sprint 1 implementations."""

from enum import StrEnum
from typing import Protocol, Self

from pydantic import AliasChoices, Field, model_validator

from preserve.schemas import (
    BlockingCutSet,
    CalibrationEvidence,
    EquipmentOperation,
    EvidenceReference,
    MetricPoint,
    MitigationOption,
    ReachabilityResult,
    Schedule,
    ScheduleRepairPlan,
    ScheduleRevalidationReport,
    SpatialObservation,
    SpatialWorldState,
    Trajectory,
    TrajectoryVerificationReport,
)
from preserve.schemas.base import Contract, Identifier, Nonnegative, Positive, PositiveInt, Text


class PerceptionBackend(Protocol):
    def observe(
        self, source: EvidenceReference, calibration: CalibrationEvidence | None
    ) -> SpatialObservation:
        """Extract a versioned observation with explicit uncertainty."""
        ...


class ObservationFusion(Protocol):
    def fuse(
        self, observations: tuple[SpatialObservation, ...], prior: SpatialWorldState | None = None
    ) -> SpatialWorldState:
        """Fuse compatible frames into a traceable world revision."""
        ...


class MotionQuery(Contract):
    world: SpatialWorldState
    operation: EquipmentOperation
    model_id: Identifier

    @model_validator(mode="after")
    def validate_frame(self) -> Self:
        if self.operation.frame_id != self.world.occupancy.frame_id:
            raise ValueError("operation and world must share a frame")
        return self


class TrajectoryVerifier(Protocol):
    def verify(self, query: MotionQuery, trajectory: Trajectory) -> TrajectoryVerificationReport:
        """Independently check endpoints and continuous swept motion under the model."""
        ...


class MotionPlanner(Protocol):
    def assess(self, query: MotionQuery, *, timeout_s: float) -> ReachabilityResult:
        """Establish a supported verdict with evidence or report the unresolved reason."""
        ...


class TemporalSimulator(Protocol):
    def before_operation(
        self, initial: SpatialWorldState, schedule: Schedule, operation: EquipmentOperation
    ) -> SpatialWorldState:
        """Resolve effects before an operation, preserving state provenance."""
        ...


class UnresolvedAccessCase(Contract):
    operation_id: Identifier
    activity_ids: tuple[Identifier, ...]
    detail: Text


class AccessDebtAssessment(Contract):
    cut_sets: tuple[BlockingCutSet, ...]
    unresolved_cases: tuple[UnresolvedAccessCase, ...]
    requested_max_order: PositiveInt
    completed: bool


class BlockingSetDiscovery(Protocol):
    def discover(
        self,
        initial: SpatialWorldState,
        schedule: Schedule,
        operations: tuple[EquipmentOperation, ...],
        *,
        max_order: int,
        timeout_s: float,
    ) -> AccessDebtAssessment:
        """Report evidenced minimal cut-sets and unresolved or unevaluated scope."""
        ...


class RepairStatus(StrEnum):
    VERIFIED_REPAIR = "VERIFIED_REPAIR"
    SOLVER_INFEASIBLE = "SOLVER_INFEASIBLE"
    TIMEOUT = "TIMEOUT"
    UNRESOLVED = "UNRESOLVED"


class RepairOutcome(Contract):
    status: RepairStatus
    detail: Text
    plan: ScheduleRepairPlan | None = None

    @model_validator(mode="after")
    def validate_status(self) -> Self:
        if (self.status is RepairStatus.VERIFIED_REPAIR) != (self.plan is not None):
            raise ValueError("only a verified repair carries a plan")
        return self


class ScheduleVerifier(Protocol):
    def revalidate(
        self,
        initial: SpatialWorldState,
        candidate: Schedule,
        operations: tuple[EquipmentOperation, ...],
    ) -> ScheduleRevalidationReport:
        """Replay the candidate independently and check every required operation."""
        ...


class ScheduleOptimizer(Protocol):
    def repair(
        self,
        initial: SpatialWorldState,
        baseline: Schedule,
        operations: tuple[EquipmentOperation, ...],
        access_debt: AccessDebtAssessment,
        mitigations: tuple[MitigationOption, ...],
        *,
        timeout_s: float,
    ) -> RepairOutcome:
        """Propose and independently revalidate a schedule, preserving repair alternatives."""
        ...


class CameraViewCandidate(Contract):
    candidate_id: Identifier
    frame_id: Identifier
    floor_position: MetricPoint
    camera_height_m: Positive
    target_on_floor: MetricPoint
    visibility_score: Nonnegative = Field(
        validation_alias=AliasChoices("visibility_score", "information_gain_bits"),
        description="Dimensionless weighted visibility heuristic.",
    )
    rationale: Text


class ActivePerception(Protocol):
    def rank_views(
        self, query: MotionQuery, result: ReachabilityResult
    ) -> tuple[CameraViewCandidate, ...]:
        """Rank candidate views for decision-relevant unknown regions."""
        ...
