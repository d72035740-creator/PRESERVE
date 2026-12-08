"""Bind the schedule receipt to exact transport inputs and independent P1 checks."""

from typing import TYPE_CHECKING, Annotated

from pydantic import Field, model_validator

from preserve.active_perception.acquisition import AcquisitionOption
from preserve.active_perception.counterfactual_nbv import (
    CounterfactualDVNBV,
    CounterfactualNBVReport,
)
from preserve.interfaces import MotionQuery
from preserve.project.context import canonical_sha, resolve_context
from preserve.schemas import ReachabilityResult
from preserve.schemas.base import Contract, Identifier
from preserve.temporal import TemporalSimulator
from preserve.transport.support import SupportSurvey, TransportSpec
from preserve.transport.verify import TransportReport, verify_transport

if TYPE_CHECKING:
    from .workflow import Investigation


class OperationEvidence(Contract):
    operation_id: Identifier
    rating: TransportSpec | None = None
    survey: SupportSurvey | None = None


class InvestigationInputs(Contract):
    physical: Annotated[tuple[OperationEvidence, ...], Field(max_length=16)] = ()
    offers: Annotated[tuple[AcquisitionOption, ...], Field(max_length=32)] = ()

    @model_validator(mode="after")
    def unique_inputs(self) -> "InvestigationInputs":
        if len({e.operation_id for e in self.physical}) != len(self.physical):
            raise ValueError("duplicate transport operation")
        if len({v.candidate.candidate_id for v in self.offers}) != len(self.offers):
            raise ValueError("duplicate observation viewpoint")
        return self


class OperationProof(Contract):
    operation_id: Identifier
    planar: ReachabilityResult | None
    physical: TransportReport | None
    unresolved_obligations: tuple[str, ...]


class InvestigationProof(Contract):
    inputs: InvestigationInputs
    world_sha256: str
    snapshot_sha256: str
    certificate_sha256: str
    schedule_sha256: str
    operations: tuple[OperationProof, ...]
    acquisition: CounterfactualNBVReport | None


def build_proof(run: "Investigation", inputs: InvestigationInputs) -> InvestigationProof:
    context, world = run.context, run.world
    envelope = run.certificate
    schedule_receipt = envelope.certificate.independent_verification
    schedule = schedule_receipt.schedule if schedule_receipt else context.schedule
    operations = resolve_context(context).operations
    evidence = {item.operation_id: item for item in inputs.physical}
    if evidence.keys() - {op.operation_id for op in operations}:
        raise ValueError("transport evidence references an unknown operation")
    planar = {
        result.context.operation_id: result
        for result in (schedule_receipt.results if schedule_receipt else ())
    }
    simulator = TemporalSimulator()
    rows = []
    for operation in operations:
        result = planar.get(operation.operation_id)
        report = None
        obligations: tuple[str, ...] = ("An independently verified planar trajectory is required.",)
        if (
            result
            and result.trajectory
            and result.verification
            and result.verification.swept_motion_verified
        ):
            state = simulator.before_operation(world, schedule, operation)
            if (state.world_id, state.version) != (
                result.context.world_id,
                result.context.world_version,
            ):
                raise ValueError("transport world differs from independent schedule replay")
            item = evidence.get(operation.operation_id)
            report = verify_transport(
                MotionQuery(world=state, operation=operation, model_id=result.context.model_id),
                result.trajectory,
                item.survey if item else None,
                item.rating if item else None,
            )
            obligations = report.reasons if report.verdict != "FEASIBLE_UNDER_MODEL" else ()
        rows.append(
            OperationProof(
                operation_id=operation.operation_id,
                planar=result,
                physical=report,
                unresolved_obligations=obligations,
            )
        )
    return InvestigationProof(
        inputs=inputs,
        world_sha256=canonical_sha(world),
        snapshot_sha256=run.snapshot.digest,
        certificate_sha256=envelope.certificate_sha256,
        schedule_sha256=canonical_sha(schedule),
        operations=tuple(rows),
        acquisition=(
            CounterfactualDVNBV().analyze(
                world,
                context.schedule,
                operations,
                settings=context.settings,
                available_views=inputs.offers,
            )
            if inputs.offers and operations
            else None
        ),
    )
