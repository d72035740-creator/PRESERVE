"""Contextual inputs and outputs. Physical artifacts retain their canonical types."""

from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from preserve.confidence import DecisionResponse
from preserve.interfaces import RepairOutcome
from preserve.optimization.model import Settings
from preserve.schemas import (
    EquipmentOperation,
    EvidenceReference,
    MitigationOption,
    Schedule,
    ScheduleRevalidationReport,
    SpatialObservation,
    SpatialWorldState,
)
from preserve.schemas.base import Contract, Nonnegative, Text
from preserve.temporal import DiscoveryReport

JobField = Literal["world", "schedule", "operations", "mitigations", "settings", "observations"]


class Job(Contract):
    world: SpatialWorldState | None = None
    schedule: Schedule | None = None
    operations: Annotated[tuple[EquipmentOperation, ...], Field(max_length=8)] = ()
    mitigations: Annotated[tuple[MitigationOption, ...], Field(max_length=16)] = ()
    settings: Settings | None = None
    observations: Annotated[tuple[SpatialObservation, ...], Field(max_length=16)] = ()


class Source(Contract):
    reference: EvidenceReference
    locator: Text


class EvidenceJob(Contract):
    job: Job
    sources: dict[JobField, Source]

    @model_validator(mode="after")
    def check_coverage(self) -> Self:
        for name in type(self.job).model_fields:
            if getattr(self.job, name) and name not in self.sources:
                raise ValueError(f"missing provenance for {name}")
        return self


class Attachment(Contract):
    source: EvidenceReference
    media_type: Literal[
        "text/plain", "text/markdown", "application/json", "text/csv", "image/png", "image/jpeg"
    ]
    data: Annotated[str, Field(min_length=1, max_length=4_000_000)]


class Request(Contract):
    goal: Annotated[str, Field(min_length=1, max_length=16_000)]
    attachments: Annotated[tuple[Attachment, ...], Field(max_length=12)] = ()


class Proposal(Contract):
    # JSON pointer into the prospective canonical job, or /scene for visual observations.
    pointer: Annotated[
        str, Field(pattern=r"^/(schedule|operations|mitigations|settings|scene)(/|$)")
    ]
    value: JsonValue
    quote: Text
    kind: Literal["explicit_candidate", "hypothesis"]


class Interpretation(Contract):
    goal_summary: Text
    proposals: Annotated[tuple[Proposal, ...], Field(max_length=64)] = ()


class Finding(Contract):
    proposal: Proposal
    source: Source


class ModelCall(Contract):
    provider: str
    model: str
    revision: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: Nonnegative
    estimated_cost_usd: Nonnegative | None = None
    failure: str | None = None
    inference_returned: bool = False


class TraceEvent(Contract):
    step: str
    elapsed_s: Nonnegative
    status: Literal["completed", "invalid", "failed"]


class Report(DecisionResponse):
    elapsed_s: Nonnegative | None = None
    paid_api_cost_usd: Nonnegative | None = None
    estimated_api_cost_usd: Nonnegative | None = None
    run_id: str
    status: Literal["clarification", "evaluated", "stopped", "failed"]
    goal: str
    goal_summary: str | None = None
    inputs: EvidenceJob
    findings: tuple[Finding, ...] = ()
    model_calls: tuple[ModelCall, ...] = ()
    source_index: tuple[EvidenceReference, ...] = ()
    clarifications: tuple[str, ...] = ()
    baseline: ScheduleRevalidationReport | None = None
    access_debt: DiscoveryReport | None = None
    repair: RepairOutcome | None = None
    candidate_check: ScheduleRevalidationReport | None = None
    optimality: str | None = None
    optimizer_iterations: tuple[dict[str, JsonValue], ...] = ()
    explanation: tuple[str, ...] = ()
    trace: tuple[TraceEvent, ...] = ()
    approval: Literal["pending", "not_requested"] = "not_requested"
