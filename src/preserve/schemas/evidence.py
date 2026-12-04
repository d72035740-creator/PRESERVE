"""Evidence, explicitly empirical uncertainty, and service telemetry."""

from typing import Annotated, Self

from pydantic import AwareDatetime, Field, StringConstraints, model_validator

from .base import Contract, Identifier, Nonnegative, NonnegativeInt, PositiveInt, Text


class EvidenceReference(Contract):
    evidence_id: Identifier
    source_uri: Text
    sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")] | None = None
    description: Text


class UncertaintyReport(Contract):
    assumptions: tuple[Text, ...] = ()
    unknown_region_ids: tuple[Identifier, ...] = ()
    empirical_error_m: Nonnegative | None = None
    sample_count: PositiveInt | None = None
    evidence: tuple[EvidenceReference, ...] = ()

    @model_validator(mode="after")
    def validate_measurement(self) -> Self:
        if (self.empirical_error_m is None) != (self.sample_count is None):
            raise ValueError("empirical error and sample count must appear together")
        if self.empirical_error_m is not None and not self.evidence:
            raise ValueError("empirical error requires evidence")
        if len(set(self.unknown_region_ids)) != len(self.unknown_region_ids):
            raise ValueError("unknown region IDs must be unique")
        return self


class ToolTelemetry(Contract):
    tool_name: Identifier
    elapsed_s: Nonnegative
    started_at: AwareDatetime
    model_id: Text | None = None
    api_cost_usd: Nonnegative | None = None
    input_tokens: NonnegativeInt | None = None
    output_tokens: NonnegativeInt | None = None

    @model_validator(mode="after")
    def validate_model_usage(self) -> Self:
        usage = (self.api_cost_usd, self.input_tokens, self.output_tokens)
        if self.model_id is None and any(value is not None for value in usage):
            raise ValueError("API usage requires a model ID")
        return self


Evidence = Annotated[tuple[EvidenceReference, ...], Field(min_length=1)]
