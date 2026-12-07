"""Canonical, integrity-checkable advisory decision records."""

from typing import Literal

from pydantic import Field

from preserve.interfaces import AccessDebtAssessment
from preserve.optimization import PhysicalOptimality
from preserve.schemas import EvidenceReference, ScheduleRevalidationReport
from preserve.schemas.base import Contract

from .context import CameraRecord, Digest, canonical_sha


class DecisionCertificate(Contract):
    version: Literal["preserve-decision-v1"] = "preserve-decision-v1"
    project_id: str
    context_sha256: Digest
    status: Literal["escalated", "awaiting_evidence", "baseline_verified", "pending_approval"]
    evidence_confidence_score: int = Field(ge=0, le=100)
    rationale: str
    citations: tuple[EvidenceReference, ...]
    world_id: str | None = None
    world_version: int | None = None
    observations: tuple[CameraRecord, ...] = ()
    equipment_ids: tuple[str, ...] = ()
    activity_ids: tuple[str, ...] = ()
    access_debt: AccessDebtAssessment | None = None
    independent_verification: ScheduleRevalidationReport | None = None
    minimum_clearance_m: float | None = None
    objective: dict[str, int] | None = None
    optimality: PhysicalOptimality = PhysicalOptimality.NOT_ESTABLISHED
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    approval: Literal["pending", "not_requested"] = "not_requested"


class SealedCertificate(Contract):
    certificate: DecisionCertificate
    certificate_sha256: Digest

    @classmethod
    def seal(cls, certificate: DecisionCertificate) -> "SealedCertificate":
        return cls(certificate=certificate, certificate_sha256=canonical_sha(certificate))
