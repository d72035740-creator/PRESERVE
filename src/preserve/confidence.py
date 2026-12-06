"""Uncalibrated certificate-completeness scores for advisory decisions."""

from collections.abc import Sequence
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat

from preserve.schemas import ReachabilityResult, ReachabilityVerdict
from preserve.schemas.base import Contract, Nonnegative

CONFIDENCE_BASIS = (
    "Binary certificate completeness under supplied model assumptions; "
    "1 means the scoped decision has required proof, 0 means unresolved or advisory. "
    "Not a calibrated probability or a measure of real-world observation accuracy."
)


class DecisionResponse(Contract):
    confidence_score: Annotated[FiniteFloat, Field(ge=0, le=1)] = 0.0
    confidence_basis: str = CONFIDENCE_BASIS
    confidence_calibrated: Literal[False] = False
    real_world_confidence: None = None
    human_review_required: Literal[True] = True
    local_compute_cost_usd: None = None


class LocalDecisionResponse(DecisionResponse):
    paid_api_cost_usd: Nonnegative = 0.0


def certificate_score(results: Sequence[ReachabilityResult]) -> float:
    """Canonical validators require matching proof for each non-UNKNOWN verdict."""
    return float(bool(results) and all(r.verdict is not ReachabilityVerdict.UNKNOWN for r in results))
