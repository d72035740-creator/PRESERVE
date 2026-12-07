"""Account for an acquisition that can fail to yield usable evidence."""

from typing import Annotated

from pydantic import Field, FiniteFloat

from preserve.interfaces import CameraViewCandidate
from preserve.schemas.base import Contract, Nonnegative

from .visibility import CalibratedOffer


class AcquisitionOption(Contract):
    """Operator-provided viewpoint availability, cost and usable-evidence probability."""

    candidate: CameraViewCandidate
    usable_probability: Annotated[FiniteFloat, Field(ge=0, le=1)]
    acquisition_cost: Nonnegative
    human_declared_safe: bool = False
    calibration: CalibratedOffer | None = None


def net_acquisition_value(
    perfect_information_value: float, usable_probability: float, acquisition_cost: float
) -> float:
    """Expected benefit when an unusable capture leaves the decision unchanged."""
    return usable_probability * max(0.0, perfect_information_value) - acquisition_cost
