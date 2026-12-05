"""Explicit static capture epochs carried by existing provenance fields."""

from datetime import UTC
from hashlib import sha256
from typing import Self

from pydantic import AwareDatetime, model_validator

from preserve.schemas import SpatialObservation
from preserve.schemas.base import Contract, Identifier

SCENE_PREFIX = "Static scene version: "


def scene_assumption(scene_version: str) -> str:
    return f"{SCENE_PREFIX}{scene_version}"


class StaticScene(Contract):
    scene_version: Identifier
    valid_from: AwareDatetime
    valid_until: AwareDatetime

    @model_validator(mode="after")
    def validate_window(self) -> Self:
        if self.valid_from >= self.valid_until:
            raise ValueError("static scene capture window must have positive duration")
        return self

    @property
    def window_assumption(self) -> str:
        start = self.valid_from.astimezone(UTC).isoformat()
        stop = self.valid_until.astimezone(UTC).isoformat()
        return f"Static capture window [from, until): {start} / {stop}"

    def validate_observation(self, observation: SpatialObservation) -> None:
        declared = tuple(
            assumption
            for assumption in observation.uncertainty.assumptions
            if assumption.startswith(SCENE_PREFIX)
        )
        if declared != (scene_assumption(self.scene_version),):
            raise ValueError("observation must declare the matching static scene version")
        if not self.valid_from <= observation.captured_at < self.valid_until:
            raise ValueError("observation lies outside the static scene capture window")

    def qualify_world_id(self, world_id: str) -> str:
        identity = f"{world_id}/{self.scene_version}/{self.window_assumption}"
        digest = sha256(identity.encode()).hexdigest()
        return f"{world_id[:55]}:scene:{digest}"
