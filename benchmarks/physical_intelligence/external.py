"""Load a named external suite without opening held-out labels or candidate captures."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Annotated

from pydantic import Field

from preserve.active_perception.acquisition import AcquisitionOption
from preserve.perception.depth_advisory import DepthAdvisory
from preserve.schemas import EquipmentOperation, Schedule, SpatialObservation
from preserve.schemas.base import Contract, Identifier
from preserve.world_model.fusion import FusionConfig

from .acquisition import Episode

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class Capture(Contract):
    id: Identifier
    sha256: Digest


class Case(Contract):
    id: Identifier
    config: FusionConfig
    operation: EquipmentOperation
    schedule: Schedule
    initial: Annotated[tuple[Capture, ...], Field(min_length=1, max_length=8)]
    captures: Annotated[tuple[Capture, ...], Field(min_length=1, max_length=8)]
    offers: Annotated[tuple[AcquisitionOption, ...], Field(min_length=1, max_length=8)]
    initial_neural_advisory: DepthAdvisory | None = None


class Manifest(Contract):
    version: Annotated[int, Field(ge=1, le=1)]
    suite: Identifier
    episodes: Annotated[tuple[Case, ...], Field(min_length=1, max_length=100)]
    evaluator_sha256: Digest


def _read(root: Path, *parts: str) -> bytes:
    path = root.joinpath(*parts)
    if path.resolve() != path or not path.is_file() or path.stat().st_size > 10_000_000:
        raise ValueError("external artifact must be a bounded non-symlink file in the suite")
    return path.read_bytes()


def external(root: Path):
    root = root.resolve(strict=True)
    manifest = Manifest.model_validate_json(_read(root, "manifest.json"))

    def episode(case: Case):
        def load(item: Capture):
            contents = _read(root, "captures", case.id, f"{item.id}.json")
            if sha256(contents).hexdigest() != item.sha256:
                raise ValueError(f"observation digest mismatch: {case.id}/{item.id}")
            return SpatialObservation.model_validate_json(contents)

        captures = {item.id: item for item in case.captures}
        ids = {item.candidate.candidate_id for item in case.offers}
        if (
            len(ids) != len(case.offers)
            or set(captures) != ids
            or len(captures) != len(case.captures)
        ):
            raise ValueError("offers and candidate capture IDs must bind one-to-one")
        if set(captures) & {item.id for item in case.initial}:
            raise ValueError("initial and candidate captures must be disjoint")
        return Episode(
            case.id,
            manifest.suite,
            case.config,
            tuple(map(load, case.initial)),
            case.operation,
            case.schedule,
            case.offers,
            lambda name: load(captures[name]),
            case.initial_neural_advisory,
        )

    def evaluate_labels():
        contents = _read(root, "labels.json")
        if sha256(contents).hexdigest() != manifest.evaluator_sha256:
            raise ValueError("external evaluator digest mismatch")
        return json.loads(contents)

    return list(map(episode, manifest.episodes)), evaluate_labels
