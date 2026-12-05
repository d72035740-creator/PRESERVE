"""Actionable evidence gaps for a future viewpoint-ranking implementation."""

from collections.abc import Iterable
from typing import Literal

from pydantic import FiniteFloat

from preserve.schemas import SpatialWorldState
from preserve.schemas.base import Contract, Identifier
from preserve.world_model.evidence import legacy_visual_evidence
from preserve.world_model.grid import GridSpec

Action = Literal["calibrate", "review-floor", "verify-obstacle", "acquire-view", "resolve-conflict"]
Bounds = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]

ACTIONS: dict[str, Action] = {
    "floor-automated": "review-floor",
    "floor-unreviewed": "review-floor",
    "inferred-footprint": "verify-obstacle",
    "conflict": "resolve-conflict",
}


class EvidenceRequest(Contract):
    frame_id: Identifier
    subject_id: Identifier
    reason: Identifier
    action: Action
    region_id: Identifier | None = None
    bounds_xyxy_m: Bounds | None = None


def region_requests(
    grid: GridSpec, subject_id: str, region_ids: Iterable[str]
) -> tuple[EvidenceRequest, ...]:
    requests = []
    for region in region_ids:
        reason, *indices = region.split(":")
        bounds = None
        if len(indices) == 3 and all(value.isascii() and value.isdecimal() for value in indices):
            row, start, stop = map(int, indices)
            if 0 <= row < grid.height_cells and 0 <= start < stop <= grid.width_cells:
                x0, y0, _, y1 = grid.bounds(row, start)
                _, _, x1, _ = grid.bounds(row, stop - 1)
                bounds = (x0, y0, x1, y1)
        requests.append(
            EvidenceRequest(
                frame_id=grid.frame_id,
                subject_id=subject_id,
                reason=reason,
                action=ACTIONS.get(reason, "acquire-view"),
                region_id=region,
                bounds_xyxy_m=bounds,
            )
        )
    return tuple(requests)


def requests_for_world(world: SpatialWorldState) -> tuple[EvidenceRequest, ...]:
    """Expose fused-world gaps to an active-perception consumer."""
    if legacy_visual_evidence(world.uncertainty):
        return (
            EvidenceRequest(
                frame_id=world.occupancy.frame_id,
                subject_id=world.world_id,
                reason="legacy-visual-occupancy",
                action="review-floor",
            ),
        )
    return region_requests(
        GridSpec.from_grid(world.occupancy), world.world_id, world.uncertainty.unknown_region_ids
    )
