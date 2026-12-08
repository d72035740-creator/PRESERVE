"""Deterministic completion-event replay over canonical world states."""

from collections.abc import Iterator
from hashlib import sha256

from preserve.schemas import (
    EquipmentOperation,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    Schedule,
    ScheduledActivity,
    SpatialWorldState,
    WorldObstacle,
)
from preserve.schemas.base import Contract


class ReplayError(ValueError):
    """The selected events do not define an unambiguous physical state."""


class GeometryEvent(Contract):
    activity_id: str
    finish_s: int
    transformation: GeometryTransformation


class ReplaySnapshot(Contract):
    world: SpatialWorldState
    schedule_id: str
    at_s: int
    events: tuple[GeometryEvent, ...]


def operation_entry(schedule: Schedule, operation: EquipmentOperation) -> ScheduledActivity:
    for entry in schedule.activities:
        if entry.activity.activity_id == operation.activity_id:
            return entry
    raise ValueError(f"operation {operation.operation_id} references an unscheduled activity")


class TemporalSimulator:
    """Apply polygon effects at completion, including at operation start."""

    def before_operation(
        self, initial: SpatialWorldState, schedule: Schedule, operation: EquipmentOperation
    ) -> SpatialWorldState:
        return self.snapshot(initial, schedule, operation).world

    def snapshot(
        self,
        initial: SpatialWorldState,
        schedule: Schedule,
        operation: EquipmentOperation,
        *,
        activity_ids: tuple[str, ...] | None = None,
        at_s: int | None = None,
    ) -> ReplaySnapshot:
        dispatch = operation_entry(schedule, operation).start_s
        start = dispatch if at_s is None else at_s
        if start < 0:
            raise ValueError("replay time must be nonnegative")
        if operation.frame_id != initial.occupancy.frame_id:
            raise ValueError("operation and world must share a frame")
        eligible = {
            entry.activity.activity_id: entry
            for entry in schedule.activities
            if entry.finish_s <= start and entry.activity.completion_effects
        }
        if activity_ids is None:
            activity_ids = tuple(eligible)
        if len(set(activity_ids)) != len(activity_ids) or not set(activity_ids) <= eligible.keys():
            raise ValueError("replay selection must contain distinct eligible activity IDs")
        obstacles = {item.obstacle_id: item for item in initial.obstacles}
        events: list[GeometryEvent] = []
        seen: set[tuple[int, str]] = set()
        for event in self._events(eligible[activity_id] for activity_id in activity_ids):
            effect = event.transformation
            key = (event.finish_s, effect.obstacle_id)
            if key in seen:
                raise ReplayError(f"simultaneous effects on {effect.obstacle_id} at {key[0]}s")
            seen.add(key)
            if effect.frame_id != operation.frame_id:
                raise ReplayError(f"effect from {event.activity_id} uses a different frame")
            if effect.effect is GeometryEffect.ADD:
                if effect.obstacle_id in obstacles or effect.footprint is None:
                    raise ReplayError(f"invalid add of {effect.obstacle_id} by {event.activity_id}")
                obstacles[effect.obstacle_id] = WorldObstacle(
                    obstacle_id=effect.obstacle_id, footprint=effect.footprint
                )
            else:
                if effect.obstacle_id not in obstacles:
                    raise ReplayError(
                        f"invalid removal of {effect.obstacle_id} by {event.activity_id}"
                    )
                del obstacles[effect.obstacle_id]
            events.append(event)

        world = initial
        if events:
            digest = sha256(initial.model_dump_json().encode())
            provenance = []
            for event in events:
                digest.update(event.model_dump_json().encode())
                event_hash = digest.hexdigest()
                effect = event.transformation
                provenance.append(
                    EvidenceReference(
                        evidence_id=f"replay-{event_hash}",
                        source_uri=f"urn:preserve:replay:{event_hash}",
                        description=(
                            f"{event.activity_id} at {event.finish_s}s "
                            f"applied {effect.effect.value} to {effect.obstacle_id}"
                        ),
                    )
                )
            world = initial.model_copy(
                update={
                    "version": initial.version + 1 + int.from_bytes(digest.digest(), "big"),
                    "obstacles": tuple(obstacles[key] for key in sorted(obstacles)),
                    "evidence": (*initial.evidence, *provenance),
                }
            )
        return ReplaySnapshot(
            world=world, schedule_id=schedule.schedule_id, at_s=start, events=tuple(events)
        )

    @staticmethod
    def _events(entries: Iterator[ScheduledActivity]) -> Iterator[GeometryEvent]:
        for entry in sorted(entries, key=lambda item: (item.finish_s, item.activity.activity_id)):
            for effect in sorted(entry.activity.completion_effects, key=lambda x: x.obstacle_id):
                yield GeometryEvent(
                    activity_id=entry.activity.activity_id,
                    finish_s=entry.finish_s,
                    transformation=effect,
                )
