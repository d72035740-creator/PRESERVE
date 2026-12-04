"""Scheduling, spatial effects, collective conflicts and candidate repairs."""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, model_validator

from .base import Contract, Identifier, NonnegativeInt, PositiveInt, Text
from .evidence import Evidence
from .planning import ObstructionCertificate, ReachabilityResult, ReachabilityVerdict
from .spatial import Polygon2D


class GeometryEffect(StrEnum):
    ADD = "ADD"
    REMOVE = "REMOVE"


class GeometryTransformation(Contract):
    effect: GeometryEffect
    frame_id: Identifier
    obstacle_id: Identifier
    footprint: Polygon2D | None = None

    @model_validator(mode="after")
    def validate_effect(self) -> Self:
        if (self.effect is GeometryEffect.ADD) != (self.footprint is not None):
            raise ValueError("add requires a footprint and remove uses an obstacle ID")
        return self


class ConstructionActivity(Contract):
    activity_id: Identifier
    name: Text
    duration_s: PositiveInt
    predecessor_ids: tuple[Identifier, ...] = ()
    earliest_start_s: NonnegativeInt = 0
    latest_finish_s: PositiveInt | None = None
    completion_effects: tuple[GeometryTransformation, ...] = ()
    reschedule_penalty_per_s: NonnegativeInt = 0

    @model_validator(mode="after")
    def validate_activity(self) -> Self:
        if self.activity_id in self.predecessor_ids:
            raise ValueError("activity cannot precede itself")
        if len(set(self.predecessor_ids)) != len(self.predecessor_ids):
            raise ValueError("predecessor IDs must be unique")
        if (
            self.latest_finish_s is not None
            and self.earliest_start_s + self.duration_s > self.latest_finish_s
        ):
            raise ValueError("activity cannot fit within its availability window")
        if len({effect.obstacle_id for effect in self.completion_effects}) != len(
            self.completion_effects
        ):
            raise ValueError("an activity may change each obstacle once")
        if len({effect.frame_id for effect in self.completion_effects}) > 1:
            raise ValueError("an activity's effects must share a frame")
        return self


class ScheduledActivity(Contract):
    activity: ConstructionActivity
    start_s: NonnegativeInt

    @property
    def finish_s(self) -> int:
        return self.start_s + self.activity.duration_s

    @model_validator(mode="after")
    def validate_window(self) -> Self:
        latest = self.activity.latest_finish_s
        if self.start_s < self.activity.earliest_start_s:
            raise ValueError("activity starts before availability")
        if latest is not None and self.finish_s > latest:
            raise ValueError("activity ends after availability")
        return self


class Schedule(Contract):
    schedule_id: Identifier
    activities: Annotated[tuple[ScheduledActivity, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_precedence(self) -> Self:
        entries = {entry.activity.activity_id: entry for entry in self.activities}
        if len(entries) != len(self.activities):
            raise ValueError("schedule activity IDs must be unique")
        for entry in self.activities:
            for predecessor_id in entry.activity.predecessor_ids:
                predecessor = entries.get(predecessor_id)
                if predecessor is None:
                    raise ValueError(f"unknown predecessor {predecessor_id}")
                if predecessor.finish_s > entry.start_s:
                    raise ValueError(f"precedence violated for predecessor {predecessor_id}")
        return self


class BlockingSubsetCheck(Contract):
    applied_activity_ids: tuple[Identifier, ...]
    result: ReachabilityResult

    @model_validator(mode="after")
    def validate_subset(self) -> Self:
        if len(set(self.applied_activity_ids)) != len(self.applied_activity_ids):
            raise ValueError("applied activity IDs must be unique")
        if self.result.verdict is not ReachabilityVerdict.FEASIBLE_UNDER_MODEL:
            raise ValueError("a minimality witness must establish feasibility")
        return self


class BlockingCutSet(Contract):
    activity_ids: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    obstruction: ObstructionCertificate
    proper_subset_checks: tuple[BlockingSubsetCheck, ...]

    @model_validator(mode="after")
    def validate_minimality_witnesses(self) -> Self:
        activities = frozenset(self.activity_ids)
        if len(activities) != len(self.activity_ids):
            raise ValueError("blocking activity IDs must be unique")
        contexts = self.obstruction.context
        seen: set[frozenset[str]] = set()
        for check in self.proper_subset_checks:
            subset = frozenset(check.applied_activity_ids)
            context = check.result.context
            if not subset < activities or subset in seen:
                raise ValueError("witnesses must cover distinct proper subsets")
            if (context.operation_id, context.model_id, context.frame_id) != (
                contexts.operation_id,
                contexts.model_id,
                contexts.frame_id,
            ):
                raise ValueError("subset witnesses must share operation, model and frame")
            seen.add(subset)
        size = len(activities)
        if size >= (len(seen) + 1).bit_length() or len(seen) + 1 != 1 << size:
            raise ValueError("minimality requires feasibility for every proper subset")
        return self


class MitigationOption(Contract):
    mitigation_id: Identifier
    description: Text
    activity: ConstructionActivity
    addresses_activity_ids: Annotated[tuple[Identifier, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_target_ids(self) -> Self:
        if len(set(self.addresses_activity_ids)) != len(self.addresses_activity_ids):
            raise ValueError("mitigation target IDs must be unique")
        return self


class ScheduleRevalidationReport(Contract):
    schedule: Schedule
    verifier_id: Identifier
    results: Annotated[tuple[ReachabilityResult, ...], Field(min_length=1)]
    evidence: Evidence


class ScheduleRepairPlan(Contract):
    original: Schedule
    candidate: Schedule
    mitigations: tuple[MitigationOption, ...] = ()
    operation_ids: Annotated[tuple[Identifier, ...], Field(min_length=1)]
    revalidation: ScheduleRevalidationReport

    @model_validator(mode="after")
    def validate_repair(self) -> Self:
        before = {entry.activity.activity_id: entry.activity for entry in self.original.activities}
        after = {entry.activity.activity_id: entry.activity for entry in self.candidate.activities}
        expected = before.copy()
        mitigation_ids: set[str] = set()
        for mitigation in self.mitigations:
            activity_id = mitigation.activity.activity_id
            if mitigation.mitigation_id in mitigation_ids or activity_id in expected:
                raise ValueError("mitigation and introduced activity IDs must be unique")
            if not set(mitigation.addresses_activity_ids) <= before.keys():
                raise ValueError("mitigations must reference original activities")
            mitigation_ids.add(mitigation.mitigation_id)
            expected[activity_id] = mitigation.activity
        if expected != after:
            raise ValueError(
                "repair must preserve activity definitions and declare added activities"
            )
        operation_ids = set(self.operation_ids)
        if self.revalidation.schedule != self.candidate:
            raise ValueError("revalidation must refer to the exact candidate schedule")
        results = self.revalidation.results
        observed_ids = {result.context.operation_id for result in results}
        if len(operation_ids) != len(self.operation_ids) or operation_ids != observed_ids:
            raise ValueError("revalidation must cover the declared required operations")
        if len(observed_ids) != len(results) or any(
            result.verdict is not ReachabilityVerdict.FEASIBLE_UNDER_MODEL for result in results
        ):
            raise ValueError("each required operation needs one feasible revalidation")
        return self
