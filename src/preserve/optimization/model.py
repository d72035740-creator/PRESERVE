"""Integer scheduling and proof-scoped disjunctive cuts."""

from dataclasses import dataclass
from itertools import combinations
from typing import Annotated

from ortools.sat.python import cp_model  # type: ignore[import-not-found, unused-ignore]
from pydantic import Field

from preserve.schemas import (
    BlockingCutSet,
    EquipmentOperation,
    GeometryEffect,
    MitigationOption,
    Schedule,
    ScheduledActivity,
    Trajectory,
)
from preserve.schemas.base import Contract, Identifier, NonnegativeInt, PositiveInt


class Resource(Contract):
    """A renewable resource with demands held for entire activity intervals."""

    capacity: PositiveInt
    demands: dict[Identifier, PositiveInt]


class TemporaryOpening(Contract):
    """Pair a removal and restoration around every affected operation."""

    opening_mitigation_id: Identifier
    restoration_mitigation_id: Identifier
    obstacle_id: Identifier
    operation_ids: Annotated[tuple[Identifier, ...], Field(min_length=1)]


class Settings(Contract):
    horizon_s: PositiveInt
    max_iterations: PositiveInt = 100
    fixed_activity_ids: tuple[Identifier, ...] = ()
    equipment_windows: dict[Identifier, tuple[tuple[NonnegativeInt, PositiveInt], ...]] = Field(
        default_factory=dict
    )
    resources: tuple[Resource, ...] = ()
    delay_weight: PositiveInt = 1
    reschedule_weight: PositiveInt = 1
    mitigation_weight: PositiveInt = 1
    mitigation_dependencies: dict[Identifier, tuple[Identifier, ...]] = Field(default_factory=dict)
    temporary_openings: tuple[TemporaryOpening, ...] = ()
    mitigation_costs: dict[Identifier, NonnegativeInt] = Field(default_factory=dict)


class Blocker(Contract):
    activity_id: Identifier
    active_from_start: bool = False
    removal_activity_id: Identifier | None = None


class BlockingRule(Contract):
    """Caller-certified scope: concurrent presence makes this operation impossible.

    The guarantee must hold across all allowed placements with no mitigation selected,
    including all other original effects and operation start times. Each blocker is
    continuously active from the indicated event until its removal or project end.
    Any nonempty common overlap must preclude the entire operation, even with
    different trajectory progress or waiting. A start-of-operation obstruction
    alone does not establish that property.
    """

    initial_world_version: PositiveInt
    cut: BlockingCutSet
    blockers: Annotated[tuple[Blocker, ...], Field(min_length=1)]


class AlternateRoute(Contract):
    activity_id: Identifier
    operation_id: Identifier
    trajectory: Trajectory


@dataclass(frozen=True)
class Objective:
    makespan_s: int
    delay_s: int
    reschedule_cost: int
    mitigation_cost: int
    weighted_total: int


class SchedulingModel:
    def __init__(
        self,
        baseline: Schedule,
        operations: tuple[EquipmentOperation, ...],
        mitigations: tuple[MitigationOption, ...],
        settings: Settings,
        routes: tuple[AlternateRoute, ...] = (),
    ) -> None:
        self.model = model = cp_model.CpModel()
        self.baseline = baseline
        self.mitigations = mitigations
        self.settings = settings
        original = {entry.activity.activity_id: entry for entry in baseline.activities}
        self.activities = {key: entry.activity for key, entry in original.items()}
        self.operations = {operation.operation_id: operation for operation in operations}
        if not operations or len(self.operations) != len(operations):
            raise ValueError("required operation IDs must be nonempty and unique")
        self.selected: dict[str, cp_model.IntVar] = {}
        route_by_activity = {route.activity_id: route for route in routes}
        if len(route_by_activity) != len(routes):
            raise ValueError("each alternate route must have a distinct setup activity")
        choices: set[str] = set()
        selection_by_option: dict[str, cp_model.IntVar] = {}
        activity_by_option: dict[str, str] = {}
        for option in mitigations:
            key = option.activity.activity_id
            if (
                key in self.activities
                or option.mitigation_id in choices
                or not set(option.addresses_activity_ids) <= original.keys()
            ):
                raise ValueError("invalid mitigation IDs or targets")
            if option.mitigation_id not in settings.mitigation_costs:
                raise ValueError(f"missing explicit cost for {option.mitigation_id}")
            if not option.activity.completion_effects and key not in route_by_activity:
                raise ValueError("mitigation must declare a geometry effect or alternate route")
            choices.add(option.mitigation_id)
            self.activities[key] = option.activity
            self.selected[key] = model.new_bool_var(f"select:{key}")
            selection_by_option[option.mitigation_id] = self.selected[key]
            activity_by_option[option.mitigation_id] = key
        for option_id, dependencies in settings.mitigation_dependencies.items():
            if option_id not in choices or not set(dependencies) <= choices:
                raise ValueError("mitigation dependency references undeclared option")
            for dependency in dependencies:
                model.add_implication(
                    selection_by_option[option_id], selection_by_option[dependency]
                )
        if not set(settings.mitigation_costs) <= choices:
            raise ValueError("costs reference undeclared mitigation options")
        if not set(settings.fixed_activity_ids) <= original.keys():
            raise ValueError("fixed IDs must reference original activities")
        if not set(settings.equipment_windows) <= self.operations.keys():
            raise ValueError("equipment windows must reference required operation IDs")

        horizon = settings.horizon_s
        self.starts: dict[str, cp_model.IntVar] = {}
        self.ends: dict[str, cp_model.IntVar] = {}
        intervals: dict[str, cp_model.IntervalVar] = {}
        for key, activity in self.activities.items():
            start = self.starts[key] = model.new_int_var(0, horizon, f"start:{key}")
            end = self.ends[key] = model.new_int_var(0, horizon, f"end:{key}")
            window = [
                model.add(start >= activity.earliest_start_s),
                model.add(end <= (activity.latest_finish_s or horizon)),
            ]
            if (selected := self.selected.get(key)) is not None:
                intervals[key] = model.new_optional_interval_var(
                    start, activity.duration_s, end, selected, f"interval:{key}"
                )
                for constraint in window:
                    constraint.only_enforce_if(selected)
                model.add(start == 0).only_enforce_if(~selected)
                model.add(end == 0).only_enforce_if(~selected)
            else:
                intervals[key] = model.new_interval_var(
                    start, activity.duration_s, end, f"interval:{key}"
                )

        for key, activity in self.activities.items():
            for predecessor in activity.predecessor_ids:
                if predecessor not in self.activities:
                    raise ValueError(f"unknown predecessor {predecessor}")
                precedence = model.add(self.starts[key] >= self.ends[predecessor])
                if key in self.selected:
                    precedence.only_enforce_if(self.selected[key])
                    if predecessor in self.selected:
                        model.add_implication(self.selected[key], self.selected[predecessor])
        for key in settings.fixed_activity_ids:
            model.add(self.starts[key] == original[key].start_s)

        for operation in operations:
            key = operation.activity_id
            if key not in original:
                raise ValueError(f"operation references unscheduled activity {key}")
            if operation.operation_id not in settings.equipment_windows:
                continue
            alternatives = []
            for lo, hi in settings.equipment_windows[operation.operation_id]:
                if lo >= hi:
                    raise ValueError("equipment availability window must have positive length")
                within = model.new_bool_var(f"availability:{operation.operation_id}:{lo}:{hi}")
                model.add(self.starts[key] >= lo).only_enforce_if(within)
                model.add(self.ends[key] <= hi).only_enforce_if(within)
                alternatives.append(within)
            model.add_bool_or(alternatives)
        for opening in settings.temporary_openings:
            self._protect_opening(opening, activity_by_option)

        route_choices: dict[str, list[cp_model.IntVar]] = {}
        for route in routes:
            route_operation = self.operations.get(route.operation_id)
            if route.activity_id not in self.selected or route_operation is None:
                raise ValueError("alternate route references unknown mitigation or operation")
            if route.trajectory.frame_id != route_operation.frame_id:
                raise ValueError("alternate route and operation must share a frame")
            selected = self.selected[route.activity_id]
            model.add(
                self.ends[route.activity_id] <= self.starts[route_operation.activity_id]
            ).only_enforce_if(selected)
            route_choices.setdefault(route.operation_id, []).append(selected)
        for alternatives in route_choices.values():
            model.add_at_most_one(alternatives)
        for resource in settings.resources:
            if not resource.demands.keys() <= intervals.keys():
                raise ValueError("resource references unknown activity")
            model.add_cumulative(
                [intervals[key] for key in resource.demands],
                list(resource.demands.values()),
                resource.capacity,
            )

        self.makespan = model.new_int_var(0, horizon, "makespan")
        model.add_max_equality(self.makespan, list(self.ends.values()))
        baseline_end = max(entry.finish_s for entry in original.values())
        self.delay = model.new_int_var(0, horizon, "delay")
        model.add_max_equality(self.delay, [self.makespan - baseline_end, 0])
        movement: list[cp_model.LinearExpr] = []
        for key, entry in original.items():
            if penalty := entry.activity.reschedule_penalty_per_s:
                distance = model.new_int_var(0, max(horizon, entry.start_s), f"movement:{key}")
                model.add_abs_equality(distance, self.starts[key] - entry.start_s)
                movement.append(distance * penalty)
        self.movement = cp_model.LinearExpr.sum(movement)
        self.cost = cp_model.LinearExpr.sum(
            [
                self.selected[option.activity.activity_id]
                * settings.mitigation_costs[option.mitigation_id]
                for option in mitigations
            ]
        )
        self.objective = (
            self.delay * settings.delay_weight
            + self.movement * settings.reschedule_weight
            + self.cost * settings.mitigation_weight
        )
        model.minimize(self.objective)

    def _protect_opening(
        self, opening: TemporaryOpening, activity_by_option: dict[str, str]
    ) -> None:
        opened = activity_by_option.get(opening.opening_mitigation_id)
        restored = activity_by_option.get(opening.restoration_mitigation_id)
        if opened is None or restored is None or opened == restored:
            raise ValueError("temporary opening requires distinct removal and restoration options")
        for key, effect in ((opened, GeometryEffect.REMOVE), (restored, GeometryEffect.ADD)):
            if not any(
                change.obstacle_id == opening.obstacle_id and change.effect is effect
                for change in self.activities[key].completion_effects
            ):
                raise ValueError("temporary opening effects must remove and restore its obstacle")
        if len(set(opening.operation_ids)) != len(opening.operation_ids):
            raise ValueError("temporary opening operation IDs must be unique")
        selected = self.selected[opened]
        self.model.add(selected == self.selected[restored])
        for operation_id in opening.operation_ids:
            operation = self.operations.get(operation_id)
            if operation is None:
                raise ValueError("temporary opening references an unknown operation")
            start = self.starts[operation.activity_id]
            end = self.ends[operation.activity_id]
            self.model.add(self.ends[opened] <= start).only_enforce_if(selected)
            self.model.add(self.ends[restored] >= end).only_enforce_if(selected)
            for key, activity in self.activities.items():
                if key == restored or not any(
                    effect.obstacle_id == opening.obstacle_id
                    and effect.effect is GeometryEffect.ADD
                    for effect in activity.completion_effects
                ):
                    continue
                # Keep this opening continuous from removal through the operation.
                before = self.model.new_bool_var(f"before-opening:{key}:{operation_id}")
                guards = [selected]
                if key in self.selected:
                    guards.append(self.selected[key])
                self.model.add(self.ends[key] < self.ends[opened]).only_enforce_if(
                    [*guards, before]
                )
                self.model.add(self.ends[key] >= end).only_enforce_if([*guards, ~before])

    def validate_rule(self, rule: BlockingRule) -> None:
        ids = {blocker.activity_id for blocker in rule.blockers}
        if ids != set(rule.cut.activity_ids) or len(ids) != len(rule.blockers):
            raise ValueError("blocking intervals must match certificate activities")
        for blocker in rule.blockers:
            key = blocker.activity_id
            removal = blocker.removal_activity_id
            added = {
                effect.obstacle_id
                for effect in self.activities[key].completion_effects
                if effect.effect is GeometryEffect.ADD
            }
            if not added or removal == key:
                raise ValueError("blocker requires an obstacle addition and distinct removal")
            if removal is not None:
                removed = {
                    effect.obstacle_id
                    for effect in self.activities[removal].completion_effects
                    if effect.effect is GeometryEffect.REMOVE
                }
                if not added <= removed:
                    raise ValueError("blocker removal does not remove all its obstacle IDs")
            if any(
                effect.obstacle_id in added
                for other, activity in self.activities.items()
                if other not in (key, removal) and other not in self.selected
                for effect in activity.completion_effects
            ):
                raise ValueError("blocker has an undeclared original geometry transition")

    def rule_violated(self, rule: BlockingRule, schedule: Schedule) -> bool:
        entries = {entry.activity.activity_id: entry for entry in schedule.activities}
        if entries.keys() & self.selected.keys():
            return False
        operation = self.operations[rule.cut.obstruction.context.operation_id]
        transport = entries[operation.activity_id]
        start, finish = transport.start_s, transport.finish_s
        for blocker in rule.blockers:
            entry = entries[blocker.activity_id]
            start = max(start, entry.start_s if blocker.active_from_start else entry.finish_s)
            if blocker.removal_activity_id is not None:
                finish = min(finish, entries[blocker.removal_activity_id].finish_s)
        return start < finish

    def result(
        self, solver: cp_model.CpSolver, schedule_id: str
    ) -> tuple[Schedule, tuple[MitigationOption, ...], Objective]:
        options = tuple(
            option
            for option in self.mitigations
            if solver.boolean_value(self.selected[option.activity.activity_id])
        )
        schedule = Schedule(
            schedule_id=schedule_id,
            activities=tuple(
                ScheduledActivity(activity=activity, start_s=solver.value(self.starts[key]))
                for key, activity in self.activities.items()
                if key not in self.selected or solver.boolean_value(self.selected[key])
            ),
        )
        return (
            schedule,
            options,
            Objective(
                makespan_s=solver.value(self.makespan),
                delay_s=solver.value(self.delay),
                reschedule_cost=solver.value(self.movement),
                mitigation_cost=solver.value(self.cost),
                weighted_total=solver.value(self.objective),
            ),
        )

    def exclude(self, schedule: Schedule) -> None:
        """Exclude precisely the physical decisions of a certified failed candidate."""
        entries = {entry.activity.activity_id: entry.start_s for entry in schedule.activities}
        differences: list[cp_model.LiteralT] = []
        for key, start in self.starts.items():
            if key not in entries:
                differences.append(self.selected[key])
                continue
            changed = self.model.new_bool_var(f"changed:{key}")
            self.model.add(start != entries[key]).only_enforce_if(changed)
            self.model.add(start == entries[key]).only_enforce_if(~changed)
            differences.append(changed)
            if key in self.selected:
                differences.append(~self.selected[key])
        self.model.add_bool_or(differences)

    def add_rule(self, rule: BlockingRule, schedule: Schedule) -> bool:
        """Exclude common overlap of all blocker intervals and the transport."""
        if not self.rule_violated(rule, schedule):
            return False
        operation = self.operations[rule.cut.obstruction.context.operation_id]
        bounds: list[tuple[cp_model.IntVar, cp_model.IntVar | int]] = [
            (self.starts[operation.activity_id], self.ends[operation.activity_id])
        ]
        for blocker in rule.blockers:
            key = blocker.activity_id
            removal = blocker.removal_activity_id
            start = self.starts[key] if blocker.active_from_start else self.ends[key]
            end = self.ends[removal] if removal else self.settings.horizon_s
            bounds.append((start, end))
        # Any pair of half-open intervals can witness an empty common intersection.
        alternatives: list[cp_model.LiteralT] = list(self.selected.values())
        for left, right in combinations(bounds, 2):
            for later, earlier in ((left, right), (right, left)):
                if isinstance(earlier[1], int):
                    continue  # A start at the horizon is handled by the empty interval below.
                separated = self.model.new_bool_var("disjoint")
                self.model.add(later[0] >= earlier[1]).only_enforce_if(separated)
                alternatives.append(separated)
        for start, end in bounds[1:]:
            empty = self.model.new_bool_var("empty blocker interval")
            self.model.add(start >= end).only_enforce_if(empty)
            alternatives.append(empty)
        self.model.add_bool_or(alternatives)
        return True
