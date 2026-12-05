"""Integer scheduling and proof-scoped disjunctive cuts."""

from dataclasses import dataclass
from itertools import combinations
from typing import Annotated

from ortools.sat.python import cp_model  # type: ignore[import-not-found, unused-ignore]
from pydantic import Field

from preserve.schemas import (
    BlockingCutSet,
    EquipmentOperation,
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
        ids = {blocker.activity_id for blocker in rule.blockers}
        if ids != set(rule.cut.activity_ids) or len(ids) != len(rule.blockers):
            raise ValueError("blocking intervals must match certificate activities")
        operation = self.operations[rule.cut.obstruction.context.operation_id]
        entries = {entry.activity.activity_id: entry for entry in schedule.activities}
        if entries.keys() & self.selected.keys():
            return False
        transport = entries[operation.activity_id]
        bounds: list[tuple[cp_model.IntVar, cp_model.IntVar | int, int, int]] = [
            (
                self.starts[operation.activity_id],
                self.ends[operation.activity_id],
                transport.start_s,
                transport.finish_s,
            )
        ]
        for blocker in rule.blockers:
            key = blocker.activity_id
            removal = blocker.removal_activity_id
            start = self.starts[key] if blocker.active_from_start else self.ends[key]
            actual_start = (
                entries[key].start_s if blocker.active_from_start else entries[key].finish_s
            )
            end = self.ends[removal] if removal else self.settings.horizon_s
            actual_end = entries[removal].finish_s if removal else self.settings.horizon_s
            bounds.append((start, end, actual_start, actual_end))
        if max(bound[2] for bound in bounds) >= min(bound[3] for bound in bounds):
            return False
        # Any pair of half-open intervals can witness an empty common intersection.
        alternatives: list[cp_model.LiteralT] = list(self.selected.values())
        for left, right in combinations(bounds, 2):
            for later, earlier in ((left, right), (right, left)):
                if isinstance(earlier[1], int):
                    continue  # A start at the horizon is handled by the empty interval below.
                separated = self.model.new_bool_var("disjoint")
                self.model.add(later[0] >= earlier[1]).only_enforce_if(separated)
                alternatives.append(separated)
        for start, end, _, _ in bounds[1:]:
            empty = self.model.new_bool_var("empty blocker interval")
            self.model.add(start >= end).only_enforce_if(empty)
            alternatives.append(empty)
        self.model.add_bool_or(alternatives)
        return True
