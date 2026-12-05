"""Compare independently evidenced reachability and discover minimal blocking sets."""

from itertools import combinations
from time import monotonic
from typing import Literal

from preserve.interfaces import (
    AccessDebtAssessment,
    MotionPlanner,
    MotionQuery,
    UnresolvedAccessCase,
)
from preserve.schemas import (
    BlockingCutSet,
    BlockingSubsetCheck,
    EquipmentOperation,
    GeometryEffect,
    PlanningContext,
    ReachabilityResult,
    Schedule,
    SpatialWorldState,
)
from preserve.schemas import ReachabilityVerdict as Verdict
from preserve.schemas.base import Contract, Identifier, NonnegativeInt, Positive

from .replay import ReplayError, ReplaySnapshot, TemporalSimulator, operation_entry

Subset = tuple[str, ...]


class Evaluation(Contract):
    snapshot: ReplaySnapshot | None = None
    result: ReachabilityResult | None = None
    unresolved: str | None = None


class OperationDebt(Contract):
    operation: EquipmentOperation
    baseline: Evaluation
    scheduled: Evaluation
    changes_during_operation: Subset
    status: Literal["confirmed", "possible", "no_loss"]


class BlockingEvidence(Contract):
    operation: EquipmentOperation
    cut_set: BlockingCutSet
    snapshot: ReplaySnapshot
    proper_subset_states: tuple[ReplaySnapshot, ...]
    assumptions: tuple[str, ...]
    candidate_deferrals: Subset


class DiscoveryReport(Contract):
    assessment: AccessDebtAssessment
    evidence: tuple[BlockingEvidence, ...]
    operations: tuple[OperationDebt, ...]
    candidate_visits: int
    planner_calls: int
    budget_exhausted: bool


class _Settings(Contract):
    model_id: Identifier
    max_candidates: NonnegativeInt
    assume_monotone: bool


class _Limits(Contract):
    timeout_s: Positive


class _Budget:
    def __init__(self, timeout_s: float, max_candidates: int) -> None:
        self.deadline = monotonic() + _Limits(timeout_s=timeout_s).timeout_s
        self.remaining = max_candidates
        self.candidate_visits = 0
        self.planner_calls = 0
        self.exhausted = False

    def time_available(self) -> bool:
        if monotonic() >= self.deadline:
            self.exhausted = True
            return False
        return True

    def visit(self) -> bool:
        if not self.time_available() or self.remaining == 0:
            self.exhausted = True
            return False
        self.remaining -= 1
        self.candidate_visits += 1
        return True


def _verdict(evaluation: Evaluation) -> Verdict:
    return evaluation.result.verdict if evaluation.result else Verdict.UNKNOWN


class _OperationSearch:
    def __init__(
        self,
        engine: "BlockingSetDiscovery",
        initial: SpatialWorldState,
        schedule: Schedule,
        operation: EquipmentOperation,
        budget: _Budget,
    ) -> None:
        self.engine = engine
        self.initial = initial
        self.schedule = schedule
        self.operation = operation
        self.budget = budget
        self.cache: dict[Subset, Evaluation] = {}
        entry = operation_entry(schedule, operation)
        if operation.frame_id != initial.occupancy.frame_id:
            raise ValueError("operation and world must share a frame")
        effects = tuple(item for item in schedule.activities if item.activity.completion_effects)
        before = tuple(item for item in effects if item.finish_s <= entry.start_s)
        self.candidates = tuple(sorted(item.activity.activity_id for item in before))
        self.during = tuple(
            sorted(
                item.activity.activity_id
                for item in effects
                if entry.start_s < item.finish_s < entry.finish_s
            )
        )
        transformations = tuple(
            effect for item in before for effect in item.activity.completion_effects
        )
        ids = [effect.obstacle_id for effect in transformations]
        self.monotone = (
            engine.settings.assume_monotone
            and not self.during
            and len(ids) == len(set(ids))
            and not set(ids).intersection(obstacle.obstacle_id for obstacle in initial.obstacles)
            and all(
                effect.effect is GeometryEffect.ADD and effect.frame_id == operation.frame_id
                for effect in transformations
            )
        )

    def evaluate(self, subset: Subset) -> Evaluation:
        if subset not in self.cache:
            self.cache[subset] = self._evaluate(subset)
        return self.cache[subset]

    def _evaluate(self, subset: Subset) -> Evaluation:
        try:
            snapshot = self.engine.simulator.snapshot(
                self.initial, self.schedule, self.operation, activity_ids=subset
            )
        except ReplayError as error:
            return Evaluation(unresolved=str(error))
        if self.during and subset and subset == self.candidates:
            return Evaluation(
                snapshot=snapshot,
                unresolved="geometry changes during transport require time-dependent verification",
            )
        query = MotionQuery(
            world=snapshot.world, operation=self.operation, model_id=self.engine.settings.model_id
        )
        remaining_s = self.budget.deadline - monotonic()
        if remaining_s <= 0:
            self.budget.exhausted = True
            return Evaluation(snapshot=snapshot, unresolved="search deadline exhausted")
        self.budget.planner_calls += 1
        result = self.engine.planner.assess(query, timeout_s=remaining_s)
        if not self.budget.time_available():
            return Evaluation(snapshot=snapshot, unresolved="search deadline exhausted")
        expected = PlanningContext(
            world_id=query.world.world_id,
            world_version=query.world.version,
            operation_id=query.operation.operation_id,
            model_id=query.model_id,
            frame_id=query.operation.frame_id,
        )
        if result.context != expected:
            return Evaluation(snapshot=snapshot, unresolved="planner returned mismatched context")
        path = result.trajectory
        if path and (
            path.poses[0] != self.operation.start or path.poses[-1] != self.operation.goal
        ):
            return Evaluation(snapshot=snapshot, unresolved="planner returned mismatched endpoints")
        detail = result.reason.value if result.verdict is Verdict.UNKNOWN else None
        return Evaluation(snapshot=snapshot, result=result, unresolved=detail)

    def scheduled_debt(self) -> OperationDebt:
        baseline = self.evaluate(())
        scheduled = self.evaluate(self.candidates)
        if self.during and not self.candidates:
            scheduled = Evaluation(
                snapshot=scheduled.snapshot,
                unresolved="geometry changes during transport require time-dependent verification",
            )
        before, after = _verdict(baseline), _verdict(scheduled)
        status: Literal["confirmed", "possible", "no_loss"] = "no_loss"
        if (
            before is Verdict.FEASIBLE_UNDER_MODEL
            and after is Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL
        ):
            status = "confirmed"
        elif (
            before is not Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL
            and after is not Verdict.FEASIBLE_UNDER_MODEL
        ):
            status = "possible"
        return OperationDebt(
            operation=self.operation,
            baseline=baseline,
            scheduled=scheduled,
            changes_during_operation=self.during,
            status=status,
        )

    def discover(
        self, max_order: int, unresolved: list[UnresolvedAccessCase]
    ) -> list[BlockingEvidence]:
        evidence: list[BlockingEvidence] = []
        baseline = self.evaluate(())
        if _verdict(baseline) is Verdict.UNKNOWN:
            unresolved.append(
                self.issue((), baseline.unresolved or "baseline reachability unknown")
            )
            return evidence
        if _verdict(baseline) is Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL:
            return evidence
        blocked: list[frozenset[str]] = []
        for order in range(1, min(max_order, len(self.candidates)) + 1):
            for subset in combinations(self.candidates, order):
                if not self.budget.visit():
                    unresolved.append(
                        self.issue(subset, "search budget exhausted at this candidate")
                    )
                    return evidence
                if self.monotone and any(cut.issubset(subset) for cut in blocked):
                    continue
                evaluation = self.evaluate(subset)
                if evaluation.unresolved:
                    unresolved.append(self.issue(subset, evaluation.unresolved))
                if evaluation.result is None or evaluation.result.obstruction is None:
                    continue
                if self.monotone:
                    blocked.append(frozenset(subset))
                item = self.minimal_evidence(subset, evaluation, unresolved)
                if item is not None:
                    evidence.append(item)
                if not self.budget.time_available():
                    return evidence
        return evidence

    def issue(self, subset: Subset, detail: str) -> UnresolvedAccessCase:
        return UnresolvedAccessCase(
            operation_id=self.operation.operation_id, activity_ids=subset, detail=detail
        )

    def minimal_evidence(
        self,
        subset: Subset,
        evaluation: Evaluation,
        unresolved: list[UnresolvedAccessCase],
    ) -> BlockingEvidence | None:
        assert evaluation.result and evaluation.result.obstruction and evaluation.snapshot
        checks: list[BlockingSubsetCheck] = []
        states: list[ReplaySnapshot] = []
        unknown = False
        for order in range(len(subset)):
            for proper in combinations(subset, order):
                if not self.budget.time_available():
                    unresolved.append(
                        self.issue(subset, "deadline exhausted during minimality checks")
                    )
                    return None
                witness = self.cache[proper]
                if _verdict(witness) is Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL:
                    return None
                if _verdict(witness) is Verdict.UNKNOWN:
                    unknown = True
                    continue
                assert witness.result and witness.snapshot
                checks.append(
                    BlockingSubsetCheck(applied_activity_ids=proper, result=witness.result)
                )
                states.append(witness.snapshot)
        if unknown:
            unresolved.append(self.issue(subset, "proper-subset feasibility is unresolved"))
            return None
        certificate = evaluation.result.obstruction
        world = evaluation.snapshot.world
        return BlockingEvidence(
            operation=self.operation,
            cut_set=BlockingCutSet(
                activity_ids=subset,
                obstruction=certificate,
                proper_subset_checks=tuple(checks),
            ),
            snapshot=evaluation.snapshot,
            proper_subset_states=tuple(states),
            assumptions=tuple(
                dict.fromkeys(
                    (
                        "Geometry is frozen at operation start in each counterfactual.",
                        *world.assumptions,
                        *world.uncertainty.assumptions,
                        *evaluation.result.uncertainty.assumptions,
                        *certificate.assumptions,
                    )
                )
            ),
            candidate_deferrals=subset,
        )


class BlockingSetDiscovery:
    """Use a caller-supplied motion planner for every reachability verdict."""

    def __init__(
        self,
        planner: MotionPlanner,
        *,
        model_id: str,
        max_candidates: int = 10_000,
        assume_monotone: bool = False,
    ) -> None:
        self.settings = _Settings(
            model_id=model_id, max_candidates=max_candidates, assume_monotone=assume_monotone
        )
        self.planner = planner
        self.simulator = TemporalSimulator()

    def discover(
        self,
        initial: SpatialWorldState,
        schedule: Schedule,
        operations: tuple[EquipmentOperation, ...],
        *,
        max_order: int,
        timeout_s: float,
    ) -> AccessDebtAssessment:
        return self.analyze(
            initial, schedule, operations, max_order=max_order, timeout_s=timeout_s
        ).assessment

    def analyze(
        self,
        initial: SpatialWorldState,
        schedule: Schedule,
        operations: tuple[EquipmentOperation, ...],
        *,
        max_order: int = 2,
        timeout_s: float,
    ) -> DiscoveryReport:
        if type(max_order) is not int or max_order < 1:
            raise ValueError("max_order must be a positive integer")
        if len({operation.operation_id for operation in operations}) != len(operations):
            raise ValueError("operation IDs must be unique")
        budget = _Budget(timeout_s, self.settings.max_candidates)
        unresolved: list[UnresolvedAccessCase] = []
        debts: list[OperationDebt] = []
        evidence: list[BlockingEvidence] = []
        for operation in operations:
            search = _OperationSearch(self, initial, schedule, operation, budget)
            debt = search.scheduled_debt()
            debts.append(debt)
            if debt.status == "possible" and debt.scheduled.unresolved:
                unresolved.append(search.issue(search.candidates, debt.scheduled.unresolved))
            if not search.during:
                evidence.extend(search.discover(max_order, unresolved))
            elif _verdict(debt.baseline) is Verdict.UNKNOWN:
                unresolved.append(search.issue((), debt.baseline.unresolved or "baseline unknown"))
        return DiscoveryReport(
            assessment=AccessDebtAssessment(
                cut_sets=tuple(item.cut_set for item in evidence),
                unresolved_cases=tuple(dict.fromkeys(unresolved)),
                requested_max_order=max_order,
                completed=not budget.exhausted,
            ),
            evidence=tuple(evidence),
            operations=tuple(debts),
            candidate_visits=budget.candidate_visits,
            planner_calls=budget.planner_calls,
            budget_exhausted=budget.exhausted,
        )
