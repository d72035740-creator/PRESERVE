"""Counterexample-guided repair with exact, independently verified proposals."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from time import monotonic
from uuid import uuid4

from ortools.sat.python import cp_model  # type: ignore[import-not-found, unused-ignore]

from preserve.interfaces import AccessDebtAssessment, RepairOutcome, RepairStatus, ScheduleVerifier
from preserve.schemas import (
    EquipmentOperation,
    GeometryEffect,
    MitigationOption,
    ReachabilityVerdict,
    Schedule,
    ScheduleRepairPlan,
    ScheduleRevalidationReport,
    SpatialWorldState,
)
from preserve.schemas.base import Contract, Identifier, Text

from .model import BlockingRule, Objective, SchedulingModel, Settings
from .verification import ReplayScheduleVerifier


class CutExplanation(Contract):
    kind: Text
    operation_ids: tuple[Identifier, ...]
    certificate_ids: tuple[Identifier, ...]
    blocker_activity_ids: tuple[Identifier, ...] = ()


@dataclass(frozen=True)
class Iteration:
    solver_status: str
    solve_s: float
    candidate: Schedule | None = None
    objective: Objective | None = None
    verification: ScheduleRevalidationReport | None = None
    verification_s: float = 0
    added_cuts: tuple[CutExplanation, ...] = ()


class PhysicalOptimality(StrEnum):
    NOT_ESTABLISHED = "NOT_ESTABLISHED"
    VERIFIED_FEASIBLE = "VERIFIED_FEASIBLE"
    BEST_VERIFIED_WITH_UNRESOLVED = "BEST_VERIFIED_WITH_UNRESOLVED"
    PROVEN_OPTIMAL_UNDER_MODEL = "PROVEN_OPTIMAL_UNDER_MODEL"


@dataclass(frozen=True)
class RepairRun:
    outcome: RepairOutcome
    iterations: tuple[Iteration, ...]
    elapsed_s: float
    requires_human_approval: bool = True
    physical_optimality: PhysicalOptimality = PhysicalOptimality.NOT_ESTABLISHED
    skipped_unresolved_candidates: int = 0

    @property
    def solver_elapsed_s(self) -> float:
        return sum(step.solve_s for step in self.iterations)


class CpSatScheduleOptimizer:
    def __init__(
        self,
        verifier: ScheduleVerifier,
        settings: Settings,
        rules: tuple[BlockingRule, ...] = (),
    ) -> None:
        self.verifier = verifier
        self.settings = settings
        self.rules = rules

    def repair(
        self,
        initial: SpatialWorldState,
        baseline: Schedule,
        operations: tuple[EquipmentOperation, ...],
        access_debt: AccessDebtAssessment,
        mitigations: tuple[MitigationOption, ...],
        *,
        timeout_s: float,
    ) -> RepairOutcome:
        return self.repair_with_trace(
            initial, baseline, operations, access_debt, mitigations, timeout_s=timeout_s
        ).outcome

    def repair_with_trace(
        self,
        initial: SpatialWorldState,
        baseline: Schedule,
        operations: tuple[EquipmentOperation, ...],
        access_debt: AccessDebtAssessment,
        mitigations: tuple[MitigationOption, ...],
        *,
        timeout_s: float,
    ) -> RepairRun:
        if not isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("timeout_s must be finite and nonnegative")
        started = monotonic()
        deadline = started + timeout_s
        replay = self.verifier if isinstance(self.verifier, ReplayScheduleVerifier) else None
        model = SchedulingModel(
            baseline,
            operations,
            mitigations,
            self.settings,
            replay.alternate_routes if replay else (),
        )
        activities = {entry.activity.activity_id for entry in baseline.activities}
        requested = {operation.operation_id: operation for operation in operations}
        for rule in self.rules:
            context = rule.cut.obstruction.context
            operation = requested.get(context.operation_id)
            if (
                rule.cut not in access_debt.cut_sets
                or rule.initial_world_version != initial.version
                or operation is None
                or context.world_id != initial.world_id
                or context.frame_id != operation.frame_id
                or any(
                    check.result.context.world_id != initial.world_id
                    for check in rule.cut.proper_subset_checks
                )
                or any(
                    blocker.activity_id not in activities
                    or (
                        blocker.removal_activity_id is not None
                        and blocker.removal_activity_id not in activities
                    )
                    for blocker in rule.blockers
                )
            ):
                raise ValueError("blocking rule is not scoped to this assessment and problem")
            model.validate_rule(rule)
        # A certified subset may rely on initial obstacles. Other original activities
        # can remove them, invalidating an interval-wide implication.
        initial_obstacle_ids = {obstacle.obstacle_id for obstacle in initial.obstacles}
        original_removes_initial = any(
            effect.effect is GeometryEffect.REMOVE and effect.obstacle_id in initial_obstacle_ids
            for entry in baseline.activities
            for effect in entry.activity.completion_effects
        )
        usable_rules = () if original_removes_initial else self.rules
        trace: list[Iteration] = []
        physical_models: dict[str, str] | None = None
        skipped_unresolved = 0
        run_id = uuid4().hex

        def finish(
            status: RepairStatus, detail: str, plan: ScheduleRepairPlan | None = None
        ) -> RepairRun:
            optimality = PhysicalOptimality.NOT_ESTABLISHED
            if plan is not None:
                if skipped_unresolved > 0:
                    optimality = PhysicalOptimality.BEST_VERIFIED_WITH_UNRESOLVED
                elif trace[-1].solver_status == "OPTIMAL":
                    optimality = PhysicalOptimality.PROVEN_OPTIMAL_UNDER_MODEL
                else:
                    optimality = PhysicalOptimality.VERIFIED_FEASIBLE
            return RepairRun(
                RepairOutcome(status=status, detail=detail, plan=plan),
                tuple(trace),
                monotonic() - started,
                physical_optimality=optimality,
                skipped_unresolved_candidates=skipped_unresolved,
            )

        for index in range(self.settings.max_iterations):
            remaining = deadline - monotonic()
            if remaining <= 0:
                return finish(RepairStatus.TIMEOUT, "Wall-clock budget exhausted.")
            solver = cp_model.CpSolver()
            solver.parameters.max_time_in_seconds = remaining
            solver.parameters.num_search_workers = 1
            status = solver.solve(model.model)
            label = solver.status_name(status)
            if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
                trace.append(Iteration(label, solver.wall_time))
                if status == cp_model.INFEASIBLE:
                    if skipped_unresolved > 0:
                        return finish(
                            RepairStatus.UNRESOLVED,
                            "Remaining candidates are solver-infeasible after skipping "
                            "unresolved candidates; physical infeasibility is unproven.",
                        )
                    return finish(RepairStatus.SOLVER_INFEASIBLE, "Encoded model is infeasible.")
                if status == cp_model.UNKNOWN:
                    return finish(RepairStatus.TIMEOUT, "CP-SAT exhausted its search time budget.")
                return finish(
                    RepairStatus.UNRESOLVED, f"CP-SAT returned {label}. Check model bounds."
                )

            candidate, options, objective = model.result(solver, f"repair-{run_id}-{index}")
            if monotonic() >= deadline:
                trace.append(Iteration(label, solver.wall_time, candidate, objective))
                return finish(
                    RepairStatus.TIMEOUT, "Budget exhausted before physical verification."
                )
            verification_started = monotonic()
            # The declared verifier protocol is synchronous. The built-in verifier can
            # additionally accept the remaining budget for its planning calls.
            if replay is not None:
                report = replay.revalidate_until(initial, candidate, operations, deadline)
            else:
                report = self.verifier.revalidate(initial, candidate, operations)

            verification_s = monotonic() - verification_started
            results = {result.context.operation_id: result for result in report.results}
            cuts: list[CutExplanation] = []
            trace.append(
                Iteration(label, solver.wall_time, candidate, objective, report, verification_s)
            )
            if monotonic() >= deadline:
                return finish(
                    RepairStatus.TIMEOUT, "Budget exhausted during physical verification."
                )
            if (
                report.schedule != candidate
                or results.keys() != requested.keys()
                or len(report.results) != len(results)
                or any(
                    result.context.frame_id != requested[key].frame_id
                    or result.context.world_id != initial.world_id
                    for key, result in results.items()
                )
            ):
                return finish(
                    RepairStatus.UNRESOLVED, "Verifier returned mismatched schedule or scope."
                )
            current_models = {key: result.context.model_id for key, result in results.items()}
            if physical_models is not None and physical_models != current_models:
                return finish(RepairStatus.UNRESOLVED, "Physical model changed during repair.")
            physical_models = current_models
            if all(
                result.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL
                for result in results.values()
            ):
                if any(
                    model.rule_violated(rule, candidate)
                    and results[rule.cut.obstruction.context.operation_id].context.model_id
                    == rule.cut.obstruction.context.model_id
                    for rule in usable_rules
                ):
                    return finish(
                        RepairStatus.UNRESOLVED,
                        "Feasible replay conflicts with a declared blocking assumption.",
                    )
                plan = ScheduleRepairPlan(
                    original=baseline,
                    candidate=candidate,
                    mitigations=options,
                    operation_ids=tuple(requested),
                    revalidation=report,
                )
                return finish(
                    RepairStatus.VERIFIED_REPAIR,
                    (
                        "Best independently verified feasible solution found; cheaper unresolved "
                        "candidates were skipped and not proven infeasible. "
                        if skipped_unresolved > 0
                        else (
                            "Independently verified and optimal under the declared model. "
                            if status == cp_model.OPTIMAL
                            else "Independently verified with physical optimality unproven. "
                        )
                    )
                    + "Human approval required before external changes.",
                    plan,
                )

            obstructions = {
                key: result.obstruction
                for key, result in results.items()
                if result.obstruction is not None
            }
            if not obstructions:
                # Skip this unresolved candidate (do NOT treat as mathematically infeasible)
                # and continue exploring other legal schedule candidates.
                skipped_unresolved += 1
                model.exclude(candidate)
                continue
            for rule in usable_rules:
                proof = rule.cut.obstruction
                observed = obstructions.get(proof.context.operation_id)
                if observed is not None and observed.context.model_id == proof.context.model_id:
                    if model.add_rule(rule, candidate):
                        cuts.append(
                            CutExplanation(
                                kind="blocking_interval_disjunction",
                                operation_ids=(proof.context.operation_id,),
                                certificate_ids=(proof.certificate_id, observed.certificate_id),
                                blocker_activity_ids=rule.cut.activity_ids,
                            )
                        )
            if not cuts:
                model.exclude(candidate)
                cuts.append(
                    CutExplanation(
                        kind="exact_candidate_exclusion",
                        operation_ids=tuple(obstructions),
                        certificate_ids=tuple(
                            proof.certificate_id for proof in obstructions.values()
                        ),
                    )
                )
            trace[-1] = Iteration(
                label, solver.wall_time, candidate, objective, report, verification_s, tuple(cuts)
            )
        return finish(RepairStatus.UNRESOLVED, "Repair iteration budget exhausted.")


CPSATScheduleOptimizer = CpSatScheduleOptimizer
