"""Checks for reproducible numerical claims and bound path receipts."""

from ortools.sat.python import cp_model

from preserve.interfaces import MotionQuery
from preserve.optimization import ReplayScheduleVerifier
from preserve.optimization.model import SchedulingModel
from preserve.planning.verifier import SweptMotionVerifier, trajectory_evidence
from preserve.project.certificate import DecisionCertificate
from preserve.project.context import ProjectContext, canonical_sha, resolve_context
from preserve.schemas import SpatialWorldState
from preserve.temporal import TemporalSimulator


def audit_numbers(context: ProjectContext, cert: DecisionCertificate) -> tuple[str, ...]:
    report = cert.independent_verification
    if report is None:
        return (
            ("Numerical claims lack a schedule receipt.",)
            if (cert.minimum_clearance_m is not None or cert.objective is not None)
            else ()
        )
    issues = []
    distances = []
    for row in report.results:
        if row.verification and row.verification.swept_motion_verified:
            if (
                row.trajectory is None
                or trajectory_evidence(row.trajectory) not in row.verification.evidence
            ):
                issues.append(f"Trajectory digest mismatch: {row.context.operation_id}")
            distances.append(row.verification.minimum_clearance_m)
    known_distances = [value for value in distances if value is not None]
    if cert.minimum_clearance_m != min(known_distances, default=None) and (
        cert.minimum_clearance_m is not None or cert.approval == "pending"
    ):
        issues.append("Reported clearance differs from independent receipts.")
    if cert.objective is None:
        if cert.approval == "pending":
            issues.append("Pending repair has no cost breakdown.")
        return tuple(issues)
    old = {entry.activity.activity_id: entry for entry in context.schedule.activities}
    new = {entry.activity.activity_id: entry for entry in report.schedule.activities}
    if not old or old.keys() != new.keys() or any(old[k].activity != new[k].activity for k in old):
        return (*issues, "Cost audit supports time changes to the declared activities only.")
    makespan = max(entry.finish_s for entry in new.values())
    delay = max(0, makespan - max(entry.finish_s for entry in old.values()))
    movement = sum(
        abs(old[k].start_s - new[k].start_s) * old[k].activity.reschedule_penalty_per_s for k in old
    )
    expected = dict(
        makespan_s=makespan,
        delay_s=delay,
        reschedule_cost=movement,
        mitigation_cost=0,
        weighted_total=delay * context.settings.delay_weight
        + movement * context.settings.reschedule_weight,
    )
    if cert.objective != expected:
        issues.append("Repair cost differs from the declared schedule and weights.")
    return tuple(issues)


def replay_paths(
    context: ProjectContext, world: SpatialWorldState, cert: DecisionCertificate
) -> tuple[str, ...]:
    report = cert.independent_verification
    if report is None:
        return ("Missing independent schedule receipt.",)
    resolved = resolve_context(context)
    operations = {op.operation_id: op for op in resolved.operations}
    if (
        not operations
        or resolved.issues
        or len(operations) != len(report.results)
        or {r.context.operation_id for r in report.results} != operations.keys()
    ):
        return ("Schedule receipt does not cover the declared operations.",)
    schedule = report.schedule
    if not ReplayScheduleVerifier._valid_effect_timeline(world, schedule):
        return ("Schedule contains inconsistent geometry transitions.",)
    model = SchedulingModel(context.schedule, resolved.operations, (), context.settings)
    if set(model.starts) != {entry.activity.activity_id for entry in schedule.activities}:
        return ("Schedule differs from declared activities.",)
    for entry in schedule.activities:
        key = entry.activity.activity_id
        if model.activities[key] != entry.activity:
            return ("Schedule modifies an activity definition.",)
        model.model.add(model.starts[key] == entry.start_s)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 3
    solver.parameters.num_search_workers = 1
    if solver.solve(model.model) not in {cp_model.OPTIMAL, cp_model.FEASIBLE}:
        return ("Schedule could not be verified against project constraints.",)
    simulator, verifier = TemporalSimulator(), SweptMotionVerifier()
    issues = []
    for row in report.results:
        op = operations[row.context.operation_id]
        entry = next(
            item for item in schedule.activities if item.activity.activity_id == op.activity_id
        )
        if any(
            entry.start_s < item.finish_s < entry.finish_s and item.activity.completion_effects
            for item in schedule.activities
        ):
            issues.append(f"Mid-transport geometry change: {op.operation_id}")
            continue
        state = simulator.before_operation(world, schedule, op)
        query = MotionQuery(world=state, operation=op, model_id=row.context.model_id)
        if row.trajectory is None or row.verification is None:
            issues.append(f"Missing independently verified path: {op.operation_id}")
            continue
        fresh = verifier.verify(query, row.trajectory)
        if not fresh.swept_motion_verified or canonical_sha(fresh) != canonical_sha(
            row.verification
        ):
            issues.append(f"Independent swept-path receipt differs on replay: {op.operation_id}")
    return tuple(issues)
