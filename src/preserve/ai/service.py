"""Bounded orchestration over explicit evidence and production engineering tools."""

import base64
import binascii
import csv
import json
import os
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from io import StringIO
from pathlib import Path
from time import monotonic
from typing import Any, Literal, Protocol, TypeVar
from uuid import uuid4

from pydantic import ValidationError

from preserve.confidence import certificate_score
from preserve.interfaces import MotionQuery, ObservationFusion
from preserve.optimization import CpSatScheduleOptimizer, ReplayScheduleVerifier, Settings
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import (
    EvidenceReference,
    ReachabilityResult,
    ReachabilityVerdict,
    Schedule,
    SpatialObservation,
    SpatialWorldState,
)
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator

from .contracts import (
    Attachment,
    EvidenceJob,
    Finding,
    Job,
    JobField,
    ModelCall,
    Report,
    Request,
    Source,
    TraceEvent,
)
from .providers import Provider

MODEL_ID = "holonomic-se2-v1"
FIELDS: tuple[JobField, ...] = (
    "world",
    "schedule",
    "operations",
    "mitigations",
    "settings",
    "observations",
)
QUESTIONS = {
    "world": "Supply a metric world or calibrated observations with a configured fusion frame.",
    "schedule": "Supply activity starts, durations, timing windows, dependencies and effects.",
    "operations": "Supply delivery IDs, measured footprints, frame and start/goal poses.",
    "settings": "Supply the optimization horizon, fixed activities and explicit mitigation costs.",
}
T = TypeVar("T")


class Invoke(Protocol):
    def __call__(self, step: str, action: Callable[[], T], /) -> T: ...


class Geo3D(Protocol):
    def observe(self, photo: Attachment, *, timeout_s: float) -> SpatialObservation | None:
        """Return a calibrated canonical observation, when supported by trusted evidence."""
        ...


class Stopped(Exception):
    pass


class _BudgetedPlanner:
    def __init__(self, remaining: Callable[[], float]) -> None:
        self.remaining = remaining
        self.planner = LatticeMotionPlanner()

    def assess(self, query: MotionQuery, *, timeout_s: float) -> ReachabilityResult:
        return self.planner.assess(query, timeout_s=min(timeout_s, self.remaining()))


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _structured(attachment: Attachment) -> dict[str, Any]:
    if attachment.media_type == "application/json":
        payload = json.loads(attachment.data, object_pairs_hook=_unique_object)
        if not isinstance(payload, dict):
            raise ValueError("expected a canonical job object")
        return payload
    rows = csv.reader(StringIO(attachment.data), strict=True)
    if next(rows, None) != ["field", "json"]:
        raise ValueError("expected field,json CSV header")
    result: dict[str, Any] = {}
    for field, value in rows:
        if field in result:
            raise ValueError("duplicate field")
        result[field] = json.loads(value, object_pairs_hook=_unique_object)
    return result


def _source(reference: EvidenceReference, data: bytes) -> EvidenceReference:
    digest = sha256(data).hexdigest()
    if reference.sha256 is not None and reference.sha256 != digest:
        raise ValueError("attachment digest mismatch")
    return reference.model_copy(update={"sha256": digest})


class ContextualService:
    def __init__(
        self,
        trace_dir: Path,
        *,
        provider: Provider | None = None,
        geo3d: Geo3D | None = None,
        fusion: ObservationFusion | None = None,
    ) -> None:
        self.trace_dir = trace_dir
        self.provider = provider
        self.geo3d = geo3d
        self.fusion = fusion

    def evaluate(
        self,
        request: Request,
        *,
        timeout_s: float = 60.0,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> Report:
        if not 0 < timeout_s <= 300:
            raise ValueError("timeout_s must be in (0, 300]")
        started = monotonic()
        deadline = started + timeout_s
        events: list[TraceEvent] = []
        values: dict[str, Any] = {}
        sources: dict[JobField, Source] = {}
        findings: list[Finding] = []
        calls: list[ModelCall] = []
        questions: list[str] = []
        goal_source = _source(
            EvidenceReference(
                evidence_id="goal",
                source_uri="urn:preserve:request:goal",
                description="User request",
            ),
            request.goal.encode(),
        )
        refs = [goal_source]
        job = Job()
        output: dict[str, Any] = {"status": "clarification"}

        def remaining() -> float:
            left = deadline - monotonic()
            if left <= 0 or cancelled():
                raise Stopped
            return left

        def event(
            step: str, status: Literal["completed", "invalid", "failed"] = "completed"
        ) -> None:
            events.append(TraceEvent(step=step, elapsed_s=monotonic() - started, status=status))

        def invoke(step: str, action: Callable[[], T]) -> T:
            remaining()
            try:
                result = action()
            except Stopped:
                raise
            except Exception:
                event(step, "failed")
                raise
            event(step)
            remaining()
            return result

        def infer(attachment: Attachment | None, ref: EvidenceReference) -> None:
            provider = self.provider
            if provider is None or len(calls) >= 5:
                return
            # One attempt per source. No request-selected endpoints or model tools.
            interpretation, record = provider.interpret(
                request.goal, attachment, min(15.0, remaining())
            )
            calls.append(record)
            event("model interpretation", "invalid" if record.failure else "completed")
            remaining()
            if interpretation is None:
                return
            if attachment is None:
                output["goal_summary"] = interpretation.goal_summary
            photo = attachment is not None and attachment.media_type.startswith("image/")
            source_text = request.goal if attachment is None else attachment.data
            for item in interpretation.proposals:
                if photo:
                    if item.pointer != "/scene":
                        continue
                    item = item.model_copy(update={"kind": "hypothesis", "quote": "image"})
                elif item.pointer == "/scene" or item.quote not in source_text:
                    continue
                findings.append(
                    Finding(proposal=item, source=Source(reference=ref, locator=item.quote))
                )

        try:
            remaining()
            infer(None, goal_source)
            for attachment in request.attachments:
                remaining()
                media = attachment.media_type
                photo = media.startswith("image/")
                try:
                    data = (
                        base64.b64decode(attachment.data, validate=True)
                        if photo
                        else attachment.data.encode()
                    )
                    if photo and not data.startswith(
                        b"\x89PNG\r\n\x1a\n" if media == "image/png" else b"\xff\xd8\xff"
                    ):
                        raise ValueError("image header does not match media type")
                    ref = _source(attachment.source, data)
                    if any(item.evidence_id == ref.evidence_id for item in refs):
                        raise ValueError("duplicate source ID")
                    refs.append(ref)
                    attachment = attachment.model_copy(update={"source": ref})
                    if media in {"application/json", "text/csv"}:
                        incoming = _structured(attachment)
                        Job.model_validate_json(json.dumps(incoming))
                        if values.keys() & incoming.keys():
                            raise ValueError("conflicting job fields")
                        values.update(incoming)
                        for field in FIELDS:
                            if field in incoming:
                                locator = (
                                    f"/{field}" if media == "application/json" else f"field={field}"
                                )
                                sources[field] = Source(reference=ref, locator=locator)
                    elif photo:
                        geo3d = self.geo3d
                        if geo3d is not None:
                            observation = invoke(
                                "Geo3D observation",
                                partial(geo3d.observe, attachment, timeout_s=remaining()),
                            )
                            if observation is not None:
                                if observation.image != ref:
                                    raise ValueError("Geo3D returned a mismatched source")
                                existing = values.get("observations", [])
                                observations = [*existing, observation.model_dump(mode="json")]
                                Job.model_validate_json(json.dumps({"observations": observations}))
                                values["observations"] = observations
                                sources.setdefault(
                                    "observations",
                                    Source(
                                        reference=ref,
                                        locator="canonical observations[].image",
                                    ),
                                )
                    event("ingest attachment")
                except (ValidationError, ValueError, csv.Error, binascii.Error, RecursionError):
                    event("ingest attachment", "invalid")
                    questions.append(f"Correct or replace source {attachment.source.evidence_id}.")
                    continue
                if media not in {"application/json", "text/csv"}:
                    infer(attachment, ref)
            job = Job.model_validate_json(json.dumps(values))
            if self.provider is None:
                event("deterministic structured-input interpretation")
            fusion = self.fusion
            world = job.world
            if job.observations and fusion is not None:
                world = invoke("spatial fusion", lambda: fusion.fuse(job.observations, job.world))
            elif job.observations:
                questions.append(
                    "Configure calibrated spatial fusion to incorporate supplied observations."
                )
            for field, present in (
                ("world", world),
                ("schedule", job.schedule),
                ("operations", job.operations),
                ("settings", job.settings),
            ):
                if not present:
                    questions.append(QUESTIONS[field])
            schedule, settings = job.schedule, job.settings
            if world and schedule and settings and job.operations:
                ids = {entry.activity.activity_id for entry in schedule.activities}
                if (
                    len(schedule.activities) > 64
                    or world.occupancy.width_cells * world.occupancy.height_cells > 250_000
                ):
                    questions.append(
                        "Reduce the job to at most 64 activities and 250,000 grid cells."
                    )
                for operation in job.operations:
                    if (
                        operation.activity_id not in ids
                        or operation.frame_id != world.occupancy.frame_id
                    ):
                        questions.append(
                            f"Confirm schedule membership and frame for {operation.operation_id}."
                        )
                    if operation.equipment.height_m is None:
                        questions.append(
                            f"Supply measured equipment height for {operation.operation_id}."
                        )
                if len({operation.operation_id for operation in job.operations}) != len(
                    job.operations
                ):
                    questions.append("Give each delivery a distinct operation ID.")
                if not questions:
                    output.update(self._evaluate(world, job, schedule, settings, remaining, invoke))
        except Stopped:
            output["status"] = "stopped"
            event("cancellation or deadline", "failed")
        except (ValueError, RuntimeError, OSError) as exc:
            output["status"] = "failed"
            step = events[-1].step if events else "input interpretation"
            questions.append(f"Engineering workflow stopped during {step} ({type(exc).__name__}).")

        decision_score = 0.0
        baseline_report = output.get("baseline")
        debt_report = output.get("access_debt")
        repair_outcome = output.get("repair")
        final_check = output.get("candidate_check")
        if (
            output["status"] == "evaluated"
            and baseline_report is not None
            and debt_report is not None
            and debt_report.assessment.completed
            and not debt_report.assessment.unresolved_cases
            and certificate_score(baseline_report.results) == 1.0
        ):
            if all(
                r.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL
                for r in baseline_report.results
            ) or (
                repair_outcome is not None
                and repair_outcome.plan is not None
                and final_check is not None
                and output.get("approval") == "pending"
                and certificate_score(final_check.results) == 1.0
            ):
                decision_score = 1.0
        known_costs = [call.estimated_cost_usd for call in calls]
        estimated_cost = (
            sum(cost for cost in known_costs if cost is not None)
            if all(cost is not None for cost in known_costs)
            else None
        )
        report = Report(
            confidence_score=decision_score,
            elapsed_s=monotonic() - started,
            paid_api_cost_usd=0.0 if not calls else None,
            estimated_api_cost_usd=estimated_cost,
            run_id=uuid4().hex,
            goal=request.goal,
            inputs=EvidenceJob(job=job, sources=sources),
            findings=tuple(findings),
            source_index=tuple(refs),
            model_calls=tuple(calls),
            clarifications=tuple(dict.fromkeys(questions)),
            trace=tuple(events),
            **output,
        )
        self.trace_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        temp = self.trace_dir / f".{report.run_id}.tmp"
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(report.model_dump_json(indent=2))
            temp.replace(self.trace_dir / f"{report.run_id}.json")
        finally:
            temp.unlink(missing_ok=True)
        return report

    @staticmethod
    def _evaluate(
        world: SpatialWorldState,
        job: Job,
        schedule: Schedule,
        settings: Settings,
        remaining: Callable[[], float],
        invoke: Invoke,
    ) -> dict[str, Any]:
        planner = _BudgetedPlanner(remaining)
        verifier = ReplayScheduleVerifier(
            TemporalSimulator(), planner, SweptMotionVerifier(), model_id=MODEL_ID
        )
        baseline = invoke(
            "baseline replay and reachability",
            lambda: verifier.revalidate_until(
                world, schedule, job.operations, monotonic() + min(15.0, remaining() / 3)
            ),
        )
        debt = invoke(
            "higher-order access debt",
            lambda: BlockingSetDiscovery(planner, model_id=MODEL_ID, max_candidates=64).analyze(
                world, schedule, job.operations, max_order=3, timeout_s=min(20.0, remaining() / 2)
            ),
        )
        explanations = [
            f"{r.context.operation_id}: {r.verdict.value} ({r.reason.value}). "
            + (
                r.verification.explanation
                if r.verification
                else f"Certificate {r.obstruction.certificate_id}: {r.obstruction.proof_summary}"
                if r.obstruction
                else "More spatial evidence or search budget may be required."
            )
            for r in baseline.results
        ]
        for cut in debt.assessment.cut_sets:
            explanations.append(
                f"{', '.join(cut.activity_ids)} jointly block access "
                f"(certificate {cut.obstruction.certificate_id}). All "
                f"{len(cut.proper_subset_checks)} proper subsets have verified paths."
            )
        if not debt.assessment.completed or debt.assessment.unresolved_cases:
            explanations.append(
                "Some access-debt checks remain unresolved. Review the assessment scope."
            )
        explanations.append(
            "This planar model leaves overhead clearance, lifting and structural loads unverified."
        )
        result: dict[str, Any] = {
            "status": "evaluated",
            "baseline": baseline,
            "access_debt": debt,
            "explanation": tuple(explanations),
        }
        if all(r.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL for r in baseline.results):
            return result
        run = invoke(
            "optimize alternative schedules and mitigations",
            lambda: CpSatScheduleOptimizer(
                verifier,
                settings.model_copy(update={"max_iterations": min(24, settings.max_iterations)}),
            ).repair_with_trace(
                world,
                schedule,
                job.operations,
                debt.assessment,
                job.mitigations,
                timeout_s=remaining() * 0.8,
            ),
        )
        result["optimizer_iterations"] = tuple(
            {
                "status": step.solver_status,
                "solve_s": step.solve_s,
                "verification_s": step.verification_s,
                "candidate_id": step.candidate.schedule_id if step.candidate else None,
                "objective": asdict(step.objective) if step.objective else None,
                "cuts": [cut.model_dump(mode="json") for cut in step.added_cuts],
            }
            for step in run.iterations
        )
        explanations.append(run.outcome.detail)
        if plan_objective := next(
            (step.objective for step in reversed(run.iterations) if step.objective), None
        ):
            if run.outcome.plan is not None:
                explanations.append(
                    f"Weighted cost {plan_objective.weighted_total} "
                    f"(delay {plan_objective.delay_s} s, "
                    f"rescheduling {plan_objective.reschedule_cost}, "
                    f"mitigation {plan_objective.mitigation_cost})."
                )
        plan = run.outcome.plan
        if plan is not None:
            check = invoke(
                "independent candidate revalidation",
                lambda: verifier.revalidate_until(
                    world, plan.candidate, job.operations, monotonic() + remaining()
                ),
            )
            result["candidate_check"] = check
            if not all(
                r.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL for r in check.results
            ):
                explanations.append(
                    "The final independent replay did not establish candidate feasibility."
                )
                result["explanation"] = tuple(explanations)
                return result
            before = {entry.activity.activity_id: entry.start_s for entry in schedule.activities}
            for entry in plan.candidate.activities:
                if before.get(entry.activity.activity_id) != entry.start_s:
                    explanations.append(f"Start {entry.activity.activity_id} at {entry.start_s} s.")
            explanations.append(
                f"Optimizer claim: {run.physical_optimality.value}. Human approval is pending."
            )
            result["approval"] = "pending"
        result.update(
            repair=run.outcome,
            optimality=run.physical_optimality.value,
            explanation=tuple(explanations),
        )
        return result
