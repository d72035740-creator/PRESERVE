"""Persistent read-only MCP orchestration for physical access debt."""

import fcntl
import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any, Literal, Protocol, TypeVar

from pydantic import BaseModel, Field, model_validator

from preserve.interfaces import MotionQuery, RepairStatus
from preserve.mcp.physical import PhysicalInput, PhysicalObservationResult
from preserve.mcp.server import (
    AccessDebtToolResult,
    CounterfactualViewsToolResult,
    IngestSiteObservationResult,
    RankViewsToolResult,
    ReachabilityToolResult,
    RepairScheduleToolResult,
    VerifyScheduleResult,
)
from preserve.optimization import Settings
from preserve.schemas import (
    EquipmentOperation,
    MitigationOption,
    ReachabilityVerdict,
    Schedule,
    SpatialWorldState,
)
from preserve.schemas.base import Contract, Identifier
from preserve.world_model.fusion import FusionConfig

T = TypeVar("T", bound=BaseModel)
Status = Literal["awaiting_evidence", "no_repair_needed", "pending_approval", "escalated", "retry"]


class AgentJob(Contract):
    run_id: Identifier
    schedule: Schedule
    operations: Annotated[tuple[EquipmentOperation, ...], Field(min_length=1, max_length=16)]
    fusion: FusionConfig
    settings: Settings
    mitigations: tuple[MitigationOption, ...] = ()
    max_observations: Annotated[int, Field(ge=1, le=8)] = 3
    max_blocking_order: Annotated[int, Field(ge=1, le=4)] = 2

    @model_validator(mode="after")
    def check_operations(self) -> "AgentJob":
        activities = {entry.activity.activity_id for entry in self.schedule.activities}
        if len({op.operation_id for op in self.operations}) != len(self.operations):
            raise ValueError("operation IDs must be unique")
        if any(op.activity_id not in activities for op in self.operations):
            raise ValueError("every required operation must map to a schedule activity")
        if any(op.frame_id != self.fusion.grid.frame_id for op in self.operations):
            raise ValueError("required operations must use the job's registered metric frame")
        return self


class AgentDecision(Contract):
    run_id: Identifier
    status: Status
    detail: str
    observations: int
    approval: Literal["pending", "not_requested"] = "not_requested"
    rank_step: str | None = None
    repair_step: str | None = None
    verification_step: str | None = None


class MCPCall(Protocol):
    async def __call__(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]: ...


def _json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _validate_verification(
    verification: VerifyScheduleResult,
    schedule: Schedule,
    operations: tuple[EquipmentOperation, ...],
    world: SpatialWorldState,
) -> None:
    required = {(op.operation_id, op.frame_id) for op in operations}
    results = verification.report.results
    covered = {(result.context.operation_id, result.context.frame_id) for result in results}
    if (
        verification.report.schedule != schedule
        or covered != required
        or len(results) != len(required)
        or any(
            result.context.world_id != world.world_id
            or result.context.world_version < world.version
            for result in results
        )
    ):
        raise ValueError("verification must cover the requested schedule, world and operations")
    feasible = all(result.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL for result in results)
    if feasible != verification.all_feasible:
        raise ValueError("verification summary disagrees with its operation verdicts")


class AgentJournal:
    """Transactional checkpoints. One local writer per journal; calls are replay-safe."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(self.path.suffix + ".lock").open("ab") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("this journal is already executing a run") from exc
            with closing(sqlite3.connect(self.path)) as conn:
                conn.execute("PRAGMA synchronous=FULL")
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, job TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS captures(
                        run TEXT, ordinal INTEGER, request TEXT NOT NULL,
                        PRIMARY KEY (run, ordinal)
                    );
                    CREATE TABLE IF NOT EXISTS events(
                        seq INTEGER PRIMARY KEY, run TEXT, step TEXT, time TEXT,
                        event TEXT, payload TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS event_lookup ON events(run, step, event);
                    """
                )
                yield conn

    def snapshot(self, run_id: str) -> dict[str, Any]:
        with self.session() as conn:
            job = conn.execute("SELECT job FROM runs WHERE id = ?", (run_id,)).fetchone()
            if job is None:
                raise KeyError(run_id)
            return {
                "job": json.loads(job[0]),
                "trace": [
                    {"step": step, "at": at, "event": event, **json.loads(payload)}
                    for step, at, event, payload in conn.execute(
                        "SELECT step, time, event, payload FROM events WHERE run=? ORDER BY seq",
                        (run_id,),
                    )
                ],
            }


class ContextualAgent:
    """Replay the exact observed world until evidence, a verified proposal or escalation."""

    def __init__(self, journal: AgentJournal, call: MCPCall) -> None:
        self.journal = journal
        self.call = call

    async def advance(
        self, job: AgentJob, *, capture: PhysicalInput | None = None
    ) -> AgentDecision:
        with self.journal.session() as conn:
            job_json = job.model_dump_json()
            conn.execute("INSERT OR IGNORE INTO runs VALUES (?, ?)", (job.run_id, job_json))
            existing = conn.execute("SELECT job FROM runs WHERE id=?", (job.run_id,)).fetchone()
            if existing is None or AgentJob.model_validate_json(existing[0]) != job:
                raise ValueError("run ID already belongs to a different immutable job")
            conn.commit()

            def event(step: str, kind: str, **payload: Any) -> None:
                with conn:
                    conn.execute(
                        "INSERT INTO events(run, step, time, event, payload) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (job.run_id, step, datetime.now(UTC).isoformat(), kind, _json(payload)),
                    )

            row = conn.execute(
                "SELECT payload FROM events WHERE run=? AND event='decision' ORDER BY seq DESC",
                (job.run_id,),
            ).fetchone()
            prior = AgentDecision.model_validate_json(row[0]) if row else None
            captures = [
                PhysicalInput.model_validate_json(row[0])
                for row in conn.execute(
                    "SELECT request FROM captures WHERE run=? ORDER BY ordinal", (job.run_id,)
                )
            ]
            old = None
            if capture is not None:
                old = next(
                    (
                        item
                        for item in captures
                        if item.config.observation_id == capture.config.observation_id
                    ),
                    None,
                )
                if old is not None and old != capture:
                    raise ValueError("observation ID reused with a different input")
            if prior and prior.status in {"pending_approval", "escalated", "no_repair_needed"}:
                if capture is not None and old is None:
                    raise ValueError("terminal runs require a new run ID for additional evidence")
                return prior

            if capture is not None and old is None:
                if captures and (
                    prior is None
                    or prior.status != "awaiting_evidence"
                    or prior.observations != len(captures)
                ):
                    raise ValueError("resume the unfinished capture before adding evidence")
                config = capture.config
                scene = job.fusion.scene
                if (
                    config.grid.frame_id != job.fusion.grid.frame_id
                    or config.floor_plane_id != job.fusion.floor_plane_id
                    or config.scene_version != scene.scene_version
                    or not scene.valid_from <= config.captured_at < scene.valid_until
                ):
                    raise ValueError("capture must match the job's frame, floor and scene window")
                if len(captures) >= job.max_observations:
                    raise ValueError("capture budget exhausted")
                captures.append(capture)
                with conn:
                    conn.execute(
                        "INSERT INTO captures VALUES (?, ?, ?)",
                        (job.run_id, len(captures), capture.model_dump_json()),
                    )

            stage = f"view-{len(captures)}"

            def decide(status: Status, detail: str, **fields: Any) -> AgentDecision:
                decision = AgentDecision(
                    run_id=job.run_id,
                    status=status,
                    detail=detail,
                    observations=len(captures),
                    **fields,
                )
                event(stage, "decision", **decision.model_dump(mode="json"))
                return decision

            async def run(
                step: str,
                name: str,
                result: type[T],
                *,
                check: Callable[[T], None] | None = None,
                **args: Any,
            ) -> T:
                saved = conn.execute(
                    "SELECT payload FROM events WHERE run=? AND step=? AND event='completed'",
                    (job.run_id, step),
                ).fetchone()
                if saved:
                    payload = json.loads(saved[0])
                    if payload["tool"] != name or payload["arguments"] != args:
                        raise RuntimeError("checkpoint arguments no longer match")
                    parsed = result.model_validate_json(_json(payload["response"]))
                    if check is not None:
                        check(parsed)
                    return parsed
                event(step, "started", tool=name, arguments=args)
                start = perf_counter()
                response = await self.call(name, args)
                parsed = result.model_validate_json(_json(response))
                if check is not None:
                    check(parsed)
                event(
                    step,
                    "completed",
                    tool=name,
                    arguments=args,
                    response=response,
                    client_elapsed_s=perf_counter() - start,
                )
                return parsed

            if not captures:
                return decide("awaiting_evidence", "Supply a registered RGB and depth observation.")
            try:
                prior_world = None
                for index, item in enumerate(captures, 1):
                    physical = await run(
                        f"capture-{index}",
                        "ingest_registered_depth",
                        PhysicalObservationResult,
                        input_json=item.model_dump_json(),
                    )
                    args = {
                        "observation_json": _json([physical.observation.model_dump(mode="json")]),
                        "fusion_config_json": job.fusion.model_dump_json(),
                    }
                    if prior_world is not None:
                        args["prior_world_json"] = prior_world
                    fused = await run(
                        f"view-{index}:fusion",
                        "ingest_site_observation",
                        IngestSiteObservationResult,
                        check=None,
                        **args,
                    )
                    prior_world = fused.world.model_dump_json()
                assert prior_world is not None
                world = fused.world.model_dump_json()
                operations = _json([op.model_dump(mode="json") for op in job.operations])
                schedule = job.schedule.model_dump_json()
                mitigations = _json([option.model_dump(mode="json") for option in job.mitigations])
                baseline = await run(
                    f"{stage}:baseline",
                    "verify_schedule",
                    VerifyScheduleResult,
                    check=lambda report: _validate_verification(
                        report, job.schedule, job.operations, fused.world
                    ),
                    initial_world_json=world,
                    candidate_schedule_json=schedule,
                    operations_json=operations,
                )
                if baseline.all_feasible:
                    return decide(
                        "no_repair_needed", "Baseline operations verified under the model."
                    )

                unresolved = any(
                    result.verdict is ReachabilityVerdict.UNKNOWN
                    for result in baseline.report.results
                )
                if unresolved:
                    rank_step = f"{stage}:rank"
                    await run(
                        rank_step,
                        "rank_counterfactual_views",
                        CounterfactualViewsToolResult,
                        initial_world_json=world,
                        schedule_json=schedule,
                        operations_json=operations,
                        mitigations_json=mitigations,
                        settings_json=job.settings.model_dump_json(),
                    )
                    if len(captures) < job.max_observations:
                        return decide(
                            "awaiting_evidence",
                            "Review the ranked evidence requests and supply "
                            "a same-epoch observation.",
                            rank_step=rank_step,
                        )
                    return decide(
                        "escalated",
                        "Evidence budget exhausted with unresolved baseline access.",
                        rank_step=rank_step,
                    )

                debt = await run(
                    f"{stage}:debt",
                    "discover_access_debt",
                    AccessDebtToolResult,
                    initial_world_json=world,
                    schedule_json=schedule,
                    operations_json=operations,
                    max_order=job.max_blocking_order,
                )
                repair_step = f"{stage}:repair"
                repair = await run(
                    repair_step,
                    "repair_schedule",
                    RepairScheduleToolResult,
                    initial_world_json=world,
                    baseline_schedule_json=schedule,
                    operations_json=operations,
                    access_debt_json=debt.assessment.model_dump_json(),
                    settings_json=job.settings.model_dump_json(),
                    mitigations_json=mitigations,
                )
                plan = repair.outcome.plan
                if repair.outcome.status is not RepairStatus.VERIFIED_REPAIR or plan is None:
                    if (
                        repair.outcome.status is RepairStatus.UNRESOLVED
                        and len(captures) < job.max_observations
                    ):
                        # Baseline can be certified blocked while the existing-site route needed
                        # for a repair is still unobserved. Request evidence on that route.
                        for op in job.operations:
                            query = MotionQuery(
                                world=fused.world, operation=op, model_id="holonomic-se2-v1"
                            ).model_dump_json()
                            reach = await run(
                                f"{stage}:site:{op.operation_id}",
                                "check_equipment_reachability",
                                ReachabilityToolResult,
                                query_json=query,
                            )
                            if reach.result.verdict is ReachabilityVerdict.UNKNOWN:
                                rank_step = f"{stage}:rank:{op.operation_id}"
                                await run(
                                    rank_step,
                                    "rank_next_best_views",
                                    RankViewsToolResult,
                                    motion_query_json=query,
                                    reachability_result_json=reach.result.model_dump_json(),
                                )
                                return decide(
                                    "awaiting_evidence",
                                    "The scheduled obstruction is confirmed. "
                                    "Supply same-epoch evidence for the unresolved repair route.",
                                    rank_step=rank_step,
                                    repair_step=repair_step,
                                )
                    return decide("escalated", repair.outcome.detail, repair_step=repair_step)
                verification_step = f"{stage}:candidate"
                verification = await run(
                    verification_step,
                    "verify_schedule",
                    VerifyScheduleResult,
                    check=lambda report: _validate_verification(
                        report, plan.candidate, job.operations, fused.world
                    ),
                    initial_world_json=world,
                    candidate_schedule_json=plan.candidate.model_dump_json(),
                    operations_json=operations,
                )
                if verification.all_feasible and repair.approval == "pending":
                    return decide(
                        "pending_approval",
                        "Candidate independently verified. Human decision pending.",
                        approval="pending",
                        repair_step=repair_step,
                        verification_step=verification_step,
                    )
                return decide(
                    "escalated",
                    "Candidate could not be independently verified.",
                    repair_step=repair_step,
                    verification_step=verification_step,
                )
            except Exception as exc:
                event(stage, "failed", error_type=type(exc).__name__, detail=str(exc)[:500])
                failures = conn.execute(
                    "SELECT COUNT(*) FROM events WHERE run=? AND step=? AND event='failed'",
                    (job.run_id, stage),
                ).fetchone()[0]
                if failures >= 3:
                    return decide(
                        "escalated", "MCP step failed three times. Operator review required."
                    )
                return decide(
                    "retry", "MCP step did not complete. Resume from the last checkpoint."
                )
