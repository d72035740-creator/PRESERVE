"""UI state, capability probes, scenario loaders, and human approval workflow."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from preserve.active_perception import DecisionValueNBV
from preserve.ai.adapters import build_contextual_service
from preserve.ai.contracts import Attachment, Job, Report, Request
from preserve.interfaces import (
    CameraViewCandidate,
    MotionQuery,
    RepairOutcome,
    RepairStatus,
)
from preserve.optimization import CpSatScheduleOptimizer, ReplayScheduleVerifier, Resource, Settings
from preserve.perception import Geo3DCapabilities, geo3d_capabilities
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import (
    BlockingCutSet,
    ConstructionActivity,
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    MetricGrid,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    PoseSE2,
    ReachabilityResult,
    ReachabilityVerdict,
    Schedule,
    ScheduledActivity,
    SpatialWorldState,
    UncertaintyReport,
    WorldObstacle,
)
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator

ApprovalStatus = Literal["not_requested", "pending", "approved", "rejected"]

SWITCHGEAR_GOAL = (
    "We need to deliver a switchgear unit before the installation of two partition walls. "
    "Determine whether our current construction sequence preserves access, and recommend "
    "the lowest-cost feasible repair."
)


@dataclass(frozen=True)
class UICapabilities:
    """Runtime availability of optional UI dependencies."""

    streamlit_available: bool
    plotly_available: bool

    @property
    def ready(self) -> bool:
        return self.streamlit_available and self.plotly_available


def detect_ui_capabilities() -> UICapabilities:
    """Probe optional UI packages without importing them at module load time."""
    return UICapabilities(
        streamlit_available=importlib.util.find_spec("streamlit") is not None,
        plotly_available=importlib.util.find_spec("plotly") is not None,
    )


@dataclass(frozen=True)
class ApprovalState:
    """Session-local human approval state; never mutates external schedules."""

    status: ApprovalStatus
    candidate_schedule_id: str | None = None
    reviewer: str | None = None
    note: str | None = None
    decided_at: datetime | None = None
    external_schedule_mutated: bool = False


def initial_approval_state(
    repair_outcome: RepairOutcome | None = None,
    *,
    report_approval: Literal["pending", "not_requested"] | None = None,
) -> ApprovalState:
    """Derive initial human approval state from a repair outcome or contextual report."""
    if (
        repair_outcome is not None
        and repair_outcome.status is RepairStatus.VERIFIED_REPAIR
        and repair_outcome.plan is not None
    ):
        return ApprovalState(
            status="pending",
            candidate_schedule_id=repair_outcome.plan.candidate.schedule_id,
        )
    if report_approval == "pending":
        return ApprovalState(status="pending")
    return ApprovalState(status="not_requested")


def approve_repair(
    state: ApprovalState,
    *,
    reviewer: str = "engineer",
    note: str = "",
) -> ApprovalState:
    """Record explicit human approval in session state without external mutation."""
    if state.status == "not_requested":
        raise ValueError("cannot approve when no verified repair candidate is pending")
    return ApprovalState(
        status="approved",
        candidate_schedule_id=state.candidate_schedule_id,
        reviewer=reviewer.strip() or "engineer",
        note=note.strip() or None,
        decided_at=datetime.now(UTC),
        external_schedule_mutated=False,
    )


def request_revision(
    state: ApprovalState,
    *,
    reviewer: str = "engineer",
    note: str = "",
) -> ApprovalState:
    """Record a human revision request (rejection) in session state."""
    if state.status == "not_requested":
        raise ValueError("cannot request revision when no verified repair candidate is pending")
    return ApprovalState(
        status="rejected",
        candidate_schedule_id=state.candidate_schedule_id,
        reviewer=reviewer.strip() or "engineer",
        note=note.strip() or None,
        decided_at=datetime.now(UTC),
        external_schedule_mutated=False,
    )


def reset_approval(state: ApprovalState) -> ApprovalState:
    """Return an approved or rejected decision back to pending review."""
    if state.status == "not_requested":
        return state
    return ApprovalState(
        status="pending",
        candidate_schedule_id=state.candidate_schedule_id,
        external_schedule_mutated=False,
    )


@dataclass(frozen=True)
class BenchmarkLoadResult:
    """Result of safely loading a JSON benchmark artifact."""

    path: Path
    loaded: bool
    data: dict[str, Any] | None = None
    error: str | None = None


def default_repo_root() -> Path:
    """Return the repository root directory, supporting editable and wheel installs."""
    candidate = Path(__file__).resolve().parents[3]
    if (candidate / "benchmarks").is_dir():
        return candidate
    cwd = Path.cwd().resolve()
    if (cwd / "benchmarks").is_dir():
        return cwd
    return candidate


def load_benchmark_json(path: Path) -> BenchmarkLoadResult:
    """Load a JSON benchmark artifact safely, returning structured errors on failure."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return BenchmarkLoadResult(path=path, loaded=False, error=f"Unable to read {path}: {exc}")
    try:
        parsed: Any = json.loads(raw)
    except json.JSONDecodeError as exc:
        return BenchmarkLoadResult(path=path, loaded=False, error=f"Invalid JSON in {path}: {exc}")
    if not isinstance(parsed, dict):
        return BenchmarkLoadResult(
            path=path,
            loaded=False,
            error=f"Expected JSON object in {path}, got {type(parsed).__name__}",
        )
    return BenchmarkLoadResult(path=path, loaded=True, data=parsed)


def load_evaluation_benchmark(repo_root: Path | None = None) -> BenchmarkLoadResult:
    """Load `benchmarks/evaluation/artifacts/results.json`."""
    root = repo_root if repo_root is not None else default_repo_root()
    return load_benchmark_json(root / "benchmarks" / "evaluation" / "artifacts" / "results.json")


def load_evidence_gating_benchmark(repo_root: Path | None = None) -> BenchmarkLoadResult:
    """Load `benchmarks/evidence_gating/results.json`."""
    root = repo_root if repo_root is not None else default_repo_root()
    return load_benchmark_json(root / "benchmarks" / "evidence_gating" / "results.json")


@dataclass(frozen=True)
class ScenarioBundle:
    """Canonical artifacts assembled for interactive inspection in the engineering UI."""

    name: str
    description: str
    world: SpatialWorldState
    baseline: Schedule
    operation: EquipmentOperation
    baseline_result: ReachabilityResult
    cut_sets: tuple[BlockingCutSet, ...]
    repair_outcome: RepairOutcome | None = None
    report: Report | None = None


def _rectangle(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        exterior=tuple(
            MetricPoint(x_m=x, y_m=y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        ),
    )


def _two_corridor_inputs() -> tuple[SpatialWorldState, Schedule, EquipmentOperation]:
    frame = "site"
    ref = EvidenceReference(
        evidence_id="two-corridor-layout",
        source_uri="urn:preserve:example:two-corridor",
        description="Synthetic 8 by 6 metre floor with independent upper and lower routes",
    )
    cells = [[OccupancyState.FREE for _ in range(16)] for _ in range(12)]
    # Mark a small unobserved corner region to demonstrate UNKNOWN provenance handling.
    cells[11][0] = OccupancyState.UNKNOWN
    cells[11][1] = OccupancyState.UNKNOWN
    world = SpatialWorldState(
        world_id="two-corridor",
        version=1,
        occupancy=MetricGrid(
            frame_id=frame,
            origin=MetricPoint(x_m=0.0, y_m=0.0),
            resolution_m=0.5,
            width_cells=16,
            height_cells=12,
            cells=tuple(tuple(row) for row in cells),
        ),
        obstacles=(WorldObstacle(obstacle_id="divider", footprint=_rectangle(3.0, 1.5, 5.0, 4.5)),),
        evidence=(ref,),
        uncertainty=UncertaintyReport(
            assumptions=("Synthetic 8x6m two-corridor floor geometry.",),
            unknown_region_ids=("nw-corner-occluded",),
        ),
    )
    wall_a = ScheduledActivity(
        activity=ConstructionActivity(
            activity_id="wall-A",
            name="Install wall-A",
            duration_s=10,
            reschedule_penalty_per_s=2,
            completion_effects=(
                GeometryTransformation(
                    effect=GeometryEffect.ADD,
                    frame_id=frame,
                    obstacle_id="wall-A",
                    footprint=_rectangle(3.0, 4.5, 3.5, 6.0),
                ),
            ),
        ),
        start_s=0,
    )
    wall_b = ScheduledActivity(
        activity=ConstructionActivity(
            activity_id="wall-B",
            name="Install wall-B",
            duration_s=10,
            reschedule_penalty_per_s=1,
            completion_effects=(
                GeometryTransformation(
                    effect=GeometryEffect.ADD,
                    frame_id=frame,
                    obstacle_id="wall-B",
                    footprint=_rectangle(4.5, 0.0, 5.0, 1.5),
                ),
            ),
        ),
        start_s=10,
    )
    delivery = ScheduledActivity(
        activity=ConstructionActivity(
            activity_id="delivery",
            name="Deliver equipment",
            duration_s=5,
            reschedule_penalty_per_s=0,
        ),
        start_s=20,
    )
    operation = EquipmentOperation(
        operation_id="move-equipment",
        activity_id="delivery",
        equipment=EquipmentSpec(
            equipment_id="crated-equipment",
            footprint=_rectangle(-0.4, -0.3, 0.4, 0.3),
        ),
        frame_id=frame,
        start=PoseSE2(position=MetricPoint(x_m=1.0, y_m=3.0), yaw_rad=0.0),
        goal=PoseSE2(position=MetricPoint(x_m=7.0, y_m=3.0), yaw_rad=0.0),
    )
    schedule = Schedule(schedule_id="both-walls-first", activities=(wall_a, wall_b, delivery))
    return world, schedule, operation


def build_two_corridor_scenario() -> ScenarioBundle:
    """Run the two-corridor scenario through planning, debt discovery, and CP-SAT repair."""
    world, baseline, operation = _two_corridor_inputs()
    model_id = "holonomic-se2-v1"
    simulator = TemporalSimulator()
    planner = LatticeMotionPlanner()
    schedule_verifier = ReplayScheduleVerifier(
        simulator, planner, SweptMotionVerifier(), model_id=model_id
    )
    discovery = BlockingSetDiscovery(planner, model_id=model_id)
    optimizer = CpSatScheduleOptimizer(schedule_verifier, Settings(horizon_s=40))

    scheduled_state = simulator.before_operation(world, baseline, operation)
    baseline_result = planner.assess(
        MotionQuery(world=scheduled_state, operation=operation, model_id=model_id),
        timeout_s=5.0,
    )
    debt = discovery.discover(world, baseline, (operation,), max_order=2, timeout_s=5.0)
    repair_outcome = optimizer.repair(
        world, baseline, (operation,), debt, mitigations=(), timeout_s=5.0
    )

    return ScenarioBundle(
        name="Two-Corridor Integration (Synthetic)",
        description=(
            "Two partition walls block upper and lower corridors; delaying one wall "
            "restores an independently verified SE(2) delivery path."
        ),
        world=scheduled_state,
        baseline=baseline,
        operation=operation,
        baseline_result=baseline_result,
        cut_sets=debt.cut_sets,
        repair_outcome=repair_outcome,
    )


def run_contextual_switchgear(
    trace_dir: Path | None = None,
    *,
    missing_evidence: bool = False,
) -> Report:
    """Execute `ContextualService` on the synthetic switchgear scenario."""
    world, baseline, base_op = _two_corridor_inputs()
    equipment = base_op.equipment.model_copy(update={"equipment_id": "switchgear", "height_m": 1.9})
    operation = base_op.model_copy(
        update={"equipment": equipment, "operation_id": "move-switchgear"}
    )
    job = Job(
        world=world,
        schedule=baseline,
        operations=(operation,),
        settings=Settings(
            horizon_s=40,
            equipment_windows={"move-switchgear": ((0, 5),)},
            resources=(Resource(capacity=1, demands={"wall-A": 1, "wall-B": 1, "delivery": 1}),),
        ),
    )
    if missing_evidence:
        request = Request(goal=SWITCHGEAR_GOAL)
    else:
        request = Request(
            goal=SWITCHGEAR_GOAL,
            attachments=(
                Attachment(
                    source=EvidenceReference(
                        evidence_id="synthetic-project-record",
                        source_uri="urn:preserve:demo:switchgear",
                        description="Synthetic survey, equipment data, sequence and costs.",
                    ),
                    media_type="application/json",
                    data=job.model_dump_json(exclude_unset=True),
                ),
            ),
        )

    if trace_dir is not None:
        service = build_contextual_service(trace_dir)
        return service.evaluate(request)

    with TemporaryDirectory(prefix="preserve-ui-trace-") as tmp:
        service = build_contextual_service(Path(tmp))
        return service.evaluate(request)


def build_switchgear_scenario(trace_dir: Path | None = None) -> ScenarioBundle:
    """Run `ContextualService` on the switchgear example and wrap it as a ScenarioBundle."""
    report = run_contextual_switchgear(trace_dir=trace_dir, missing_evidence=False)
    job = report.inputs.job
    if job.world is None or job.schedule is None or not job.operations:
        raise RuntimeError("contextual switchgear report did not produce canonical job inputs")
    world = job.world
    baseline = job.schedule
    operation = job.operations[0]

    baseline_result: ReachabilityResult
    if report.access_debt is not None and report.access_debt.operations:
        op_debt = report.access_debt.operations[0]
        if op_debt.scheduled.result is not None:
            baseline_result = op_debt.scheduled.result
        else:
            from preserve.interfaces import MotionQuery

            baseline_result = LatticeMotionPlanner().assess(
                MotionQuery(world=world, operation=operation, model_id="holonomic-se2-v1"),
                timeout_s=5.0,
            )
    else:
        from preserve.interfaces import MotionQuery

        baseline_result = LatticeMotionPlanner().assess(
            MotionQuery(world=world, operation=operation, model_id="holonomic-se2-v1"),
            timeout_s=5.0,
        )

    cut_sets = report.access_debt.assessment.cut_sets if report.access_debt is not None else ()
    return ScenarioBundle(
        name="Contextual Switchgear Delivery (Synthetic)",
        description=(
            "ContextualService evaluation of switchgear delivery with a 5s supplier window "
            "before partition wall installation."
        ),
        world=world,
        baseline=baseline,
        operation=operation,
        baseline_result=baseline_result,
        cut_sets=cut_sets,
        repair_outcome=report.repair,
        report=report,
    )


def load_preservebench30_benchmark(repo_root: Path | None = None) -> BenchmarkLoadResult:
    """Load `benchmarks/preservebench30/artifacts/results.json` if present."""
    root = repo_root if repo_root is not None else default_repo_root()
    return load_benchmark_json(
        root / "benchmarks" / "preservebench30" / "artifacts" / "results.json"
    )


def run_live_planner(
    world: SpatialWorldState,
    operation: EquipmentOperation,
    *,
    width_m: float,
    length_m: float,
    start_x: float,
    start_y: float,
    start_yaw: float,
    goal_x: float,
    goal_y: float,
    goal_yaw: float,
) -> tuple[EquipmentOperation, ReachabilityResult]:
    """Re-run LatticeMotionPlanner + SweptMotionVerifier with updated equipment/pose params."""
    half_l = 0.5 * length_m
    half_w = 0.5 * width_m
    new_fp = Polygon2D(
        exterior=(
            MetricPoint(x_m=-half_l, y_m=-half_w),
            MetricPoint(x_m=half_l, y_m=-half_w),
            MetricPoint(x_m=half_l, y_m=half_w),
            MetricPoint(x_m=-half_l, y_m=half_w),
        )
    )
    updated_op = operation.model_copy(
        update={
            "equipment": operation.equipment.model_copy(update={"footprint": new_fp}),
            "start": PoseSE2(position=MetricPoint(x_m=start_x, y_m=start_y), yaw_rad=start_yaw),
            "goal": PoseSE2(position=MetricPoint(x_m=goal_x, y_m=goal_y), yaw_rad=goal_yaw),
        }
    )
    planner = LatticeMotionPlanner(verifier=SweptMotionVerifier())
    result = planner.assess(
        MotionQuery(world=world, operation=updated_op, model_id="holonomic-se2-v1"),
        timeout_s=5.0,
    )
    return updated_op, result


def simulate_world_at_time(
    initial: SpatialWorldState,
    schedule: Schedule,
    t_s: int,
) -> tuple[SpatialWorldState, tuple[str, ...]]:
    """Apply all schedule completion effects finished at or before t_s."""
    obstacles = {obs.obstacle_id: obs for obs in initial.obstacles}
    applied: list[str] = []
    ordered = sorted(schedule.activities, key=lambda e: (e.finish_s, e.activity.activity_id))
    for entry in ordered:
        if entry.finish_s > t_s or not entry.activity.completion_effects:
            continue
        applied.append(f"{entry.activity.activity_id} (t={entry.finish_s}s)")
        for eff in entry.activity.completion_effects:
            if eff.effect is GeometryEffect.ADD and eff.footprint is not None:
                obstacles[eff.obstacle_id] = WorldObstacle(
                    obstacle_id=eff.obstacle_id,
                    footprint=eff.footprint,
                )
            elif eff.effect is GeometryEffect.REMOVE:
                obstacles.pop(eff.obstacle_id, None)
    evolved = initial.model_copy(
        update={
            "version": initial.version + len(applied),
            "obstacles": tuple(obstacles.values()),
        }
    )
    return evolved, tuple(applied)


def compute_signature_comparison(
    world: SpatialWorldState,
    schedule: Schedule,
    operation: EquipmentOperation,
    repair_outcome: RepairOutcome | None,
) -> tuple[dict[str, str], ...]:
    """Evaluate Baseline, each single-wall subset, both walls, and Repaired schedule."""
    planner = LatticeMotionPlanner(verifier=SweptMotionVerifier())
    sim = TemporalSimulator()
    added_ids = {
        eff.obstacle_id
        for e in schedule.activities
        for eff in e.activity.completion_effects
        if eff.effect is GeometryEffect.ADD
    }
    base_world = world.model_copy(
        update={
            "obstacles": tuple(obs for obs in world.obstacles if obs.obstacle_id not in added_ids)
        }
    )
    rows: list[dict[str, str]] = []

    base_res = planner.assess(
        MotionQuery(world=base_world, operation=operation, model_id="holonomic-se2-v1"),
        timeout_s=3.0,
    )
    rows.append(
        {
            "Case": "Baseline (initial world)",
            "Verdict": base_res.verdict.value,
            "Reason": base_res.reason.value,
        }
    )

    effect_entries = [e for e in schedule.activities if e.activity.completion_effects]
    for entry in effect_entries:
        single_sched = schedule.model_copy(
            update={
                "schedule_id": f"single-{entry.activity.activity_id}",
                "activities": tuple(
                    e
                    for e in schedule.activities
                    if e.activity.activity_id in {entry.activity.activity_id, operation.activity_id}
                ),
            }
        )
        w_single = sim.before_operation(base_world, single_sched, operation)
        r_single = planner.assess(
            MotionQuery(world=w_single, operation=operation, model_id="holonomic-se2-v1"),
            timeout_s=3.0,
        )
        rows.append(
            {
                "Case": f"Single activity: {entry.activity.activity_id}",
                "Verdict": r_single.verdict.value,
                "Reason": r_single.reason.value,
            }
        )

    w_both = sim.before_operation(base_world, schedule, operation)
    r_both = planner.assess(
        MotionQuery(world=w_both, operation=operation, model_id="holonomic-se2-v1"),
        timeout_s=3.0,
    )
    rows.append(
        {
            "Case": "Scheduled together (collective)",
            "Verdict": r_both.verdict.value,
            "Reason": r_both.reason.value,
        }
    )

    if repair_outcome is not None and repair_outcome.plan is not None:
        rep_res = repair_outcome.plan.revalidation.results[0]
        rows.append(
            {
                "Case": "Independently verified repair",
                "Verdict": rep_res.verdict.value,
                "Reason": rep_res.reason.value,
            }
        )
    return tuple(rows)


def compute_active_perception_views(
    world: SpatialWorldState,
    operation: EquipmentOperation,
    *,
    reveal_corridor: bool = False,
) -> tuple[SpatialWorldState, ReachabilityResult, tuple[CameraViewCandidate, ...]]:
    """Run DecisionValueNBV; create an UNKNOWN corridor slice if world is already resolved."""
    planner = LatticeMotionPlanner(verifier=SweptMotionVerifier())
    query = MotionQuery(world=world, operation=operation, model_id="holonomic-se2-v1")
    result = planner.assess(query, timeout_s=3.0)
    if result.verdict is ReachabilityVerdict.UNKNOWN and not reveal_corridor:
        return world, result, DecisionValueNBV().rank_views(query, result)

    # Demonstrate DV-NBV on a clean UNKNOWN-corridor slice (or reveal it when requested).
    mid_col = world.occupancy.width_cells // 2
    target_cells = (
        tuple(tuple(OccupancyState.FREE for _ in row) for row in world.occupancy.cells)
        if reveal_corridor
        else tuple(
            tuple(
                OccupancyState.UNKNOWN if c == mid_col else OccupancyState.FREE
                for c, _ in enumerate(row)
            )
            for row in world.occupancy.cells
        )
    )
    target_world = world.model_copy(
        update={
            "world_id": f"{world.world_id}-nbv",
            "version": world.version + 1,
            "obstacles": (),
            "occupancy": world.occupancy.model_copy(update={"cells": target_cells}),
        }
    )
    nbv_query = MotionQuery(world=target_world, operation=operation, model_id="holonomic-se2-v1")
    nbv_result = planner.assess(nbv_query, timeout_s=3.0)
    return target_world, nbv_result, DecisionValueNBV().rank_views(nbv_query, nbv_result)


def run_contextual_query(
    goal_text: str,
    bundle: ScenarioBundle,
    *,
    image_bytes: bytes | None = None,
    image_media_type: Literal["image/png", "image/jpeg"] = "image/png",
) -> Report:
    """Execute ContextualService.evaluate with Geo3D + fusion and optional site image."""
    import base64

    ev = EvidenceReference(
        evidence_id="ui-query-context",
        source_uri="urn:preserve:ui:context",
        description="Command center interactive scenario context",
    )
    job = Job(
        world=bundle.world,
        schedule=bundle.baseline,
        operations=(bundle.operation,),
    )
    attachments: list[Attachment] = [
        Attachment(source=ev, media_type="application/json", data=job.model_dump_json())
    ]
    if image_bytes is not None:
        img_ev = EvidenceReference(
            evidence_id="ui-uploaded-photo",
            source_uri="urn:preserve:ui:uploaded-photo",
            description="User-uploaded site photograph",
        )
        attachments.append(
            Attachment(
                source=img_ev,
                media_type=image_media_type,
                data=base64.b64encode(image_bytes).decode("ascii"),
            )
        )
    request = Request(goal=goal_text, attachments=tuple(attachments))
    with TemporaryDirectory(prefix="preserve-ui-query-") as tmp:
        service = build_contextual_service(Path(tmp))
        return service.evaluate(request)


def probe_geo3d_status() -> Geo3DCapabilities:
    """Expose A1 Geo3D capability status to the UI."""
    return geo3d_capabilities(prefer_gpu=True)
