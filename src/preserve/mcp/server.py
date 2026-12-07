"""Unified FastMCP server exposing canonical PRESERVE physical-access and schedule-repair tools."""

import asyncio
import os
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from threading import Event
from typing import Literal, TypeVar

from fastmcp import FastMCP
from pydantic import BaseModel, TypeAdapter

from preserve.active_perception import (
    CounterfactualDVNBV,
    CounterfactualNBVReport,
    DecisionValueNBV,
)
from preserve.active_perception.acquisition import AcquisitionOption
from preserve.active_perception.counterfactual_nbv import CounterfactualNBVConfig
from preserve.ai.adapters import build_contextual_service
from preserve.ai.contracts import Report, Request
from preserve.interfaces import (
    AccessDebtAssessment,
    CameraViewCandidate,
    MotionQuery,
    RepairOutcome,
    RepairStatus,
)
from preserve.optimization import (
    CpSatScheduleOptimizer,
    PhysicalOptimality,
    ReplayScheduleVerifier,
    Settings,
)
from preserve.optimization.crew_rules import crew_scoped_rules
from preserve.perception import (
    Geo3DCapabilities,
    Geo3DPerceptionBackend,
    Geo3DPerceptionConfig,
    geo3d_capabilities,
)
from preserve.perception.depth_advisory import DepthAdvisory
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.project.certificate import DecisionCertificate, SealedCertificate
from preserve.project.context import (
    ProjectContext,
    ResolvedContext,
    bind_observations,
    resolve_context,
)
from preserve.schemas import (
    CalibrationEvidence,
    EquipmentOperation,
    EvidenceReference,
    MitigationOption,
    OccupancyState,
    ReachabilityResult,
    Schedule,
    ScheduleRevalidationReport,
    SpatialObservation,
    SpatialWorldState,
    ToolTelemetry,
)
from preserve.schemas.base import Contract, Identifier, Text
from preserve.telemetry import ToolTimer
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import SCENE_PREFIX, StaticScene

from .physical import ingest_registered_depth
from .store import ProjectRecord, ProjectStore, SafePathPolicy, validate_safe_id

MAX_JSON_BYTES = 50_000_000
DEFAULT_MODEL_ID = "holonomic-se2-v1"
_CONCURRENCY_LIMIT = asyncio.Semaphore(4)
_PROJECT_STORE = ProjectStore()

ModelT = TypeVar("ModelT", bound=BaseModel)

_OBSERVATIONS_ADAPTER: TypeAdapter[tuple[SpatialObservation, ...]] = TypeAdapter(
    tuple[SpatialObservation, ...]
)
_OPERATIONS_ADAPTER: TypeAdapter[tuple[EquipmentOperation, ...]] = TypeAdapter(
    tuple[EquipmentOperation, ...]
)
_MITIGATIONS_ADAPTER: TypeAdapter[tuple[MitigationOption, ...]] = TypeAdapter(
    tuple[MitigationOption, ...]
)

mcp = FastMCP("PRESERVE unified engineering server")
mcp.tool(ingest_registered_depth)


class IngestSiteObservationResult(Contract):
    """Output of ingest_site_observation with fused world state and measured telemetry."""

    world: SpatialWorldState
    telemetry: ToolTelemetry


class ReachabilityToolResult(Contract):
    """Output of check_equipment_reachability with reachability verdict and telemetry."""

    result: ReachabilityResult
    telemetry: ToolTelemetry


class AccessDebtToolResult(Contract):
    """Output of discover_access_debt with minimal blocking cut-sets and telemetry."""

    assessment: AccessDebtAssessment
    telemetry: ToolTelemetry


class RepairScheduleToolResult(Contract):
    """Advisory output of repair_schedule; never mutates external schedules."""

    outcome: RepairOutcome
    telemetry: ToolTelemetry
    approval: Literal["pending", "not_requested"] = "not_requested"
    objective: dict[str, int] | None = None
    crew_scoped_cut_count: int = 0
    optimality: PhysicalOptimality = PhysicalOptimality.NOT_ESTABLISHED


class RankViewsToolResult(Contract):
    """Output of rank_next_best_views with decision-value camera candidates and telemetry."""

    candidates: tuple[CameraViewCandidate, ...]
    telemetry: ToolTelemetry


class CounterfactualViewsToolResult(Contract):
    """Output of rank_counterfactual_views with schedule-aware DV-NBV analysis and telemetry."""

    report: CounterfactualNBVReport
    telemetry: ToolTelemetry


class CreateProjectResult(Contract):
    project: ProjectRecord
    telemetry: ToolTelemetry


class NeuralReconstructionResult(Contract):
    observation: SpatialObservation
    capabilities: Geo3DCapabilities
    telemetry: ToolTelemetry


class WorldInspectionResult(Contract):
    world_id: Identifier
    version: int
    free_cells: int
    occupied_cells: int
    unknown_cells: int
    obstacle_ids: tuple[Identifier, ...]
    assumptions: tuple[Text, ...]
    evidence_ids: tuple[Identifier, ...]
    telemetry: ToolTelemetry


class SimulatedOperationState(Contract):
    operation_id: Identifier
    world_revision: int
    mid_transport_geometry_change: bool


class SimulateScheduleResult(Contract):
    schedule_id: Identifier
    operations: tuple[SimulatedOperationState, ...]
    telemetry: ToolTelemetry


class BlockingSetExplanationItem(Contract):
    operation_id: Identifier
    blocker_activity_ids: tuple[Identifier, ...]
    proper_subset_witness_count: int
    summary: Text


class ExplainBlockingSetsResult(Contract):
    cut_set_count: int
    unresolved_count: int
    completed: bool
    explanations: tuple[BlockingSetExplanationItem, ...]
    telemetry: ToolTelemetry


class VerifyScheduleResult(Contract):
    report: ScheduleRevalidationReport
    all_feasible: bool
    telemetry: ToolTelemetry


class MitigationComparisonItem(Contract):
    label: Text
    status: RepairStatus
    makespan_s: int | None = None
    weighted_total: int | None = None
    detail: Text


class CompareMitigationsResult(Contract):
    comparisons: tuple[MitigationComparisonItem, ...]
    telemetry: ToolTelemetry


class DecisionReportArtifactResult(Contract):
    project_id: Identifier
    artifact_id: Identifier
    approval: Literal["pending", "not_requested"]
    summary: Text
    telemetry: ToolTelemetry


class ArtifactRetrievalResult(Contract):
    project_id: Identifier
    artifact_id: Identifier
    content_json: Text
    telemetry: ToolTelemetry


def _validate_json_size(raw_json: str, label: str) -> None:
    if len(raw_json.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError(f"{label} exceeds {MAX_JSON_BYTES} bytes")


def _parse_model(raw_json: str, model_cls: type[ModelT], label: str) -> ModelT:
    _validate_json_size(raw_json, label)
    return model_cls.model_validate_json(raw_json)


def _parse_observations(raw_json: str) -> tuple[SpatialObservation, ...]:
    _validate_json_size(raw_json, "observation_json")
    stripped = raw_json.lstrip()
    if stripped.startswith("["):
        observations = _OBSERVATIONS_ADAPTER.validate_json(raw_json)
        if not observations:
            raise ValueError("observation_json array must not be empty")
        return observations
    return (SpatialObservation.model_validate_json(raw_json),)


def _derive_fusion_config(
    observations: tuple[SpatialObservation, ...],
    prior: SpatialWorldState | None,
) -> FusionConfig:
    first = observations[0]
    grid = (
        GridSpec.from_grid(prior.occupancy)
        if prior is not None
        else (
            GridSpec.from_grid(first.floor_occupancy) if first.floor_occupancy is not None else None
        )
    )
    if grid is None:
        raise ValueError(
            "fusion_config_json is required when observation lacks floor_occupancy "
            "and no prior is given"
        )
    floor_plane_id: str | None = None
    for obs in observations:
        if obs.calibration is not None:
            floor_plane_id = obs.calibration.floor_plane_id
            break
    if floor_plane_id is None and prior is not None:
        for assumption in prior.assumptions:
            if assumption.startswith("Floor plane: ") and assumption.endswith("."):
                floor_plane_id = assumption.removeprefix("Floor plane: ").removesuffix(".")
                break
    if floor_plane_id is None:
        raise ValueError("fusion_config_json is required when calibration floor_plane_id is absent")

    scene_version: str | None = None
    for assumption in first.uncertainty.assumptions:
        if assumption.startswith(SCENE_PREFIX):
            scene_version = assumption.removeprefix(SCENE_PREFIX)
            break
    if scene_version is None:
        raise ValueError(
            "fusion_config_json is required when observation lacks a static scene version"
        )
    valid_from = min(obs.captured_at for obs in observations)
    valid_until = max(obs.captured_at for obs in observations) + timedelta(seconds=1)
    world_id = prior.world_id if prior is not None else "site-world"
    return FusionConfig(
        world_id=world_id,
        floor_plane_id=floor_plane_id,
        grid=grid,
        scene=StaticScene(
            scene_version=scene_version,
            valid_from=valid_from,
            valid_until=valid_until,
        ),
    )


@mcp.tool
def ingest_site_observation(
    observation_json: str,
    prior_world_json: str | None = None,
    fusion_config_json: str | None = None,
) -> IngestSiteObservationResult:
    """Fuse one or more SpatialObservations with optional prior SpatialWorldState."""
    with ToolTimer("ingest_site_observation") as timer:
        observations = _parse_observations(observation_json)
        prior = (
            _parse_model(prior_world_json, SpatialWorldState, "prior_world_json")
            if prior_world_json is not None
            else None
        )
        config = (
            _parse_model(fusion_config_json, FusionConfig, "fusion_config_json")
            if fusion_config_json is not None
            else _derive_fusion_config(observations, prior)
        )
        world = ConservativeFusion(config).fuse(observations, prior=prior)
    return IngestSiteObservationResult(world=world, telemetry=timer.telemetry)


@mcp.tool
def check_equipment_reachability(
    query_json: str,
    timeout_s: float = 10.0,
) -> ReachabilityToolResult:
    """Assess equipment reachability with independent swept-motion verification."""
    if not 0 < timeout_s <= 300:
        raise ValueError("timeout_s must be in (0, 300]")
    with ToolTimer("check_equipment_reachability") as timer:
        query = _parse_model(query_json, MotionQuery, "query_json")
        planner = LatticeMotionPlanner(verifier=SweptMotionVerifier())
        result = planner.assess(query, timeout_s=timeout_s)
    return ReachabilityToolResult(result=result, telemetry=timer.telemetry)


@mcp.tool
def discover_access_debt(
    initial_world_json: str,
    schedule_json: str,
    operations_json: str,
    max_order: int = 2,
    timeout_s: float = 30.0,
    model_id: str = DEFAULT_MODEL_ID,
) -> AccessDebtToolResult:
    """Discover minimal collective-blocking cut-sets across scheduled activities."""
    if not 0 < timeout_s <= 300:
        raise ValueError("timeout_s must be in (0, 300]")
    if max_order < 1:
        raise ValueError("max_order must be at least 1")
    with ToolTimer("discover_access_debt") as timer:
        initial = _parse_model(initial_world_json, SpatialWorldState, "initial_world_json")
        schedule = _parse_model(schedule_json, Schedule, "schedule_json")
        _validate_json_size(operations_json, "operations_json")
        operations = _OPERATIONS_ADAPTER.validate_json(operations_json)
        if not operations:
            raise ValueError("operations_json must contain at least one EquipmentOperation")
        planner = LatticeMotionPlanner(verifier=SweptMotionVerifier())
        discovery = BlockingSetDiscovery(planner, model_id=model_id)
        assessment = discovery.discover(
            initial,
            schedule,
            operations,
            max_order=max_order,
            timeout_s=timeout_s,
        )
    return AccessDebtToolResult(assessment=assessment, telemetry=timer.telemetry)


@mcp.tool
def repair_schedule(
    initial_world_json: str,
    baseline_schedule_json: str,
    operations_json: str,
    access_debt_json: str,
    mitigations_json: str = "[]",
    settings_json: str | None = None,
    timeout_s: float = 30.0,
    model_id: str = DEFAULT_MODEL_ID,
    use_crew_scoped_cuts: bool = False,
) -> RepairScheduleToolResult:
    """Propose and independently revalidate an advisory schedule repair (read-only)."""
    if not 0 < timeout_s <= 300:
        raise ValueError("timeout_s must be in (0, 300]")
    with ToolTimer("repair_schedule") as timer:
        initial = _parse_model(initial_world_json, SpatialWorldState, "initial_world_json")
        baseline = _parse_model(baseline_schedule_json, Schedule, "baseline_schedule_json")
        _validate_json_size(operations_json, "operations_json")
        operations = _OPERATIONS_ADAPTER.validate_json(operations_json)
        if not operations:
            raise ValueError("operations_json must contain at least one EquipmentOperation")
        access_debt = _parse_model(access_debt_json, AccessDebtAssessment, "access_debt_json")
        _validate_json_size(mitigations_json, "mitigations_json")
        mitigations = _MITIGATIONS_ADAPTER.validate_json(mitigations_json)
        if settings_json is not None:
            settings = _parse_model(settings_json, Settings, "settings_json")
        else:
            horizon = max((entry.finish_s for entry in baseline.activities), default=0) + 100
            settings = Settings(horizon_s=horizon)
        swept_verifier = SweptMotionVerifier()
        planner = LatticeMotionPlanner(verifier=swept_verifier)
        schedule_verifier = ReplayScheduleVerifier(
            TemporalSimulator(),
            planner,
            swept_verifier,
            model_id=model_id,
        )
        rules = (
            crew_scoped_rules(initial, baseline, operations, access_debt, settings)
            if use_crew_scoped_cuts and not mitigations
            else ()
        )
        optimizer = CpSatScheduleOptimizer(schedule_verifier, settings, rules=rules)
        run = optimizer.repair_with_trace(
            initial,
            baseline,
            operations,
            access_debt,
            mitigations,
            timeout_s=timeout_s,
        )
        outcome = run.outcome
        objective = run.iterations[-1].objective if outcome.plan and run.iterations else None
        approval: Literal["pending", "not_requested"] = (
            "pending" if outcome.status is RepairStatus.VERIFIED_REPAIR else "not_requested"
        )
    return RepairScheduleToolResult(
        outcome=outcome,
        telemetry=timer.telemetry,
        approval=approval,
        objective=asdict(objective) if objective is not None else None,
        optimality=run.physical_optimality,
        crew_scoped_cut_count=len(rules),
    )


@mcp.tool
async def evaluate_construction(
    request_json: str,
    timeout_s: float = 60.0,
    capture_config_json: str | None = None,
    calibration_json: str | None = None,
) -> Report:
    """Evaluate supplied construction evidence and return a decision report for human review."""
    _validate_json_size(request_json, "request_json")
    request = Request.model_validate_json(request_json)
    capture_config = (
        _parse_model(capture_config_json, Geo3DPerceptionConfig, "capture_config_json")
        if capture_config_json is not None
        else None
    )
    calibration = (
        _parse_model(calibration_json, CalibrationEvidence, "calibration_json")
        if calibration_json is not None
        else None
    )
    service = build_contextual_service(
        Path(os.getenv("PRESERVE_TRACE_DIR", "contextual-traces")),
        capture_config=capture_config,
        calibration=calibration,
    )
    cancelled = Event()
    try:
        async with _CONCURRENCY_LIMIT:
            return await asyncio.to_thread(
                service.evaluate,
                request,
                timeout_s=timeout_s,
                cancelled=cancelled.is_set,
            )
    except asyncio.CancelledError:
        cancelled.set()
        raise


@mcp.tool
def rank_next_best_views(
    motion_query_json: str,
    reachability_result_json: str,
) -> RankViewsToolResult:
    """Rank decision-value camera viewpoints for unresolved UNKNOWN regions."""
    with ToolTimer("rank_next_best_views") as timer:
        query = _parse_model(motion_query_json, MotionQuery, "motion_query_json")
        result = _parse_model(
            reachability_result_json, ReachabilityResult, "reachability_result_json"
        )
        candidates = DecisionValueNBV().rank_views(query, result)
    return RankViewsToolResult(candidates=candidates, telemetry=timer.telemetry)


@mcp.tool
def rank_counterfactual_views(
    initial_world_json: str,
    schedule_json: str,
    operations_json: str,
    mitigations_json: str = "[]",
    settings_json: str | None = None,
    available_views_json: str | None = None,
    neural_advisory_json: str | None = None,
    planning_timeout_s: float = 2.0,
) -> CounterfactualViewsToolResult:
    """Rank viewpoints by counterfactual FREE/OCCUPIED scheduling consequences."""
    if not 0 < planning_timeout_s <= 10:
        raise ValueError("planning_timeout_s must be in (0, 10]")
    with ToolTimer("rank_counterfactual_views") as timer:
        initial = _parse_model(initial_world_json, SpatialWorldState, "initial_world_json")
        schedule = _parse_model(schedule_json, Schedule, "schedule_json")
        _validate_json_size(operations_json, "operations_json")
        operations = _OPERATIONS_ADAPTER.validate_json(operations_json)
        if not operations:
            raise ValueError("operations_json must contain at least one EquipmentOperation")
        _validate_json_size(mitigations_json, "mitigations_json")
        mitigations = _MITIGATIONS_ADAPTER.validate_json(mitigations_json)
        settings = _parse_model(settings_json, Settings, "settings_json") if settings_json else None
        offers = None
        if available_views_json is not None:
            _validate_json_size(available_views_json, "available_views_json")
            offers = TypeAdapter(tuple[AcquisitionOption, ...]).validate_json(available_views_json)
            if len(offers) > 64 or len({v.candidate.candidate_id for v in offers}) != len(offers):
                raise ValueError("provide at most 64 available views with unique identifiers")
        report = CounterfactualDVNBV(
            CounterfactualNBVConfig(planning_timeout_s=planning_timeout_s)
        ).analyze(
            initial,
            schedule,
            operations,
            mitigations=mitigations,
            settings=settings,
            available_views=offers,
            neural_advisory=(
                _parse_model(neural_advisory_json, DepthAdvisory, "neural_advisory_json")
                if neural_advisory_json is not None
                else None
            ),
        )
    return CounterfactualViewsToolResult(report=report, telemetry=timer.telemetry)


@mcp.tool
def create_project(
    project_id: str,
    name: str,
    initial_world_json: str | None = None,
) -> CreateProjectResult:
    """Create a session-isolated, versioned PRESERVE project."""
    with ToolTimer("create_project") as timer:
        world = (
            _parse_model(initial_world_json, SpatialWorldState, "initial_world_json")
            if initial_world_json is not None
            else None
        )
        record = _PROJECT_STORE.create_project(project_id, name, world=world)
    return CreateProjectResult(project=record, telemetry=timer.telemetry)


@mcp.tool
def reconstruct_neural_scene(
    image_path: str,
    image_ref_json: str,
    capture_config_json: str,
    calibration_json: str | None = None,
) -> NeuralReconstructionResult:
    """Run A1 Geo3DPerceptionBackend on a validated local image path."""
    with ToolTimer("reconstruct_neural_scene") as timer:
        safe_path = SafePathPolicy.check_image_path(image_path)
        image_ref = _parse_model(image_ref_json, EvidenceReference, "image_ref_json")
        # Bind the source URI to the validated local path so backend reads safely.
        bound_ref = image_ref.model_copy(update={"source_uri": safe_path.as_uri()})
        config = _parse_model(capture_config_json, Geo3DPerceptionConfig, "capture_config_json")
        calibration = (
            _parse_model(calibration_json, CalibrationEvidence, "calibration_json")
            if calibration_json is not None
            else None
        )
        caps = geo3d_capabilities(prefer_gpu=(config.device != "cpu"))
        obs = Geo3DPerceptionBackend(config, bound_ref).observe(bound_ref, calibration)
    return NeuralReconstructionResult(observation=obs, capabilities=caps, telemetry=timer.telemetry)


@mcp.tool
def inspect_world(
    world_json: str | None = None,
    project_id: str | None = None,
) -> WorldInspectionResult:
    """Inspect a SpatialWorldState (from JSON or an isolated project store)."""
    with ToolTimer("inspect_world") as timer:
        if world_json is not None:
            world = _parse_model(world_json, SpatialWorldState, "world_json")
        elif project_id is not None:
            rec = _PROJECT_STORE.get_project(project_id)
            if rec.world is None:
                raise ValueError(f"project {project_id!r} has no stored world")
            world = rec.world
        else:
            raise ValueError("supply either world_json or project_id")
        free_cnt = sum(c is OccupancyState.FREE for r in world.occupancy.cells for c in r)
        occ_cnt = sum(c is OccupancyState.OCCUPIED for r in world.occupancy.cells for c in r)
        unk_cnt = sum(c is OccupancyState.UNKNOWN for r in world.occupancy.cells for c in r)
    return WorldInspectionResult(
        world_id=world.world_id,
        version=world.version,
        free_cells=free_cnt,
        occupied_cells=occ_cnt,
        unknown_cells=unk_cnt,
        obstacle_ids=tuple(obs.obstacle_id for obs in world.obstacles),
        assumptions=world.uncertainty.assumptions,
        evidence_ids=tuple(ev.evidence_id for ev in world.evidence),
        telemetry=timer.telemetry,
    )


@mcp.tool
def simulate_future_schedule(
    initial_world_json: str,
    schedule_json: str,
    operations_json: str,
) -> SimulateScheduleResult:
    """Replay schedule effects before each operation and flag mid-transport changes."""
    with ToolTimer("simulate_future_schedule") as timer:
        initial = _parse_model(initial_world_json, SpatialWorldState, "initial_world_json")
        schedule = _parse_model(schedule_json, Schedule, "schedule_json")
        _validate_json_size(operations_json, "operations_json")
        operations = _OPERATIONS_ADAPTER.validate_json(operations_json)
        if not operations:
            raise ValueError("operations_json must contain at least one EquipmentOperation")
        sim = TemporalSimulator()
        entries = {e.activity.activity_id: e for e in schedule.activities}
        changes = {e.finish_s for e in schedule.activities if e.activity.completion_effects}
        states: list[SimulatedOperationState] = []
        for op in operations:
            world_before = sim.before_operation(initial, schedule, op)
            ent = entries[op.activity_id]
            mid_change = any(ent.start_s < ch < ent.finish_s for ch in changes)
            states.append(
                SimulatedOperationState(
                    operation_id=op.operation_id,
                    world_revision=world_before.version,
                    mid_transport_geometry_change=mid_change,
                )
            )
    return SimulateScheduleResult(
        schedule_id=schedule.schedule_id,
        operations=tuple(states),
        telemetry=timer.telemetry,
    )


@mcp.tool
def explain_blocking_sets(access_debt_json: str) -> ExplainBlockingSetsResult:
    """Produce structured explanations of minimal blocking cut-sets and witnesses."""
    with ToolTimer("explain_blocking_sets") as timer:
        debt = _parse_model(access_debt_json, AccessDebtAssessment, "access_debt_json")
        items = tuple(
            BlockingSetExplanationItem(
                operation_id=cut.obstruction.context.operation_id,
                blocker_activity_ids=cut.activity_ids,
                proper_subset_witness_count=len(cut.proper_subset_checks),
                summary=(
                    f"Activities {list(cut.activity_ids)} together obstruct "
                    f"{cut.obstruction.context.operation_id}; all "
                    f"{len(cut.proper_subset_checks)} proper-subset witnesses remain feasible."
                ),
            )
            for cut in debt.cut_sets
        )
    return ExplainBlockingSetsResult(
        cut_set_count=len(debt.cut_sets),
        unresolved_count=len(debt.unresolved_cases),
        completed=debt.completed,
        explanations=items,
        telemetry=timer.telemetry,
    )


@mcp.tool
def verify_schedule(
    initial_world_json: str,
    candidate_schedule_json: str,
    operations_json: str,
    model_id: str = DEFAULT_MODEL_ID,
) -> VerifyScheduleResult:
    """Independently replay and verify every required operation on a candidate schedule."""
    with ToolTimer("verify_schedule") as timer:
        initial = _parse_model(initial_world_json, SpatialWorldState, "initial_world_json")
        candidate = _parse_model(candidate_schedule_json, Schedule, "candidate_schedule_json")
        _validate_json_size(operations_json, "operations_json")
        operations = _OPERATIONS_ADAPTER.validate_json(operations_json)
        if not operations:
            raise ValueError("operations_json must contain at least one EquipmentOperation")
        swept = SweptMotionVerifier()
        verifier = ReplayScheduleVerifier(
            TemporalSimulator(),
            LatticeMotionPlanner(verifier=swept),
            swept,
            model_id=model_id,
        )
        report = verifier.revalidate(initial, candidate, operations)
        all_ok = all(r.verdict.value == "FEASIBLE_UNDER_MODEL" for r in report.results)
    return VerifyScheduleResult(report=report, all_feasible=all_ok, telemetry=timer.telemetry)


@mcp.tool
def compare_mitigations(
    initial_world_json: str,
    baseline_schedule_json: str,
    operations_json: str,
    access_debt_json: str,
    mitigations_json: str = "[]",
    timeout_s: float = 20.0,
) -> CompareMitigationsResult:
    """Compare baseline repair (no mitigations) against declared mitigation options."""
    if not 0 < timeout_s <= 300:
        raise ValueError("timeout_s must be in (0, 300]")
    with ToolTimer("compare_mitigations") as timer:
        initial = _parse_model(initial_world_json, SpatialWorldState, "initial_world_json")
        baseline = _parse_model(baseline_schedule_json, Schedule, "baseline_schedule_json")
        _validate_json_size(operations_json, "operations_json")
        operations = _OPERATIONS_ADAPTER.validate_json(operations_json)
        access_debt = _parse_model(access_debt_json, AccessDebtAssessment, "access_debt_json")
        _validate_json_size(mitigations_json, "mitigations_json")
        mitigations = _MITIGATIONS_ADAPTER.validate_json(mitigations_json)
        horizon = max((e.finish_s for e in baseline.activities), default=0) + 100
        swept = SweptMotionVerifier()
        verifier = ReplayScheduleVerifier(
            TemporalSimulator(),
            LatticeMotionPlanner(verifier=swept),
            swept,
            model_id=DEFAULT_MODEL_ID,
        )
        opt = CpSatScheduleOptimizer(verifier, Settings(horizon_s=horizon))
        items: list[MitigationComparisonItem] = []
        variants: list[tuple[str, tuple[MitigationOption, ...]]] = [("no_mitigation", ())]
        if mitigations:
            variants.append(("all_mitigations", mitigations))
        for label, mits in variants:
            run = opt.repair_with_trace(
                initial, baseline, operations, access_debt, mits, timeout_s=timeout_s
            )
            obj = run.iterations[-1].objective if run.iterations else None
            items.append(
                MitigationComparisonItem(
                    label=label,
                    status=run.outcome.status,
                    makespan_s=obj.makespan_s if obj is not None else None,
                    weighted_total=obj.weighted_total if obj is not None else None,
                    detail=run.outcome.detail,
                )
            )
    return CompareMitigationsResult(comparisons=tuple(items), telemetry=timer.telemetry)


@mcp.tool
def generate_decision_report(
    project_id: str,
    artifact_id: str,
    repair_outcome_json: str,
    access_debt_json: str | None = None,
) -> DecisionReportArtifactResult:
    """Persist an advisory engineering decision report inside the isolated project store."""
    with ToolTimer("generate_decision_report") as timer:
        pid = validate_safe_id(project_id, "project_id")
        aid = validate_safe_id(artifact_id, "artifact_id")
        outcome = _parse_model(repair_outcome_json, RepairOutcome, "repair_outcome_json")
        debt = (
            _parse_model(access_debt_json, AccessDebtAssessment, "access_debt_json")
            if access_debt_json is not None
            else None
        )
        approval: Literal["pending", "not_requested"] = (
            "pending" if outcome.status is RepairStatus.VERIFIED_REPAIR else "not_requested"
        )
        payload = (
            '{"project_id": "'
            + pid
            + '", "approval": "'
            + approval
            + '", "repair_outcome": '
            + outcome.model_dump_json()
            + (', "access_debt": ' + debt.model_dump_json() if debt is not None else "")
            + "}"
        )
        _PROJECT_STORE.save_artifact(pid, aid, payload)
    return DecisionReportArtifactResult(
        project_id=pid,
        artifact_id=aid,
        approval=approval,
        summary=f"Saved decision report {aid} for project {pid} (approval={approval}).",
        telemetry=timer.telemetry,
    )


@mcp.tool
def get_artifact(project_id: str, artifact_id: str) -> ArtifactRetrievalResult:
    """Retrieve a previously saved JSON artifact from an isolated project directory."""
    with ToolTimer("get_artifact") as timer:
        content = _PROJECT_STORE.load_artifact(project_id, artifact_id)
    return ArtifactRetrievalResult(
        project_id=project_id,
        artifact_id=artifact_id,
        content_json=content,
        telemetry=timer.telemetry,
    )


@mcp.tool
def ingest_project_context(context_json: str) -> ResolvedContext:
    """Resolve explicit project-record joins and return typed issues if records conflict."""
    return resolve_context(_parse_model(context_json, ProjectContext, "context_json"))


@mcp.tool
def certify_project_decision(
    context_json: str, observations_json: str, timeout_s: float = 30.0
) -> SealedCertificate:
    """Replay exact project inputs and emit an integrity-checkable advisory decision."""
    if not 0 < timeout_s <= 300:
        raise ValueError("timeout_s must be in (0, 300]")
    context = _parse_model(context_json, ProjectContext, "context_json")
    resolved = resolve_context(context)
    if resolved.issues:
        return SealedCertificate.seal(
            DecisionCertificate(
                project_id=context.project_id,
                context_sha256=resolved.context_sha256,
                citations=resolved.citations,
                status="escalated",
                evidence_confidence_score=0,
                rationale="The project-record checks failed.",
                limitations=resolved.issues,
            )
        )
    try:
        observations = _parse_observations(observations_json)
        records = bind_observations(context, observations)
        fusion = ConservativeFusion(context.fusion)
        current = None
        for observation in observations:
            current = fusion.fuse((observation,), prior=current)
        assert current is not None
        world = current
        references = (*resolved.citations, *world.evidence)
        evidence: dict[str, EvidenceReference] = {}
        for ref in references:
            if evidence.setdefault(ref.evidence_id, ref) != ref:
                raise ValueError(f"project and physical sources conflict at {ref.evidence_id}")
    except ValueError as exc:
        return SealedCertificate.seal(
            DecisionCertificate(
                project_id=context.project_id,
                context_sha256=resolved.context_sha256,
                citations=resolved.citations,
                status="escalated",
                evidence_confidence_score=0,
                rationale="Observation binding or fusion failed.",
                limitations=(str(exc)[:400],),
            )
        )
    world_json = world.model_dump_json()
    schedule = context.schedule.model_dump_json()
    operations = _OPERATIONS_ADAPTER.dump_json(resolved.operations).decode()
    baseline = verify_schedule(world_json, schedule, operations)
    limitations: tuple[str, ...] = (
        "Planar rigid footprint only. Overhead, loading and site certification require review.",
        "Integrity digest uses the documented canonical profile and has no signer.",
    )
    if context.scenario_kind == "synthetic_project":
        limitations += ("Synthetic project records and declared observation-to-project mapping.",)

    certificate = DecisionCertificate(
        project_id=context.project_id,
        context_sha256=resolved.context_sha256,
        status="baseline_verified" if baseline.all_feasible else "awaiting_evidence",
        evidence_confidence_score=80 if baseline.all_feasible else 40,
        rationale=(
            "Rubric: 0 invalid inputs, 40 bound evidence with unresolved decision, "
            "80 bound evidence plus independently verified motion. Scores are ordinal policy "
            "indicators and carry no probability calibration."
        ),
        citations=tuple(evidence.values()),
        world_id=world.world_id,
        world_version=world.version,
        observations=records,
        equipment_ids=tuple(sorted({op.equipment.equipment_id for op in resolved.operations})),
        activity_ids=tuple(entry.activity.activity_id for entry in context.schedule.activities),
        independent_verification=baseline.report,
        assumptions=world.assumptions,
        limitations=limitations,
    )
    if baseline.all_feasible:
        minimum = min(
            (
                v.verification.minimum_clearance_m
                for v in baseline.report.results
                if v.verification and v.verification.minimum_clearance_m is not None
            ),
            default=None,
        )
        return SealedCertificate.seal(
            certificate.model_copy(
                update={"minimum_clearance_m": minimum},
            )
        )
    debt = discover_access_debt(world_json, schedule, operations, timeout_s=timeout_s)
    certificate = certificate.model_copy(update={"access_debt": debt.assessment})
    if any(r.verdict.value == "UNKNOWN" for r in baseline.report.results) or (
        debt.assessment.unresolved_cases and not debt.assessment.cut_sets
    ):
        return SealedCertificate.seal(
            certificate.model_copy(
                update={
                    "limitations": (
                        *limitations,
                        "Additional registered evidence is needed for access debt.",
                    ),
                }
            )
        )
    repair = repair_schedule(
        world_json,
        schedule,
        operations,
        debt.assessment.model_dump_json(),
        settings_json=context.settings.model_dump_json(),
        timeout_s=timeout_s,
        use_crew_scoped_cuts=True,
    )
    if repair.outcome.plan is None:
        terminal = repair.outcome.status in {RepairStatus.SOLVER_INFEASIBLE, RepairStatus.TIMEOUT}
        return SealedCertificate.seal(
            certificate.model_copy(
                update={
                    "status": "escalated" if terminal else "awaiting_evidence",
                    "limitations": (
                        *limitations,
                        repair.outcome.status.value,
                        repair.outcome.detail,
                    ),
                }
            )
        )
    if repair.crew_scoped_cut_count:
        certificate = certificate.model_copy(
            update={
                "assumptions": (
                    *certificate.assumptions,
                    "Crew-scoped cut: exclusive shared resource precludes all mid-transport "
                    "geometry changes, and effects add distinct obstacles.",
                ),
            }
        )
    exact = verify_schedule(world_json, repair.outcome.plan.candidate.model_dump_json(), operations)
    if not exact.all_feasible:
        return SealedCertificate.seal(
            certificate.model_copy(
                update={
                    "status": "escalated",
                    "independent_verification": exact.report,
                    "limitations": (
                        *limitations,
                        "The separately replayed candidate was unresolved.",
                    ),
                }
            )
        )
    minimum = min(
        (
            v.verification.minimum_clearance_m
            for v in exact.report.results
            if v.verification and v.verification.minimum_clearance_m is not None
        ),
        default=None,
    )
    return SealedCertificate.seal(
        certificate.model_copy(
            update={
                "status": "pending_approval",
                "approval": "pending",
                "evidence_confidence_score": 80,
                "independent_verification": exact.report,
                "minimum_clearance_m": minimum,
                "objective": repair.objective,
                "optimality": repair.optimality,
            }
        )
    )
