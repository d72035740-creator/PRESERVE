"""Unified FastMCP server exposing canonical PRESERVE physical-access and schedule-repair tools."""

import asyncio
import os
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
from preserve.ai.contracts import Report, Request
from preserve.ai.providers import CompatibleProvider
from preserve.ai.service import ContextualService
from preserve.interfaces import (
    AccessDebtAssessment,
    CameraViewCandidate,
    MotionQuery,
    RepairOutcome,
    RepairStatus,
)
from preserve.optimization import (
    CpSatScheduleOptimizer,
    ReplayScheduleVerifier,
    Settings,
)
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import (
    EquipmentOperation,
    MitigationOption,
    ReachabilityResult,
    Schedule,
    SpatialObservation,
    SpatialWorldState,
    ToolTelemetry,
)
from preserve.schemas.base import Contract
from preserve.telemetry import ToolTimer
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import SCENE_PREFIX, StaticScene

MAX_JSON_BYTES = 50_000_000
DEFAULT_MODEL_ID = "holonomic-se2-v1"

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


class RankViewsToolResult(Contract):
    """Output of rank_next_best_views with decision-value camera candidates and telemetry."""

    candidates: tuple[CameraViewCandidate, ...]
    telemetry: ToolTelemetry


class CounterfactualViewsToolResult(Contract):
    """Output of rank_counterfactual_views with schedule-aware DV-NBV analysis and telemetry."""

    report: CounterfactualNBVReport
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
        optimizer = CpSatScheduleOptimizer(schedule_verifier, settings)
        outcome = optimizer.repair(
            initial,
            baseline,
            operations,
            access_debt,
            mitigations,
            timeout_s=timeout_s,
        )
        approval: Literal["pending", "not_requested"] = (
            "pending" if outcome.status is RepairStatus.VERIFIED_REPAIR else "not_requested"
        )
    return RepairScheduleToolResult(
        outcome=outcome,
        telemetry=timer.telemetry,
        approval=approval,
    )


@mcp.tool
async def evaluate_construction(request_json: str, timeout_s: float = 60.0) -> Report:
    """Evaluate supplied construction evidence and return a decision report for human review."""
    _validate_json_size(request_json, "request_json")
    request = Request.model_validate_json(request_json)
    service = ContextualService(
        Path(os.getenv("PRESERVE_TRACE_DIR", "contextual-traces")),
        provider=CompatibleProvider.from_env(),
    )
    cancelled = Event()
    try:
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
) -> CounterfactualViewsToolResult:
    """Rank viewpoints by counterfactual FREE/OCCUPIED scheduling consequences."""
    with ToolTimer("rank_counterfactual_views") as timer:
        initial = _parse_model(initial_world_json, SpatialWorldState, "initial_world_json")
        schedule = _parse_model(schedule_json, Schedule, "schedule_json")
        _validate_json_size(operations_json, "operations_json")
        operations = _OPERATIONS_ADAPTER.validate_json(operations_json)
        if not operations:
            raise ValueError("operations_json must contain at least one EquipmentOperation")
        _validate_json_size(mitigations_json, "mitigations_json")
        mitigations = _MITIGATIONS_ADAPTER.validate_json(mitigations_json)
        report = CounterfactualDVNBV().analyze(
            initial, schedule, operations, mitigations=mitigations
        )
    return CounterfactualViewsToolResult(report=report, telemetry=timer.telemetry)
