"""Tests for the unified FastMCP server, telemetry tracker, and provenance audit."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from examples.contextual_switchgear import make_request
from examples.two_corridor_integration import FRAME, WALLS, fixture, rectangle
from preserve.interfaces import MotionQuery, RepairStatus
from preserve.mcp import (
    AccessDebtToolResult,
    IngestSiteObservationResult,
    RankViewsToolResult,
    ReachabilityToolResult,
    RepairScheduleToolResult,
    check_equipment_reachability,
    discover_access_debt,
    evaluate_construction,
    ingest_site_observation,
    mcp,
    rank_next_best_views,
    repair_schedule,
)
from preserve.provenance import (
    audit_provenance_chain,
    build_evidence_reference,
    compute_model_sha256,
    verify_evidence_digest,
)
from preserve.schemas import (
    CalibrationEvidence,
    EvidenceReference,
    MetricGrid,
    MetricPoint,
    OccupancyState,
    ReachabilityVerdict,
    SpatialObservation,
    UncertaintyReport,
    WorldObstacle,
)
from preserve.telemetry import ToolTimer, build_telemetry, track_tool
from preserve.temporal import TemporalSimulator
from preserve.world_model.evidence import GATE_ASSUMPTION
from preserve.world_model.scene import scene_assumption


def _synthetic_observation() -> SpatialObservation:
    image_ref = EvidenceReference(
        evidence_id="cam-north-01",
        source_uri="urn:preserve:synthetic:cam-north-01",
        sha256=compute_model_sha256(
            EvidenceReference(
                evidence_id="seed",
                source_uri="urn:preserve:seed",
                description="seed",
            )
        ),
        description="Synthetic overhead floor capture for two-corridor test",
    )
    cal_ref = EvidenceReference(
        evidence_id="cal-north-01",
        source_uri="urn:preserve:synthetic:cal-north-01",
        description="Synthetic floor homography calibration",
    )
    calibration = CalibrationEvidence(
        calibration_id="cal-01",
        frame_id=FRAME,
        floor_plane_id="floor-z0",
        pixel_to_floor_homography=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        evidence=(cal_ref,),
        uncertainty=UncertaintyReport(
            assumptions=("Synthetic calibration.",),
            empirical_error_m=0.02,
            sample_count=4,
            evidence=(cal_ref,),
        ),
    )
    grid = MetricGrid(
        frame_id=FRAME,
        origin=MetricPoint(x_m=0.0, y_m=0.0),
        resolution_m=0.5,
        width_cells=16,
        height_cells=12,
        cells=((OccupancyState.FREE,) * 16,) * 12,
    )
    return SpatialObservation(
        observation_id="obs-01",
        captured_at=datetime(2026, 12, 5, 12, 0, 0, tzinfo=UTC),
        frame_id=FRAME,
        image=image_ref,
        calibration=calibration,
        floor_occupancy=grid,
        uncertainty=UncertaintyReport(
            assumptions=(
                GATE_ASSUMPTION,
                scene_assumption("scene-v1"),
                "Synthetic floor occupancy.",
            ),
            evidence=(image_ref,),
        ),
    )


def test_unified_tools_registered_on_fastmcp() -> None:
    tools = asyncio.run(mcp.list_tools())
    names = {tool.name for tool in tools}
    assert names == {
        "create_project",
        "ingest_site_observation",
        "ingest_registered_depth",
        "ingest_project_context",
        "certify_project_decision",
        "reconstruct_neural_scene",
        "inspect_world",
        "check_equipment_reachability",
        "simulate_future_schedule",
        "discover_access_debt",
        "explain_blocking_sets",
        "repair_schedule",
        "verify_schedule",
        "rank_next_best_views",
        "rank_counterfactual_views",
        "compare_mitigations",
        "evaluate_construction",
        "generate_decision_report",
        "get_artifact",
    }


def test_end_to_end_tool_chain_collective_blocking() -> None:
    obs = _synthetic_observation()
    ingest_res = ingest_site_observation(obs.model_dump_json())
    assert isinstance(ingest_res, IngestSiteObservationResult)
    assert ingest_res.telemetry.tool_name == "ingest_site_observation"
    assert ingest_res.telemetry.elapsed_s >= 0.0
    assert ingest_res.world.observation_ids == ("obs-01",)

    # Attach the central divider obstacle from the two-corridor fixture onto the fused world
    # so wall-A and wall-B form a minimal collective-blocking cut-set.
    _, baseline, operation = fixture()
    initial_world = ingest_res.world.model_copy(
        update={
            "obstacles": (
                WorldObstacle(obstacle_id="divider", footprint=rectangle(3, 1.5, 5, 4.5)),
            )
        }
    )

    # 1) Initial world is feasible for the equipment operation.
    feasible_query = MotionQuery(
        world=initial_world,
        operation=operation,
        model_id="holonomic-se2-v1",
    )
    reach_ok = check_equipment_reachability(feasible_query.model_dump_json(), timeout_s=10.0)
    assert isinstance(reach_ok, ReachabilityToolResult)
    assert reach_ok.result.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL
    assert reach_ok.telemetry.tool_name == "check_equipment_reachability"

    # 2) World at operation start under baseline schedule (both walls installed) is infeasible.
    blocked_world = TemporalSimulator().before_operation(initial_world, baseline, operation)
    blocked_query = MotionQuery(
        world=blocked_world,
        operation=operation,
        model_id="holonomic-se2-v1",
    )
    reach_blocked = check_equipment_reachability(blocked_query.model_dump_json(), timeout_s=10.0)
    assert reach_blocked.result.verdict is ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL

    # 3) Discover collective access debt.
    ops_json = json.dumps([operation.model_dump(mode="json")])
    debt_res = discover_access_debt(
        initial_world.model_dump_json(),
        baseline.model_dump_json(),
        ops_json,
        max_order=2,
        timeout_s=30.0,
    )
    assert isinstance(debt_res, AccessDebtToolResult)
    assert debt_res.telemetry.tool_name == "discover_access_debt"
    assert len(debt_res.assessment.cut_sets) == 1
    assert debt_res.assessment.cut_sets[0].activity_ids == WALLS

    # 4) Propose and independently revalidate a schedule repair (never mutates baseline).
    baseline_snapshot = baseline.model_dump_json()
    repair_res = repair_schedule(
        initial_world.model_dump_json(),
        baseline_snapshot,
        ops_json,
        debt_res.assessment.model_dump_json(),
        timeout_s=30.0,
    )
    assert isinstance(repair_res, RepairScheduleToolResult)
    assert repair_res.telemetry.tool_name == "repair_schedule"
    assert repair_res.outcome.status is RepairStatus.VERIFIED_REPAIR
    assert repair_res.approval == "pending"
    assert repair_res.outcome.plan is not None
    assert repair_res.outcome.plan.original.model_dump_json() == baseline_snapshot

    # 5) Verify end-to-end provenance chain across observation, world, and repair.
    audit = audit_provenance_chain(
        observations=(obs,),
        worlds=(initial_world,),
        repairs=(repair_res.outcome.plan,),
    )
    assert audit.verified, audit.issues
    assert audit.observation_ids == ("obs-01",)
    assert audit.world_versions == (1,)
    assert len(audit.repair_schedule_ids) == 1


def test_evaluate_construction_approval_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PRESERVE_TRACE_DIR", str(tmp_path))

    verified_report = asyncio.run(
        evaluate_construction(make_request(missing_evidence=False).model_dump_json())
    )
    assert verified_report.status == "evaluated"
    assert verified_report.approval == "pending"

    missing_report = asyncio.run(
        evaluate_construction(make_request(missing_evidence=True).model_dump_json())
    )
    assert missing_report.status == "clarification"
    assert missing_report.approval == "not_requested"


def test_fastmcp_call_tool_dispatch() -> None:
    obs = _synthetic_observation()
    result = asyncio.run(
        mcp.call_tool("ingest_site_observation", {"observation_json": obs.model_dump_json()})
    )
    assert not result.is_error
    assert result.structured_content is not None
    assert result.structured_content["telemetry"]["tool_name"] == "ingest_site_observation"


def test_invalid_json_and_size_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRESERVE_TRACE_DIR", str(tmp_path))

    with pytest.raises(ValidationError):
        ingest_site_observation("{not-valid-json")

    with pytest.raises(ValidationError):
        check_equipment_reachability("{}")

    with pytest.raises(ValueError, match="operations_json must contain at least one"):
        _, baseline, _ = fixture()
        obs = _synthetic_observation()
        world = ingest_site_observation(obs.model_dump_json()).world
        discover_access_debt(world.model_dump_json(), baseline.model_dump_json(), "[]")

    oversized = "x" * 50_000_001
    with pytest.raises(ValueError, match="exceeds 50000000 bytes"):
        ingest_site_observation(oversized)
    with pytest.raises(ValueError, match="exceeds 50000000 bytes"):
        check_equipment_reachability(oversized)
    with pytest.raises(ValueError, match="exceeds 50000000 bytes"):
        asyncio.run(evaluate_construction(oversized))

    with pytest.raises(ValueError, match="timeout_s"):
        check_equipment_reachability("{}", timeout_s=0.0)


def test_telemetry_and_provenance_helpers() -> None:
    with ToolTimer("unit-step") as timer:
        timer.record_usage(
            model_id="test-model",
            api_cost_usd=0.01,
            input_tokens=10,
            output_tokens=20,
        )
    assert timer.telemetry.tool_name == "unit-step"
    assert timer.telemetry.elapsed_s >= 0.0
    assert timer.telemetry.model_id == "test-model"

    value, tracked = track_tool("pure-step", lambda: 42)
    assert value == 42
    assert tracked.tool_name == "pure-step"

    explicit = build_telemetry(
        "explicit",
        elapsed_s=0.25,
        started_at=datetime(2026, 12, 5, 12, 0, tzinfo=UTC),
    )
    assert explicit.elapsed_s == 0.25

    ref = build_evidence_reference(
        "payload-1",
        "urn:preserve:test:payload-1",
        "Test payload",
        payload=b"hello",
    )
    assert verify_evidence_digest(ref, b"hello") is True
    assert verify_evidence_digest(ref, b"tampered") is False

    with pytest.raises(ValueError, match="digest mismatch"):
        build_evidence_reference(
            "payload-2",
            "urn:preserve:test:payload-2",
            "Bad digest",
            payload=b"hello",
            digest="0" * 64,
        )

    bad_call: Any = {"tool_name": "x", "elapsed_s": 0.1, "started_at": datetime.now(UTC)}
    assert build_telemetry(**bad_call).model_id is None


def test_rank_next_best_views_tool() -> None:
    obs = _synthetic_observation()
    # Mark a full column across the corridor as UNKNOWN so reachability is UNKNOWN.
    rows = [list(row) for row in obs.floor_occupancy.cells]  # type: ignore[union-attr]
    for row in rows:
        row[4] = OccupancyState.UNKNOWN
    unknown_grid = obs.floor_occupancy.model_copy(  # type: ignore[union-attr]
        update={"cells": tuple(tuple(r) for r in rows)}
    )
    obs_unknown = obs.model_copy(update={"floor_occupancy": unknown_grid})
    ingest_res = ingest_site_observation(obs_unknown.model_dump_json())
    _, _, operation = fixture()
    query = MotionQuery(world=ingest_res.world, operation=operation, model_id="holonomic-se2-v1")
    reach = check_equipment_reachability(query.model_dump_json(), timeout_s=5.0)
    assert reach.result.verdict is ReachabilityVerdict.UNKNOWN
    ranked = rank_next_best_views(query.model_dump_json(), reach.result.model_dump_json())
    assert isinstance(ranked, RankViewsToolResult)
    assert ranked.telemetry.tool_name == "rank_next_best_views"
    assert len(ranked.candidates) >= 1
    assert ranked.candidates[0].visibility_score > 0.0
