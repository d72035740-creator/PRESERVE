"""Tests for `preserve.ui` view-models, Plotly figure builders, and `ui/app.py`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from preserve.interfaces import RepairOutcome, RepairStatus
from preserve.schemas import ReachabilityVerdict
from preserve.ui import (
    ApprovalState,
    approve_repair,
    build_3d_world_figure,
    build_active_perception_figure,
    build_benchmark_summary_figure,
    build_blocking_cutsets_figure,
    build_occupancy_map_figure,
    build_preservebench30_figure,
    build_schedule_gantt_figure,
    build_switchgear_scenario,
    build_trajectory_sweep_figure,
    build_two_corridor_scenario,
    compute_active_perception_views,
    compute_signature_comparison,
    detect_ui_capabilities,
    initial_approval_state,
    load_benchmark_json,
    load_evaluation_benchmark,
    load_evidence_gating_benchmark,
    load_preservebench30_benchmark,
    probe_geo3d_status,
    request_revision,
    reset_approval,
    run_contextual_query,
    run_contextual_switchgear,
    run_live_planner,
    simulate_world_at_time,
    summarize_reachability,
    summarize_revalidation,
)


def test_ui_capabilities_and_imports() -> None:
    caps = detect_ui_capabilities()
    assert caps.streamlit_available is True
    assert caps.plotly_available is True
    assert caps.ready is True

    app_path = Path(__file__).resolve().parents[2] / "ui" / "app.py"
    spec = importlib.util.spec_from_file_location("preserve_ui_app", app_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.main)


def test_two_corridor_figures_and_summaries() -> None:
    bundle = build_two_corridor_scenario()

    occ_fig = build_occupancy_map_figure(bundle.world, operation=bundle.operation)
    assert len(occ_fig.data) >= 3  # heatmap + obstacle + start/goal poses

    # Baseline is blocked (certified infeasible with ObstructionCertificate).
    assert bundle.baseline_result.verdict is ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL
    infeasible_fig = build_trajectory_sweep_figure(
        bundle.world, bundle.operation, bundle.baseline_result
    )
    assert any(
        "CERTIFIED INFEASIBLE" in (ann.text or "") for ann in infeasible_fig.layout.annotations
    )
    infeasible_summary = summarize_reachability(bundle.baseline_result)
    assert infeasible_summary["verdict"] == "CERTIFIED_INFEASIBLE_UNDER_MODEL"
    assert infeasible_summary["certificate_id"] is not None

    # Blocking cut-sets (order-2 with 3 subset witnesses).
    assert len(bundle.cut_sets) >= 1
    cut_fig = build_blocking_cutsets_figure(bundle.cut_sets)
    assert len(cut_fig.data) == 2
    empty_cut_fig = build_blocking_cutsets_figure(())
    assert len(empty_cut_fig.data) == 0

    # Repaired schedule has verified trajectory + revalidation.
    assert bundle.repair_outcome is not None
    assert bundle.repair_outcome.status is RepairStatus.VERIFIED_REPAIR
    plan = bundle.repair_outcome.plan
    assert plan is not None
    repaired_result = plan.revalidation.results[0]
    assert repaired_result.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL

    feasible_fig = build_trajectory_sweep_figure(bundle.world, bundle.operation, repaired_result)
    assert len(feasible_fig.data) > len(occ_fig.data)
    assert any("VERIFIED PATH" in (ann.text or "") for ann in feasible_fig.layout.annotations)

    gantt_fig = build_schedule_gantt_figure(bundle.baseline, plan.candidate, repair_plan=plan)
    assert len(gantt_fig.data) == 2
    reval_summary = summarize_revalidation(plan.revalidation, bundle.repair_outcome)
    assert reval_summary["all_feasible"] is True
    assert reval_summary["status"] == "VERIFIED_REPAIR"


def test_contextual_switchgear_scenario_and_missing_evidence(tmp_path: Path) -> None:
    missing_report = run_contextual_switchgear(
        trace_dir=tmp_path / "missing", missing_evidence=True
    )
    assert missing_report.approval == "not_requested"

    bundle = build_switchgear_scenario(trace_dir=tmp_path / "switchgear")
    assert bundle.report is not None
    assert bundle.report.approval == "pending"
    assert bundle.repair_outcome is not None
    assert bundle.repair_outcome.status is RepairStatus.VERIFIED_REPAIR

    gantt_fig = build_schedule_gantt_figure(
        bundle.baseline,
        bundle.repair_outcome.plan.candidate if bundle.repair_outcome.plan else None,
        repair_plan=bundle.repair_outcome.plan,
    )
    assert len(gantt_fig.data) == 2


def test_human_approval_state_transitions() -> None:
    not_req = initial_approval_state(
        RepairOutcome(status=RepairStatus.SOLVER_INFEASIBLE, detail="No feasible schedule")
    )
    assert not_req.status == "not_requested"
    with pytest.raises(ValueError, match="cannot approve"):
        approve_repair(not_req)
    with pytest.raises(ValueError, match="cannot request revision"):
        request_revision(not_req)

    pending = initial_approval_state(None, report_approval="pending")
    assert pending.status == "pending"
    assert pending.external_schedule_mutated is False

    approved = approve_repair(pending, reviewer="alice", note="Clearance verified")
    assert approved.status == "approved"
    assert approved.reviewer == "alice"
    assert approved.note == "Clearance verified"
    assert approved.decided_at is not None
    assert approved.external_schedule_mutated is False

    rejected = request_revision(approved, reviewer="bob", note="Delay wall-B instead")
    assert rejected.status == "rejected"
    assert rejected.reviewer == "bob"
    assert rejected.external_schedule_mutated is False

    reset = reset_approval(ApprovalState(status="approved", candidate_schedule_id="cand-1"))
    assert reset.status == "pending"
    assert reset.candidate_schedule_id == "cand-1"
    assert reset.external_schedule_mutated is False


def test_benchmark_loaders_and_figure(tmp_path: Path) -> None:
    eval_res = load_evaluation_benchmark()
    assert eval_res.loaded is True
    assert eval_res.data is not None
    assert "manifest" in eval_res.data

    gating_res = load_evidence_gating_benchmark()
    assert gating_res.loaded is True
    assert gating_res.data is not None
    assert "scenes" in gating_res.data

    bench_fig = build_benchmark_summary_figure(eval_res.data, gating_res.data)
    assert len(bench_fig.data) >= 3

    missing = load_benchmark_json(tmp_path / "does_not_exist.json")
    assert missing.loaded is False
    assert missing.error is not None

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    corrupt = load_benchmark_json(bad_json)
    assert corrupt.loaded is False
    assert corrupt.error is not None

    pb30 = load_preservebench30_benchmark()
    assert pb30.loaded is True
    pb30_fig = build_preservebench30_figure(pb30.data)
    assert len(pb30_fig.data) >= 2


def test_command_center_live_services_and_3d_figures() -> None:
    bundle = build_two_corridor_scenario()
    fig_3d = build_3d_world_figure(bundle.world)
    assert len(fig_3d.data) >= 2

    _, live_res = run_live_planner(
        bundle.world,
        bundle.operation,
        width_m=0.4,
        length_m=0.6,
        start_x=bundle.operation.start.position.x_m,
        start_y=bundle.operation.start.position.y_m,
        start_yaw=bundle.operation.start.yaw_rad,
        goal_x=bundle.operation.goal.position.x_m,
        goal_y=bundle.operation.goal.position.y_m,
        goal_yaw=bundle.operation.goal.yaw_rad,
    )
    assert live_res.verdict is ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL

    evolved, applied = simulate_world_at_time(bundle.world, bundle.baseline, 100)
    assert len(applied) >= 1
    assert evolved.version > bundle.world.version

    sig_rows = compute_signature_comparison(
        bundle.world, bundle.baseline, bundle.operation, bundle.repair_outcome
    )
    assert len(sig_rows) >= 4

    nbv_world, _, views = compute_active_perception_views(bundle.world, bundle.operation)
    assert len(views) >= 1
    nbv_fig = build_active_perception_figure(nbv_world, bundle.operation, views)
    assert len(nbv_fig.data) >= 2

    geo_caps = probe_geo3d_status()
    assert geo_caps.fallback_mode in ("cpu-deterministic", "torch-neural")

    rep = run_contextual_query("Check access for switchgear delivery.", bundle)
    assert rep.status in ("evaluated", "clarification")


def test_streamlit_apptest_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[2] / "ui" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1
