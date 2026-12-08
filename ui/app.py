"""PRESERVE Engineering Command Center (`streamlit run ui/app.py`)."""

from __future__ import annotations

import json
import os
from typing import Any

import streamlit as st

from preserve.interfaces import RepairStatus
from preserve.ui.figures import (
    build_3d_world_figure,
    build_active_perception_figure,
    build_benchmark_summary_figure,
    build_blocking_cutsets_figure,
    build_occupancy_map_figure,
    build_preservebench30_figure,
    build_schedule_gantt_figure,
    build_trajectory_sweep_figure,
    summarize_reachability,
    summarize_revalidation,
)
from preserve.ui.state import (
    ApprovalState,
    ScenarioBundle,
    approve_repair,
    build_switchgear_scenario,
    build_two_corridor_scenario,
    compute_active_perception_views,
    compute_signature_comparison,
    detect_ui_capabilities,
    initial_approval_state,
    load_evaluation_benchmark,
    load_evidence_gating_benchmark,
    load_preservebench30_benchmark,
    probe_geo3d_status,
    request_revision,
    reset_approval,
    run_contextual_query,
    run_live_planner,
    simulate_world_at_time,
)
from ui.competition import render_competition


def _get_or_init_scenario(scenario_key: str) -> ScenarioBundle:
    cache: dict[str, ScenarioBundle] = st.session_state.setdefault("preserve_scenarios", {})
    if scenario_key not in cache:
        if scenario_key == "switchgear":
            cache[scenario_key] = build_switchgear_scenario()
        else:
            cache[scenario_key] = build_two_corridor_scenario()
    return cache[scenario_key]


def _get_or_init_approval(scenario_key: str, bundle: ScenarioBundle) -> ApprovalState:
    approvals: dict[str, ApprovalState] = st.session_state.setdefault("preserve_approvals", {})
    if scenario_key not in approvals:
        report_approval = bundle.report.approval if bundle.report is not None else None
        approvals[scenario_key] = initial_approval_state(
            bundle.repair_outcome, report_approval=report_approval
        )
    return approvals[scenario_key]


def _render_spatial_view(bundle: ScenarioBundle) -> None:
    st.subheader("1. Spatial Reconstruction & Evidence-Supported Map")
    geo3d = probe_geo3d_status()
    st.caption(
        f"Geo3D Backend: `{geo3d.fallback_mode}` on `{geo3d.active_device}` — {geo3d.detail}"
    )

    view_mode = st.radio(
        "Spatial Layer",
        ["2D Metric Occupancy Map", "3D Orbit & Volume View", "Split 2D + 3D"],
        horizontal=True,
    )
    if view_mode == "2D Metric Occupancy Map":
        st.plotly_chart(
            build_occupancy_map_figure(bundle.world, operation=bundle.operation),
            use_container_width=True,
        )
    elif view_mode == "3D Orbit & Volume View":
        st.plotly_chart(build_3d_world_figure(bundle.world), use_container_width=True)
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                build_occupancy_map_figure(bundle.world, operation=bundle.operation),
                use_container_width=True,
            )
        with c2:
            st.plotly_chart(build_3d_world_figure(bundle.world), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Evidence Provenance**")
        if bundle.world.evidence:
            for ref in bundle.world.evidence:
                st.write(f"- `{ref.evidence_id}`: {ref.description} (`{ref.source_uri}`)")
        else:
            st.info("No explicit evidence references attached.")
        if bundle.world.observation_ids:
            st.write("Observations:", ", ".join(bundle.world.observation_ids))
    with col2:
        st.markdown("**Uncertainty & Planar Scope**")
        unc = bundle.world.uncertainty
        st.write("Assumptions:", list(unc.assumptions) or ["None declared"])
        st.write("Unknown regions:", list(unc.unknown_region_ids) or ["None declared"])
        if unc.empirical_error_m is not None:
            st.write(f"Empirical error: {unc.empirical_error_m:.4f} m (n={unc.sample_count})")


def _render_physical_reasoning_view(bundle: ScenarioBundle) -> None:
    st.subheader("2. Physical Reasoning — Interactive SE(2) Planner & Swept-Path")
    options: list[tuple[str, Any]] = [("Baseline Schedule Replay", bundle.baseline_result)]
    if (
        bundle.repair_outcome is not None
        and bundle.repair_outcome.plan is not None
        and bundle.repair_outcome.plan.revalidation.results
    ):
        options.append(
            ("Repaired Schedule Replay", bundle.repair_outcome.plan.revalidation.results[0])
        )

    with st.expander("Interactive Equipment & Pose Controls (Live Planner)", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            eq_len = st.slider("Equipment Length (m)", 0.3, 2.0, 0.8, 0.1)
            eq_wid = st.slider("Equipment Width (m)", 0.3, 1.5, 0.6, 0.1)
        with c2:
            sx = st.number_input("Start X (m)", value=float(bundle.operation.start.position.x_m))
            sy = st.number_input("Start Y (m)", value=float(bundle.operation.start.position.y_m))
            syaw = st.slider("Start Yaw (rad)", -3.14, 3.13, float(bundle.operation.start.yaw_rad))
        with c3:
            gx = st.number_input("Goal X (m)", value=float(bundle.operation.goal.position.x_m))
            gy = st.number_input("Goal Y (m)", value=float(bundle.operation.goal.position.y_m))
            gyaw = st.slider("Goal Yaw (rad)", -3.14, 3.13, float(bundle.operation.goal.yaw_rad))
        if st.button("Run Live SE(2) Planner & Verifier"):
            live_op, live_res = run_live_planner(
                bundle.world,
                bundle.operation,
                width_m=eq_wid,
                length_m=eq_len,
                start_x=sx,
                start_y=sy,
                start_yaw=syaw,
                goal_x=gx,
                goal_y=gy,
                goal_yaw=gyaw,
            )
            st.session_state["live_se2"] = (live_op, live_res)

    if "live_se2" in st.session_state:
        live_op, live_res = st.session_state["live_se2"]
        st.info("Showing live interactive SE(2) planner result.")
        st.plotly_chart(
            build_trajectory_sweep_figure(bundle.world, live_op, live_res),
            use_container_width=True,
        )
        st.json(summarize_reachability(live_res))
        if st.button("Clear Live Override"):
            del st.session_state["live_se2"]
        return

    labels = [label for label, _ in options]
    choice = st.radio("Inspection target", labels, horizontal=True)
    selected_result = dict(options)[choice]
    st.plotly_chart(
        build_trajectory_sweep_figure(bundle.world, bundle.operation, selected_result),
        use_container_width=True,
    )
    st.json(summarize_reachability(selected_result))
    if selected_result.verification is not None:
        st.success(selected_result.verification.explanation)
    if selected_result.obstruction is not None:
        st.error(
            f"Obstruction Certificate `{selected_result.obstruction.certificate_id}` "
            f"({selected_result.obstruction.method}): "
            f"{selected_result.obstruction.proof_summary}"
        )


def _render_future_intelligence_view(bundle: ScenarioBundle) -> None:
    st.subheader("3. Future Construction Intelligence & Signature Demonstration")
    max_t = max((e.finish_s for e in bundle.baseline.activities), default=20)
    t_s = st.slider("Timeline Replay Instant t (s)", 0, max_t, 0, 1)
    evolved, applied = simulate_world_at_time(bundle.world, bundle.baseline, t_s)
    st.write(
        f"At `t = {t_s} s` (world rev `{evolved.version}`), applied effects: "
        + (", ".join(applied) if applied else "None yet")
    )
    st.plotly_chart(
        build_occupancy_map_figure(
            evolved, operation=bundle.operation, title=f"Site State at t = {t_s} s"
        ),
        use_container_width=True,
    )

    st.markdown("### Signature Demonstration: Why Individual Checks Miss Collective Blocking")
    sig_rows = compute_signature_comparison(
        bundle.world, bundle.baseline, bundle.operation, bundle.repair_outcome
    )
    st.table(list(sig_rows))

    st.plotly_chart(
        build_blocking_cutsets_figure(bundle.cut_sets),
        use_container_width=True,
    )
    for idx, cut_set in enumerate(bundle.cut_sets, start=1):
        with st.expander(
            f"Cut-Set #{idx} (Order {len(cut_set.activity_ids)}): "
            f"{', '.join(cut_set.activity_ids)}",
            expanded=(idx == 1),
        ):
            st.write(
                f"**Obstruction:** `{cut_set.obstruction.certificate_id}` — "
                f"{cut_set.obstruction.proof_summary}"
            )
            for chk in cut_set.proper_subset_checks:
                subset_label = ", ".join(chk.applied_activity_ids) or "(baseline / empty)"
                st.write(f"- `{subset_label}` -> `{chk.result.verdict.value}`")


def _render_active_perception_view(bundle: ScenarioBundle) -> None:
    st.subheader("4. Active Perception (A2 DV-NBV Viewpoint Guidance)")
    reveal = st.checkbox("Simulate acquiring top recommended observation (clear UNKNOWN corridor)")
    nbv_world, nbv_res, views = compute_active_perception_views(
        bundle.world, bundle.operation, reveal_corridor=reveal
    )
    st.write(
        f"Reachability on inspected world: `{nbv_res.verdict.value}` (`{nbv_res.reason.value}`)"
    )
    st.plotly_chart(
        build_active_perception_figure(nbv_world, bundle.operation, views),
        use_container_width=True,
    )
    if views:
        st.markdown("**Ranked Next-Best-View Requests**")
        st.table(
            [
                {
                    "Candidate": v.candidate_id,
                    "Position (x, y)": f"({v.floor_position.x_m:.2f}, {v.floor_position.y_m:.2f})",
                    "Target (x, y)": f"({v.target_on_floor.x_m:.2f}, {v.target_on_floor.y_m:.2f})",
                    "Visibility score": round(v.visibility_score, 3),
                    "Rationale": v.rationale,
                }
                for v in views
            ]
        )
    else:
        st.success("No additional viewpoint required; reachability is already resolved.")


def _render_contextual_assistant_view(bundle: ScenarioBundle) -> None:
    st.subheader("5. Contextual Assistant (A3 Natural-Language Construction Analysis)")
    default_goal = (
        bundle.report.goal
        if bundle.report is not None
        else "Verify whether delivery preserves access before wall installation and propose repair."
    )
    goal_text = st.text_area("Construction Query", value=default_goal, height=90)
    uploaded_photo = st.file_uploader(
        "Upload Site Photograph (optional PNG/JPEG for Geo3D / VLM)",
        type=["png", "jpg", "jpeg"],
        key="contextual_site_photo",
    )
    if st.button("Evaluate Contextual Query"):
        img_bytes: bytes | None = None
        img_mime: str = "image/png"
        if uploaded_photo is not None:
            img_bytes = uploaded_photo.getvalue()
            img_mime = (
                "image/jpeg"
                if uploaded_photo.name.lower().endswith((".jpg", ".jpeg"))
                else "image/png"
            )
        report = run_contextual_query(
            goal_text,
            bundle,
            image_bytes=img_bytes,
            image_media_type="image/jpeg" if img_mime == "image/jpeg" else "image/png",
        )
        st.session_state["last_contextual_report"] = report

    active_report = st.session_state.get("last_contextual_report", bundle.report)
    if active_report is None:
        st.info("Click 'Evaluate Contextual Query' to run ContextualService.")
        return

    mode_label = (
        "Live Model Inference"
        if any(call.inference_returned for call in active_report.model_calls)
        else "Deterministic Fallback (no external model credentials)"
    )
    st.caption(f"Execution Mode: **{mode_label}** | Report Status: `{active_report.status}`")
    if active_report.explanation:
        for line in active_report.explanation:
            st.write(f"- {line}")
    if active_report.clarifications:
        st.warning("Clarifications requested: " + "; ".join(active_report.clarifications))
    with st.expander("Model Calls & Trace Telemetry", expanded=False):
        st.json(
            {
                "model_calls": [c.model_dump(mode="json") for c in active_report.model_calls],
                "trace": [t.model_dump(mode="json") for t in active_report.trace],
            }
        )


def _render_repair_and_approval_view(scenario_key: str, bundle: ScenarioBundle) -> None:
    st.subheader("6. Decision Reports, Gantt & Human Approval Gate")
    repair = bundle.repair_outcome
    plan = repair.plan if repair is not None else None
    candidate = plan.candidate if plan is not None else None

    st.plotly_chart(
        build_schedule_gantt_figure(bundle.baseline, candidate, repair_plan=plan),
        use_container_width=True,
    )

    if repair is not None:
        st.write(f"**Optimizer Status:** `{repair.status.value}` — {repair.detail}")
    if plan is not None:
        st.json(summarize_revalidation(plan.revalidation))
        st.download_button(
            "Export Decision Report (JSON)",
            data=plan.model_dump_json(indent=2),
            file_name=f"preserve-decision-{scenario_key}.json",
            mime="application/json",
        )

    approval = _get_or_init_approval(scenario_key, bundle)
    st.markdown("### Human Approval Gate (Read-Only Advisory)")
    st.info(
        f"Approval status: **{approval.status.upper()}** | "
        f"External schedule mutated: **{approval.external_schedule_mutated}**"
    )

    can_decide = repair is not None and repair.status is RepairStatus.VERIFIED_REPAIR
    reviewer = st.text_input("Reviewer ID", value=approval.reviewer or "site-engineer-1")
    note = st.text_input("Decision Note", value=approval.note or "")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        if st.button("Approve Candidate", disabled=not can_decide, type="primary"):
            st.session_state["preserve_approvals"][scenario_key] = approve_repair(
                approval, reviewer=reviewer, note=note
            )
            st.rerun()
    with col_b:
        if st.button("Request Revision", disabled=not can_decide):
            st.session_state["preserve_approvals"][scenario_key] = request_revision(
                approval, reviewer=reviewer, note=note or "Needs field review"
            )
            st.rerun()
    with col_c:
        if st.button("Reset Approval"):
            report_approval = bundle.report.approval if bundle.report is not None else None
            st.session_state["preserve_approvals"][scenario_key] = reset_approval(
                repair, report_approval=report_approval
            )
            st.rerun()


def _render_benchmarks_view() -> None:
    st.subheader("7. Scientific Results — PreserveBench-30 & Evaluation Artifacts")
    pb30 = load_preservebench30_benchmark()
    eval_res = load_evaluation_benchmark()
    gating_res = load_evidence_gating_benchmark()

    if pb30.data is not None:
        st.markdown("**PreserveBench-30 (30 Planar SE(2) Scenarios, CPU)**")
        st.plotly_chart(build_preservebench30_figure(pb30.data), use_container_width=True)
        summary = pb30.data.get("summary", {})
        if isinstance(summary, dict) and summary:
            st.table(
                [
                    {
                        "Method": m,
                        "Scenarios": v.get("evaluated_scenarios"),
                        "Verdict Accuracy": f"{v['verdict_accuracy'] * 100:.1f}%"
                        if v.get("verdict_accuracy") is not None
                        else "—",
                        "False-Feasibility": f"{v['false_feasibility_rate'] * 100:.1f}%"
                        if v.get("false_feasibility_rate") is not None
                        else "—",
                        "Cut-Set Recall": f"{v['cut_set_recall'] * 100:.1f}%"
                        if v.get("cut_set_recall") is not None
                        else "—",
                        "Repair Validity": f"{v['repair_validity_rate'] * 100:.1f}%"
                        if v.get("repair_validity_rate") is not None
                        else "—",
                        "Mean Latency (ms)": f"{v.get('mean_latency_s', 0.0) * 1000.0:.1f}",
                    }
                    for m, v in summary.items()
                ]
            )

    st.plotly_chart(
        build_benchmark_summary_figure(eval_res.data, gating_res.data),
        use_container_width=True,
    )
    st.caption(
        "Scope Disclosure: Planar SE(2) evaluation only. Overhead clearance, structural loading, "
        "and lifting dynamics remain outside model scope."
    )


def main() -> None:
    st.set_page_config(page_title="PRESERVE Engineering Command Center", layout="wide")
    caps = detect_ui_capabilities()
    st.title("PRESERVE — Construction Spatial & Schedule Command Center")
    st.caption(
        "Predictive Reachability Engine for Spatial Execution, Risk and Verified Environments "
        f"| UI Ready: {caps.ready} | Kaya AI Grand Challenge 2026 Track 02"
    )

    views: tuple[str, ...] = (
        "Overview",
        "Spatial Intelligence",
        "Future Accessibility",
        "Active Perception",
        "Schedule Repair",
        "Physical Verification",
        "Evidence & Review",
        "Scientific Results",
        "Competition scenes",
        "Engineering workspace",
    )
    if os.getenv("PRESERVE_INDUSTRIAL_REPORT"):
        views = (*views, "Industrial evidence")
    database = os.getenv("PRESERVE_INVESTIGATION_DB")
    if database:
        views = (*views, "Evidence investigations")
    view = st.sidebar.radio("Navigation", views)

    from ui.command_center import (
        render_active_perception,
        render_evidence_and_review,
        render_future_accessibility,
        render_overview,
        render_physical_verification,
        render_schedule_repair,
        render_scientific_results,
        render_spatial_intelligence,
    )

    dispatch = {
        "Overview": render_overview,
        "Spatial Intelligence": render_spatial_intelligence,
        "Future Accessibility": render_future_accessibility,
        "Active Perception": render_active_perception,
        "Schedule Repair": render_schedule_repair,
        "Physical Verification": render_physical_verification,
        "Evidence & Review": render_evidence_and_review,
        "Scientific Results": render_scientific_results,
    }
    if view in dispatch:
        dispatch[view]()
        return
    if view == "Evidence investigations" and database:
        from ui.investigation import render_investigation

        render_investigation(database)
        return
    if view == "Industrial evidence":
        from ui.industrial import render_industrial

        render_industrial()
        return
    if view == "Competition scenes":
        render_competition()
        return

    with st.sidebar:
        st.header("Project Workspace")
        mode = st.radio(
            "Execution Mode",
            ["Live Backend Computation", "Offline Artifact Demonstration"],
        )
        scenario_label = st.selectbox(
            "Active Project",
            options=["Switchgear Collective Blocking", "Two-Corridor Network"],
            index=0,
        )
        scenario_key = (
            "switchgear" if scenario_label == "Switchgear Collective Blocking" else "two_corridor"
        )
        bundle = _get_or_init_scenario(scenario_key)
        st.markdown(f"**Mode:** `{mode}`")
        st.markdown(f"**World:** `{bundle.world.world_id}` (rev `{bundle.world.version}`)")
        st.markdown(f"**Schedule:** `{bundle.baseline.schedule_id}`")
        st.info(bundle.description)

        uploaded_sched = st.file_uploader("Inspect Schedule JSON (optional)", type=["json"])
        if uploaded_sched is not None:
            try:
                parsed = json.loads(uploaded_sched.getvalue().decode("utf-8"))
                st.success(f"Loaded JSON keys: {list(parsed.keys())[:6]}")
            except Exception as exc:
                st.error(f"Invalid JSON: {exc}")

    tab_spatial, tab_plan, tab_future, tab_nbv, tab_ai, tab_report, tab_bench = st.tabs(
        [
            "1. Spatial Reconstruction",
            "2. Physical Reasoning",
            "3. Future Intelligence",
            "4. Active Perception",
            "5. Contextual AI",
            "6. Decision & Approval",
            "7. Scientific Results",
        ]
    )
    with tab_spatial:
        _render_spatial_view(bundle)
    with tab_plan:
        _render_physical_reasoning_view(bundle)
    with tab_future:
        _render_future_intelligence_view(bundle)
    with tab_nbv:
        _render_active_perception_view(bundle)
    with tab_ai:
        _render_contextual_assistant_view(bundle)
    with tab_report:
        _render_repair_and_approval_view(scenario_key, bundle)
    with tab_bench:
        _render_benchmarks_view()


if __name__ == "__main__":
    main()
