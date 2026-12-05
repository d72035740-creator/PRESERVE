"""PRESERVE Interactive Engineering Application (`streamlit run ui/app.py`)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from preserve.interfaces import RepairStatus
from preserve.ui.figures import (
    build_benchmark_summary_figure,
    build_blocking_cutsets_figure,
    build_occupancy_map_figure,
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
    detect_ui_capabilities,
    initial_approval_state,
    load_evaluation_benchmark,
    load_evidence_gating_benchmark,
    request_revision,
    reset_approval,
)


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


def _render_occupancy_view(bundle: ScenarioBundle) -> None:
    st.subheader("1. Site & Metric Occupancy Map")
    st.plotly_chart(
        build_occupancy_map_figure(bundle.world, operation=bundle.operation),
        use_container_width=True,
    )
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
        st.markdown("**Uncertainty & Scope**")
        unc = bundle.world.uncertainty
        st.write("Assumptions:", list(unc.assumptions) or ["None declared"])
        st.write("Unknown regions:", list(unc.unknown_region_ids) or ["None declared"])
        if unc.empirical_error_m is not None:
            st.write(f"Empirical error: {unc.empirical_error_m:.4f} m (n={unc.sample_count})")


def _render_trajectory_view(bundle: ScenarioBundle) -> None:
    st.subheader("2. SE(2) Trajectory & Swept-Path Audit")
    options: list[tuple[str, Any]] = [("Baseline Schedule Replay", bundle.baseline_result)]
    if (
        bundle.repair_outcome is not None
        and bundle.repair_outcome.plan is not None
        and bundle.repair_outcome.plan.revalidation.results
    ):
        options.append(
            ("Repaired Schedule Replay", bundle.repair_outcome.plan.revalidation.results[0])
        )

    labels = [label for label, _ in options]
    choice = st.radio("Inspection target", labels, horizontal=True)
    selected_result = dict(options)[choice]

    st.plotly_chart(
        build_trajectory_sweep_figure(bundle.world, bundle.operation, selected_result),
        use_container_width=True,
    )
    summary = summarize_reachability(selected_result)
    st.json(summary)
    if selected_result.verification is not None:
        st.success(selected_result.verification.explanation)
    if selected_result.obstruction is not None:
        st.error(
            f"Obstruction Certificate `{selected_result.obstruction.certificate_id}` "
            f"({selected_result.obstruction.method}): "
            f"{selected_result.obstruction.proof_summary}"
        )


def _render_access_debt_view(bundle: ScenarioBundle) -> None:
    st.subheader("3. Access Debt & Minimal Blocking Cut-Sets")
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
            st.markdown("**Proper Subset Feasibility Witnesses:**")
            for chk in cut_set.proper_subset_checks:
                subset_label = ", ".join(chk.applied_activity_ids) or "(baseline / empty)"
                st.write(f"- `{subset_label}` -> `{chk.result.verdict.value}`")


def _render_repair_and_approval_view(scenario_key: str, bundle: ScenarioBundle) -> None:
    st.subheader("4. Schedule Repair, Before/After Gantt & Human Approval")
    repair = bundle.repair_outcome
    plan = repair.plan if repair is not None else None
    candidate = plan.candidate if plan is not None else None

    st.plotly_chart(
        build_schedule_gantt_figure(bundle.baseline, candidate, repair_plan=plan),
        use_container_width=True,
    )

    reval_summary = summarize_revalidation(plan.revalidation if plan is not None else None, repair)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Repair & Independent Revalidation**")
        if repair is None:
            st.info("No repair outcome computed for this scenario.")
        elif repair.status is RepairStatus.VERIFIED_REPAIR and plan is not None:
            st.success(
                f"Status: `{repair.status.value}` | Verifier: `{plan.revalidation.verifier_id}`"
            )
            if plan.mitigations:
                st.write(
                    "Mitigations:",
                    [f"{m.mitigation_id}: {m.description}" for m in plan.mitigations],
                )
        else:
            st.warning(f"Status: `{repair.status.value}` — {repair.detail}")
        st.json(reval_summary)

    with col2:
        st.markdown("**Human Approval Gate (Read-Only / Session-Local)**")
        approval = _get_or_init_approval(scenario_key, bundle)
        st.write(f"Current Status: **`{approval.status}`**")
        if approval.candidate_schedule_id:
            st.write(f"Candidate Schedule: `{approval.candidate_schedule_id}`")
        st.caption(
            f"External schedule mutated: `{approval.external_schedule_mutated}` "
            "(explicit human approval is required before any external write)."
        )

        reviewer = st.text_input("Reviewer", value=approval.reviewer or "engineer")
        note = st.text_input("Decision note", value=approval.note or "")

        approvals_map: dict[str, ApprovalState] = st.session_state["preserve_approvals"]
        btn_col1, btn_col2, btn_col3 = st.columns(3)
        disabled = approval.status == "not_requested"
        if btn_col1.button("Approve", disabled=disabled, type="primary"):
            approvals_map[scenario_key] = approve_repair(approval, reviewer=reviewer, note=note)
            st.rerun()
        if btn_col2.button("Request Revision", disabled=disabled):
            approvals_map[scenario_key] = request_revision(approval, reviewer=reviewer, note=note)
            st.rerun()
        if btn_col3.button("Reset", disabled=disabled):
            approvals_map[scenario_key] = reset_approval(approval)
            st.rerun()


def _render_benchmark_view(bundle: ScenarioBundle) -> None:
    st.subheader("5. Benchmark & Contextual Report Explorer")
    eval_res = load_evaluation_benchmark()
    gating_res = load_evidence_gating_benchmark()

    if not eval_res.loaded:
        st.warning(eval_res.error or "Evaluation benchmark not loaded.")
    if not gating_res.loaded:
        st.warning(gating_res.error or "Evidence gating benchmark not loaded.")

    st.plotly_chart(
        build_benchmark_summary_figure(eval_res.data, gating_res.data),
        use_container_width=True,
    )

    tab_eval, tab_gating, tab_ctx = st.tabs(
        ["PreserveBench Evaluation", "Evidence Gating", "Contextual Report"]
    )
    with tab_eval:
        if eval_res.data is not None:
            st.json(
                {
                    "manifest": eval_res.data.get("manifest"),
                    "synthetic": eval_res.data.get("synthetic"),
                    "vlm": eval_res.data.get("vlm"),
                    "runtime_s": eval_res.data.get("runtime_s"),
                }
            )
    with tab_gating:
        if gating_res.data is not None:
            st.json(
                {
                    "protocol": gating_res.data.get("protocol"),
                    "historical_baseline": gating_res.data.get("historical_baseline"),
                    "runtime_s": gating_res.data.get("runtime_s"),
                    "scene_count": len(gating_res.data.get("scenes", [])),
                }
            )
    with tab_ctx:
        if bundle.report is not None:
            st.json(bundle.report.model_dump(mode="json"))
        else:
            st.info(
                "Select the 'Contextual Switchgear Delivery' scenario in the sidebar "
                "to inspect a full `ContextualService` Report."
            )


def main() -> None:
    """Run the Streamlit engineering application."""
    st.set_page_config(page_title="PRESERVE Engineering Console", layout="wide")
    caps = detect_ui_capabilities()
    if not caps.ready:
        st.error(
            "Optional UI dependencies (`streamlit`, `plotly`) are required. "
            "Install with `pip install -e '.[ui]'`."
        )
        return

    st.title("PRESERVE — Physical Access Debt & Schedule Repair Console")
    with st.sidebar:
        st.header("Scenario")
        scenario_label = st.selectbox(
            "Select Scenario",
            ["Two-Corridor Integration (Synthetic)", "Contextual Switchgear Delivery (Synthetic)"],
        )
        scenario_key = "switchgear" if "Switchgear" in scenario_label else "two_corridor"
        bundle = _get_or_init_scenario(scenario_key)
        st.caption(bundle.description)

    tabs = st.tabs(
        [
            "1. Occupancy Map",
            "2. SE(2) Trajectory Audit",
            "3. Blocking Cut-Sets",
            "4. Schedule Repair & Approval",
            "5. Benchmarks & Report",
        ]
    )
    with tabs[0]:
        _render_occupancy_view(bundle)
    with tabs[1]:
        _render_trajectory_view(bundle)
    with tabs[2]:
        _render_access_debt_view(bundle)
    with tabs[3]:
        _render_repair_and_approval_view(scenario_key, bundle)
    with tabs[4]:
        _render_benchmark_view(bundle)


if __name__ == "__main__":
    main()
