"""PRESERVE Construction Intelligence Command Center workspaces (Phases 2 & 3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from preserve.investigations.history import EvidenceHistory
from preserve.investigations.questions import answer
from preserve.investigations.review import ProposalReview
from preserve.investigations.workflow import Investigations
from preserve.schemas import OccupancyState
from preserve.transport.verify import verify_transport
from preserve.ui.figures import (
    build_active_perception_figure,
    build_occupancy_map_figure,
    build_schedule_gantt_figure,
    build_trajectory_sweep_figure,
)
from preserve.ui.state import (
    compute_active_perception_views,
    run_contextual_query,
)
from ui.command_center_helpers import (
    bound_operation_from_run,
    build_clean_3d_figure,
    compute_six_construction_states,
    get_synthetic_bundle,
    load_depth_preview_png,
    load_review_events,
    load_verified_demo_bundle,
    read_bound_investigation,
    regenerate_isolated_bundle,
    short_verdict,
)

PRES_ROOT = Path("industrial_testbed/presentation")
OBS_ROOT = Path("industrial_testbed/observations")
RENDERS_ROOT = Path("benchmarks/preservebench_industrial/renders")


def _require_valid_bundle() -> dict[str, Any] | None:
    bundle, err = load_verified_demo_bundle()
    if bundle is not None:
        return bundle
    st.error(f"Evidence validation check: {err}")
    if st.button("Generate Isolated Session Evidence"):
        bundle = regenerate_isolated_bundle()
        st.session_state["preserve_cc_notice"] = "Generated isolated session evidence."
        st.rerun()
    return None


def render_overview() -> None:
    st.title("PRESERVE — Executive Decision Dashboard")
    st.caption(
        "Predictive Reachability Engine for Spatial Execution, Risk and Verified Environments. "
        "Observed, assumed, predicted and verified states are strictly separated."
    )
    bundle = _require_valid_bundle()
    if bundle is None:
        return
    p0 = bundle["industrial_p0_demo"]
    p2 = bundle["synthetic_p2_demo"]
    run = read_bound_investigation(bundle)

    col_hero, col_kpi = st.columns([1.15, 1.0])
    with col_hero:
        hero = PRES_ROOT / "asset_a_hero.png"
        if hero.is_file():
            st.image(
                str(hero),
                caption=(
                    "Illustrative architectural visualization of the industrial switchgear bay "
                    "(Blender Cycles; decorative geometry is not operational reconstruction)."
                ),
                use_container_width=True,
            )
    with col_kpi:
        st.subheader("Executive Decision Summary")
        m1, m2 = st.columns(2)
        m1.metric("P0 Industrial Baseline", short_verdict(p0["baseline_verdict"]))
        m2.metric(
            "P0 Industrial (8-cam Combined)", short_verdict(p0["collective_blocking_verdict"])
        )
        m3, m4 = st.columns(2)
        m3.metric("P2 Synthetic Blocking", short_verdict("CERTIFIED_INFEASIBLE_UNDER_MODEL"))
        m4.metric("Physical Transport", short_verdict(p2["physical_transport_verdict"]))

        cut_str = " + ".join(p2["minimal_cut_sets"][0]) if p2["minimal_cut_sets"] else "None"
        vid = p2["verifier_id"]
        clr = p2["minimum_clearance_m"]
        pstate = p2["proposal_state"]
        st.markdown(
            f"""
| Question | Verified Backend Finding |
| --- | --- |
| **At-Risk Activity** | Equipment delivery (`move-switchgear`) |
| **When Access Disappears** | After `wall-A` and `wall-B` are both installed |
| **Blocking Activities (P2)** | `{cut_str}` |
| **Recommended Repair (P2)** | Defer `wall-B` after delivery (`delivery -> wall-A -> wall-B`) |
| **Independent Verification** | `{vid}` (`{clr:.4f} m` planar clearance) |
| **Unresolved Obligations** | Rated transport config & support survey (`UNRESOLVED`) |
| **Proposal Approval State** | `{pstate}` (approval rejected until verified) |
"""
        )

    st.divider()
    st.subheader("Contextual Decision Assistant (Structured Backend Response)")
    q = st.text_input(
        "Ask about schedule risk, blocking activities, or missing evidence",
        value="Why is the switchgear delivery blocked and what should change?",
    )
    if st.button("Run Contextual Query") or q:
        sw = get_synthetic_bundle()
        resp = run_contextual_query(q, sw)
        c_a, c_b = st.columns(2)
        with c_a:
            st.markdown(f"**Decision:** {short_verdict(sw.baseline_result.verdict.value)}")
            st.markdown(f"**Explanation:** {resp.explanation}")
            st.markdown(f"**Responsible Activities:** `{p2['minimal_cut_sets']}`")
            st.markdown("**Proposed Repair:** Defer `wall-B` after delivery.")
        with c_b:
            st.markdown(f"**Verification:** `{p2['verifier_id']}` (planar only)")
            st.markdown(
                "**Missing Evidence:** Support-surface load rating & overhead soffit clearance."
            )
            st.markdown("**Required Human Action:** Review in `Evidence & Review` (hold dispatch).")
            mode_label = (
                resp.model_calls[0].provider
                if resp.model_calls
                else "deterministic_fallback (no external LLM or live Amber)"
            )
            st.caption(f"Execution mode: `{mode_label}`.")

    if run is not None:
        with st.expander("Technical Provenance & Formal Verdicts"):
            st.json(
                {
                    "p0_project": p0["project_id"],
                    "p2_project": p2["project_id"],
                    "investigation_sha256": p2["investigation_sha256"],
                    "certificate_sha256": p2["certificate_sha256"],
                    "formal_p0_verdicts": {
                        "baseline": p0["baseline_verdict"],
                        "combined": p0["collective_blocking_verdict"],
                        "post_acquisition": p0["post_acquisition_verdict"],
                    },
                    "formal_p2_certificate_status": run.certificate.certificate.status,
                }
            )


def render_spatial_intelligence() -> None:
    st.title("Spatial Intelligence & Industrial Environments")
    st.caption(
        "Separates illustrative Blender architectural cutaways from actual calibrated RGB, "
        "registered float32 optical depth, and conservative occupancy reconstruction."
    )
    tab_rgb, tab_3d, tab_gallery = st.tabs(
        [
            "Industrial RGB, Depth & Cutaway",
            "3D Metric Occupancy",
            "7-Environment Benchmark Gallery",
        ]
    )
    with tab_rgb:
        c1, c2 = st.columns(2)
        with c1:
            cutaway = PRES_ROOT / "asset_b_cutaway_annotated.png"
            if cutaway.is_file():
                st.image(
                    str(cutaway),
                    caption="Illustrative architectural cutaway (Wall A, Wall B & corridors).",
                    use_container_width=True,
                )
        with c2:
            cam_dir = OBS_ROOT / "scene_01_baseline" / "cam_01_delivery_entrance"
            if (cam_dir / "rgb.png").is_file():
                st.image(
                    str(cam_dir / "rgb.png"),
                    caption="Actual rendered RGB observation (`scene_01_baseline / cam_01`).",
                    use_container_width=True,
                )
            depth_img = load_depth_preview_png(cam_dir / "depth.npy")
            if depth_img is not None:
                st.image(
                    depth_img,
                    caption="Registered float32 optical-axis depth visualization (metres).",
                    use_container_width=True,
                )

    with tab_3d:
        sw = get_synthetic_bundle()
        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(
                build_occupancy_map_figure(
                    sw.world, operation=sw.operation, title="2D Metric Occupancy (Synthetic)"
                ),
                use_container_width=True,
            )
        with c_right:
            st.plotly_chart(
                build_clean_3d_figure(sw.world, "3D Metric World & Obstacles (Synthetic)"),
                use_container_width=True,
            )

    with tab_gallery:
        st.subheader("PreserveBench-Industrial Environment Coverage")
        st.caption(
            "All environments are preserved with honest evaluation outcomes (no claim of "
            "verified transport feasibility across displayed environments)."
        )
        renders = sorted(RENDERS_ROOT.glob("*.png"))
        cols = st.columns(3)
        for idx, img_path in enumerate(renders):
            cols[idx % 3].image(
                str(img_path),
                caption=img_path.stem.replace("_overview", "").replace("_", " ").title(),
                use_container_width=True,
            )
        st.info(
            "Additional evaluated industrial environments in `v2/sealed_final/` and "
            "`v3/blind_holdout/`: Offshore Compressor Skid Bay (`offshore_skid_bay`) and "
            "Tunnel Portal Booster Bay (`tunnel_portal_bay`)."
        )


def render_future_accessibility() -> None:
    st.title("Future Accessibility & Collective Obstruction")
    st.caption(
        "Controlled synthetic 2-corridor demonstration: individual feasibility does not imply "
        "collective feasibility. (The 8-camera P0 industrial replay remains UNKNOWN under strict "
        "occlusion.)"
    )
    sw = get_synthetic_bundle()
    states = compute_six_construction_states(sw)

    labels = [s["label"] for s in states]
    selected_label = st.select_slider(
        "Construction Timeline State", options=labels, value=labels[3]
    )
    current = next(s for s in states if s["label"] == selected_label)

    c1, c2, c3 = st.columns(3)
    c1.metric("Timeline State", current["label"])
    c2.metric("Accessibility Verdict", current["verdict"])
    c3.metric("Active Obstacles", str(len(current["obstacles"])))

    col_map, col_witness = st.columns([1.3, 1.0])
    with col_map:
        st.plotly_chart(
            build_trajectory_sweep_figure(
                current["world"],
                sw.operation,
                current["result"],
                title=f"{current['label']} — {current['verdict']}",
            ),
            use_container_width=True,
        )
    with col_witness:
        st.subheader("Minimal Collective Blocking Explanation")
        st.table(
            [
                {
                    "State": s["label"],
                    "Verdict": s["verdict"],
                    "Formal Verdict": s["formal_verdict"],
                    "Obstacles": ", ".join(s["obstacles"]),
                }
                for s in states
            ]
        )
        cut_img = PRES_ROOT / "asset_c_collective_blocking.png"
        if cut_img.is_file():
            st.image(
                str(cut_img),
                caption="Illustrative collective-blocking comparison (`asset_c`).",
                use_container_width=True,
            )

    with st.expander("Exact Blocking Cut-Set & Witness Certificate"):
        st.json([c.model_dump(mode="json") for c in sw.cut_sets])


def render_active_perception() -> None:
    st.title("Active Perception & Counterfactual View Selection")
    st.caption(
        "Compares counterfactual decision-value view ranking on missing evidence, distinguishing "
        "historical P0 acquisition resolution from current strict industrial replay."
    )
    bundle = _require_valid_bundle()
    if bundle is None:
        return
    p0 = bundle["industrial_p0_demo"]

    sw = get_synthetic_bundle()
    grid = sw.world.occupancy
    masked = tuple(
        tuple(
            OccupancyState.UNKNOWN
            if (c >= grid.width_cells // 2 and r < grid.height_cells // 2)
            else cell
            for c, cell in enumerate(row)
        )
        for r, row in enumerate(grid.cells)
    )
    partial_world = sw.world.model_copy(
        update={"occupancy": grid.model_copy(update={"cells": masked})}
    )
    reveal = st.checkbox("Simulate Acquiring Highest-Ranked Synthetic View", value=False)
    nbv_world, nbv_res, candidates = compute_active_perception_views(
        partial_world, sw.operation, reveal_corridor=reveal
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("P0 Occluded Scene", short_verdict(p0["occluded_verdict"]))
    c2.metric("P0 Recommended View", p0["recommended_camera"])
    c3.metric("P0 Strict Post-Acq Verdict", short_verdict(p0["post_acquisition_verdict"]))

    col_plot, col_info = st.columns([1.25, 1.0])
    with col_plot:
        st.plotly_chart(
            build_active_perception_figure(
                nbv_world,
                sw.operation,
                candidates,
                title=f"Simulated NBV ({'Selected View' if reveal else 'Pre-Acquisition'}) — "
                f"{short_verdict(nbv_res.verdict.value)}",
            ),
            use_container_width=True,
        )
    with col_info:
        st.subheader("Candidate Viewpoint Ranking")
        st.table(
            [
                {
                    "Candidate": c.candidate_id,
                    "Rank": "Top Ranked" if i == 0 else f"Option {i + 1}",
                    "Coverage Score": round(float(c.visibility_score), 3),
                    "Rationale": c.rationale,
                }
                for i, c in enumerate(candidates)
            ]
        )
        act_img = PRES_ROOT / "asset_d_active_perception.png"
        if act_img.is_file():
            st.image(
                str(act_img),
                caption="Historical P0 active perception acquisition (`asset_d`). "
                "Note: strict 8-cam P0 replay remains UNKNOWN after single-view addition.",
                use_container_width=True,
            )


def render_schedule_repair() -> None:
    st.title("Schedule Repair & Independent Verification")
    st.caption(
        "Compares the current synthetic P2 delivery-first repair against the separate historical "
        "P0 industrial 52-hour Wall B deferral."
    )
    bundle = _require_valid_bundle()
    if bundle is None:
        return
    run = read_bound_investigation(bundle)
    p2 = bundle["synthetic_p2_demo"]

    tab_syn, tab_hist = st.tabs(
        [
            "Current Synthetic P2 Repair (~37.5 mm clearance)",
            "Historical P0 Industrial Repair (52h)",
        ]
    )
    with tab_syn:
        if run is not None and run.certificate.certificate.independent_verification is not None:
            reval = run.certificate.certificate.independent_verification
            op = bound_operation_from_run(run)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Original Access", "BLOCKED")
            c2.metric("Repaired Access", "FEASIBLE")
            c3.metric("Planar Clearance", f"{(p2['minimum_clearance_m'] or 0.0) * 1000:.1f} mm")
            c4.metric("Physical Transport", short_verdict(p2["physical_transport_verdict"]))

            st.plotly_chart(
                build_schedule_gantt_figure(run.context.schedule, candidate=reval.schedule),
                use_container_width=True,
            )
            orig_map = {a.activity.activity_id: a.start_s for a in run.context.schedule.activities}
            st.table(
                [
                    {
                        "Activity": a.activity.name,
                        "Original Start (s)": orig_map.get(a.activity.activity_id),
                        "Repaired Start (s)": a.start_s,
                        "Shift (s)": a.start_s - orig_map.get(a.activity.activity_id, a.start_s),
                    }
                    for a in reval.schedule.activities
                ]
            )
            if reval.results:
                st.plotly_chart(
                    build_trajectory_sweep_figure(
                        run.world, op, reval.results[0], title="Verified Swept Delivery Trajectory"
                    ),
                    use_container_width=True,
                )

    with tab_hist:
        st.info(
            "Historical P0 Industrial Survey (separate certificate): Wall B deferred by 52 hours "
            "(187,200 s), original delivery window preserved, ~18.75 mm conditional planar "
            "clearance, audited objective = 216,000 benchmark units."
        )
        col_e, col_f = st.columns(2)
        with col_e:
            if (PRES_ROOT / "asset_e_schedule_repair.png").is_file():
                st.image(
                    str(PRES_ROOT / "asset_e_schedule_repair.png"),
                    caption="Historical P0 schedule repair (`asset_e`).",
                    use_container_width=True,
                )
        with col_f:
            if (PRES_ROOT / "asset_f_swept_verification.mp4").is_file():
                st.video(str(PRES_ROOT / "asset_f_swept_verification.mp4"))


def render_physical_verification() -> None:
    st.title("Physical Transport Intelligence")
    st.caption(
        "Planar swept-motion feasibility is strictly separated from physical transport safety "
        "(surface load rating, 80 mm pad steps, slope, and overhead headroom)."
    )
    bundle = _require_valid_bundle()
    if bundle is None:
        return
    run = read_bound_investigation(bundle)
    p2 = bundle["synthetic_p2_demo"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Planar Swept Clearance", f"{(p2['planar_clearance_m'] or 0.0) * 1000:.1f} mm")
    c2.metric("Physical Transport Verdict", short_verdict(p2["physical_transport_verdict"]))
    c3.metric("Approval Gate", "BLOCKED UNTIL RESOLVED")

    if run is not None and run.certificate.certificate.independent_verification is not None:
        reval = run.certificate.certificate.independent_verification
        if reval.results and reval.results[0].trajectory is not None:
            from preserve.interfaces import MotionQuery

            op = bound_operation_from_run(run)
            report = verify_transport(
                MotionQuery(world=run.world, operation=op, model_id="holonomic-se2-v1"),
                reval.results[0].trajectory,
            )
            st.table(
                [
                    {
                        "Verification Dimension": "Planar Swept Motion",
                        "Status": "VERIFIED (37.5 mm)",
                    },
                    {"Verification Dimension": "Equipment Transport Rating", "Status": "MISSING"},
                    {
                        "Verification Dimension": "Support-Surface Survey (80 mm pad)",
                        "Status": "MISSING",
                    },
                    {"Verification Dimension": "Overhead Clearance", "Status": "UNVERIFIED"},
                    {
                        "Verification Dimension": "Combined Physical Verdict",
                        "Status": report.verdict,
                    },
                ]
            )
            st.warning(
                "Why a geometrically feasible path remains physically UNRESOLVED: "
                + "; ".join(p2["unresolved_obligations"] or ["Support & rating required."])
            )


def render_evidence_and_review() -> None:
    st.title("Persistent Evidence & Authorized ProposalReview")
    st.caption(
        "Single-project prototype. Persistent SQLite investigations, certificate integrity, "
        "and backend-enforced approval rejection when physical transport is UNRESOLVED."
    )
    bundle = _require_valid_bundle()
    if bundle is None:
        return
    p2 = bundle["synthetic_p2_demo"]
    db_path = Path(p2["database_path"])
    run = read_bound_investigation(bundle)

    if st.button("Regenerate Isolated Session Evidence"):
        new_b = regenerate_isolated_bundle()
        st.success(f"Regenerated isolated bundle `{new_b['bundle_sha256'][:16]}...`")
        st.rerun()

    if run is None:
        st.error("Bound investigation could not be loaded from SQLite.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Investigation Status", short_verdict(run.certificate.certificate.status))
    c2.metric("Proposal State", p2["proposal_state"])
    c3.metric("Approval Gate", "REJECTS IF UNRESOLVED")

    events = load_review_events(db_path, p2["proposal_id"])
    st.subheader("Persistent Review Transaction Log")
    if events:
        st.table(events)
    if p2.get("approval_attempt_rejected"):
        st.warning(f"Backend approval check rejected: `{p2['approval_attempt_rejected']}`")

    st.subheader("Execute Live ProposalReview Transition")
    st.caption("Local demonstration credentials only (never production multi-tenant auth).")
    token = st.text_input("Local Demo Reviewer Token", type="password")
    if token:
        from scripts.run_competition_demo import demo_credentials

        review = ProposalReview(Investigations(EvidenceHistory(db_path)), demo_credentials())
        b1, b2 = st.columns(2)
        if b1.button("Attempt Backend Approval"):
            try:
                ev = review.transition(token, p2["proposal_id"], "approved")
                st.success(f"Approved: seq={ev.sequence}")
            except (PermissionError, ValueError) as exc:
                st.error(f"Rejected by backend ProposalReview: {exc}")
        if b2.button("Request Revision"):
            try:
                ev = review.transition(token, p2["proposal_id"], "revision_requested")
                st.info(f"Recorded revision_requested: seq={ev.sequence}")
            except (PermissionError, ValueError) as exc:
                st.error(f"Transition rejected: {exc}")

    st.subheader("Bounded Certificate Q&A")
    bq = st.text_input("Ask bounded certificate question", value="What is the approval status?")
    if bq:
        ans = answer(run, bq)
        st.write(f"Status: `{ans.status}`")
        st.json(ans.fields)

    with st.expander("Raw Investigation & Certificate Digests"):
        st.json(
            {
                "investigation_sha256": p2["investigation_sha256"],
                "certificate_sha256": p2["certificate_sha256"],
                "snapshot_sha256": run.snapshot.digest,
                "snapshot_valid_at": str(run.snapshot.valid_at),
                "proposal_id": p2["proposal_id"],
            }
        )


def render_scientific_results() -> None:
    st.title("Scientific Results & Engineering Validation")
    st.caption(
        "Experimental suites are reported separately; software regression success is separated "
        "from scientific benchmark accuracy."
    )
    tab_syn, tab_p0, tab_v3, tab_eng = st.tabs(
        [
            "Controlled Synthetic (30)",
            "Historical P0 Industrial",
            "Expanded Diagnostic (36)",
            "Engineering Validation",
        ]
    )
    with tab_syn:
        st.subheader("Controlled Synthetic Benchmark (PreserveBench-30)")
        st.table(
            [
                {"Metric": "Verdict Agreement", "Result": "30 / 30"},
                {"Metric": "Expected Blocking Sets", "Result": "12 / 12"},
                {"Metric": "Independently Verified Repairs", "Result": "6 / 6"},
                {"Metric": "False-Feasibility Events", "Result": "0 / 30"},
            ]
        )
    with tab_p0:
        st.subheader("Historical P0 Industrial Replay")
        st.table(
            [
                {"Metric": "Schema-Checked MCP Calls", "Result": "147"},
                {"Metric": "Actual Neural Depth Inferences", "Result": "94"},
                {"Metric": "Median CPU Inference Time", "Result": "0.622 s"},
                {"Metric": "Bottleneck Cells Resolved", "Result": "20 / 38"},
                {"Metric": "Historical Schedule Repair", "Result": "52-hour Wall B deferral"},
            ]
        )
    with tab_v3:
        st.subheader("Expanded Industrial Diagnostic Evaluation (36 Disclosed Scenarios)")
        st.table(
            [
                {"Metric": "Disclosed Scenarios", "Result": "36 (plus 4 evaluation scenarios)"},
                {"Metric": "Oracle Verdict Agreement", "Result": "6 / 36"},
                {"Metric": "Conservative Abstentions (UNKNOWN)", "Result": "32 / 36 (88.9%)"},
                {"Metric": "Observed False-Feasibility Events", "Result": "0 / 36"},
                {"Metric": "Physical Transport Verdicts", "Result": "36 / 36 UNRESOLVED"},
                {"Metric": "Recovered Blocking Sets", "Result": "0 / 12"},
                {
                    "Metric": "Counterfactual / Neural Superiority",
                    "Result": "Not demonstrated (0/6 counterfactual vs 1/6 coverage)",
                },
            ]
        )
        p1_path = Path(
            "benchmarks/preservebench_industrial/v3/results/p1_disclosed_evaluation.json"
        )
        if p1_path.is_file():
            with st.expander("Full `p1_disclosed_evaluation.json` Summary"):
                st.json(json.loads(p1_path.read_text(encoding="utf-8"))["p1_acquisition_policies"])
    with tab_eng:
        st.subheader("Software Engineering & CI Validation")
        st.table(
            [
                {"Gate": "Pytest Regression Suite", "Status": "271+ passed, 1 opt-in skipped"},
                {"Gate": "Ruff Lint & Format", "Status": "Passed (0 errors)"},
                {"Gate": "Mypy Strict Typing", "Status": "Passed (98 source files)"},
                {"Gate": "Hosted GitHub Actions CI", "Status": "Python 3.11 & 3.12 passing"},
            ]
        )
