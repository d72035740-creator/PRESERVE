"""90-Second Judge Demonstration view with separated P0 Industrial and P2 Synthetic tracks."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import streamlit as st

from preserve.investigations.history import EvidenceHistory
from preserve.investigations.review import ProposalReview
from preserve.investigations.workflow import Investigations
from preserve.project.context import resolve_context
from preserve.ui.figures import (
    build_occupancy_map_figure,
    build_schedule_gantt_figure,
    build_trajectory_sweep_figure,
)


def _load_demo_bundle() -> dict[str, Any]:
    path = Path(
        os.getenv("PRESERVE_DEMO_BUNDLE", "submission/evidence/competition_demo_bundle.json")
    )
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    from scripts.run_competition_demo import run_demo

    return run_demo()


def _load_review_events(db_path: Path, proposal_id: str) -> list[dict[str, Any]]:
    if not db_path.is_file():
        return []
    with sqlite3.connect(db_path) as db:
        rows = db.execute(
            "SELECT sequence, actor, state, recorded_at FROM review_events "
            "WHERE proposal_id=? ORDER BY sequence ASC",
            (proposal_id,),
        ).fetchall()
    return [{"sequence": r[0], "actor": r[1], "state": r[2], "recorded_at": r[3]} for r in rows]


def render_judge_demo() -> None:
    st.header("PRESERVE — Judge Demonstration (Separated P0 & P2 Tracks)")
    st.caption(
        "Single-project prototype. P0 industrial observations and P2 synthetic switchgear "
        "investigations are executed and displayed with strictly separated provenance."
    )

    if st.button("Re-run Live Separated P0 + P2 Backend"):
        from scripts.run_competition_demo import run_demo

        st.session_state["judge_demo_bundle"] = run_demo()

    demo = st.session_state.setdefault("judge_demo_bundle", _load_demo_bundle())
    st.code(f"Evidence Bundle SHA-256: {demo['bundle_sha256']}", language="text")

    tab_p0, tab_p2 = st.tabs(
        [
            "1. P0 Industrial Observation Replay",
            "2. P2 Synthetic Switchgear Investigation & ProposalReview",
        ]
    )

    with tab_p0:
        p0 = demo["industrial_p0_demo"]
        st.subheader(f"Project `{p0['project_id']}` — {p0['evidence_origin']}")
        st.caption(f"Planar mode: {p0['planar_mode']}. Synthetic geometry is not mixed.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baseline (scene_01)", p0["baseline_verdict"])
        c2.metric("Combined (scene_04, 8-cam)", p0["collective_blocking_verdict"])
        c3.metric("Post-Acq (cam_05)", p0["post_acquisition_verdict"])
        c4.metric("Physical Transport", p0["physical_transport_verdict"])
        st.json(p0, expanded=True)

    with tab_p2:
        p2 = demo["synthetic_p2_demo"]
        st.subheader(f"Project `{p2['project_id']}` — {p2['evidence_origin']}")
        st.caption("Synthetic 2-corridor switchgear model (not observed site sensor geometry).")

        db_path = Path(p2["database_path"])
        if db_path.is_file():
            run = Investigations(EvidenceHistory(db_path)).read(p2["investigation_sha256"])
            cert = run.certificate.certificate
            reval = cert.independent_verification
            op = resolve_context(run.context).operations[0]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Certificate Status", cert.status)
            m2.metric("Minimal Cut-Sets", str(p2["minimal_cut_sets"]))
            m3.metric("Physical Transport", p2["physical_transport_verdict"])
            m4.metric("Proposal State", p2["proposal_state"])

            col_l, col_r = st.columns(2)
            with col_l:
                st.subheader("Synthetic World & Investigation-Bound Trajectory")
                if reval is not None and reval.results:
                    st.plotly_chart(
                        build_trajectory_sweep_figure(run.world, op, reval.results[0]),
                        use_container_width=True,
                    )
                else:
                    st.plotly_chart(
                        build_occupancy_map_figure(run.world, operation=op),
                        use_container_width=True,
                    )
            with col_r:
                st.subheader("Investigation-Bound Original vs. Repaired Schedule")
                st.plotly_chart(
                    build_schedule_gantt_figure(
                        run.context.schedule,
                        repaired=reval.schedule if reval is not None else run.context.schedule,
                    ),
                    use_container_width=True,
                )

            st.subheader("Authorized ProposalReview Transaction Log")
            proposal_id = p2["proposal_id"]
            events = _load_review_events(db_path, proposal_id)
            if events:
                st.table(events)
            if p2.get("approval_attempt_rejected"):
                st.warning(
                    f"Initial backend approval check rejected: `{p2['approval_attempt_rejected']}`"
                )

            st.caption(
                "Local demonstration credentials only (non-production). "
                "Proposal remains `pending_review` so reviewers can verify live backend rejection."
            )
            reviewer_token = st.text_input("Local Demo Reviewer Token", type="password")
            if reviewer_token:
                from scripts.run_competition_demo import demo_credentials

                review = ProposalReview(
                    Investigations(EvidenceHistory(db_path)), demo_credentials()
                )
                col_a, col_b = st.columns(2)
                if col_a.button("Attempt Backend Approval"):
                    try:
                        ev = review.transition(reviewer_token, proposal_id, "approved")
                        st.success(f"Approved: seq={ev.sequence}")
                    except (PermissionError, ValueError) as exc:
                        st.error(f"Rejected by backend ProposalReview: {exc}")
                if col_b.button("Request Revision"):
                    try:
                        ev = review.transition(reviewer_token, proposal_id, "revision_requested")
                        st.info(f"Recorded revision_requested: seq={ev.sequence}")
                    except (PermissionError, ValueError) as exc:
                        st.error(f"Transition rejected: {exc}")
