"""90-Second Judge Demonstration view for the PRESERVE Command Center."""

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
from preserve.ui.figures import (
    build_occupancy_map_figure,
    build_schedule_gantt_figure,
    build_trajectory_sweep_figure,
)
from preserve.ui.state import build_switchgear_scenario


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
    st.header("PRESERVE — 90-Second Judge Demonstration")
    st.caption(
        "Uninterrupted 12-step backend execution on P0 industrial observations and P2 "
        "Investigation + ProposalReview SQLite transactions. Single-project prototype."
    )

    if st.button("Re-run Live 12-Step Backend Pipeline"):
        from scripts.run_competition_demo import run_demo

        st.session_state["judge_demo_bundle"] = run_demo()

    demo = st.session_state.setdefault("judge_demo_bundle", _load_demo_bundle())
    st.code(f"Evidence Bundle SHA-256: {demo['bundle_sha256']}", language="text")

    bundle = build_switchgear_scenario()
    steps = demo["steps"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("1. Initial Access", steps[0]["verdict"])
    c2.metric("6. Recommended View", steps[5]["recommended_camera"])
    c3.metric("10. Physical Transport", steps[9]["physical_verdict"])
    c4.metric("12. Review State", steps[11]["recorded_state"])

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Observed World & Swept Delivery Trajectory")
        repaired_res = (
            bundle.repair_outcome.plan.revalidation.results[0]
            if bundle.repair_outcome and bundle.repair_outcome.plan
            else None
        )
        if repaired_res is not None:
            st.plotly_chart(
                build_trajectory_sweep_figure(bundle.world, bundle.operation, repaired_res),
                use_container_width=True,
            )
        else:
            st.plotly_chart(
                build_occupancy_map_figure(bundle.world, operation=bundle.operation),
                use_container_width=True,
            )
    with col_right:
        st.subheader("Original vs. Repaired Schedule")
        repaired = (
            bundle.repair_outcome.plan.candidate
            if bundle.repair_outcome and bundle.repair_outcome.plan
            else bundle.baseline
        )
        st.plotly_chart(
            build_schedule_gantt_figure(bundle.baseline, repaired=repaired),
            use_container_width=True,
        )

    st.subheader("12-Step Verified Execution Trace")
    st.json(steps, expanded=False)

    st.subheader("Authorized ProposalReview Transaction Log (Step 12)")
    db_path = Path(demo.get("database_path", "submission/evidence/competition_demo.sqlite"))
    proposal_id = steps[11]["proposal_id"]
    events = _load_review_events(db_path, proposal_id)
    if events:
        st.table(events)
    if steps[11].get("approval_attempt_rejected"):
        st.error(
            f"Backend ProposalReview rejected approval: `{steps[11]['approval_attempt_rejected']}`"
        )

    reviewer_token = st.text_input("Reviewer Token (optional live transition)", type="password")
    if reviewer_token and db_path.is_file():
        from scripts.run_competition_demo import demo_credentials

        review = ProposalReview(Investigations(EvidenceHistory(db_path)), demo_credentials())
        col_a, col_b = st.columns(2)
        if col_a.button("Attempt Backend Approval"):
            try:
                ev = review.transition(reviewer_token, proposal_id, "approved")
                st.success(f"Approved: seq={ev.sequence}")
            except (PermissionError, ValueError) as exc:
                st.error(f"Rejected by backend ProposalReview: {exc}")
        if col_b.button("Record Rejection"):
            try:
                ev = review.transition(reviewer_token, proposal_id, "rejected")
                st.warning(f"Recorded rejection: seq={ev.sequence}")
            except (PermissionError, ValueError) as exc:
                st.error(f"Transition rejected: {exc}")
