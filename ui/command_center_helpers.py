"""Shared lifecycle, formatting, and visualization helpers for the PRESERVE Command Center."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from preserve.interfaces import MotionQuery
from preserve.investigations.history import EvidenceHistory
from preserve.investigations.workflow import Investigation, Investigations
from preserve.planning import LatticeMotionPlanner
from preserve.project.context import resolve_context
from preserve.schemas import OccupancyState, SpatialWorldState
from preserve.temporal import TemporalSimulator
from preserve.ui.state import ScenarioBundle, build_switchgear_scenario
from scripts.run_competition_demo import run_demo, validate_demo_bundle

SHORT_VERDICTS = {
    "FEASIBLE_UNDER_MODEL": "FEASIBLE",
    "CERTIFIED_INFEASIBLE_UNDER_MODEL": "BLOCKED",
    "UNKNOWN": "UNKNOWN",
    "UNRESOLVED": "UNRESOLVED",
    "pending_approval": "PENDING",
    "baseline_verified": "VERIFIED",
    "awaiting_evidence": "AWAITING EVIDENCE",
    "escalated": "ESCALATED",
}


def short_verdict(raw: str | None) -> str:
    if not raw:
        return "UNKNOWN"
    return SHORT_VERDICTS.get(raw, raw.replace("_", " ").upper())


def load_verified_demo_bundle() -> tuple[dict[str, Any] | None, str | None]:
    """Load the active session's isolated bundle or the published bundle, validating SQLite."""
    session_dir = st.session_state.get("preserve_session_evidence_dir")
    if isinstance(session_dir, str):
        candidate = Path(session_dir) / "competition_demo_bundle.json"
    else:
        candidate = Path(
            os.getenv("PRESERVE_DEMO_BUNDLE", "submission/evidence/competition_demo_bundle.json")
        )
    if not candidate.is_file():
        return None, f"Evidence bundle not found at {candidate}."
    try:
        bundle = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"Unable to parse evidence bundle: {exc}"
    ok, msg = validate_demo_bundle(bundle)
    if not ok:
        return None, msg
    return bundle, None


def regenerate_isolated_bundle() -> dict[str, Any]:
    """Generate a fresh session-isolated bundle without overwriting published evidence."""
    session_dir = st.session_state.get("preserve_session_evidence_dir")
    if not isinstance(session_dir, str) or not Path(session_dir).is_dir():
        session_dir = tempfile.mkdtemp(prefix="preserve_ui_session_")
        st.session_state["preserve_session_evidence_dir"] = session_dir
    return run_demo(output_dir=Path(session_dir))


def read_bound_investigation(bundle: dict[str, Any]) -> Investigation | None:
    p2 = bundle.get("synthetic_p2_demo", {})
    db_path = Path(str(p2.get("database_path", "")))
    inv_sha = str(p2.get("investigation_sha256", ""))
    if not db_path.is_file() or len(inv_sha) != 64:
        return None
    try:
        return Investigations(EvidenceHistory(db_path)).read(inv_sha)
    except (KeyError, ValueError, OSError):
        return None


def load_review_events(db_path: Path, proposal_id: str) -> list[dict[str, Any]]:
    if not db_path.is_file():
        return []
    with sqlite3.connect(db_path) as db:
        rows = db.execute(
            "SELECT sequence, actor, state, recorded_at FROM review_events "
            "WHERE proposal_id=? ORDER BY sequence ASC",
            (proposal_id,),
        ).fetchall()
    return [
        {"Sequence": r[0], "Actor": r[1], "State": r[2], "Recorded At (UTC)": r[3]} for r in rows
    ]


def get_synthetic_bundle() -> ScenarioBundle:
    cache: dict[str, ScenarioBundle] = st.session_state.setdefault("preserve_cc_bundles", {})
    if "switchgear" not in cache:
        cache["switchgear"] = build_switchgear_scenario()
    return cache["switchgear"]


def build_clean_3d_figure(world: SpatialWorldState, title: str) -> go.Figure:
    """Build a readable 3D occupancy & obstacle figure with proper aspect ratio."""
    grid = world.occupancy
    z_map = {OccupancyState.FREE: 0, OccupancyState.UNKNOWN: 1, OccupancyState.OCCUPIED: 2}
    z_vals = [[z_map[c] for c in row] for row in grid.cells]
    xs = [grid.origin.x_m + (c + 0.5) * grid.resolution_m for c in range(grid.width_cells)]
    ys = [grid.origin.y_m + (r + 0.5) * grid.resolution_m for r in range(grid.height_cells)]

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=xs,
            y=ys,
            z=[[0.0] * grid.width_cells for _ in range(grid.height_cells)],
            surfacecolor=z_vals,
            cmin=0,
            cmax=2,
            colorscale=[
                [0.0, "#2e6f73"],
                [0.33, "#2e6f73"],
                [0.34, "#d4a359"],
                [0.66, "#d4a359"],
                [0.67, "#b34d56"],
                [1.0, "#b34d56"],
            ],
            showscale=False,
            name="Floor Support",
        )
    )
    for idx, obs in enumerate(world.obstacles):
        pts = list(obs.footprint.exterior)
        xs_o = [p.x_m for p in pts] + [pts[0].x_m]
        ys_o = [p.y_m for p in pts] + [pts[0].y_m]
        fig.add_trace(
            go.Scatter3d(
                x=xs_o,
                y=ys_o,
                z=[1.6] * len(xs_o),
                mode="lines",
                line={"color": "#d9534f", "width": 6},
                name=obs.obstacle_id,
                showlegend=idx < 6,
            )
        )
    lx = grid.width_cells * grid.resolution_m
    ly = grid.height_cells * grid.resolution_m
    fig.update_layout(
        title=title,
        height=460,
        margin={"l": 10, "r": 10, "t": 44, "b": 10},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        scene={
            "xaxis_title": "Site X (m)",
            "yaxis_title": "Site Y (m)",
            "zaxis_title": "Height (m)",
            "aspectmode": "manual",
            "aspectratio": {"x": max(1.0, lx / max(1.0, ly)), "y": 1.0, "z": 0.45},
            "camera": {"eye": {"x": 1.35, "y": -1.35, "z": 1.05}},
            "bgcolor": "#f7f9fb",
        },
    )
    return fig


def compute_six_construction_states(bundle: ScenarioBundle) -> list[dict[str, Any]]:
    """Compute the 6-state interactive construction timeline using TemporalSimulator."""
    sim = TemporalSimulator()
    planner = LatticeMotionPlanner()
    world = bundle.world
    sched = bundle.baseline
    op = bundle.operation
    acts = list(sched.activities)
    repaired = (
        bundle.repair_outcome.plan.candidate
        if bundle.repair_outcome and bundle.repair_outcome.plan
        else sched
    )

    states_spec = [
        ("1. Initial Site", sched.model_copy(update={"activities": (acts[2],)}), 0),
        ("2. Wall A Installed", sched.model_copy(update={"activities": (acts[0], acts[2])}), 15),
        ("3. Wall B Installed", sched.model_copy(update={"activities": (acts[1], acts[2])}), 15),
        ("4. Both Walls Installed", sched, 20),
        ("5. Original Delivery Attempt", sched, acts[2].start_s),
        (
            "6. Repaired Construction Sequence",
            repaired,
            next(
                a.start_s for a in repaired.activities if a.activity.activity_id == op.activity_id
            ),
        ),
    ]
    rows: list[dict[str, Any]] = []
    for label, sc, at_s in states_spec:
        snap = sim.snapshot(world, sc, op, at_s=at_s)
        res = planner.assess(
            MotionQuery(world=snap.world, operation=op, model_id="holonomic-se2-v1"), timeout_s=5.0
        )
        rows.append(
            {
                "label": label,
                "at_s": at_s,
                "world": snap.world,
                "result": res,
                "verdict": short_verdict(res.verdict.value),
                "formal_verdict": res.verdict.value,
                "obstacles": [o.obstacle_id for o in snap.world.obstacles],
            }
        )
    return rows


def load_depth_preview_png(npy_path: Path) -> np.ndarray | None:
    if not npy_path.is_file():
        return None
    arr = np.load(npy_path, allow_pickle=False)
    valid = np.isfinite(arr) & (arr > 0)
    if not np.any(valid):
        return None
    norm = np.zeros_like(arr, dtype=np.float32)
    vmax = float(np.percentile(arr[valid], 98))
    vmin = float(np.percentile(arr[valid], 2))
    span = max(0.1, vmax - vmin)
    norm[valid] = np.clip((arr[valid] - vmin) / span, 0.0, 1.0)
    return np.uint8(norm * 255)


def bound_operation_from_run(run: Investigation) -> Any:
    return resolve_context(run.context).operations[0]
