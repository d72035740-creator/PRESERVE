"""Browse stored evidence and projected construction states."""

from datetime import UTC, datetime
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from preserve.investigations.history import EvidenceHistory
from preserve.investigations.workflow import Investigations
from preserve.project.context import resolve_context
from preserve.temporal import TemporalSimulator

_COLORS = {"UNKNOWN": "#d9aa65", "FREE": "#36666a", "OCCUPIED": "#ae5e66"}
_STATES = tuple(_COLORS)


def render_investigation(database: str) -> None:
    st.header("Evidence investigation")
    digest = st.text_input("Investigation SHA-256", max_chars=64).strip()
    if not digest:
        return
    runs = Investigations(EvidenceHistory(Path(database)))
    try:
        run = runs.read(digest)
        stale = runs.stale(digest, known_at=datetime.now(UTC), context=run.context)
    except (KeyError, ValueError) as exc:
        st.error(f"Investigation unavailable: {exc}")
        return
    cert = run.certificate.certificate
    st.write(cert.rationale)
    if stale:
        st.warning("The evidence has changed. This investigation is historical.")
    st.caption(
        f"{cert.status.replace('_', ' ').title()} · Approval {cert.approval.replace('_', ' ')}. "
        "The map depicts a planar model. Physical transport requires separate verification."
    )
    operations = resolve_context(run.context).operations
    if not operations:
        return
    operation = st.selectbox(
        "Equipment operation", operations, format_func=lambda op: op.operation_id
    )
    if operation is None:
        return
    report = cert.independent_verification
    schedules = {"Original": run.context.schedule}
    if report is not None:
        schedules["Verified planar repair"] = report.schedule
    label = st.radio("Schedule", tuple(schedules), horizontal=True)
    schedule = schedules[label]
    dispatch = next(
        entry.start_s
        for entry in schedule.activities
        if entry.activity.activity_id == operation.activity_id
    )
    events = sorted({0, dispatch, *(entry.finish_s for entry in schedule.activities)})
    at = st.select_slider("Completion time (seconds)", options=events)
    projected = schedule.model_copy(
        update={
            "activities": tuple(
                entry.model_copy(update={"start_s": at})
                if entry.activity.activity_id == operation.activity_id
                else entry
                for entry in schedule.activities
            )
        }
    )
    simulated = TemporalSimulator().snapshot(run.world, projected, operation)
    grid = run.world.occupancy
    z = [[_STATES.index(cell.value) for cell in row] for row in grid.cells]
    discrete = []
    for i, name in enumerate(_STATES):
        discrete.extend([(i / 3, _COLORS[name]), ((i + 1) / 3, _COLORS[name])])
    fig = go.Figure(
        go.Surface(
            x=[grid.origin.x_m + (i + 0.5) * grid.resolution_m for i in range(grid.width_cells)],
            y=[grid.origin.y_m + (i + 0.5) * grid.resolution_m for i in range(grid.height_cells)],
            z=[[0] * grid.width_cells for _ in grid.cells],
            surfacecolor=z,
            cmin=-0.5,
            cmax=2.5,
            colorscale=discrete,
            colorbar={"tickvals": list(range(3)), "ticktext": _STATES},
            hoverinfo="x+y",
        )
    )
    original_ids = {obstacle.obstacle_id for obstacle in run.world.obstacles}
    for obstacle in simulated.world.obstacles:
        ring = (*obstacle.footprint.exterior, obstacle.footprint.exterior[0])
        source = "observed world" if obstacle.obstacle_id in original_ids else "simulated"
        fig.add_scatter3d(
            x=[p.x_m for p in ring],
            y=[p.y_m for p in ring],
            z=[0.025] * len(ring),
            mode="lines",
            name=f"{obstacle.obstacle_id} · {source}",
        )
    if label == "Verified planar repair" and report is not None and at == dispatch:
        st.caption(f"Verified path for the proposed dispatch at {dispatch:,} s.")
        for result in report.results:
            path = result.trajectory
            if result.context.operation_id == operation.operation_id and path is not None:
                fig.add_scatter3d(
                    x=[p.position.x_m for p in path.poses],
                    y=[p.position.y_m for p in path.poses],
                    z=[0.05] * len(path.poses),
                    mode="lines",
                    name="Verified planar path at dispatch",
                )
    fig.update_scenes(xaxis_title="Site X (m)", yaxis_title="Site Y (m)", zaxis_visible=False)
    fig.update_layout(height=540, margin={"l": 0, "r": 0, "t": 12, "b": 0})
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        [{"Activity": e.activity_id, "Completed (s)": e.finish_s} for e in simulated.events],
        hide_index=True,
    )
    with st.expander("Evidence and decision certificate"):
        st.json(run.certificate.model_dump(mode="json"))
