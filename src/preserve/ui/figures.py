"""Strictly typed Plotly figure builders and view-model summaries for PRESERVE."""

from __future__ import annotations

from collections.abc import Sequence
from math import cos, sin
from typing import Any

import plotly.graph_objects as go  # type: ignore[import-untyped]
from shapely.geometry import Polygon

from preserve.interfaces import RepairOutcome
from preserve.planning.geometry import footprint_at, polygon
from preserve.schemas import (
    BlockingCutSet,
    EquipmentOperation,
    OccupancyState,
    Polygon2D,
    PoseSE2,
    ReachabilityResult,
    ReachabilityVerdict,
    Schedule,
    ScheduleRepairPlan,
    ScheduleRevalidationReport,
    SpatialWorldState,
)

_OCCUPANCY_CODE: dict[OccupancyState, int] = {
    OccupancyState.FREE: 0,
    OccupancyState.UNKNOWN: 1,
    OccupancyState.OCCUPIED: 2,
}


def _polygon_xy(poly: Polygon) -> tuple[list[float], list[float]]:
    coords = list(poly.exterior.coords)
    return [pt[0] for pt in coords], [pt[1] for pt in coords]


def _add_polygon_trace(
    fig: go.Figure,
    poly_spec: Polygon2D,
    *,
    name: str,
    fill_color: str,
    line_color: str,
    line_width: float = 1.5,
    showlegend: bool = True,
    hover_text: str | None = None,
) -> None:
    poly = polygon(poly_spec)
    xs, ys = _polygon_xy(poly)
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            fill="toself",
            fillcolor=fill_color,
            line={"color": line_color, "width": line_width},
            name=name,
            showlegend=showlegend,
            text=hover_text or name,
            hoverinfo="text",
        )
    )


def _add_pose_footprint(
    fig: go.Figure,
    equipment_footprint: Polygon2D,
    pose: PoseSE2,
    *,
    name: str,
    fill_color: str,
    line_color: str,
    line_width: float = 1.5,
    showlegend: bool = True,
    arrow_length_m: float = 0.45,
) -> None:
    transformed = footprint_at(polygon(equipment_footprint), pose)
    xs, ys = _polygon_xy(transformed)
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            fill="toself",
            fillcolor=fill_color,
            line={"color": line_color, "width": line_width},
            name=name,
            showlegend=showlegend,
            hoverinfo="name",
        )
    )
    if arrow_length_m > 0:
        x0, y0 = pose.position.x_m, pose.position.y_m
        x1 = x0 + arrow_length_m * cos(pose.yaw_rad)
        y1 = y0 + arrow_length_m * sin(pose.yaw_rad)
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines+markers",
                line={"color": line_color, "width": 2},
                marker={"size": [6, 4], "color": line_color},
                name=f"{name} heading",
                showlegend=False,
                hoverinfo="skip",
            )
        )


def build_occupancy_map_figure(
    world: SpatialWorldState,
    *,
    operation: EquipmentOperation | None = None,
    title: str | None = None,
) -> go.Figure:
    """Build View 1: metric occupancy grid (FREE/UNKNOWN/OCCUPIED), obstacles, and poses."""
    grid = world.occupancy
    res = grid.resolution_m
    xs = [grid.origin.x_m + (col + 0.5) * res for col in range(grid.width_cells)]
    ys = [grid.origin.y_m + (row + 0.5) * res for row in range(grid.height_cells)]
    z = [[_OCCUPANCY_CODE[cell] for cell in row] for row in grid.cells]
    hover = [
        [
            f"x={xs[col]:.2f} m, y={ys[r_idx]:.2f} m<br>state={cell.value}"
            for col, cell in enumerate(row)
        ]
        for r_idx, row in enumerate(grid.cells)
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            x=xs,
            y=ys,
            z=z,
            text=hover,
            hoverinfo="text",
            zmin=0,
            zmax=2,
            colorscale=[
                [0.0, "#e8f5e9"],
                [0.33, "#e8f5e9"],
                [0.34, "#ffe082"],
                [0.66, "#ffe082"],
                [0.67, "#455a64"],
                [1.0, "#455a64"],
            ],
            colorbar={
                "title": "Occupancy",
                "tickvals": [0, 1, 2],
                "ticktext": ["FREE", "UNKNOWN", "OCCUPIED"],
            },
            name="Occupancy Grid",
        )
    )

    for idx, obstacle in enumerate(world.obstacles):
        _add_polygon_trace(
            fig,
            obstacle.footprint,
            name=f"Obstacle: {obstacle.obstacle_id}",
            fill_color="rgba(183, 28, 28, 0.35)",
            line_color="#b71c1c",
            line_width=2.0,
            showlegend=True,
            hover_text=f"Obstacle {obstacle.obstacle_id} (index {idx})",
        )

    if operation is not None:
        _add_pose_footprint(
            fig,
            operation.equipment.footprint,
            operation.start,
            name=f"Start ({operation.equipment.equipment_id})",
            fill_color="rgba(46, 125, 50, 0.25)",
            line_color="#1b5e20",
            line_width=2.0,
        )
        _add_pose_footprint(
            fig,
            operation.equipment.footprint,
            operation.goal,
            name=f"Goal ({operation.equipment.equipment_id})",
            fill_color="rgba(21, 101, 192, 0.25)",
            line_color="#0d47a1",
            line_width=2.0,
        )

    resolved_title = title or (
        f"Site Occupancy Map — {world.world_id} v{world.version} (frame: {grid.frame_id})"
    )
    fig.update_layout(
        title=resolved_title,
        xaxis_title="x [m]",
        yaxis_title="y [m]",
        yaxis={"scaleanchor": "x", "scaleratio": 1},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        margin={"l": 50, "r": 30, "t": 80, "b": 50},
    )
    return fig


def summarize_reachability(result: ReachabilityResult) -> dict[str, str | float | bool | None]:
    """Extract a flat, strictly typed summary of a `ReachabilityResult` for UI display."""
    verification = result.verification
    obstruction = result.obstruction
    return {
        "verdict": result.verdict.value,
        "reason": result.reason.value,
        "world_id": result.context.world_id,
        "world_version": result.context.world_version,
        "operation_id": result.context.operation_id,
        "model_id": result.context.model_id,
        "pose_count": len(result.trajectory.poses) if result.trajectory is not None else 0,
        "swept_motion_verified": (
            verification.swept_motion_verified if verification is not None else None
        ),
        "minimum_clearance_m": (
            verification.minimum_clearance_m if verification is not None else None
        ),
        "verifier_id": verification.verifier_id if verification is not None else None,
        "certificate_id": obstruction.certificate_id if obstruction is not None else None,
        "obstruction_method": obstruction.method if obstruction is not None else None,
        "proof_summary": obstruction.proof_summary if obstruction is not None else None,
    }


def build_trajectory_sweep_figure(
    world: SpatialWorldState,
    operation: EquipmentOperation,
    result: ReachabilityResult,
    *,
    title: str | None = None,
    max_footprints: int = 25,
) -> go.Figure:
    """Build View 2: SE(2) trajectory centerline, swept footprints, and verdict/certificate."""
    resolved_title = title or (
        f"SE(2) Trajectory & Swept-Path Audit — {operation.operation_id} ({result.verdict.value})"
    )
    fig = build_occupancy_map_figure(world, operation=operation, title=resolved_title)

    if result.trajectory is not None:
        poses = result.trajectory.poses
        step = max(1, len(poses) // max(1, max_footprints))
        sampled_indices = list(range(0, len(poses), step))
        if sampled_indices[-1] != len(poses) - 1:
            sampled_indices.append(len(poses) - 1)

        for idx in sampled_indices:
            _add_pose_footprint(
                fig,
                operation.equipment.footprint,
                poses[idx],
                name="Swept Footprint",
                fill_color="rgba(25, 118, 210, 0.12)",
                line_color="rgba(25, 118, 210, 0.55)",
                line_width=1.0,
                showlegend=(idx == sampled_indices[0]),
                arrow_length_m=0.0,
            )

        fig.add_trace(
            go.Scatter(
                x=[p.position.x_m for p in poses],
                y=[p.position.y_m for p in poses],
                mode="lines+markers",
                line={"color": "#1565c0", "width": 2.5},
                marker={"size": 5, "color": "#1565c0"},
                name=f"Trajectory ({len(poses)} poses)",
            )
        )

    if (
        result.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL
        and result.verification is not None
    ):
        clearance = result.verification.minimum_clearance_m
        clearance_txt = f"{clearance:.3f} m" if clearance is not None else "n/a"
        badge = (
            f"VERIFIED PATH | verifier={result.verification.verifier_id} | "
            f"min_clearance={clearance_txt}"
        )
        badge_color = "#1b5e20"
    elif result.obstruction is not None:
        badge = (
            f"CERTIFIED INFEASIBLE | cert={result.obstruction.certificate_id} | "
            f"method={result.obstruction.method}"
        )
        badge_color = "#b71c1c"
    else:
        badge = f"UNRESOLVED ({result.reason.value})"
        badge_color = "#e65100"

    fig.add_annotation(
        x=0.0,
        y=1.08,
        xref="paper",
        yref="paper",
        text=badge,
        showarrow=False,
        font={"size": 12, "color": badge_color},
        align="left",
    )
    return fig


def build_blocking_cutsets_figure(
    cut_sets: Sequence[BlockingCutSet],
    *,
    title: str | None = None,
) -> go.Figure:
    """Build View 3: minimal blocking cut-sets by order and verified subset witnesses."""
    fig = go.Figure()
    resolved_title = title or "Access Debt & Minimal Blocking Cut-Sets"

    if not cut_sets:
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="No minimal blocking cut-sets discovered for this scenario.",
            showarrow=False,
            font={"size": 14, "color": "#455a64"},
        )
        fig.update_layout(title=resolved_title, xaxis={"visible": False}, yaxis={"visible": False})
        return fig

    labels: list[str] = []
    orders: list[int] = []
    witness_counts: list[int] = []
    hover_texts: list[str] = []

    for cut_set in cut_sets:
        order = len(cut_set.activity_ids)
        label = f"Order-{order}: {', '.join(cut_set.activity_ids)}"
        labels.append(label)
        orders.append(order)
        witness_counts.append(len(cut_set.proper_subset_checks))
        witness_lines = [
            f"  subset={list(chk.applied_activity_ids) or ['baseline']}"
            f" -> {chk.result.verdict.value}"
            for chk in cut_set.proper_subset_checks
        ]
        hover_texts.append(
            f"Cut-set: {', '.join(cut_set.activity_ids)}<br>"
            f"Certificate: {cut_set.obstruction.certificate_id} ({cut_set.obstruction.method})<br>"
            f"Proper subset witnesses ({len(cut_set.proper_subset_checks)}):<br>"
            + "<br>".join(witness_lines)
        )

    fig.add_trace(
        go.Bar(
            y=labels,
            x=orders,
            orientation="h",
            name="Cut-Set Order",
            marker_color="#c62828",
            text=[f"Order {o}" for o in orders],
            textposition="auto",
            hovertext=hover_texts,
            hoverinfo="text",
        )
    )
    fig.add_trace(
        go.Bar(
            y=labels,
            x=witness_counts,
            orientation="h",
            name="Verified Feasible Subset Witnesses",
            marker_color="#2e7d32",
            text=[f"{w} witnesses" for w in witness_counts],
            textposition="auto",
            hovertext=hover_texts,
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=resolved_title,
        barmode="group",
        xaxis_title="Count",
        yaxis_title="Minimal Blocking Cut-Set",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        margin={"l": 160, "r": 30, "t": 80, "b": 50},
    )
    return fig


def summarize_revalidation(
    revalidation: ScheduleRevalidationReport | None,
    repair: RepairOutcome | None = None,
) -> dict[str, Any]:
    """Summarize schedule repair outcome and independent revalidation status."""
    operations: list[dict[str, Any]] = []
    if revalidation is not None:
        for res in revalidation.results:
            operations.append(summarize_reachability(res))
    return {
        "status": repair.status.value if repair is not None else None,
        "detail": repair.detail if repair is not None else None,
        "candidate_schedule_id": revalidation.schedule.schedule_id if revalidation else None,
        "verifier_id": revalidation.verifier_id if revalidation else None,
        "all_feasible": bool(
            revalidation is not None
            and all(
                res.verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL
                for res in revalidation.results
            )
        ),
        "operations": operations,
    }


def build_schedule_gantt_figure(
    baseline: Schedule,
    candidate: Schedule | None = None,
    *,
    repair_plan: ScheduleRepairPlan | None = None,
    title: str | None = None,
) -> go.Figure:
    """Build View 4: before/after Gantt comparing baseline vs. repaired schedule."""
    fig = go.Figure()
    resolved_title = title or (
        f"Schedule Comparison — {baseline.schedule_id}"
        + (f" vs. {candidate.schedule_id}" if candidate is not None else "")
    )

    mitigation_ids = (
        {m.activity.activity_id for m in repair_plan.mitigations}
        if repair_plan is not None
        else set()
    )

    # Baseline bars
    base_y = [f"{entry.activity.activity_id} (baseline)" for entry in baseline.activities]
    base_start = [entry.start_s for entry in baseline.activities]
    base_dur = [entry.activity.duration_s for entry in baseline.activities]
    base_hover = [
        f"{entry.activity.name}<br>start={entry.start_s}s, finish={entry.finish_s}s"
        for entry in baseline.activities
    ]
    fig.add_trace(
        go.Bar(
            y=base_y,
            x=base_dur,
            base=base_start,
            orientation="h",
            name=f"Baseline ({baseline.schedule_id})",
            marker_color="#546e7a",
            text=[f"{s}–{s + d}s" for s, d in zip(base_start, base_dur, strict=True)],
            textposition="inside",
            hovertext=base_hover,
            hoverinfo="text",
        )
    )

    if candidate is not None:
        cand_y: list[str] = []
        cand_start: list[int] = []
        cand_dur: list[int] = []
        cand_colors: list[str] = []
        cand_hover: list[str] = []
        for entry in candidate.activities:
            aid = entry.activity.activity_id
            is_mitigation = aid in mitigation_ids
            tag = "mitigation" if is_mitigation else "repaired"
            cand_y.append(f"{aid} ({tag})")
            cand_start.append(entry.start_s)
            cand_dur.append(entry.activity.duration_s)
            cand_colors.append("#fb8c00" if is_mitigation else "#00897b")
            cand_hover.append(
                f"{entry.activity.name} [{tag}]<br>start={entry.start_s}s, finish={entry.finish_s}s"
            )
        fig.add_trace(
            go.Bar(
                y=cand_y,
                x=cand_dur,
                base=cand_start,
                orientation="h",
                name=f"Repaired ({candidate.schedule_id})",
                marker_color=cand_colors,
                text=[f"{s}–{s + d}s" for s, d in zip(cand_start, cand_dur, strict=True)],
                textposition="inside",
                hovertext=cand_hover,
                hoverinfo="text",
            )
        )

    fig.update_layout(
        title=resolved_title,
        xaxis_title="Time [s]",
        yaxis_title="Activity",
        yaxis={"autorange": "reversed"},
        barmode="overlay",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        margin={"l": 160, "r": 30, "t": 80, "b": 50},
    )
    return fig


def build_benchmark_summary_figure(
    eval_data: dict[str, Any] | None,
    gating_data: dict[str, Any] | None,
    *,
    title: str | None = None,
) -> go.Figure:
    """Build View 5: summary chart of actual loaded benchmark artifacts."""
    fig = go.Figure()
    resolved_title = title or "Benchmark Artifact Summary (PreserveBench & Evidence Gating)"

    if gating_data is not None and isinstance(gating_data.get("scenes"), list):
        scene_names: list[str] = []
        false_free_vals: list[int] = []
        true_occupied_vals: list[int] = []
        unknown_ref_known_vals: list[int] = []
        for scene in gating_data["scenes"]:
            if not isinstance(scene, dict):
                continue
            scene_id = str(scene.get("scene_id", "unknown"))
            frames = scene.get("frames")
            if isinstance(frames, list) and frames:
                last_prod = frames[-1].get("production_occupancy", {})
                if isinstance(last_prod, dict):
                    scene_names.append(f"Gating: {scene_id}")
                    false_free_vals.append(int(last_prod.get("false_free", 0)))
                    true_occupied_vals.append(int(last_prod.get("true_occupied", 0)))
                    unknown_ref_known_vals.append(int(last_prod.get("unknown_reference_known", 0)))

        if scene_names:
            fig.add_trace(
                go.Bar(
                    name="False Free Cells",
                    x=scene_names,
                    y=false_free_vals,
                    marker_color="#c62828",
                )
            )
            fig.add_trace(
                go.Bar(
                    name="True Occupied Cells",
                    x=scene_names,
                    y=true_occupied_vals,
                    marker_color="#2e7d32",
                )
            )
            fig.add_trace(
                go.Bar(
                    name="Unknown (Ref Known)",
                    x=scene_names,
                    y=unknown_ref_known_vals,
                    marker_color="#f9a825",
                )
            )

    if eval_data is not None and isinstance(eval_data.get("synthetic"), dict):
        synth = eval_data["synthetic"]
        runtime_val = synth.get("runtime_s")
        if isinstance(runtime_val, int | float):
            fig.add_trace(
                go.Bar(
                    name="Evaluation Synthetic Runtime [s]",
                    x=["PreserveBench Synthetic"],
                    y=[float(runtime_val)],
                    marker_color="#1565c0",
                )
            )

    if not fig.data:
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="No benchmark metrics available to plot.",
            showarrow=False,
        )

    fig.update_layout(
        title=resolved_title,
        barmode="group",
        xaxis_title="Benchmark Scene / Suite",
        yaxis_title="Count / Seconds",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        margin={"l": 60, "r": 30, "t": 80, "b": 60},
    )
    return fig
