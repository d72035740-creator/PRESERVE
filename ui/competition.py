"""Competition scene view for the existing engineering command center."""

import json
import os
from collections import Counter
from pathlib import Path

import cv2
import streamlit as st

from examples.competition_demo import (
    ASSETS,
    EngineeringReport,
    SceneReport,
    run_engineering,
    run_scene,
)
from examples.two_corridor_integration import fixture
from preserve.synthetic.loader import discover_scenes
from preserve.synthetic.spec import SceneStateId
from preserve.temporal import TemporalSimulator
from preserve.ui.figures import (
    build_active_perception_figure,
    build_blocking_cutsets_figure,
    build_schedule_gantt_figure,
    build_trajectory_sweep_figure,
)


def render_competition() -> None:
    default_root = Path(__file__).resolve().parents[1] / ASSETS
    root = Path(os.getenv("PRESERVE_SYNTHETIC_SCENES", str(default_root)))
    scenes = {scene.manifest.scene_state.state_id: scene for scene in discover_scenes(root)}
    if set(scenes) != set(SceneStateId):
        st.warning("The competition view requires all six synthetic scene manifests.")
        return
    state = st.selectbox("Synthetic scene", list(SceneStateId), format_func=lambda key: key.value)
    scene = scenes[state]
    camera = scene.manifest.camera_intrinsics
    st.caption(
        f"Synthetic renderer · {scene.manifest.render_backend} · "
        f"{camera.width_px} × {camera.height_px}"
    )
    rgb, depth_col, seg = st.columns(3)
    rgb.image(str(scene.rgb_path), caption="Rendered RGB observation")
    depth = cv2.imread(str(scene.depth_path), cv2.IMREAD_UNCHANGED)
    if depth is not None and depth.max():
        scale = scene.manifest.artifacts.depth_units_per_m
        depth_col.image(
            (depth.astype(float) * (255 / depth.max())).astype("uint8"),
            caption=f"Ground-truth Z depth · 0–{depth.max() / scale:.2f} m",
        )
    mask = cv2.imread(str(scene.segmentation_path), cv2.IMREAD_GRAYSCALE)
    if mask is not None:
        max_id = max(scene.manifest.artifacts.segmentation_legend.values(), default=1)
        indexed = (mask.astype(float) * (255 / max(1, max_id))).clip(0, 255).astype("uint8")
        palette = cv2.cvtColor(cv2.applyColorMap(indexed, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        seg.image(palette, caption="Ground-truth segmentation · color by class ID")
    st.caption("Predicted depth and segmentation are unavailable in this OpenCV execution.")
    with st.expander("Synthetic camera calibration"):
        st.json(
            {
                "intrinsics": scene.manifest.camera_intrinsics.model_dump(mode="json"),
                "extrinsics": scene.manifest.camera_extrinsics.model_dump(mode="json"),
                "asset_provenance": scene.manifest.data_provenance,
            }
        )
    comparisons = (
        (root / "comparison_4panel.png", "Collective blocking · four rendered states"),
        (root / "comparison_occlusion_2panel.png", "Occlusion · two rendered viewpoints"),
    )
    available = [(path, caption) for path, caption in comparisons if path.is_file()]
    if available:
        with st.expander("Published Blender comparisons"):
            for path, caption in available:
                st.image(str(path), caption=caption)
    if st.button("Run selected scene"):
        previous = (
            scenes[SceneStateId.OCCLUDED_VIEW_UNKNOWN]
            if state is SceneStateId.RESOLVED_ADDITIONAL_VIEW
            else None
        )
        with st.spinner("Fusing observations and verifying the reference schedule"):
            report = run_scene(scene, previous)
            engineering = run_engineering(scenes[SceneStateId.WALL_A_AND_B_BLOCKED])
        st.session_state["competition-result"] = (str(root), state, report, engineering)
    stored = st.session_state.get("competition-result")
    if stored and stored[:2] == (str(root), state):
        _render_result(stored[2], stored[3])


def _render_result(report: SceneReport, engineering: EngineeringReport) -> None:
    _, _, operation = fixture()
    st.table(
        [
            {
                "Evidence track": "RGB with synthetic calibration",
                "Verdict": report.rgb_only.verdict,
            },
            {
                "Evidence track": "Visibility-gated synthetic review",
                "Verdict": report.assisted.verdict,
            },
            {"Evidence track": "Reference geometry", "Verdict": report.reference.verdict},
        ]
    )
    track = st.selectbox("Occupancy and motion evidence", ("Reviewed", "RGB", "Reference"))
    world, result = {
        "Reviewed": (report.assisted_world, report.assisted),
        "RGB": (report.rgb_only_world, report.rgb_only),
        "Reference": (report.reference_world, report.reference),
    }[track]
    counts = Counter(cell.value for row in world.occupancy.cells for cell in row)
    for column, state in zip(st.columns(3), ("FREE", "OCCUPIED", "UNKNOWN"), strict=True):
        count = counts[state]
        column.metric(f"{state} · cells", count, f"{count / counts.total():.1%}", delta_color="off")
    st.plotly_chart(build_trajectory_sweep_figure(world, operation, result))
    with st.expander("Observation calibration and evidence requests"):
        st.json(
            {
                "calibrations": [
                    observation.calibration.model_dump(mode="json")
                    for observation in report.assisted_observations
                    if observation.calibration
                ],
                "requests": [req.model_dump(mode="json") for req in report.evidence_requests],
            }
        )
    if report.next_views:
        candidates = tuple(request.candidate for request in report.next_views.ranked_requests)
        st.plotly_chart(
            build_active_perception_figure(report.assisted_world, operation, candidates)
        )
        st.table(
            [
                {
                    "View": request.candidate.candidate_id,
                    "Expected net decision value": request.net_decision_value,
                    "Whole cluster visible": request.full_cluster_visibility,
                }
                for request in report.next_views.ranked_requests
            ]
        )
        st.caption(" ".join(report.next_views.decision_model_assumptions))
    st.subheader("Reference geometry · collective blocking and schedule repair")
    st.plotly_chart(build_blocking_cutsets_figure(engineering.access_debt.cut_sets))
    plan = engineering.repair.plan
    st.plotly_chart(
        build_schedule_gantt_figure(
            engineering.schedule, plan.candidate if plan else None, repair_plan=plan
        )
    )
    st.write(f"Human approval gate · {engineering.approval}")
    if plan and engineering.verification:
        repaired_world = TemporalSimulator().before_operation(
            engineering.reference_initial, plan.candidate, operation
        )
        st.plotly_chart(
            build_trajectory_sweep_figure(
                repaired_world,
                operation,
                engineering.verification.results[0],
                title="Independently verified reference repair trajectory",
            )
        )
    with st.expander("Certificate, verification and execution telemetry"):
        st.json(
            {
                "certificate": engineering.access_debt.model_dump(mode="json"),
                "independent_verification": engineering.verification.model_dump(mode="json")
                if engineering.verification
                else None,
                "scene_wall_seconds": report.runtime_s,
                "reference_engineering_wall_seconds": engineering.runtime_s,
                "weighted_objective": engineering.weighted_objective,
            }
        )
    st.download_button(
        "Download engineering decision report",
        json.dumps(
            {
                "scene": report.model_dump(mode="json"),
                "engineering": engineering.model_dump(mode="json"),
            },
            indent=2,
        ),
        "preserve-decision.json",
        "application/json",
    )
