"""Geo3D reconstruction, risk-coverage, and downstream reachability evaluation."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from preserve.interfaces import MotionQuery
from preserve.perception.reconstruction import (
    ScaleAnchor,
    reconstruct_spatial_world,
)
from preserve.perception.waterfall import unproject_depth_to_camera
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import (
    EquipmentOperation,
    EquipmentSpec,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    PoseSE2,
)
from preserve.world_model.grid import GridSpec


def _box_poly(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        exterior=(
            MetricPoint(x_m=x0, y_m=y0),
            MetricPoint(x_m=x1, y_m=y0),
            MetricPoint(x_m=x1, y_m=y1),
            MetricPoint(x_m=x0, y_m=y1),
        )
    )


def _eval_occupancy_metrics(
    pred_cells: tuple[tuple[OccupancyState, ...], ...],
    gt_cells: tuple[tuple[OccupancyState, ...], ...],
) -> dict[str, float | int | None]:
    tp_occ = fp_occ = fn_occ = 0
    pred_free = pred_free_known = false_free = 0
    unknown_cnt = total = 0
    for pr, gr in zip(pred_cells, gt_cells, strict=True):
        for p, g in zip(pr, gr, strict=True):
            total += 1
            if p is OccupancyState.UNKNOWN:
                unknown_cnt += 1
            elif p is OccupancyState.FREE:
                pred_free += 1
                if g is not OccupancyState.UNKNOWN:
                    pred_free_known += 1
                    if g is OccupancyState.OCCUPIED:
                        false_free += 1
            elif p is OccupancyState.OCCUPIED:
                if g is OccupancyState.OCCUPIED:
                    tp_occ += 1
                elif g is OccupancyState.FREE:
                    fp_occ += 1
            if g is OccupancyState.OCCUPIED and p is not OccupancyState.OCCUPIED:
                fn_occ += 1
    occ_prec = tp_occ / (tp_occ + fp_occ) if (tp_occ + fp_occ) > 0 else None
    occ_rec = tp_occ / (tp_occ + fn_occ) if (tp_occ + fn_occ) > 0 else None
    ff_rate = false_free / pred_free_known if pred_free_known > 0 else None
    return {
        "total_cells": total,
        "predicted_free": pred_free,
        "false_free": false_free,
        "false_free_rate": ff_rate,
        "occupancy_precision": occ_prec,
        "occupancy_recall": occ_rec,
        "free_coverage": pred_free / total if total > 0 else 0.0,
        "unknown_coverage": unknown_cnt / total if total > 0 else 0.0,
    }


def run_evaluation(output_dir: Path) -> dict[str, Any]:
    """Run controlled Geo3D metric, risk-coverage, and reachability evaluation."""
    h, w = 48, 64
    k = np.array([[60.0, 0.0, w / 2.0], [0.0, 60.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam_h = 1.5
    true_scale = 2.0

    # Ground truth depth & floor/overhang layout.
    gt_depth = np.full((h, w), 3.0, dtype=np.float64)
    for v in range(h // 2 + 2, h):
        dy = (v - h / 2.0) / 60.0
        gt_depth[v, :] = np.clip(cam_h / dy, 0.5, 10.0)
    # Overhang obstacle in center columns.
    for v in range(h // 2 + 2, h - 4):
        dy = (v - h / 2.0) / 60.0
        gt_depth[v, w // 2 - 4 : w // 2 + 4] = 0.7 / dy

    pred_depth_unscaled = gt_depth / true_scale
    conf = np.ones((1, h, w), dtype=np.float64) * 0.85
    conf[0, :, w // 2 - 4 : w // 2 + 4] = 0.55

    spec = GridSpec(
        frame_id="site",
        origin=MetricPoint(x_m=-2.0, y_m=0.0),
        resolution_m=0.5,
        width_cells=8,
        height_cells=8,
    )
    anchor = ScaleAnchor(
        anchor_id="a1",
        view_index=0,
        pixel_a=(20.0, 36.0),
        pixel_b=(44.0, 36.0),
        measured_length_m=3.0,
    )

    # Build ground-truth grid from unscaled gt_depth.
    gt_bundle = reconstruct_spatial_world(
        world_id="gt",
        revision=1,
        frame_id="site",
        depth_m=gt_depth[None, ...],
        intrinsics=k,
        floor_offset_m=cam_h,
        grid_spec=spec,
    )
    gt_cells = gt_bundle.hypothesis_map.grid.cells

    # Risk-coverage sweep across confidence thresholds.
    risk_coverage: list[dict[str, Any]] = []
    for min_conf in (0.3, 0.5, 0.7, 0.9):
        t0 = time.perf_counter()
        bundle = reconstruct_spatial_world(
            world_id=f"eval-c{min_conf}",
            revision=1,
            frame_id="site",
            depth_m=pred_depth_unscaled[None, ...],
            intrinsics=k,
            confidence=conf,
            floor_offset_m=cam_h,
            anchors=(anchor,),
            reviewed_floor_cells=np.ones((8, 8), dtype=bool),
            grid_spec=spec,
            min_confidence=min_conf,
        )
        lat = time.perf_counter() - t0
        pts_pred = unproject_depth_to_camera(pred_depth_unscaled, k) * (
            bundle.hypothesis_map.scale_alignment.scale_factor
        )
        pts_gt = unproject_depth_to_camera(gt_depth, k)
        depth_rmse = float(np.sqrt(np.mean((pts_pred[..., 2] - pts_gt[..., 2]) ** 2)))
        scale_err = abs(bundle.hypothesis_map.scale_alignment.scale_factor - true_scale)
        risk_coverage.append(
            {
                "min_confidence": min_conf,
                "latency_s": lat,
                "depth_rmse_m": depth_rmse,
                "scale_error": scale_err,
                "overhang_conflicts_flagged": bundle.evidence_world.overhang_conflicts_flagged,
                "hypothesis_metrics": _eval_occupancy_metrics(
                    bundle.hypothesis_map.grid.cells, gt_cells
                ),
                "evidence_metrics": _eval_occupancy_metrics(
                    bundle.evidence_world.world.occupancy.cells, gt_cells
                ),
            }
        )

    # Downstream reachability check on exploratory vs evidence world.
    op = EquipmentOperation(
        operation_id="eval-move",
        activity_id="act-eval",
        frame_id="site",
        equipment=EquipmentSpec(
            equipment_id="cart",
            footprint=_box_poly(-0.2, -0.2, 0.2, 0.2),
            height_m=1.2,
        ),
        start=PoseSE2(position=MetricPoint(x_m=-1.0, y_m=2.0), yaw_rad=0.0),
        goal=PoseSE2(position=MetricPoint(x_m=1.0, y_m=2.0), yaw_rad=0.0),
    )
    planner = LatticeMotionPlanner(verifier=SweptMotionVerifier())
    base_bundle = reconstruct_spatial_world(
        world_id="eval-reach",
        revision=1,
        frame_id="site",
        depth_m=pred_depth_unscaled[None, ...],
        intrinsics=k,
        confidence=conf,
        floor_offset_m=cam_h,
        anchors=(anchor,),
        grid_spec=spec,
    )
    exp_reach = planner.assess(
        MotionQuery(
            world=base_bundle.exploratory_world.world, operation=op, model_id="holonomic-se2-v1"
        ),
        timeout_s=5.0,
    )
    ev_reach = planner.assess(
        MotionQuery(
            world=base_bundle.evidence_world.world, operation=op, model_id="holonomic-se2-v1"
        ),
        timeout_s=5.0,
    )

    report = {
        "risk_coverage_curve": risk_coverage,
        "downstream_reachability": {
            "exploratory_verdict": exp_reach.verdict.value,
            "evidence_verdict": ev_reach.verdict.value,
        },
        "waterfall": base_bundle.hypothesis_map.waterfall.model_dump(mode="json"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "geo3d_eval.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/geo3d/artifacts"))
    args = parser.parse_args()
    report = run_evaluation(args.output)
    print(json.dumps(report["downstream_reachability"], indent=2))


if __name__ == "__main__":
    main()
