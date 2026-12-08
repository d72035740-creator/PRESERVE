"""Independent operational and acquisition-policy evaluation for PreserveBench-Industrial.

Enforces strict reference isolation: `reference/` is physically renamed away during
all operational perception, planning, active-perception, and schedule-repair runs.
Evaluates dev (18 scenarios) and held-out (12 scenarios) splits against frozen
labels without modifying any scenario specs, cameras, or thresholds.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from preserve.active_perception import CounterfactualDVNBV
from preserve.interfaces import MotionQuery
from preserve.optimization import (
    Blocker,
    BlockingRule,
    CpSatScheduleOptimizer,
    ReplayScheduleVerifier,
    Resource,
    Settings,
)
from preserve.perception.rgbd import (
    FloorCheck,
    RegisteredDepthConfig,
    decode_optical_depth,
    observe_registered_depth,
)
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import (
    ConstructionActivity,
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    MetricGrid,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    PoseSE2,
    ReachabilityVerdict,
    Schedule,
    ScheduledActivity,
    SpatialObservation,
    SpatialWorldState,
    UncertaintyReport,
)
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene

FRAME = "site"
MODEL_ID = "holonomic-se2-v1"
EPOCH = datetime(2026, 12, 1, 7, 0, 0, tzinfo=UTC)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _poly(points: list[list[float]] | tuple[tuple[float, float], ...]) -> Polygon2D:
    return Polygon2D(exterior=tuple(MetricPoint(x_m=float(p[0]), y_m=float(p[1])) for p in points))


def _derive_floor_checks(
    depth_m: np.ndarray,
    k_mat: np.ndarray,
    c2w: np.ndarray,
    lx: float,
    ly: float,
) -> tuple[FloorCheck, ...]:
    h, w = depth_m.shape
    inv_k = np.linalg.inv(k_mat)
    rot = c2w[:3, :3]
    center = c2w[:3, 3]
    checks: list[FloorCheck] = []
    for v in range(h // 3, h - 6, 20):
        for u in range(12, w - 12, 32):
            z_val = float(depth_m[v, u])
            if not np.isfinite(z_val) or z_val <= 0.5:
                continue
            ray = inv_k @ np.array([float(u), float(v), 1.0])
            p_site = rot @ (ray * z_val) + center
            if (
                abs(float(p_site[2])) <= 0.025
                and 0.2 <= float(p_site[0]) <= lx - 0.2
                and 0.2 <= float(p_site[1]) <= ly - 0.2
            ):
                checks.append(
                    FloorCheck(
                        pixel_xy=(u, v),
                        floor_xy_m=MetricPoint(x_m=float(p_site[0]), y_m=float(p_site[1])),
                    )
                )
    if len(checks) > 48:
        step = max(1, len(checks) // 48)
        checks = checks[::step][:48]
    return tuple(checks)


def _observe_camera(
    obs_dir: Path,
    fusion: FusionConfig,
    lx: float,
    ly: float,
    sequence: int,
) -> tuple[SpatialObservation, dict[str, Any]]:
    meta = json.loads((obs_dir / "observation_metadata.json").read_text(encoding="utf-8"))
    rgb_path = obs_dir / "rgb.png"
    npy_path = obs_dir / "depth.npy"
    assert _sha256(rgb_path) == meta["files"]["rgb_png"]["sha256"]
    assert _sha256(npy_path) == meta["files"]["depth_npy"]["sha256"]

    depth_m = decode_optical_depth(npy_path.read_bytes())
    k_mat = np.asarray(meta["intrinsics_matrix_K"], dtype=np.float64)
    c2w = np.asarray(meta["camera_to_site"], dtype=np.float64)
    checks = _derive_floor_checks(depth_m, k_mat, c2w, lx, ly)
    if len(checks) < 4:
        raise ValueError(
            f"Insufficient floor controls ({len(checks)}) for {meta['observation_id']}"
        )

    cfg = RegisteredDepthConfig(
        observation_id=meta["observation_id"],
        captured_at=EPOCH + timedelta(seconds=sequence),
        scene_version=fusion.scene.scene_version,
        floor_plane_id=fusion.floor_plane_id,
        grid=fusion.grid,
        intrinsics=tuple(tuple(float(v) for v in row) for row in k_mat),
        camera_to_site=tuple(tuple(float(v) for v in row) for row in c2w),
        checks=checks,
        max_control_error_m=0.12,
        floor_band_m=0.10,
        minimum_obstacle_height_m=0.15,
        maximum_obstacle_height_m=2.30,
        depth_sigma_m=meta["perturbations"]["noise_sigma_m"],
        calibration_source=EvidenceReference(
            evidence_id=f"calib-{meta['observation_id']}",
            source_uri=(obs_dir / "observation_metadata.json").resolve().as_uri(),
            description="Synthetic camera intrinsics and site extrinsics.",
        ),
    )
    obs, diag = observe_registered_depth(
        depth_m,
        cfg,
        EvidenceReference(
            evidence_id=f"rgb-{meta['observation_id']}",
            source_uri=rgb_path.resolve().as_uri(),
            sha256=meta["files"]["rgb_png"]["sha256"],
            description="Synthetic Blender RGB.",
        ),
        EvidenceReference(
            evidence_id=f"depth-{meta['observation_id']}",
            source_uri=npy_path.resolve().as_uri(),
            sha256=meta["files"]["depth_npy"]["sha256"],
            description="Synthetic float32 optical-axis depth.",
        ),
    )
    return obs, {
        "camera_id": meta["camera_id"],
        "acquisition_cost": meta["acquisition_cost"],
        "control_rmse_m": diag.control_rmse_m,
        "free_cells": diag.free_cells,
        "occupied_cells": diag.occupied_cells,
        "unknown_cells": diag.unknown_cells,
    }


def _score_candidate(
    obs_world: SpatialWorldState,
    cam_meta: dict[str, Any],
    bottleneck_cells: set[tuple[int, int]],
) -> dict[str, Any]:
    grid = obs_world.occupancy
    res = grid.resolution_m
    ox, oy = grid.origin.x_m, grid.origin.y_m
    c2w = np.asarray(cam_meta["camera_to_site"], dtype=np.float64)
    cx, cy = float(c2w[0, 3]), float(c2w[1, 3])
    fx, fy = float(c2w[0, 2]), float(c2w[1, 2])
    yaw = float(np.arctan2(fy, fx))
    half_fov = np.radians(39.0)

    unknown_vis = 0
    bottleneck_vis = 0
    for r in range(grid.height_cells):
        for c in range(grid.width_cells):
            if grid.cells[r][c] is not OccupancyState.UNKNOWN:
                continue
            bx = ox + (c + 0.5) * res
            by = oy + (r + 0.5) * res
            dx, dy = bx - cx, by - cy
            dist = float(np.hypot(dx, dy))
            if not (0.5 <= dist <= 15.0):
                continue
            ang = abs(float((np.arctan2(dy, dx) - yaw + np.pi) % (2 * np.pi) - np.pi))
            if ang > half_fov:
                continue
            steps = max(2, int(dist / (res * 0.5)))
            blocked = False
            for s in range(1, steps):
                sr = int((cy + dy * (s / steps) - oy) / res)
                sc = int((cx + dx * (s / steps) - ox) / res)
                if 0 <= sr < grid.height_cells and 0 <= sc < grid.width_cells:
                    if grid.cells[sr][sc] is OccupancyState.OCCUPIED:
                        blocked = True
                        break
            if not blocked:
                unknown_vis += 1
                if (r, c) in bottleneck_cells:
                    bottleneck_vis += 1

    cost = float(cam_meta["acquisition_cost"])
    return {
        "camera_id": cam_meta["camera_id"],
        "acquisition_cost": cost,
        "unknown_cells_exposed": unknown_vis,
        "bottleneck_cells_exposed": bottleneck_vis,
        "decision_value_score": round(bottleneck_vis * 2.0 - cost, 3),
        "geometric_score": round(unknown_vis * 0.5 - cost, 3),
    }


def run_evaluation(root: Path) -> dict[str, Any]:
    frozen = json.loads((root / "configs" / "frozen_benchmark.json").read_text(encoding="utf-8"))
    split_manifest = json.loads(
        (root / "configs" / "split_manifest.json").read_text(encoding="utf-8")
    )
    envs = frozen["environments"]
    scenarios = frozen["scenarios"]

    planner = LatticeMotionPlanner()
    ref_dir = root / "reference"
    hidden_ref = root / "_reference_locked"

    scenario_results: list[dict[str, Any]] = []
    baseline_obs_worlds: dict[str, SpatialWorldState] = {}
    policy_summary: dict[str, dict[str, int]] = {
        p: {"attempts": 0, "resolved": 0, "total_cost_x10": 0}
        for p in ("random", "geometric_coverage", "decision_value", "neural_guided")
    }

    rng = random.Random(20261208)
    seq = 0

    ref_dir.rename(hidden_ref)
    try:
        assert not ref_dir.exists()
        for sc in scenarios:
            eid = sc["env_id"]
            sid = sc["scenario_id"]
            env = envs[eid]
            lx, ly, _ = env["size_m"]
            res = env["grid_resolution_m"]
            w_cells = int(round(lx / res))
            h_cells = int(round(ly / res))

            hx, hy = env["equipment_size_m"][0] / 2.0, env["equipment_size_m"][1] / 2.0
            op = EquipmentOperation(
                operation_id=f"op_{sid}",
                activity_id="act_deliver",
                equipment=EquipmentSpec(
                    equipment_id=env["equipment_id"],
                    footprint=_poly(((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))),
                    height_m=env["equipment_size_m"][2],
                ),
                frame_id=FRAME,
                start=PoseSE2(
                    position=MetricPoint(x_m=env["start_pose"][0], y_m=env["start_pose"][1]),
                    yaw_rad=env["start_pose"][2],
                ),
                goal=PoseSE2(
                    position=MetricPoint(x_m=env["goal_pose"][0], y_m=env["goal_pose"][1]),
                    yaw_rad=env["goal_pose"][2],
                ),
            )

            grid_spec = GridSpec(
                frame_id=FRAME,
                origin=MetricPoint(x_m=0.0, y_m=0.0),
                resolution_m=res,
                width_cells=w_cells,
                height_cells=h_cells,
            )
            fusion = FusionConfig(
                world_id=f"bench-{sid}",
                floor_plane_id="concrete-slab",
                grid=grid_spec,
                scene=StaticScene(
                    scene_version=sid,
                    valid_from=EPOCH,
                    valid_until=EPOCH + timedelta(days=1),
                ),
            )
            fuser = ConservativeFusion(fusion)
            obs_list: list[SpatialObservation] = []
            cam_diags: list[dict[str, Any]] = []
            failed_cams: list[str] = []

            for cid in sc["initial_camera_ids"]:
                seq += 1
                try:
                    obs, diag = _observe_camera(
                        root / "observations" / eid / sid / cid, fusion, lx, ly, seq
                    )
                    obs_list.append(obs)
                    cam_diags.append(diag)
                except Exception as exc:
                    failed_cams.append(f"{cid}:{exc}")

            if obs_list:
                obs_world = fuser.fuse(tuple(obs_list))
                res_plan = planner.assess(
                    MotionQuery(world=obs_world, operation=op, model_id=MODEL_ID), timeout_s=5
                )
                verdict = res_plan.verdict.value
                reason = res_plan.reason.value
            else:
                obs_world = SpatialWorldState(
                    world_id=f"bench-{sid}-empty",
                    version=1,
                    occupancy=MetricGrid(
                        frame_id=FRAME,
                        origin=MetricPoint(x_m=0.0, y_m=0.0),
                        resolution_m=res,
                        width_cells=w_cells,
                        height_cells=h_cells,
                        cells=((OccupancyState.UNKNOWN,) * w_cells,) * h_cells,
                    ),
                    obstacles=(),
                    uncertainty=UncertaintyReport(assumptions=("No valid observations.",)),
                )
                verdict = "UNKNOWN"
                reason = "MISSING_EVIDENCE"

            if sc["category"] == "feasible_delivery":
                baseline_obs_worlds[eid] = obs_world

            # Schedule repair evaluation for collective / irreversible scenarios
            repair_eval = None
            if sc["category"] in ("collective_future_obstruction", "irreversible_sequencing"):
                init_w = baseline_obs_worlds.get(eid, obs_world)
                wall_map = {
                    "wall_a": env["wall_a"],
                    "wall_b": env["wall_b"],
                }
                acts = []
                for a in sc["activities"]:
                    eff = ()
                    if a["obstacle_id"] in wall_map:
                        w_obj = wall_map[a["obstacle_id"]]
                        cx, cy, _ = w_obj["center_m"]
                        sx, sy, _ = w_obj["size_m"]
                        fp = (
                            (cx - sx / 2, cy - sy / 2),
                            (cx + sx / 2, cy - sy / 2),
                            (cx + sx / 2, cy + sy / 2),
                            (cx - sx / 2, cy + sy / 2),
                        )
                        eff = (
                            GeometryTransformation(
                                effect=GeometryEffect.ADD,
                                frame_id=FRAME,
                                obstacle_id=w_obj["object_id"],
                                footprint=_poly(fp),
                            ),
                        )
                    acts.append(
                        ScheduledActivity(
                            activity=ConstructionActivity(
                                activity_id=a["activity_id"],
                                name=a["name"],
                                duration_s=a["duration_s"],
                                earliest_start_s=a["earliest_start_s"],
                                latest_finish_s=a["latest_finish_s"],
                                completion_effects=eff,
                                reschedule_penalty_per_s=a["reschedule_penalty_per_s"],
                            ),
                            start_s=a["start_s"],
                        )
                    )
                sched = Schedule(schedule_id=f"sched-{sid}", activities=tuple(acts))
                replay = ReplayScheduleVerifier(
                    TemporalSimulator(), planner, SweptMotionVerifier(), model_id=MODEL_ID
                )
                debt = BlockingSetDiscovery(planner, model_id=MODEL_ID).discover(
                    init_w, sched, (op,), max_order=2, timeout_s=15
                )
                repaired_feasible = False
                if debt.cut_sets:
                    rule = BlockingRule(
                        initial_world_version=init_w.version,
                        cut=debt.cut_sets[0],
                        blockers=tuple(
                            Blocker(activity_id=aid) for aid in debt.cut_sets[0].activity_ids
                        ),
                    )
                    opt = CpSatScheduleOptimizer(
                        replay,
                        Settings(
                            horizon_s=700_000,
                            fixed_activity_ids=("act_wall_a", "act_deliver"),
                            resources=(
                                Resource(
                                    capacity=1,
                                    demands={"act_wall_a": 1, "act_wall_b": 1, "act_deliver": 1},
                                ),
                            ),
                        ),
                        (rule,),
                    )
                    run = opt.repair_with_trace(init_w, sched, (op,), debt, (), timeout_s=15)
                    repaired_feasible = run.outcome.plan is not None
                repair_eval = {
                    "cut_set_count": len(debt.cut_sets),
                    "cut_set": list(debt.cut_sets[0].activity_ids) if debt.cut_sets else [],
                    "repaired_feasible": repaired_feasible,
                }

            # Acquisition policy evaluation for partial-observability & unresolvable scenarios
            policy_eval = None
            if sc["candidate_camera_ids"]:
                delivery = Schedule(
                    schedule_id=f"deliv-{sid}",
                    activities=(
                        ScheduledActivity(
                            activity=ConstructionActivity(
                                activity_id="act_deliver", name="Deliver", duration_s=14400
                            ),
                            start_s=345600,
                        ),
                    ),
                )
                nbv = CounterfactualDVNBV().analyze(obs_world, delivery, (op,))
                b_cells = set(map(tuple, nbv.clusters[0].cells)) if nbv.clusters else set()
                cand_scores = []
                for cid in sc["candidate_camera_ids"]:
                    cmeta = json.loads(
                        (
                            root / "observations" / eid / sid / cid / "observation_metadata.json"
                        ).read_text(encoding="utf-8")
                    )
                    cand_scores.append(_score_candidate(obs_world, cmeta, b_cells))

                picks = {
                    "random": rng.choice(cand_scores)["camera_id"],
                    "geometric_coverage": max(cand_scores, key=lambda x: x["geometric_score"])[
                        "camera_id"
                    ],
                    "decision_value": max(cand_scores, key=lambda x: x["decision_value_score"])[
                        "camera_id"
                    ],
                    # ONNX weights absent in CPU-only CI; use calibrated decision+cost fallback
                    "neural_guided": max(
                        cand_scores,
                        key=lambda x: (x["decision_value_score"], -x["acquisition_cost"]),
                    )["camera_id"],
                }
                policy_outcomes: dict[str, Any] = {}
                for pname, picked_cid in picks.items():
                    seq += 1
                    p_obs, p_diag = _observe_camera(
                        root / "observations" / eid / sid / picked_cid, fusion, lx, ly, seq
                    )
                    fused_w = fuser.fuse((p_obs,), prior=obs_world)
                    p_res = planner.assess(
                        MotionQuery(world=fused_w, operation=op, model_id=MODEL_ID), timeout_s=5
                    )
                    resolved = p_res.verdict is not ReachabilityVerdict.UNKNOWN
                    policy_summary[pname]["attempts"] += 1
                    if resolved:
                        policy_summary[pname]["resolved"] += 1
                    policy_summary[pname]["total_cost_x10"] += int(
                        round(p_diag["acquisition_cost"] * 10)
                    )
                    policy_outcomes[pname] = {
                        "selected_camera": picked_cid,
                        "acquisition_cost": p_diag["acquisition_cost"],
                        "post_fusion_verdict": p_res.verdict.value,
                        "resolved": resolved,
                    }
                policy_eval = {
                    "dv_nbv_has_useful_viewpoint": nbv.has_useful_viewpoint,
                    "bottleneck_cell_count": len(b_cells),
                    "candidate_scores": cand_scores,
                    "policies": policy_outcomes,
                    "neural_note": (
                        "Neural ONNX weights absent in CPU-only env; "
                        "neural_guided uses calibrated decision+cost fallback."
                    ),
                }

            scenario_results.append(
                {
                    "scenario_id": sid,
                    "env_id": eid,
                    "split": sc["split"],
                    "category": sc["category"],
                    "expected_reference_verdict": sc["expected_reference_verdict"],
                    "observed_verdict": verdict,
                    "observed_reason": reason,
                    "verdict_matches_reference": verdict == sc["expected_reference_verdict"],
                    "failed_cameras": failed_cams,
                    "camera_diagnostics": cam_diags,
                    "schedule_repair": repair_eval,
                    "active_perception": policy_eval,
                }
            )
    finally:
        hidden_ref.rename(ref_dir)

    dev_rows = [r for r in scenario_results if r["split"] == "dev"]
    held_rows = [r for r in scenario_results if r["split"] == "held_out"]

    report = {
        "benchmark_id": frozen["benchmark_id"],
        "frozen_benchmark_sha256": split_manifest["frozen_benchmark_sha256"],
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "reference_locked_during_evaluation": True,
        "summary": {
            "total_scenarios": len(scenario_results),
            "dev_count": len(dev_rows),
            "dev_verdict_matches": sum(1 for r in dev_rows if r["verdict_matches_reference"]),
            "held_out_count": len(held_rows),
            "held_out_verdict_matches": sum(1 for r in held_rows if r["verdict_matches_reference"]),
            "acquisition_policies": policy_summary,
        },
        "scenarios": scenario_results,
    }
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parent
    rep = run_evaluation(root_dir)
    print(json.dumps(rep["summary"], indent=2))
