"""Strict P1 export adapter and operational/evaluator separation for PreserveBench-Industrial v2.

Exports:
  - v2/operational/manifest.json: Strict P1-compatible Manifest (active-perception episodes)
  - v2/operational/all_scenarios_manifest.json: All scenarios with declared schedules,
    equipment specs, support-surface/rating records, candidate offers, and SHA-256 digests
    (zero reference labels or reference geometry paths)
  - v2/operational/captures/<case_id>/<capture_id>.json: SpatialObservation payloads derived
    from calibrated registered depth observations
  - v2/evaluator/labels.json: Isolated evaluator-only ground-truth verdicts, blocking sets,
    schedule repair objectives, and support-surface/rating ground truth, bound by evaluator_sha256
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import Field

from preserve.active_perception.acquisition import AcquisitionOption
from preserve.active_perception.visibility import CalibratedOffer
from preserve.interfaces import CameraViewCandidate
from preserve.perception.rgbd import (
    FloorCheck,
    RegisteredDepthConfig,
    decode_optical_depth,
    observe_registered_depth,
)
from preserve.planning import LatticeMotionPlanner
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
    Schedule,
    ScheduledActivity,
    SpatialWorldState,
    UncertaintyReport,
)
from preserve.schemas.base import Contract, Identifier
from preserve.temporal import BlockingSetDiscovery
from preserve.world_model.fusion import FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene

FRAME = "site"
MODEL_ID = "holonomic-se2-v1"
EPOCH = datetime(2026, 12, 1, 7, 0, 0, tzinfo=UTC)

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class P1Capture(Contract):
    """P1-compatible capture digest reference."""

    id: Identifier
    sha256: Digest


class P1Case(Contract):
    """P1-compatible active-perception episode contract."""

    id: Identifier
    config: FusionConfig
    operation: EquipmentOperation
    schedule: Schedule
    initial: Annotated[tuple[P1Capture, ...], Field(min_length=1, max_length=8)]
    captures: Annotated[tuple[P1Capture, ...], Field(min_length=1, max_length=8)]
    offers: Annotated[tuple[AcquisitionOption, ...], Field(min_length=1, max_length=8)]


class P1Manifest(Contract):
    """P1-compatible benchmark manifest contract."""

    version: Annotated[int, Field(ge=1, le=1)]
    suite: Identifier
    episodes: Annotated[tuple[P1Case, ...], Field(min_length=1, max_length=100)]
    evaluator_sha256: Digest


def sha256_file(path: Path) -> str:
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


def _build_capture_payload(
    obs_dir: Path,
    fusion: FusionConfig,
    lx: float,
    ly: float,
    sequence: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    meta = json.loads((obs_dir / "observation_metadata.json").read_text(encoding="utf-8"))
    rgb_path = obs_dir / "rgb.png"
    npy_path = obs_dir / "depth.npy"
    rgb_sha = sha256_file(rgb_path)
    npy_sha = sha256_file(npy_path)
    assert rgb_sha == meta["files"]["rgb_png"]["sha256"], f"RGB digest mismatch in {obs_dir}"
    assert npy_sha == meta["files"]["depth_npy"]["sha256"], f"Depth digest mismatch in {obs_dir}"

    depth_m = decode_optical_depth(npy_path.read_bytes())
    k_mat = np.asarray(meta["intrinsics_matrix_K"], dtype=np.float64)
    c2w = np.asarray(meta["camera_to_site"], dtype=np.float64)
    checks = _derive_floor_checks(depth_m, k_mat, c2w, lx, ly)
    if len(checks) < 4:
        raise ValueError(f"Insufficient floor controls ({len(checks)}) in {obs_dir}")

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
            source_uri=f"observation://{meta['observation_id']}/observation_metadata.json",
            description="Calibrated camera intrinsics and site extrinsics.",
        ),
    )
    obs, _ = observe_registered_depth(
        depth_m,
        cfg,
        EvidenceReference(
            evidence_id=f"rgb-{meta['observation_id']}",
            source_uri=f"observation://{meta['observation_id']}/rgb.png",
            sha256=rgb_sha,
            description="Calibrated RGB observation.",
        ),
        EvidenceReference(
            evidence_id=f"depth-{meta['observation_id']}",
            source_uri=f"observation://{meta['observation_id']}/depth.npy",
            sha256=npy_sha,
            description="Float32 optical-axis depth observation.",
        ),
    )
    return obs.model_dump(mode="json"), {
        "camera_id": meta["camera_id"],
        "acquisition_cost": float(meta["acquisition_cost"]),
        "camera_to_site": meta["camera_to_site"],
        "world_to_camera": meta["world_to_camera"],
        "intrinsics_matrix_K": meta["intrinsics_matrix_K"],
        "image_width_px": int(depth_m.shape[1]),
        "image_height_px": int(depth_m.shape[0]),
        "rgb_sha256": rgb_sha,
        "depth_npy_sha256": npy_sha,
    }


def _build_operation(env: dict[str, Any], sid: str) -> EquipmentOperation:
    hx, hy = env["equipment_size_m"][0] / 2.0, env["equipment_size_m"][1] / 2.0
    return EquipmentOperation(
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


def _build_schedule(env: dict[str, Any], sc: dict[str, Any], sid: str) -> Schedule:
    wall_map = {"wall_a": env["wall_a"], "wall_b": env["wall_b"]}
    acts: list[ScheduledActivity] = []
    for a in sc["activities"]:
        eff: tuple[GeometryTransformation, ...] = ()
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
                    reschedule_penalty_per_s=int(a["reschedule_penalty_per_s"]),
                ),
                start_s=a["start_s"],
            )
        )
    if not acts:
        acts.append(
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="act_deliver",
                    name="Deliver Equipment",
                    duration_s=3600,
                    earliest_start_s=0,
                    latest_finish_s=100_000,
                    completion_effects=(),
                    reschedule_penalty_per_s=5,
                ),
                start_s=0,
            )
        )
    return Schedule(schedule_id=f"sched-{sid}", activities=tuple(acts))


def _build_support_and_rating_record(env: dict[str, Any], sc: dict[str, Any]) -> dict[str, Any]:
    cat = sc["category"]
    eid = env["env_id"]
    if cat == "raised_platform_ramp":
        return {
            "support_surface_id": f"{eid}_platform_ramp",
            "surface_type": "steel_deck_ramp_and_platform",
            "certified_load_kpa": None,
            "required_equipment_pressure_kpa": 18.5,
            "evidence_status": "unresolved_missing_evidence",
            "notes": "Platform structural load rating certificate not present in project record.",
        }
    if cat == "overhead_clearance_limitation":
        return {
            "support_surface_id": f"{eid}_main_slab",
            "surface_type": "reinforced_concrete_slab",
            "certified_load_kpa": 35.0,
            "required_equipment_pressure_kpa": 16.0,
            "overhead_clearance_m": 1.95,
            "equipment_height_m": env["equipment_size_m"][2],
            "evidence_status": "verified_from_structural_drawing",
            "notes": "Slab load verified; overhead soffit clearance below equipment height.",
        }
    return {
        "support_surface_id": f"{eid}_main_slab",
        "surface_type": "reinforced_concrete_slab",
        "certified_load_kpa": 35.0,
        "required_equipment_pressure_kpa": 16.0,
        "overhead_clearance_m": env["size_m"][2],
        "equipment_height_m": env["equipment_size_m"][2],
        "evidence_status": "verified_from_structural_drawing",
        "notes": "Slab load rating and vertical clearance verified for equipment transport.",
    }


def _reference_world_from_scene(
    ref_scene: dict[str, Any], fusion: FusionConfig, lx: float, ly: float
) -> SpatialWorldState:
    res = fusion.grid.resolution_m
    w_cells = fusion.grid.width_cells
    h_cells = fusion.grid.height_cells
    grid = [[OccupancyState.FREE for _ in range(w_cells)] for _ in range(h_cells)]
    from shapely.geometry import Point, Polygon

    obs_polys = [
        Polygon(o["footprint_polygon_m"]) for o in ref_scene["objects"] if o["is_obstacle"]
    ]
    for r in range(h_cells):
        cy = (r + 0.5) * res
        for c in range(w_cells):
            cx = (c + 0.5) * res
            pt = Point(cx, cy)
            if any(p.contains(pt) for p in obs_polys):
                grid[r][c] = OccupancyState.OCCUPIED
    return SpatialWorldState(
        world_id=f"{fusion.world_id}-ref",
        version=1,
        occupancy=MetricGrid(
            frame_id=FRAME,
            origin=MetricPoint(x_m=0.0, y_m=0.0),
            resolution_m=res,
            width_cells=w_cells,
            height_cells=h_cells,
            cells=tuple(tuple(row) for row in grid),
        ),
        obstacles=(),
        uncertainty=UncertaintyReport(assumptions=("Independent reference scene geometry.",)),
    )


def export_suite(
    *,
    suite_name: str,
    frozen: dict[str, Any],
    split_manifest: dict[str, Any],
    frozen_sha256: str,
    split_sha256: str,
    obs_root: Path,
    ref_root: Path,
    out_v2_root: Path,
) -> dict[str, Any]:
    op_root = out_v2_root / "operational"
    eval_root = out_v2_root / "evaluator"
    captures_root = op_root / "captures"
    captures_root.mkdir(parents=True, exist_ok=True)
    eval_root.mkdir(parents=True, exist_ok=True)

    envs = frozen["environments"]
    scenarios = frozen["scenarios"]
    planner = LatticeMotionPlanner()
    blocking_disc = BlockingSetDiscovery(planner, model_id=MODEL_ID)

    p1_cases: list[P1Case] = []
    all_episodes: list[dict[str, Any]] = []
    eval_labels: list[dict[str, Any]] = []
    seq = 0

    for sc in scenarios:
        eid = sc["env_id"]
        sid = sc["scenario_id"]
        env = envs[eid]
        lx, ly, _ = env["size_m"]
        res = env["grid_resolution_m"]
        w_cells = int(round(lx / res))
        h_cells = int(round(ly / res))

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
        operation = _build_operation(env, sid)
        schedule = _build_schedule(env, sc, sid)
        support_record = _build_support_and_rating_record(env, sc)

        case_cap_dir = captures_root / sid
        case_cap_dir.mkdir(parents=True, exist_ok=True)

        initial_caps: list[P1Capture] = []
        cand_caps: list[P1Capture] = []
        offers: list[AcquisitionOption] = []
        raw_obs_digests: dict[str, dict[str, str]] = {}
        cam_lookup = {c["camera_id"]: c for c in env["candidate_cameras"]}

        for cid in sc["initial_camera_ids"]:
            seq += 1
            obs_dir = obs_root / eid / sid / cid
            payload, cam_info = _build_capture_payload(obs_dir, fusion, lx, ly, seq)
            cap_path = case_cap_dir / f"{cid}.json"
            cap_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            initial_caps.append(P1Capture(id=cid, sha256=sha256_file(cap_path)))
            raw_obs_digests[cid] = {
                "rgb_sha256": cam_info["rgb_sha256"],
                "depth_npy_sha256": cam_info["depth_npy_sha256"],
            }

        for cid in sc["candidate_camera_ids"]:
            if cid in sc["initial_camera_ids"]:
                continue
            seq += 1
            obs_dir = obs_root / eid / sid / cid
            payload, cam_info = _build_capture_payload(obs_dir, fusion, lx, ly, seq)
            cap_path = case_cap_dir / f"{cid}.json"
            cap_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            cand_caps.append(P1Capture(id=cid, sha256=sha256_file(cap_path)))
            raw_obs_digests[cid] = {
                "rgb_sha256": cam_info["rgb_sha256"],
                "depth_npy_sha256": cam_info["depth_npy_sha256"],
            }

            k_mat = np.asarray(cam_info["intrinsics_matrix_K"], dtype=np.float64)
            w2c = np.asarray(cam_info["world_to_camera"], dtype=np.float64)
            proj = k_mat @ w2c[:3, :]
            cam_spec = cam_lookup[cid]
            offers.append(
                AcquisitionOption(
                    candidate=CameraViewCandidate(
                        candidate_id=cid,
                        frame_id=FRAME,
                        floor_position=MetricPoint(
                            x_m=float(cam_spec["position_m"][0]),
                            y_m=float(cam_spec["position_m"][1]),
                        ),
                        camera_height_m=float(cam_spec["position_m"][2]),
                        target_on_floor=MetricPoint(
                            x_m=float(cam_spec["target_m"][0]),
                            y_m=float(cam_spec["target_m"][1]),
                        ),
                        visibility_score=0.8 if "decision" in cid else 0.5,
                        rationale=f"Candidate camera {cid} for {sid}",
                    ),
                    usable_probability=0.95,
                    acquisition_cost=cam_info["acquisition_cost"],
                    human_declared_safe=True,
                    calibration=CalibratedOffer(
                        projection=tuple(tuple(float(v) for v in row) for row in proj),
                        width_px=cam_info["image_width_px"],
                        height_px=cam_info["image_height_px"],
                    ),
                )
            )

        if initial_caps and cand_caps and offers:
            p1_cases.append(
                P1Case(
                    id=sid,
                    config=fusion,
                    operation=operation,
                    schedule=schedule,
                    initial=tuple(initial_caps),
                    captures=tuple(cand_caps),
                    offers=tuple(offers),
                )
            )

        all_episodes.append(
            {
                "id": sid,
                "env_id": eid,
                "split": sc["split"],
                "category": sc["category"],
                "config": fusion.model_dump(mode="json"),
                "operation": operation.model_dump(mode="json"),
                "schedule": schedule.model_dump(mode="json"),
                "initial": [c.model_dump(mode="json") for c in initial_caps],
                "captures": [c.model_dump(mode="json") for c in cand_caps],
                "offers": [o.model_dump(mode="json") for o in offers],
                "raw_observation_digests": raw_obs_digests,
                "support_and_rating_record": support_record,
            }
        )

        # Evaluator-only independent reference assessment
        ref_scene = json.loads(
            (ref_root / eid / sid / "reference_scene.json").read_text(encoding="utf-8")
        )
        ref_world = _reference_world_from_scene(ref_scene, fusion, lx, ly)
        ref_plan = planner.assess(
            MotionQuery_or := __import__(
                "preserve.interfaces", fromlist=["MotionQuery"]
            ).MotionQuery(world=ref_world, operation=operation, model_id=MODEL_ID),
            timeout_s=5,
        )
        del MotionQuery_or

        expected_blocking_sets: list[list[str]] = []
        repair_obj: dict[str, Any] | None = None
        if sc["category"] in ("collective_future_obstruction", "irreversible_sequencing"):
            debt = blocking_disc.discover(
                ref_world, schedule, (operation,), max_order=2, timeout_s=15
            )
            expected_blocking_sets = [sorted(c.activity_ids) for c in debt.cut_sets]
            repair_obj = {
                "objective": "preserve_at_least_one_delivery_corridor_and_minimize_delay_penalty",
                "repair_feasible": bool(sc["expected_schedule_repair_feasible"]),
                "required_corridor_preservation": "wall_a_or_wall_b_deferred_past_delivery",
            }

        eval_labels.append(
            {
                "id": sid,
                "env_id": eid,
                "split": sc["split"],
                "category": sc["category"],
                "initial_reference_verdict": sc["expected_reference_verdict"],
                "post_acquisition_reference_verdict": sc["expected_reference_verdict"],
                "computed_reference_plan_verdict": ref_plan.verdict.value,
                "expected_blocking_sets": expected_blocking_sets,
                "expected_schedule_repair_feasible": sc["expected_schedule_repair_feasible"],
                "schedule_repair_objective": repair_obj,
                "support_surface_expected_status": support_record["evidence_status"],
            }
        )

    labels_doc = {
        "suite": suite_name,
        "frozen_benchmark_sha256": frozen_sha256,
        "split_manifest_sha256": split_sha256,
        "labels": eval_labels,
    }
    labels_path = eval_root / "labels.json"
    labels_path.write_text(json.dumps(labels_doc, indent=2) + "\n", encoding="utf-8")
    eval_sha = sha256_file(labels_path)

    p1_manifest = P1Manifest(
        version=1,
        suite=suite_name,
        episodes=tuple(p1_cases),
        evaluator_sha256=eval_sha,
    )
    (op_root / "manifest.json").write_text(
        json.dumps(p1_manifest.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )

    all_manifest_doc = {
        "version": 1,
        "suite": suite_name,
        "frozen_benchmark_sha256": frozen_sha256,
        "split_manifest_sha256": split_sha256,
        "evaluator_sha256": eval_sha,
        "episodes": all_episodes,
    }
    (op_root / "all_scenarios_manifest.json").write_text(
        json.dumps(all_manifest_doc, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "suite": suite_name,
        "p1_active_episodes": len(p1_cases),
        "total_episodes": len(all_episodes),
        "evaluator_sha256": eval_sha,
    }


def main() -> None:
    bench_root = Path(__file__).resolve().parents[1]
    frozen_path = bench_root / "configs" / "frozen_benchmark.json"
    split_path = bench_root / "configs" / "split_manifest.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
    frozen_sha = sha256_file(frozen_path)
    split_sha = sha256_file(split_path)
    assert frozen_sha == split_manifest["frozen_benchmark_sha256"]

    summary = export_suite(
        suite_name="preservebench_industrial_v2",
        frozen=frozen,
        split_manifest=split_manifest,
        frozen_sha256=frozen_sha,
        split_sha256=split_sha,
        obs_root=bench_root / "observations",
        ref_root=bench_root / "reference",
        out_v2_root=bench_root / "v2",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
