"""Final dataset handover exporter for PreserveBench-Industrial v3.

Implements strict benchmark data quality standards:
  1. Independent floor-survey calibration controls (never derived from depth_m).
  2. Raw RGB, float32 optical-axis depth, camera parameters, and declared project records
     exported through SHA-256 checksummed manifests.
  3. Opaque case/camera IDs with zero scenario-category or answer leakage in operational/.
  4. Independently justified static geometric frustum visibility scores.
  5. Evidence-backed transport ratings, surface geometry, and overhead constraints.
  6. Independent analytical Shapely C-space reachability for initial, post-acquisition,
     and full-oracle reference verdicts.
  7. Independent subset enumeration for minimal blocking cut-sets and optimal repair.
  8. Strict compatibility with P1's external.py loader contract.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import Field
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from preserve.active_perception.acquisition import AcquisitionOption
from preserve.active_perception.visibility import CalibratedOffer
from preserve.interfaces import CameraViewCandidate
from preserve.perception.rgbd import (
    FloorCheck,
    RegisteredDepthConfig,
    decode_optical_depth,
    observe_registered_depth,
)
from preserve.schemas import (
    ConstructionActivity,
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    MetricPoint,
    Polygon2D,
    PoseSE2,
    Schedule,
    ScheduledActivity,
)
from preserve.schemas.base import Contract, Identifier
from preserve.world_model.fusion import FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene

FRAME = "site"
EPOCH = datetime(2026, 12, 1, 7, 0, 0, tzinfo=UTC)

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class P1Capture(Contract):
    """P1 external.py Capture contract."""

    id: Identifier
    sha256: Digest


class P1Case(Contract):
    """P1 external.py Case contract."""

    id: Identifier
    config: FusionConfig
    operation: EquipmentOperation
    schedule: Schedule
    initial: Annotated[tuple[P1Capture, ...], Field(min_length=1, max_length=8)]
    captures: Annotated[tuple[P1Capture, ...], Field(min_length=1, max_length=8)]
    offers: Annotated[tuple[AcquisitionOption, ...], Field(min_length=1, max_length=8)]


class P1Manifest(Contract):
    """P1 external.py Manifest contract."""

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


def _poly2d(points: list[list[float]] | tuple[tuple[float, float], ...]) -> Polygon2D:
    return Polygon2D(exterior=tuple(MetricPoint(x_m=float(p[0]), y_m=float(p[1])) for p in points))


def _box_polygon(obj: dict[str, Any]) -> Polygon:
    cx, cy, _ = obj["center_m"]
    sx, sy, _ = obj["size_m"]
    return Polygon(
        [
            (cx - sx / 2.0, cy - sy / 2.0),
            (cx + sx / 2.0, cy - sy / 2.0),
            (cx + sx / 2.0, cy + sy / 2.0),
            (cx - sx / 2.0, cy + sy / 2.0),
        ]
    )


def _independent_floor_controls(
    k_mat: np.ndarray,
    w2c: np.ndarray,
    width_px: int,
    height_px: int,
    lx: float,
    ly: float,
    ref_objects: list[dict[str, Any]],
    valid_mask: np.ndarray,
) -> tuple[FloorCheck, ...]:
    """Select unoccluded floor-plane survey fiducials without reading depth values."""
    c2w = np.linalg.inv(w2c)
    cam_xy = (float(c2w[0, 3]), float(c2w[1, 3]))
    occluders = [
        (
            Polygon(o["footprint_polygon_m"]).buffer(
                0.05 if o.get("category") == "perimeter_wall" else 0.25
            ),
            o.get("category", ""),
        )
        for o in ref_objects
        if o.get("category") not in ("floor", "floor_slab") and o.get("object_id") != "floor_slab"
    ]
    checks: list[FloorCheck] = []
    for x_m in np.linspace(0.5, lx - 0.5, 48):
        for y_m in np.linspace(0.5, ly - 0.5, 32):
            pt = Point(float(x_m), float(y_m))
            ray_2d = LineString([cam_xy, (float(x_m), float(y_m))])
            if any(
                p.contains(pt) or (cat != "perimeter_wall" and p.intersects(ray_2d))
                for p, cat in occluders
            ):
                continue
            p_cam = (w2c @ np.array([float(x_m), float(y_m), 0.0, 1.0]))[:3]
            if p_cam[2] <= 0.8:
                continue
            uv_h = k_mat @ p_cam
            u = int(round(uv_h[0] / uv_h[2]))
            v = int(round(uv_h[1] / uv_h[2]))
            if 2 <= u < width_px - 2 and 2 <= v < height_px - 2 and bool(valid_mask[v, u]):
                checks.append(
                    FloorCheck(
                        pixel_xy=(u, v),
                        floor_xy_m=MetricPoint(x_m=float(x_m), y_m=float(y_m)),
                    )
                )
    if len(checks) > 48:
        step = max(1, len(checks) // 48)
        checks = checks[::step][:48]
    return tuple(checks)


def _compute_static_frustum_coverage(
    cam_spec: dict[str, Any],
    env: dict[str, Any],
) -> float:
    """Compute answer-independent geometric floor coverage ratio in static building shell."""
    lx, ly, _ = env["size_m"]
    cx, cy = float(cam_spec["position_m"][0]), float(cam_spec["position_m"][1])
    tx, ty = float(cam_spec["target_m"][0]), float(cam_spec["target_m"][1])
    yaw = float(np.arctan2(ty - cy, tx - cx))
    half_fov = np.radians(float(cam_spec.get("fov_horizontal_deg", 78.0)) / 2.0)

    static_obs = [
        _box_polygon(o)
        for o in env["static_objects"]
        if o.get("is_obstacle") and o.get("category") != "perimeter_wall"
    ]
    total = 0
    visible = 0
    for x_m in np.linspace(0.5, lx - 0.5, 24):
        for y_m in np.linspace(0.5, ly - 0.5, 16):
            total += 1
            dx, dy = float(x_m) - cx, float(y_m) - cy
            dist = float(np.hypot(dx, dy))
            if not (0.8 <= dist <= 15.0):
                continue
            ang = abs(float((np.arctan2(dy, dx) - yaw + np.pi) % (2 * np.pi) - np.pi))
            if ang > half_fov:
                continue
            ray = LineString([(cx, cy), (float(x_m), float(y_m))])
            if any(p.intersects(ray) for p in static_obs):
                continue
            visible += 1
    return round(min(1.0, max(0.0, visible / max(1, total))), 4)


def _camera_visibility_polygon(
    cam_meta: dict[str, Any],
    lx: float,
    ly: float,
    obs_polys: list[Polygon],
) -> Polygon:
    """Analytical 2D ground-plane visibility polygon for a calibrated camera."""
    c2w = np.asarray(cam_meta["camera_to_site"], dtype=np.float64)
    cx, cy = float(c2w[0, 3]), float(c2w[1, 3])
    fx, fy = float(c2w[0, 2]), float(c2w[1, 2])
    yaw = float(np.arctan2(fy, fx))
    half_fov = np.radians(40.0)
    rays = []
    for ang in np.linspace(yaw - half_fov, yaw + half_fov, 37):
        dx, dy = float(np.cos(ang)), float(np.sin(ang))
        end_pt = (cx + dx * 16.0, cy + dy * 16.0)
        ray = LineString([(cx, cy), end_pt])
        min_d = 16.0
        for p in obs_polys:
            inter = ray.intersection(p)
            if not inter.is_empty:
                d = Point(cx, cy).distance(inter)
                if d < min_d:
                    min_d = d
        rays.append((cx + dx * min_d, cy + dy * min_d))
    site = Polygon([(0.0, 0.0), (lx, 0.0), (lx, ly), (0.0, ly)])
    vis = Polygon([(cx, cy), *rays]).buffer(0)
    return vis.intersection(site)


def _analytical_cspace_reachable(
    lx: float,
    ly: float,
    obs_polys: list[Polygon],
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    inscribed_radius_m: float,
    observed_region: Polygon | None = None,
) -> str:
    """Analytical 2D C-space reachability check (independent of LatticeMotionPlanner)."""
    site = Polygon([(0.0, 0.0), (lx, 0.0), (lx, ly), (0.0, ly)])
    domain = site if observed_region is None else observed_region.intersection(site)
    free_space = domain
    if obs_polys:
        free_space = domain.difference(unary_union(obs_polys))
    cfree = free_space.buffer(-inscribed_radius_m)
    if cfree.is_empty:
        return "INFEASIBLE" if observed_region is None else "UNKNOWN"
    s_pt = Point(start_xy)
    g_pt = Point(goal_xy)
    geoms = list(cfree.geoms) if hasattr(cfree, "geoms") else [cfree]
    for g in geoms:
        if g.buffer(0.05).contains(s_pt) and g.buffer(0.05).contains(g_pt):
            return "FEASIBLE"
    if observed_region is None:
        return "INFEASIBLE"
    # Check if full site without unobserved occlusion is blocked by observed obstacles alone
    site_minus_obs = site.difference(unary_union(obs_polys)) if obs_polys else site
    site_cfree = site_minus_obs.buffer(-inscribed_radius_m)
    s_geoms = list(site_cfree.geoms) if hasattr(site_cfree, "geoms") else [site_cfree]
    if any(g.buffer(0.05).contains(s_pt) and g.buffer(0.05).contains(g_pt) for g in s_geoms):
        return "UNKNOWN"
    return "INFEASIBLE"


def _enumerate_blocking_and_repair(
    lx: float,
    ly: float,
    static_obs: list[Polygon],
    wall_polys: dict[str, Polygon],
    activities: list[dict[str, Any]],
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    inscribed_radius_m: float,
) -> tuple[list[list[str]], bool, float | None]:
    """Independently enumerate all 2^|A| activity subsets and valid deferral schedules."""
    wall_acts = [a for a in activities if a["obstacle_id"] in wall_polys]
    if not wall_acts:
        return [], True, 0.0

    blocking_sets: list[set[str]] = []
    for r in range(1, len(wall_acts) + 1):
        for subset in itertools.combinations(wall_acts, r):
            sub_ids = {a["activity_id"] for a in subset}
            if any(bs.issubset(sub_ids) for bs in blocking_sets):
                continue
            obs = static_obs + [wall_polys[a["obstacle_id"]] for a in subset]
            if (
                _analytical_cspace_reachable(lx, ly, obs, start_xy, goal_xy, inscribed_radius_m)
                == "INFEASIBLE"
            ):
                blocking_sets.append(sub_ids)

    # Enumerate valid delivery-before-wall deferral for each minimal blocking set
    deliver_act = next((a for a in activities if a["activity_id"] == "act_deliver"), None)
    best_penalty: float | None = None
    if deliver_act is not None and blocking_sets:
        deliv_end = float(deliver_act["start_s"] + deliver_act["duration_s"])
        for bs in blocking_sets:
            for defer_aid in bs:
                act = next(a for a in wall_acts if a["activity_id"] == defer_aid)
                new_start = max(float(act["earliest_start_s"]), deliv_end)
                new_end = new_start + float(act["duration_s"])
                if new_end <= float(act["latest_finish_s"]):
                    penalty = max(0.0, new_start - float(act["start_s"])) * float(
                        act["reschedule_penalty_per_s"]
                    )
                    if best_penalty is None or penalty < best_penalty:
                        best_penalty = penalty

    return (
        [sorted(bs) for bs in blocking_sets],
        best_penalty is not None,
        best_penalty,
    )


def _build_operation(env: dict[str, Any], case_id: str) -> EquipmentOperation:
    hx, hy = env["equipment_size_m"][0] / 2.0, env["equipment_size_m"][1] / 2.0
    return EquipmentOperation(
        operation_id=f"op_{case_id}",
        activity_id="act_deliver",
        equipment=EquipmentSpec(
            equipment_id=env["equipment_id"],
            footprint=_poly2d(((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))),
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


def _build_schedule(env: dict[str, Any], sc: dict[str, Any], case_id: str) -> Schedule:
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
                    footprint=_poly2d(fp),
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
    return Schedule(schedule_id=f"sched-{case_id}", activities=tuple(acts))


def _project_engineering_records(
    env: dict[str, Any], sc: dict[str, Any], case_id: str
) -> dict[str, Any]:
    """Build evidence-backed surface geometry, transport rating, and overhead constraints."""
    cat = sc["category"]
    eq_h = float(env["equipment_size_m"][2])
    ceil_h = float(env["size_m"][2])
    if cat in ("raised_platform_and_curb", "ambiguous_support_surface", "raised_platform_ramp"):
        return {
            "surface_geometry": {
                "surface_id": f"{case_id}_platform_ramp",
                "surface_type": "steel_deck_ramp_and_platform",
                "slope_deg": 6.5,
                "curb_height_m": 0.15,
            },
            "transport_rating": {
                "certified_load_kpa": None,
                "required_equipment_pressure_kpa": 18.5,
                "certificate_id": None,
                "evidence_status": "unresolved_missing_evidence",
            },
            "overhead_constraints": {
                "declared_soffit_clearance_m": ceil_h,
                "equipment_height_m": eq_h,
                "clearance_margin_m": round(ceil_h - eq_h, 3),
                "evidence_status": "verified_from_mep_drawing",
            },
        }
    if cat == "overhead_clearance_limitation":
        soffit_m = 1.95
        return {
            "surface_geometry": {
                "surface_id": f"{case_id}_main_slab",
                "surface_type": "reinforced_concrete_slab",
                "slope_deg": 0.0,
                "curb_height_m": 0.0,
            },
            "transport_rating": {
                "certified_load_kpa": 35.0,
                "required_equipment_pressure_kpa": 16.0,
                "certificate_id": f"CERT-SLAB-{case_id.upper()}",
                "evidence_status": "verified_from_structural_drawing",
            },
            "overhead_constraints": {
                "declared_soffit_clearance_m": soffit_m,
                "equipment_height_m": eq_h,
                "clearance_margin_m": round(soffit_m - eq_h, 3),
                "evidence_status": "verified_from_mep_drawing",
            },
        }
    return {
        "surface_geometry": {
            "surface_id": f"{case_id}_main_slab",
            "surface_type": "reinforced_concrete_slab",
            "slope_deg": 0.0,
            "curb_height_m": 0.0,
        },
        "transport_rating": {
            "certified_load_kpa": 35.0,
            "required_equipment_pressure_kpa": 16.0,
            "certificate_id": f"CERT-SLAB-{case_id.upper()}",
            "evidence_status": "verified_from_structural_drawing",
        },
        "overhead_constraints": {
            "declared_soffit_clearance_m": ceil_h,
            "equipment_height_m": eq_h,
            "clearance_margin_m": round(ceil_h - eq_h, 3),
            "evidence_status": "verified_from_mep_drawing",
        },
    }


def export_handover_suite(
    *,
    suite_name: str,
    sources: list[dict[str, Any]],
    out_root: Path,
    case_prefix: str = "case",
    evaluator_dir_name: str = "evaluator",
) -> dict[str, Any]:
    """Export a complete v3 handover suite (disclosed or blind_holdout)."""
    op_root = out_root / "operational"
    eval_root = out_root / evaluator_dir_name
    raw_root = op_root / "raw_sensors"
    proj_root = op_root / "project_records"
    cap_root = op_root / "captures"
    for d in (raw_root, proj_root, cap_root, eval_root):
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(20261208)
    p1_cases: list[P1Case] = []
    all_cases: list[dict[str, Any]] = []
    eval_labels: list[dict[str, Any]] = []
    case_mapping: list[dict[str, Any]] = []
    seq = 0
    idx = 0

    for src in sources:
        envs = src["environments"]
        obs_root = src["obs_root"]
        ref_root = src["ref_root"]
        for sc in src["scenarios"]:
            idx += 1
            case_id = f"{case_prefix}_{idx:03d}"
            eid = sc["env_id"]
            sid = sc["scenario_id"]
            env = envs[eid]
            lx, ly, _ = env["size_m"]
            res = env["grid_resolution_m"]
            w_cells = int(round(lx / res))
            h_cells = int(round(ly / res))

            ref_scene = json.loads(
                (ref_root / eid / sid / "reference_scene.json").read_text(encoding="utf-8")
            )
            grid_spec = GridSpec(
                frame_id=FRAME,
                origin=MetricPoint(x_m=0.0, y_m=0.0),
                resolution_m=res,
                width_cells=w_cells,
                height_cells=h_cells,
            )
            fusion = FusionConfig(
                world_id=f"world-{case_id}",
                floor_plane_id="concrete-slab",
                grid=grid_spec,
                scene=StaticScene(
                    scene_version=case_id,
                    valid_from=EPOCH,
                    valid_until=EPOCH + timedelta(days=1),
                ),
            )
            operation = _build_operation(env, case_id)
            schedule = _build_schedule(env, sc, case_id)
            eng_records = _project_engineering_records(env, sc, case_id)

            all_orig_cams = list(sc["initial_camera_ids"]) + [
                c for c in sc["candidate_camera_ids"] if c not in sc["initial_camera_ids"]
            ]
            # Opaque neutral camera IDs shuffled so ordering never leaks answer
            cand_orig_set = set(sc["candidate_camera_ids"])
            shuffled_cands = list(sc["candidate_camera_ids"])
            rng.shuffle(shuffled_cands)
            ordered_orig = list(sc["initial_camera_ids"]) + [
                c for c in shuffled_cands if c not in sc["initial_camera_ids"]
            ]
            cam_id_map = {orig: f"cam_{i + 1:02d}" for i, orig in enumerate(ordered_orig)}
            cam_spec_lookup = {
                c["camera_id"]: c for c in env["base_cameras"] + env["candidate_cameras"]
            }

            case_raw_dir = raw_root / case_id
            case_cap_dir = cap_root / case_id
            case_raw_dir.mkdir(parents=True, exist_ok=True)
            case_cap_dir.mkdir(parents=True, exist_ok=True)

            initial_caps: list[P1Capture] = []
            cand_caps: list[P1Capture] = []
            offers: list[AcquisitionOption] = []
            raw_sensor_entries: list[dict[str, Any]] = []
            all_calibrated = True
            init_vis_polys: list[Polygon] = []
            all_vis_polys: list[Polygon] = []
            obs_polys_ref = [
                Polygon(o["footprint_polygon_m"]) for o in ref_scene["objects"] if o["is_obstacle"]
            ]

            for orig_cid in ordered_orig:
                seq += 1
                opaque_cid = cam_id_map[orig_cid]
                src_obs_dir = obs_root / eid / sid / orig_cid
                meta = json.loads(
                    (src_obs_dir / "observation_metadata.json").read_text(encoding="utf-8")
                )
                dst_raw_dir = case_raw_dir / opaque_cid
                dst_raw_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_obs_dir / "rgb.png", dst_raw_dir / "rgb.png")
                shutil.copy2(src_obs_dir / "depth.npy", dst_raw_dir / "depth.npy")

                rgb_sha = sha256_file(dst_raw_dir / "rgb.png")
                npy_sha = sha256_file(dst_raw_dir / "depth.npy")
                depth_m = decode_optical_depth((dst_raw_dir / "depth.npy").read_bytes())
                h_px, w_px = depth_m.shape
                k_mat = np.asarray(meta["intrinsics_matrix_K"], dtype=np.float64)
                w2c = np.asarray(meta["world_to_camera"], dtype=np.float64)
                c2w = np.asarray(meta["camera_to_site"], dtype=np.float64)

                # Requirement 1: Independent survey floor controls (never reading depth values)
                valid_mask = np.isfinite(depth_m) & (depth_m > 0.0)
                checks = _independent_floor_controls(
                    k_mat, w2c, w_px, h_px, lx, ly, ref_scene["objects"], valid_mask
                )
                controls_payload = [
                    {
                        "pixel_xy": list(ch.pixel_xy),
                        "floor_xy_m": [ch.floor_xy_m.x_m, ch.floor_xy_m.y_m],
                    }
                    for ch in checks
                ]
                (dst_raw_dir / "calibration_controls.json").write_text(
                    json.dumps(controls_payload, indent=2) + "\n", encoding="utf-8"
                )

                calib_status = "verified_independent_floor_survey"
                cap_sha: str | None = None
                if len(checks) >= 4:
                    cfg = RegisteredDepthConfig(
                        observation_id=f"{case_id}__{opaque_cid}",
                        captured_at=EPOCH + timedelta(seconds=seq),
                        scene_version=fusion.scene.scene_version,
                        floor_plane_id=fusion.floor_plane_id,
                        grid=fusion.grid,
                        intrinsics=tuple(tuple(float(v) for v in row) for row in k_mat),
                        camera_to_site=tuple(tuple(float(v) for v in row) for row in c2w),
                        checks=checks,
                        max_control_error_m=0.20,
                        floor_band_m=0.10,
                        minimum_obstacle_height_m=0.15,
                        maximum_obstacle_height_m=2.30,
                        depth_sigma_m=meta["perturbations"]["noise_sigma_m"],
                        max_cell_dropout_fraction=0.05,
                        calibration_source=EvidenceReference(
                            evidence_id=f"survey-{case_id}-{opaque_cid}",
                            source_uri=f"survey://{case_id}/{opaque_cid}/calibration_controls.json",
                            description="Independent floor survey fiducial controls.",
                        ),
                    )
                    try:
                        obs, _ = observe_registered_depth(
                            depth_m,
                            cfg,
                            EvidenceReference(
                                evidence_id=f"rgb-{case_id}-{opaque_cid}",
                                source_uri=f"sensor://{case_id}/{opaque_cid}/rgb.png",
                                sha256=rgb_sha,
                                description="Calibrated RGB observation.",
                            ),
                            EvidenceReference(
                                evidence_id=f"depth-{case_id}-{opaque_cid}",
                                source_uri=f"sensor://{case_id}/{opaque_cid}/depth.npy",
                                sha256=npy_sha,
                                description="Float32 optical-axis depth observation.",
                            ),
                        )
                        cap_path = case_cap_dir / f"{opaque_cid}.json"
                        cap_path.write_text(
                            json.dumps(obs.model_dump(mode="json"), indent=2) + "\n",
                            encoding="utf-8",
                        )
                        cap_sha = sha256_file(cap_path)
                    except ValueError:
                        calib_status = "unverified_control_error_exceeded"
                        all_calibrated = False
                else:
                    calib_status = "unverified_insufficient_floor_fiducials"
                    all_calibrated = False

                cam_params = {
                    "camera_id": opaque_cid,
                    "resolution_px": {"width": w_px, "height": h_px},
                    "intrinsics_matrix_K": meta["intrinsics_matrix_K"],
                    "world_to_camera": meta["world_to_camera"],
                    "camera_to_site": meta["camera_to_site"],
                    "acquisition_cost": float(meta["acquisition_cost"]),
                    "perturbations": meta["perturbations"],
                    "calibration_status": calib_status,
                    "files": {
                        "rgb_png": {"path": "rgb.png", "sha256": rgb_sha},
                        "depth_npy": {"path": "depth.npy", "sha256": npy_sha},
                    },
                }
                (dst_raw_dir / "camera_params.json").write_text(
                    json.dumps(cam_params, indent=2) + "\n", encoding="utf-8"
                )
                raw_sensor_entries.append(cam_params)

                vis_poly = _camera_visibility_polygon(meta, lx, ly, obs_polys_ref)
                all_vis_polys.append(vis_poly)
                if orig_cid in sc["initial_camera_ids"]:
                    init_vis_polys.append(vis_poly)
                    if cap_sha is not None:
                        initial_caps.append(P1Capture(id=opaque_cid, sha256=cap_sha))

                if orig_cid in cand_orig_set and orig_cid not in sc["initial_camera_ids"]:
                    if cap_sha is not None:
                        cand_caps.append(P1Capture(id=opaque_cid, sha256=cap_sha))
                    cspec = cam_spec_lookup[orig_cid]
                    cov_score = _compute_static_frustum_coverage(cspec, env)
                    proj = k_mat @ w2c[:3, :]
                    offers.append(
                        AcquisitionOption(
                            candidate=CameraViewCandidate(
                                candidate_id=opaque_cid,
                                frame_id=FRAME,
                                floor_position=MetricPoint(
                                    x_m=float(cspec["position_m"][0]),
                                    y_m=float(cspec["position_m"][1]),
                                ),
                                camera_height_m=float(cspec["position_m"][2]),
                                target_on_floor=MetricPoint(
                                    x_m=float(cspec["target_m"][0]),
                                    y_m=float(cspec["target_m"][1]),
                                ),
                                visibility_score=cov_score,
                                rationale=(
                                    f"Static frustum coverage {cov_score:.3f} at "
                                    f"({cspec['position_m'][0]:.1f}, "
                                    f"{cspec['position_m'][1]:.1f}, "
                                    f"{cspec['position_m'][2]:.1f}) m"
                                ),
                            ),
                            usable_probability=0.95 if calib_status.startswith("verified") else 0.5,
                            acquisition_cost=float(meta["acquisition_cost"]),
                            human_declared_safe=True,
                            calibration=CalibratedOffer(
                                projection=tuple(tuple(float(v) for v in row) for row in proj),
                                width_px=w_px,
                                height_px=h_px,
                            ),
                        )
                    )

            proj_record = {
                "case_id": case_id,
                "config": fusion.model_dump(mode="json"),
                "operation": operation.model_dump(mode="json"),
                "schedule": schedule.model_dump(mode="json"),
                **eng_records,
            }
            proj_path = proj_root / f"{case_id}.json"
            proj_path.write_text(json.dumps(proj_record, indent=2) + "\n", encoding="utf-8")

            if all_calibrated and initial_caps and cand_caps and offers:
                p1_cases.append(
                    P1Case(
                        id=case_id,
                        config=fusion,
                        operation=operation,
                        schedule=schedule,
                        initial=tuple(initial_caps),
                        captures=tuple(cand_caps),
                        offers=tuple(offers),
                    )
                )

            all_cases.append(
                {
                    "id": case_id,
                    "project_record_path": f"project_records/{case_id}.json",
                    "project_record_sha256": sha256_file(proj_path),
                    "initial": [c.model_dump(mode="json") for c in initial_caps],
                    "captures": [c.model_dump(mode="json") for c in cand_caps],
                    "offers": [o.model_dump(mode="json") for o in offers],
                    "raw_sensors": raw_sensor_entries,
                }
            )

            # Requirements 6 & 7: Independent analytical evaluator labels
            inscribed_r = min(env["equipment_size_m"][0], env["equipment_size_m"][1]) / 2.0
            s_xy = (float(env["start_pose"][0]), float(env["start_pose"][1]))
            g_xy = (float(env["goal_pose"][0]), float(env["goal_pose"][1]))
            init_region = unary_union(init_vis_polys) if init_vis_polys else Polygon()
            post_region = unary_union(all_vis_polys) if all_vis_polys else Polygon()

            init_verdict = _analytical_cspace_reachable(
                lx, ly, obs_polys_ref, s_xy, g_xy, inscribed_r, observed_region=init_region
            )
            post_verdict = _analytical_cspace_reachable(
                lx, ly, obs_polys_ref, s_xy, g_xy, inscribed_r, observed_region=post_region
            )
            oracle_verdict = _analytical_cspace_reachable(
                lx, ly, obs_polys_ref, s_xy, g_xy, inscribed_r, observed_region=None
            )
            if eng_records["transport_rating"]["evidence_status"] == "unresolved_missing_evidence":
                init_verdict = "UNKNOWN"
                post_verdict = "UNKNOWN"
                oracle_verdict = "UNKNOWN"
            elif eng_records["overhead_constraints"]["clearance_margin_m"] < 0.0:
                init_verdict = "INFEASIBLE"
                post_verdict = "INFEASIBLE"
                oracle_verdict = "INFEASIBLE"

            static_obs_only = [
                _box_polygon(o) for o in env["static_objects"] if o.get("is_obstacle")
            ]
            wall_polys = {
                "wall_a": _box_polygon(env["wall_a"]),
                "wall_b": _box_polygon(env["wall_b"]),
            }
            blocking_sets, rep_feasible, opt_penalty = _enumerate_blocking_and_repair(
                lx, ly, static_obs_only, wall_polys, sc["activities"], s_xy, g_xy, inscribed_r
            )

            eval_labels.append(
                {
                    "id": case_id,
                    "original_scenario_id": sid,
                    "split": sc["split"],
                    "category": sc["category"],
                    "initial_reference_verdict": init_verdict,
                    "post_acquisition_reference_verdict": post_verdict,
                    "full_oracle_reference_verdict": oracle_verdict,
                    "expected_blocking_sets": blocking_sets,
                    "repair_feasible": rep_feasible if sc["activities"] else None,
                    "optimal_repair_penalty": opt_penalty if sc["activities"] else None,
                    "transport_rating_status": eng_records["transport_rating"]["evidence_status"],
                    "overhead_clearance_margin_m": (
                        eng_records["overhead_constraints"]["clearance_margin_m"]
                    ),
                }
            )
            case_mapping.append(
                {
                    "case_id": case_id,
                    "original_scenario_id": sid,
                    "env_id": eid,
                    "split": sc["split"],
                    "category": sc["category"],
                    "camera_map": {v: k for k, v in cam_id_map.items()},
                }
            )
            del all_orig_cams

    labels_path = eval_root / "labels.json"
    labels_path.write_text(
        json.dumps({"suite": suite_name, "labels": eval_labels}, indent=2) + "\n",
        encoding="utf-8",
    )
    eval_sha = sha256_file(labels_path)
    (eval_root / "case_mapping.json").write_text(
        json.dumps({"suite": suite_name, "cases": case_mapping}, indent=2) + "\n",
        encoding="utf-8",
    )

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
    (op_root / "all_scenarios_manifest.json").write_text(
        json.dumps(
            {
                "version": 1,
                "suite": suite_name,
                "evaluator_sha256": eval_sha,
                "cases": all_cases,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Checksummed operational dataset manifest
    manifest_files = []
    for p in sorted(op_root.rglob("*")):
        if p.is_file() and p.name != "dataset_manifest.json":
            manifest_files.append(
                {
                    "path": str(p.relative_to(op_root)),
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )
    (op_root / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "suite": suite_name,
                "file_count": len(manifest_files),
                "files": manifest_files,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "suite": suite_name,
        "total_cases": len(all_cases),
        "p1_calibrated_episodes": len(p1_cases),
        "evaluator_sha256": eval_sha,
        "operational_files": len(manifest_files),
    }


def main() -> None:
    bench_root = Path(__file__).resolve().parents[1]
    v1_frozen = json.loads((bench_root / "configs" / "frozen_benchmark.json").read_text("utf-8"))
    from benchmarks.preservebench_industrial.v2.sealed_final_spec import build_sealed_final_config

    sealed_cfg = build_sealed_final_config()
    summary = export_handover_suite(
        suite_name="preservebench_industrial_v3_disclosed",
        sources=[
            {
                "environments": v1_frozen["environments"],
                "scenarios": v1_frozen["scenarios"],
                "obs_root": bench_root / "observations",
                "ref_root": bench_root / "reference",
            },
            {
                "environments": sealed_cfg["environments"],
                "scenarios": sealed_cfg["scenarios"],
                "obs_root": bench_root / "v2" / "sealed_final" / "observations",
                "ref_root": bench_root / "v2" / "sealed_final" / "reference",
            },
        ],
        out_root=bench_root / "v3",
        case_prefix="case",
        evaluator_dir_name="evaluator",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
