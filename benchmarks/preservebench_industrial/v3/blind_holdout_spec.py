"""Independent 7th environment (tunnel_portal_bay) for PreserveBench-Industrial v3 blind_holdout.

Retains undisclosed evaluator labels separately in v3/blind_holdout/undisclosed_evaluator/
until the evaluated implementation is frozen.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.preservebench_industrial.specs import BoxPrimitive, CameraOffer  # noqa: E402


def build_blind_holdout_config() -> dict[str, Any]:
    lx, ly, lz = 22.0, 14.0, 4.0
    eid = "tunnel_portal_bay"
    static_objects = [
        {
            "object_id": "floor_slab",
            "category": "floor",
            "label": "Portal Slab",
            "center_m": [lx / 2, ly / 2, -0.05],
            "size_m": [lx, ly, 0.1],
            "semantic_id": 1,
            "is_obstacle": False,
        },
        {
            "object_id": "perim_n",
            "category": "perimeter_wall",
            "label": "North Wall",
            "center_m": [lx / 2, ly - 0.1, lz / 2],
            "size_m": [lx, 0.2, lz],
            "semantic_id": 2,
            "is_obstacle": True,
        },
        {
            "object_id": "perim_s",
            "category": "perimeter_wall",
            "label": "South Wall",
            "center_m": [lx / 2, 0.1, lz / 2],
            "size_m": [lx, 0.2, lz],
            "semantic_id": 2,
            "is_obstacle": True,
        },
        {
            "object_id": "perim_e",
            "category": "perimeter_wall",
            "label": "East Portal Wall",
            "center_m": [lx - 0.1, ly / 2, lz / 2],
            "size_m": [0.2, ly, lz],
            "semantic_id": 2,
            "is_obstacle": True,
        },
        {
            "object_id": "perim_ws",
            "category": "perimeter_wall",
            "label": "West Wall S",
            "center_m": [0.1, 2.0, lz / 2],
            "size_m": [0.2, 4.0, lz],
            "semantic_id": 2,
            "is_obstacle": True,
        },
        {
            "object_id": "perim_wn",
            "category": "perimeter_wall",
            "label": "West Wall N",
            "center_m": [0.1, ly - 2.0, lz / 2],
            "size_m": [0.2, 4.0, lz],
            "semantic_id": 2,
            "is_obstacle": True,
        },
        {
            "object_id": "vent_shaft_core",
            "category": "core",
            "label": "Ventilation Shaft Core",
            "center_m": [11.0, 7.0, 1.5],
            "size_m": [3.0, 4.0, 3.0],
            "semantic_id": 3,
            "is_obstacle": True,
        },
        {
            "object_id": "portal_goal_pad",
            "category": "goal_marker",
            "label": "Booster Fan Pad",
            "center_m": [18.5, 7.0, 0.01],
            "size_m": [2.2, 2.0, 0.02],
            "semantic_id": 4,
            "is_obstacle": False,
        },
    ]
    wall_a = {
        "object_id": "wall_a",
        "category": "partition_wall",
        "label": "North Bulkhead Partition",
        "center_m": [11.0, 11.5, 1.4],
        "size_m": [0.4, 4.6, 2.8],
        "semantic_id": 5,
        "is_obstacle": True,
    }
    wall_b = {
        "object_id": "wall_b",
        "category": "partition_wall",
        "label": "South Bulkhead Partition",
        "center_m": [11.0, 2.5, 1.4],
        "size_m": [0.4, 4.6, 2.8],
        "semantic_id": 6,
        "is_obstacle": True,
    }
    hazard_obstacle = {
        "object_id": "temp_grout_mixer",
        "category": "temporary_obstacle",
        "label": "Temporary Grout Mixer",
        "center_m": [11.0, 11.5, 0.6],
        "size_m": [1.4, 1.4, 1.2],
        "semantic_id": 7,
        "is_obstacle": True,
    }
    unresolvable_obstacle = {
        "object_id": "blind_cable_drum",
        "category": "equipment_aux",
        "label": "Blind Cable Drum",
        "center_m": [15.5, 2.5, 0.8],
        "size_m": [1.6, 1.6, 1.6],
        "semantic_id": 8,
        "is_obstacle": True,
    }
    base_cameras = [
        {
            "camera_id": "cam_west_bay",
            "role": "West staging bay",
            "position_m": [1.5, 7.0, 2.3],
            "target_m": [9.5, 7.0, 0.5],
            "fov_horizontal_deg": 80.0,
            "width_px": 640,
            "height_px": 360,
            "acquisition_cost": 0.0,
            "noise_sigma_m": 0.004,
            "dropout_rate": 0.02,
            "calib_jitter_rad": 0.0,
            "light_scale": 1.0,
        },
        {
            "camera_id": "cam_north_insp",
            "role": "North corridor overview",
            "position_m": [7.5, 12.8, 2.2],
            "target_m": [12.0, 10.5, 0.5],
            "fov_horizontal_deg": 78.0,
            "width_px": 640,
            "height_px": 360,
            "acquisition_cost": 0.0,
            "noise_sigma_m": 0.004,
            "dropout_rate": 0.02,
            "calib_jitter_rad": 0.0,
            "light_scale": 1.0,
        },
        {
            "camera_id": "cam_east_bay",
            "role": "East booster pad",
            "position_m": [20.5, 7.0, 2.3],
            "target_m": [12.5, 7.0, 0.5],
            "fov_horizontal_deg": 80.0,
            "width_px": 640,
            "height_px": 360,
            "acquisition_cost": 0.0,
            "noise_sigma_m": 0.004,
            "dropout_rate": 0.02,
            "calib_jitter_rad": 0.0,
            "light_scale": 1.0,
        },
    ]
    candidate_cameras = [
        {
            "camera_id": "cand_nw_corner",
            "role": "NW corner view",
            "position_m": [3.0, 12.0, 2.0],
            "target_m": [7.0, 11.0, 0.6],
            "fov_horizontal_deg": 78.0,
            "width_px": 640,
            "height_px": 360,
            "acquisition_cost": 0.9,
            "noise_sigma_m": 0.004,
            "dropout_rate": 0.02,
            "calib_jitter_rad": 0.0,
            "light_scale": 1.0,
        },
        {
            "camera_id": "cand_south_corridor",
            "role": "South corridor view",
            "position_m": [6.5, 2.4, 2.1],
            "target_m": [12.5, 2.6, 0.5],
            "fov_horizontal_deg": 80.0,
            "width_px": 640,
            "height_px": 360,
            "acquisition_cost": 1.1,
            "noise_sigma_m": 0.004,
            "dropout_rate": 0.02,
            "calib_jitter_rad": 0.0,
            "light_scale": 1.0,
        },
        {
            "camera_id": "cand_east_south",
            "role": "East south corridor view",
            "position_m": [17.5, 2.4, 2.1],
            "target_m": [11.5, 2.6, 0.5],
            "fov_horizontal_deg": 80.0,
            "width_px": 640,
            "height_px": 360,
            "acquisition_cost": 2.4,
            "noise_sigma_m": 0.004,
            "dropout_rate": 0.02,
            "calib_jitter_rad": 0.0,
            "light_scale": 1.0,
        },
    ]
    env = {
        "env_id": eid,
        "name": "Tunnel Portal Booster Bay",
        "split": "blind_holdout",
        "size_m": [lx, ly, lz],
        "grid_resolution_m": 0.25,
        "equipment_id": "booster_fan_unit",
        "equipment_size_m": [1.5, 1.0, 1.8],
        "start_pose": [3.5, 7.0, 0.0],
        "goal_pose": [18.5, 7.0, 0.0],
        "static_objects": static_objects,
        "wall_a": wall_a,
        "wall_b": wall_b,
        "hazard_obstacle": hazard_obstacle,
        "unresolvable_obstacle": unresolvable_obstacle,
        "base_cameras": base_cameras,
        "candidate_cameras": candidate_cameras,
        "hazard_label": "temporary_obstruction",
    }
    acts_collective = [
        {
            "activity_id": "act_wall_a",
            "name": "Erect North Bulkhead",
            "obstacle_id": "wall_a",
            "duration_s": 7200,
            "earliest_start_s": 0,
            "latest_finish_s": 100_000,
            "start_s": 0,
            "reschedule_penalty_per_s": 1,
        },
        {
            "activity_id": "act_wall_b",
            "name": "Erect South Bulkhead",
            "obstacle_id": "wall_b",
            "duration_s": 7200,
            "earliest_start_s": 7200,
            "latest_finish_s": 250_000,
            "start_s": 7200,
            "reschedule_penalty_per_s": 2,
        },
        {
            "activity_id": "act_deliver",
            "name": "Deliver Booster Fan Unit",
            "obstacle_id": "",
            "duration_s": 3600,
            "earliest_start_s": 7200,
            "latest_finish_s": 250_000,
            "start_s": 14400,
            "reschedule_penalty_per_s": 5,
        },
    ]
    scenarios = [
        {
            "scenario_id": f"{eid}__01_feasible",
            "env_id": eid,
            "split": "blind_holdout",
            "category": "feasible_delivery",
            "title": "Baseline",
            "active_obstacle_ids": [],
            "initial_camera_ids": ["cam_west_bay", "cam_north_insp", "cam_east_bay"],
            "candidate_camera_ids": [],
            "activities": [],
        },
        {
            "scenario_id": f"{eid}__02_collective",
            "env_id": eid,
            "split": "blind_holdout",
            "category": "collective_future_obstruction",
            "title": "Collective",
            "active_obstacle_ids": ["wall_a", "wall_b"],
            "initial_camera_ids": ["cam_west_bay", "cam_north_insp", "cam_east_bay"],
            "candidate_camera_ids": [],
            "activities": acts_collective,
        },
        {
            "scenario_id": f"{eid}__03_partial_resolvable",
            "env_id": eid,
            "split": "blind_holdout",
            "category": "partial_observability_resolvable",
            "title": "Partial",
            "active_obstacle_ids": ["wall_a"],
            "initial_camera_ids": ["cam_west_bay", "cam_north_insp"],
            "candidate_camera_ids": ["cand_nw_corner", "cand_south_corridor", "cand_east_south"],
            "activities": [],
        },
        {
            "scenario_id": f"{eid}__04_unresolvable",
            "env_id": eid,
            "split": "blind_holdout",
            "category": "unresolvable_sensing",
            "title": "Unresolvable",
            "active_obstacle_ids": ["wall_a", "blind_cable_drum"],
            "initial_camera_ids": ["cam_west_bay"],
            "candidate_camera_ids": ["cand_nw_corner"],
            "activities": [],
        },
    ]
    return {"environments": {eid: env}, "scenarios": scenarios}


def render_blind_holdout() -> None:
    from benchmarks.preservebench_industrial.render_benchmark import (
        _build_scene,
        _render_view,
        _sha256,
    )

    cfg = build_blind_holdout_config()
    envs = cfg["environments"]
    scenarios = cfg["scenarios"]
    holdout_root = Path(__file__).resolve().parent / "blind_holdout"
    obs_root = holdout_root / "_raw_observations"
    ref_root = holdout_root / "_raw_reference"
    render_cache: dict[tuple[str, tuple[str, ...], str], Path] = {}

    for sc_idx, sc in enumerate(scenarios):
        eid = sc["env_id"]
        sid = sc["scenario_id"]
        env = envs[eid]
        obj_lookup: dict[str, dict[str, Any]] = {
            "wall_a": env["wall_a"],
            "wall_b": env["wall_b"],
            env["hazard_obstacle"]["object_id"]: env["hazard_obstacle"],
            env["unresolvable_obstacle"]["object_id"]: env["unresolvable_obstacle"],
        }
        active_ids = tuple(sorted(sc["active_obstacle_ids"]))
        active_objs = list(env["static_objects"]) + [obj_lookup[oid] for oid in active_ids]

        ref_dir = ref_root / eid / sid
        ref_dir.mkdir(parents=True, exist_ok=True)
        ref_payload = {
            "scenario_id": sid,
            "env_id": eid,
            "split": sc["split"],
            "objects": [
                {
                    **o,
                    "footprint_polygon_m": BoxPrimitive(
                        o["object_id"],
                        o["category"],
                        o["label"],
                        tuple(o["center_m"]),
                        tuple(o["size_m"]),
                        o["semantic_id"],
                        o["is_obstacle"],
                    ).footprint_polygon_m,
                }
                for o in active_objs
            ],
        }
        (ref_dir / "reference_scene.json").write_text(
            json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8"
        )

        cam_lookup = {
            c["camera_id"]: CameraOffer(
                **{**c, "position_m": tuple(c["position_m"]), "target_m": tuple(c["target_m"])}
            )
            for c in env["base_cameras"] + env["candidate_cameras"]
        }
        all_cams = list(sc["initial_camera_ids"]) + [
            cid for cid in sc["candidate_camera_ids"] if cid not in sc["initial_camera_ids"]
        ]
        if any((eid, active_ids, cid) not in render_cache for cid in all_cams):
            _build_scene(env, active_objs, samples=8, light_scale=1.0, include_equipment=False)

        for c_idx, cid in enumerate(all_cams):
            cam = cam_lookup[cid]
            obs_dir = obs_root / eid / sid / cid
            obs_dir.mkdir(parents=True, exist_ok=True)
            cache_key = (eid, active_ids, cid)
            if cache_key in render_cache:
                src = render_cache[cache_key]
                shutil.copy2(src / "rgb.png", obs_dir / "rgb.png")
                shutil.copy2(src / "depth.npy", obs_dir / "depth.npy")
                rgb_path, npy_path = obs_dir / "rgb.png", obs_dir / "depth.npy"
            else:
                rgb_path, npy_path = _render_view(cam, obs_dir, seed=12000 + sc_idx * 100 + c_idx)
                render_cache[cache_key] = obs_dir

            w2c, c2w = cam.compute_matrices(apply_jitter=True)
            meta = {
                "observation_id": f"{sid}__{cid}",
                "scenario_id": sid,
                "env_id": eid,
                "camera_id": cid,
                "acquisition_cost": cam.acquisition_cost,
                "intrinsics_matrix_K": cam.intrinsics_matrix(),
                "world_to_camera": w2c,
                "camera_to_site": c2w,
                "perturbations": {
                    "noise_sigma_m": cam.noise_sigma_m,
                    "dropout_rate": cam.dropout_rate,
                    "calib_jitter_rad": cam.calib_jitter_rad,
                    "light_scale": cam.light_scale,
                },
                "files": {
                    "rgb_png": {"path": "rgb.png", "sha256": _sha256(rgb_path)},
                    "depth_npy": {"path": "depth.npy", "sha256": _sha256(npy_path)},
                },
            }
            (obs_dir / "observation_metadata.json").write_text(
                json.dumps(meta, indent=2) + "\n", encoding="utf-8"
            )
        print(f"[BLIND_HOLDOUT] {sid} ({len(all_cams)} views)")


def export_blind_holdout() -> None:
    from benchmarks.preservebench_industrial.v3.export_handover import export_handover_suite

    cfg = build_blind_holdout_config()
    holdout_root = Path(__file__).resolve().parent / "blind_holdout"
    summary = export_handover_suite(
        suite_name="preservebench_industrial_v3_blind_holdout",
        sources=[
            {
                "environments": cfg["environments"],
                "scenarios": cfg["scenarios"],
                "obs_root": holdout_root / "_raw_observations",
                "ref_root": holdout_root / "_raw_reference",
            }
        ],
        out_root=holdout_root,
        case_prefix="blind",
        evaluator_dir_name="undisclosed_evaluator",
    )
    # Remove intermediate raw staging dirs so only operational/ and undisclosed_evaluator/ remain
    shutil.rmtree(holdout_root / "_raw_observations", ignore_errors=True)
    shutil.rmtree(holdout_root / "_raw_reference", ignore_errors=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if "--render" in sys.argv:
        render_blind_holdout()
    elif "--export" in sys.argv:
        export_blind_holdout()
    else:
        print("Pass --render (in Blender) or --export (in Python)")
