"""Independent 6th environment (offshore_skid_bay) for PreserveBench-Industrial v2 sealed_final.

Provides 6 held-out scenarios in a 22m x 15m x 4.2m offshore compressor skid bay,
rendered via Blender 5.2 Cycles and exported into v2/sealed_final/{operational,evaluator}.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.preservebench_industrial.specs import BoxPrimitive, CameraOffer  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_sealed_final_config() -> dict[str, Any]:
    """Build the independent offshore_skid_bay environment and 6 scenarios."""
    lx, ly, lz = 22.0, 15.0, 4.2
    eid = "offshore_skid_bay"
    static_objects = [
        {
            "object_id": "floor_slab",
            "category": "floor",
            "label": "Offshore Deck Slab",
            "center_m": [lx / 2, ly / 2, -0.05],
            "size_m": [lx, ly, 0.1],
            "semantic_id": 1,
            "is_obstacle": False,
        },
        {
            "object_id": "perim_n",
            "category": "perimeter_wall",
            "label": "North Bulkhead",
            "center_m": [lx / 2, ly - 0.1, lz / 2],
            "size_m": [lx, 0.2, lz],
            "semantic_id": 2,
            "is_obstacle": True,
        },
        {
            "object_id": "perim_s",
            "category": "perimeter_wall",
            "label": "South Bulkhead",
            "center_m": [lx / 2, 0.1, lz / 2],
            "size_m": [lx, 0.2, lz],
            "semantic_id": 2,
            "is_obstacle": True,
        },
        {
            "object_id": "perim_e",
            "category": "perimeter_wall",
            "label": "East Bulkhead",
            "center_m": [lx - 0.1, ly / 2, lz / 2],
            "size_m": [0.2, ly, lz],
            "semantic_id": 2,
            "is_obstacle": True,
        },
        {
            "object_id": "perim_ws",
            "category": "perimeter_wall",
            "label": "West Bulkhead S",
            "center_m": [0.1, 2.2, lz / 2],
            "size_m": [0.2, 4.4, lz],
            "semantic_id": 2,
            "is_obstacle": True,
        },
        {
            "object_id": "perim_wn",
            "category": "perimeter_wall",
            "label": "West Bulkhead N",
            "center_m": [0.1, ly - 2.2, lz / 2],
            "size_m": [0.2, 4.4, lz],
            "semantic_id": 2,
            "is_obstacle": True,
        },
        {
            "object_id": "skid_central_manifold",
            "category": "core",
            "label": "Central Manifold Core",
            "center_m": [11.0, 7.5, 1.5],
            "size_m": [3.2, 4.4, 3.0],
            "semantic_id": 3,
            "is_obstacle": True,
        },
        {
            "object_id": "skid_goal_pad",
            "category": "goal_marker",
            "label": "Compressor Pad",
            "center_m": [18.5, 7.5, 0.01],
            "size_m": [2.2, 2.0, 0.02],
            "semantic_id": 4,
            "is_obstacle": False,
        },
    ]

    wall_a = {
        "object_id": "wall_a",
        "category": "partition_wall",
        "label": "Blast Partition North (Wall A)",
        "center_m": [11.0, 12.2, 1.4],
        "size_m": [0.4, 5.0, 2.8],
        "semantic_id": 5,
        "is_obstacle": True,
    }
    wall_b = {
        "object_id": "wall_b",
        "category": "partition_wall",
        "label": "Blast Partition South (Wall B)",
        "center_m": [11.0, 2.8, 1.4],
        "size_m": [0.4, 5.0, 2.8],
        "semantic_id": 6,
        "is_obstacle": True,
    }
    hazard_obstacle = {
        "object_id": "temp_valve_crate",
        "category": "temporary_obstacle",
        "label": "Temporary Valve Crate",
        "center_m": [11.0, 12.0, 0.6],
        "size_m": [1.4, 1.4, 1.2],
        "semantic_id": 7,
        "is_obstacle": True,
    }
    unresolvable_obstacle = {
        "object_id": "blind_pipe_spool",
        "category": "equipment_aux",
        "label": "Blind Alcove Pipe Spool",
        "center_m": [15.5, 2.8, 0.9],
        "size_m": [1.8, 1.8, 1.8],
        "semantic_id": 8,
        "is_obstacle": True,
    }

    base_cameras = [
        {
            "camera_id": "cam_west_bay",
            "role": "West staging bay",
            "position_m": [1.2, 7.5, 2.3],
            "target_m": [9.5, 7.5, 0.5],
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
            "position_m": [7.5, 13.8, 2.2],
            "target_m": [12.0, 11.2, 0.5],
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
            "role": "East compressor pad",
            "position_m": [20.5, 7.5, 2.3],
            "target_m": [12.5, 7.5, 0.5],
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
            "camera_id": "cand_useless_far",
            "role": "Far NW corner",
            "position_m": [2.0, 12.5, 1.7],
            "target_m": [1.0, 13.5, 0.9],
            "fov_horizontal_deg": 78.0,
            "width_px": 640,
            "height_px": 360,
            "acquisition_cost": 0.8,
            "noise_sigma_m": 0.004,
            "dropout_rate": 0.02,
            "calib_jitter_rad": 0.0,
            "light_scale": 1.0,
        },
        {
            "camera_id": "cand_generic_cov",
            "role": "West generic overview",
            "position_m": [4.5, 11.0, 2.1],
            "target_m": [8.5, 9.5, 0.7],
            "fov_horizontal_deg": 78.0,
            "width_px": 640,
            "height_px": 360,
            "acquisition_cost": 1.6,
            "noise_sigma_m": 0.004,
            "dropout_rate": 0.02,
            "calib_jitter_rad": 0.0,
            "light_scale": 1.0,
        },
        {
            "camera_id": "cand_decision_opt",
            "role": "South corridor bottleneck",
            "position_m": [6.5, 2.5, 2.1],
            "target_m": [12.5, 2.8, 0.5],
            "fov_horizontal_deg": 80.0,
            "width_px": 640,
            "height_px": 360,
            "acquisition_cost": 1.0,
            "noise_sigma_m": 0.004,
            "dropout_rate": 0.02,
            "calib_jitter_rad": 0.0,
            "light_scale": 1.0,
        },
        {
            "camera_id": "cand_costly_redun",
            "role": "High-cost east south view",
            "position_m": [17.5, 2.5, 2.1],
            "target_m": [11.5, 2.8, 0.5],
            "fov_horizontal_deg": 80.0,
            "width_px": 640,
            "height_px": 360,
            "acquisition_cost": 3.4,
            "noise_sigma_m": 0.004,
            "dropout_rate": 0.02,
            "calib_jitter_rad": 0.0,
            "light_scale": 1.0,
        },
    ]

    env = {
        "env_id": eid,
        "name": "Offshore Compressor Skid Bay",
        "split": "sealed_final",
        "size_m": [lx, ly, lz],
        "grid_resolution_m": 0.25,
        "equipment_id": "compressor_skid",
        "equipment_size_m": [1.6, 1.1, 1.85],
        "start_pose": [3.5, 7.5, 0.0],
        "goal_pose": [18.5, 7.5, 0.0],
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
            "name": "Erect Blast Partition North (Wall A)",
            "obstacle_id": "wall_a",
            "duration_s": 7200,
            "earliest_start_s": 0,
            "latest_finish_s": 100_000,
            "start_s": 0,
            "reschedule_penalty_per_s": 1.0,
        },
        {
            "activity_id": "act_wall_b",
            "name": "Erect Blast Partition South (Wall B)",
            "obstacle_id": "wall_b",
            "duration_s": 7200,
            "earliest_start_s": 7200,
            "latest_finish_s": 250_000,
            "start_s": 7200,
            "reschedule_penalty_per_s": 2.0,
        },
        {
            "activity_id": "act_deliver",
            "name": "Transport Compressor Skid",
            "obstacle_id": "",
            "duration_s": 3600,
            "earliest_start_s": 7200,
            "latest_finish_s": 250_000,
            "start_s": 14400,
            "reschedule_penalty_per_s": 5.0,
        },
    ]

    scenarios = [
        {
            "scenario_id": f"{eid}__01_feasible_baseline",
            "env_id": eid,
            "split": "sealed_final",
            "category": "feasible_delivery",
            "title": "Feasible baseline skid delivery",
            "active_obstacle_ids": [],
            "initial_camera_ids": ["cam_west_bay", "cam_north_insp", "cam_east_bay"],
            "candidate_camera_ids": [],
            "activities": [],
            "expected_reference_verdict": "FEASIBLE",
            "expected_schedule_repair_feasible": None,
            "notes": "Both corridors open.",
        },
        {
            "scenario_id": f"{eid}__02_collective_blocking",
            "env_id": eid,
            "split": "sealed_final",
            "category": "collective_future_obstruction",
            "title": "Collective future obstruction (Wall A + Wall B)",
            "active_obstacle_ids": ["wall_a", "wall_b"],
            "initial_camera_ids": ["cam_west_bay", "cam_north_insp", "cam_east_bay"],
            "candidate_camera_ids": [],
            "activities": acts_collective,
            "expected_reference_verdict": "INFEASIBLE",
            "expected_schedule_repair_feasible": True,
            "notes": "Collective cut-set {act_wall_a, act_wall_b}; repairable by deferring Wall B.",
        },
        {
            "scenario_id": f"{eid}__03_irreversible_sequencing",
            "env_id": eid,
            "split": "sealed_final",
            "category": "irreversible_sequencing",
            "title": "Irreversible sequencing (Wall A built, Wall B pending)",
            "active_obstacle_ids": ["wall_a"],
            "initial_camera_ids": ["cam_west_bay", "cam_north_insp", "cam_east_bay"],
            "candidate_camera_ids": [],
            "activities": acts_collective,
            "expected_reference_verdict": "FEASIBLE",
            "expected_schedule_repair_feasible": True,
            "notes": "Wall A already built; South corridor still open if Wall B deferred.",
        },
        {
            "scenario_id": f"{eid}__04_temporary_obstruction",
            "env_id": eid,
            "split": "sealed_final",
            "category": "temporary_obstruction",
            "title": "Temporary valve crate obstructing North corridor",
            "active_obstacle_ids": ["temp_valve_crate"],
            "initial_camera_ids": ["cam_west_bay", "cam_north_insp", "cam_east_bay"],
            "candidate_camera_ids": [],
            "activities": [],
            "expected_reference_verdict": "FEASIBLE",
            "expected_schedule_repair_feasible": None,
            "notes": "South corridor remains clear.",
        },
        {
            "scenario_id": f"{eid}__05_partial_obs_resolvable",
            "env_id": eid,
            "split": "sealed_final",
            "category": "partial_observability_resolvable",
            "title": "Partial observability resolvable via cand_decision_opt",
            "active_obstacle_ids": ["wall_a"],
            "initial_camera_ids": ["cam_west_bay", "cam_north_insp"],
            "candidate_camera_ids": [
                "cand_useless_far",
                "cand_generic_cov",
                "cand_decision_opt",
                "cand_costly_redun",
            ],
            "activities": [],
            "expected_reference_verdict": "FEASIBLE",
            "expected_schedule_repair_feasible": None,
            "notes": (
                "North corridor blocked by Wall A; cand_decision_opt proves South corridor clear."
            ),
        },
        {
            "scenario_id": f"{eid}__06_unresolvable_sensing",
            "env_id": eid,
            "split": "sealed_final",
            "category": "unresolvable_sensing",
            "title": "Unresolvable sensing in blind alcove",
            "active_obstacle_ids": ["wall_a", "blind_pipe_spool"],
            "initial_camera_ids": ["cam_west_bay"],
            "candidate_camera_ids": ["cand_useless_far", "cand_generic_cov"],
            "activities": [],
            "expected_reference_verdict": "UNKNOWN",
            "expected_schedule_repair_feasible": None,
            "notes": "No candidate view resolves the South corridor.",
        },
    ]

    return {"environments": {eid: env}, "scenarios": scenarios}


def render_sealed_final() -> None:
    """Render sealed_final observations via Blender Cycles."""
    from benchmarks.preservebench_industrial.render_benchmark import (
        _build_scene,
        _render_view,
        _sha256,
    )

    cfg = build_sealed_final_config()
    envs = cfg["environments"]
    scenarios = cfg["scenarios"]
    sealed_root = Path(__file__).resolve().parent / "sealed_final"
    obs_root = sealed_root / "observations"
    ref_root = sealed_root / "reference"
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
            "expected_reference_verdict": sc["expected_reference_verdict"],
            "expected_schedule_repair_feasible": sc["expected_schedule_repair_feasible"],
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
                **{
                    **c,
                    "position_m": tuple(c["position_m"]),
                    "target_m": tuple(c["target_m"]),
                }
            )
            for c in env["base_cameras"] + env["candidate_cameras"]
        }
        all_cams = list(sc["initial_camera_ids"]) + [
            cid for cid in sc["candidate_camera_ids"] if cid not in sc["initial_camera_ids"]
        ]
        need_render = [cid for cid in all_cams if (eid, active_ids, cid) not in render_cache]
        if need_render:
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
                rgb_path, npy_path = _render_view(cam, obs_dir, seed=9000 + sc_idx * 100 + c_idx)
                render_cache[cache_key] = obs_dir

            w2c, c2w = cam.compute_matrices(apply_jitter=True)
            meta = {
                "observation_id": f"{sid}__{cid}",
                "scenario_id": sid,
                "env_id": eid,
                "camera_id": cid,
                "is_candidate_offer": cid in sc["candidate_camera_ids"],
                "acquisition_cost": cam.acquisition_cost,
                "synthetic_notice": "Synthetic Blender Cycles observation for sealed_final.",
                "resolution_px": {"width": cam.width_px, "height": cam.height_px},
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
        print(f"[SEALED] {sid} ({len(all_cams)} views)")


def export_sealed_final() -> None:
    """Export sealed_final into P1 operational/ and isolated evaluator/."""
    from benchmarks.preservebench_industrial.v2.export_p1 import export_suite

    cfg = build_sealed_final_config()
    sealed_root = Path(__file__).resolve().parent / "sealed_final"
    frozen_bytes = (json.dumps(cfg, indent=2) + "\n").encode("utf-8")
    frozen_sha = _sha256_bytes(frozen_bytes)
    split_manifest = {
        "suite": "preservebench_industrial_sealed_final",
        "frozen_benchmark_sha256": frozen_sha,
    }
    split_sha = _sha256_bytes((json.dumps(split_manifest, indent=2) + "\n").encode("utf-8"))
    summary = export_suite(
        suite_name="preservebench_industrial_sealed_final",
        frozen=cfg,
        split_manifest=split_manifest,
        frozen_sha256=frozen_sha,
        split_sha256=split_sha,
        obs_root=sealed_root / "observations",
        ref_root=sealed_root / "reference",
        out_v2_root=sealed_root,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if "--render" in sys.argv:
        render_sealed_final()
    elif "--export" in sys.argv:
        export_sealed_final()
    else:
        print("Pass --render (in Blender) or --export (in Python)")
