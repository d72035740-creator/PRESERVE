"""Blender 5.2 Cycles dataset generator for PreserveBench-Industrial (30 scenarios).

Reads the frozen `configs/frozen_benchmark.json` and exports:
- Calibrated RGB (`rgb.png`) + lossless float32 optical-axis depth (`depth.npy`)
  with realistic deterministic sensor noise, depth dropouts, lighting & calibration
  perturbations under `observations/<env_id>/<scenario_id>/<cam_id>/`.
- Isolated ground-truth reference geometry under `reference/<env_id>/<scenario_id>/`.
- 5 representative architectural renders (`1280x720`) under `renders/`.

Run inside Blender headless mode:
    blender --background --python benchmarks/preservebench_industrial/render_benchmark.py
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import bpy
import mathutils
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.preservebench_industrial.specs import (  # noqa: E402
    BoxPrimitive,
    CameraOffer,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _new_mat(
    name: str, rgba: tuple[float, float, float, float], rough: float = 0.75, metal: float = 0.0
) -> Any:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    return mat


def _build_env_materials(env_id: str) -> dict[str, Any]:
    palettes = {
        "substation": ((0.30, 0.31, 0.30, 1.0), (0.36, 0.37, 0.39, 1.0), (0.20, 0.35, 0.45, 1.0)),
        "hospital_mech": (
            (0.38, 0.40, 0.41, 1.0),
            (0.58, 0.60, 0.61, 1.0),
            (0.25, 0.48, 0.42, 1.0),
        ),
        "data_centre": ((0.33, 0.34, 0.35, 1.0), (0.42, 0.44, 0.47, 1.0), (0.22, 0.30, 0.42, 1.0)),
        "manufacturing_plant": (
            (0.24, 0.24, 0.23, 1.0),
            (0.32, 0.31, 0.29, 1.0),
            (0.62, 0.36, 0.08, 1.0),
        ),
        "multistorey_floor": (
            (0.35, 0.33, 0.30, 1.0),
            (0.45, 0.43, 0.40, 1.0),
            (0.55, 0.26, 0.14, 1.0),
        ),
    }
    fl_col, wall_col, eq_col = palettes.get(
        env_id, ((0.32, 0.32, 0.32, 1.0), (0.42, 0.42, 0.42, 1.0), (0.3, 0.4, 0.5, 1.0))
    )
    return {
        "floor": _new_mat(f"{env_id}_floor", fl_col, rough=0.72),
        "perimeter_wall": _new_mat(f"{env_id}_perim", wall_col, rough=0.84),
        "core": _new_mat(f"{env_id}_core", (0.28, 0.29, 0.31, 1.0), rough=0.80),
        "partition_wall": _new_mat(f"{env_id}_part", (0.70, 0.52, 0.26, 1.0), rough=0.75),
        "goal_marker": _new_mat(f"{env_id}_goal", (0.14, 0.52, 0.28, 1.0), rough=0.55),
        "ramp": _new_mat(f"{env_id}_ramp", (0.22, 0.44, 0.52, 1.0), rough=0.50, metal=0.2),
        "overhead_mep": _new_mat(f"{env_id}_mep", (0.18, 0.42, 0.65, 1.0), rough=0.35, metal=0.8),
        "low_obstacle": _new_mat(f"{env_id}_low", (0.78, 0.48, 0.08, 1.0), rough=0.40, metal=0.5),
        "temporary_obstacle": _new_mat(f"{env_id}_temp", (0.76, 0.34, 0.10, 1.0), rough=0.65),
        "ambiguous_surface": _new_mat(f"{env_id}_wet", (0.18, 0.22, 0.26, 1.0), rough=0.18),
        "equipment_aux": _new_mat(f"{env_id}_aux", (0.35, 0.38, 0.42, 1.0), rough=0.45, metal=0.6),
        "equipment": _new_mat(f"{env_id}_eq", eq_col, rough=0.38, metal=0.5),
        "ramp_curb": _new_mat(f"{env_id}_curb", (0.75, 0.18, 0.16, 1.0), rough=0.60),
    }


def _add_box(
    name: str, center: tuple[float, float, float], size: tuple[float, float, float], mat: Any
) -> Any:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    obj.data.materials.append(mat)
    return obj


def _build_scene(
    env: dict[str, Any],
    objects: list[dict[str, Any]],
    *,
    samples: int,
    light_scale: float,
    include_equipment: bool = False,
    hide_ceiling: bool = False,
) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.view_settings.view_transform = "AgX"

    mats = _build_env_materials(env["env_id"])
    for obj in objects:
        sz = tuple(obj["size_m"])
        ctr = tuple(obj["center_m"])
        if hide_ceiling and obj["category"] in ("perimeter_wall", "core"):
            sz = (sz[0], sz[1], min(sz[2], 2.4))
            ctr = (ctr[0], ctr[1], sz[2] / 2.0)
        mat = mats.get(obj["category"], mats["core"])
        _add_box(obj["object_id"], ctr, sz, mat)

    lx, ly, lz = env["size_m"]
    if not hide_ceiling:
        _add_box(
            "ceiling_slab", (lx / 2.0, ly / 2.0, lz + 0.08), (lx, ly, 0.16), mats["perimeter_wall"]
        )

    if include_equipment:
        sx, sy, sz = env["equipment_size_m"]
        ex, ey, _ = env["start_pose"]
        _add_box(env["equipment_id"], (ex, ey, sz / 2.0), (sx, sy, sz), mats["equipment"])

    world = bpy.data.worlds.new("BenchWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (
        (0.14, 0.17, 0.22, 1.0) if hide_ceiling else (0.50, 0.58, 0.68, 1.0)
    )
    bg.inputs["Strength"].default_value = 0.9 if hide_ceiling else 1.2 * light_scale

    sun = bpy.data.lights.new("Sun", type="SUN")
    sun.energy = 2.6 * light_scale
    sun_obj = bpy.data.objects.new("Sun", sun)
    sun_obj.rotation_euler = (math.radians(50), math.radians(-18), math.radians(22))
    scene.collection.objects.link(sun_obj)

    for idx, (ax, ay) in enumerate(
        (
            (lx * 0.25, ly * 0.5),
            (lx * 0.55, ly * 0.22),
            (lx * 0.55, ly * 0.78),
            (lx * 0.82, ly * 0.5),
        )
    ):
        ld = bpy.data.lights.new(f"Area_{idx}", type="AREA")
        ld.energy = 280.0 * light_scale
        ld.size = 2.2
        lo = bpy.data.objects.new(f"Area_{idx}", ld)
        lo.location = (ax, ay, lz - 0.35)
        scene.collection.objects.link(lo)


def _render_view(
    cam: CameraOffer,
    out_dir: Path,
    *,
    seed: int,
    export_depth_npy: bool = True,
) -> tuple[Path, Path | None]:
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new(cam.camera_id)
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(cam.fov_horizontal_deg)
    cam_data.clip_start = 0.1
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new(cam.camera_id, cam_data)
    _, c2w = cam.compute_matrices(apply_jitter=False)
    cv_to_bl = mathutils.Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))
    cam_obj.matrix_world = mathutils.Matrix(c2w) @ cv_to_bl
    scene.collection.objects.link(cam_obj)

    scene.camera = cam_obj
    scene.render.resolution_x = cam.width_px
    scene.render.resolution_y = cam.height_px
    scene.render.resolution_percentage = 100

    out_dir.mkdir(parents=True, exist_ok=True)
    rgb_path = out_dir / "rgb.png"

    if export_depth_npy:
        scene.use_nodes = True
        scene.view_layers[0].use_pass_z = True
        ng = bpy.data.node_groups.new("BenchComp", "CompositorNodeTree")
        scene.compositing_node_group = ng
        rl = ng.nodes.new("CompositorNodeRLayers")
        comp = ng.nodes.new("NodeGroupOutput")
        ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        ng.links.new(rl.outputs["Image"], comp.inputs["Image"])

        tmp_dir = out_dir / "_exr_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        fout = ng.nodes.new("CompositorNodeOutputFile")
        fout.directory = str(tmp_dir)
        fout.format.media_type = "IMAGE"
        fout.format.file_format = "OPEN_EXR"
        fout.format.color_depth = "32"
        fout.file_output_items.clear()
        fout.file_output_items.new("FLOAT", "depth")
        ng.links.new(rl.outputs["Depth"], fout.inputs["depth"])
    else:
        scene.use_nodes = False
        scene.compositing_node_group = None

    scene.render.filepath = str(rgb_path)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    bpy.ops.render.render(write_still=True)

    npy_path: Path | None = None
    if export_depth_npy:
        exr_files = sorted(tmp_dir.glob("*.exr"))
        if exr_files:
            img = bpy.data.images.load(str(exr_files[0]))
            w, h = img.size
            arr = np.asarray(img.pixels[:], dtype=np.float32).reshape((h, w, 4))[:, :, 0]
            arr = np.flipud(arr)
            bpy.data.images.remove(img)

            rng = np.random.default_rng(seed)
            valid = np.isfinite(arr) & (arr > 0.0) & (arr < 100.0)
            depth_m = np.zeros((h, w), dtype=np.float32)
            depth_m[valid] = arr[valid]
            if cam.noise_sigma_m > 0.0:
                noise = rng.normal(0.0, cam.noise_sigma_m, size=(h, w)).astype(np.float32)
                depth_m[valid] = np.maximum(0.0, depth_m[valid] + noise[valid])
            if cam.dropout_rate > 0.0:
                drop = rng.random((h, w)) < cam.dropout_rate
                depth_m[drop] = 0.0

            npy_path = out_dir / "depth.npy"
            np.save(npy_path, depth_m)
        for p in tmp_dir.glob("*"):
            p.unlink(missing_ok=True)
        tmp_dir.rmdir()
        scene.compositing_node_group = None
        bpy.data.node_groups.remove(ng)

    bpy.data.objects.remove(cam_obj, do_unlink=True)
    return rgb_path, npy_path


def main() -> None:
    root = Path(__file__).resolve().parent
    frozen = json.loads((root / "configs" / "frozen_benchmark.json").read_text(encoding="utf-8"))
    envs = frozen["environments"]
    scenarios = frozen["scenarios"]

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

        # Export isolated reference geometry
        ref_dir = root / "reference" / eid / sid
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

        # Check which cameras need rendering vs cache
        need_render = [cid for cid in all_cams if (eid, active_ids, cid) not in render_cache]
        if need_render:
            light_scale = cam_lookup[need_render[0]].light_scale
            _build_scene(
                env, active_objs, samples=8, light_scale=light_scale, include_equipment=False
            )

        for c_idx, cid in enumerate(all_cams):
            cam = cam_lookup[cid]
            obs_dir = root / "observations" / eid / sid / cid
            obs_dir.mkdir(parents=True, exist_ok=True)
            cache_key = (eid, active_ids, cid)
            if cache_key in render_cache:
                src = render_cache[cache_key]
                shutil.copy2(src / "rgb.png", obs_dir / "rgb.png")
                shutil.copy2(src / "depth.npy", obs_dir / "depth.npy")
                rgb_path, npy_path = obs_dir / "rgb.png", obs_dir / "depth.npy"
            else:
                rgb_path, npy_path = _render_view(cam, obs_dir, seed=sc_idx * 100 + c_idx)
                render_cache[cache_key] = obs_dir

            w2c, c2w = cam.compute_matrices(apply_jitter=True)
            meta = {
                "observation_id": f"{sid}__{cid}",
                "scenario_id": sid,
                "env_id": eid,
                "camera_id": cid,
                "is_candidate_offer": cid in sc["candidate_camera_ids"],
                "acquisition_cost": cam.acquisition_cost,
                "synthetic_notice": (
                    "Synthetic Blender Cycles observation for PreserveBench-Industrial."
                ),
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
        print(f"[BENCH] {sid} ({len(all_cams)} views)")

    # Render 5 representative architectural renders (1280x720, 20 samples)
    renders_dir = root / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    for eid, env in envs.items():
        lx, ly, _ = env["size_m"]
        objs = list(env["static_objects"]) + [env["wall_a"], env["hazard_obstacle"]]
        _build_scene(
            env, objs, samples=20, light_scale=1.0, include_equipment=True, hide_ceiling=True
        )
        cam = CameraOffer(
            f"{eid}_overview",
            "Architectural overview",
            (lx * 0.5, -ly * 0.55, max(lx, ly) * 0.72),
            (lx * 0.5, ly * 0.5, 0.6),
            fov_horizontal_deg=50.0,
            width_px=1280,
            height_px=720,
        )
        rgb_path, _ = _render_view(
            cam, renders_dir / f"_tmp_{eid}", seed=999, export_depth_npy=False
        )
        rgb_path.replace(renders_dir / f"{eid}_overview.png")
        (renders_dir / f"_tmp_{eid}").rmdir()
        print(f"[ARCH RENDER] {eid}_overview.png")


if __name__ == "__main__":
    main()
