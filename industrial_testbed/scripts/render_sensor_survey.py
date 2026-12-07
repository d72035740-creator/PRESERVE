"""Export an isolated pre-delivery survey from the Antigravity Blender testbed."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

import bpy
import mathutils
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from industrial_testbed.scripts import build_blender_env as builder  # noqa: E402
from industrial_testbed.scripts.scene_spec import CameraViewpoint, build_scenarios  # noqa: E402

SURVEY = "industrial-pre-delivery-survey"
STAMP = "2026-12-01T07:00:00+00:00"


def export(output: Path, samples: int) -> None:
    # A separate authored work stage leaves the transport floor vacant. The
    # originating Blender files and all published native views stay intact.
    baseline = next(x for x in build_scenarios() if x.scene_id == "scene_01_baseline")
    original_lighting = builder.build_mep_and_lighting

    def prefit_lighting(materials, collection):
        original_lighting(materials, collection)
        for obj in list(collection.objects):
            if obj.get("semantic_id") == 8 or obj.name == "ceiling_slab":
                bpy.data.objects.remove(obj, do_unlink=True)

    builder.build_mep_and_lighting = prefit_lighting
    try:
        builder.build_scene_for_config(baseline, samples=samples)
    finally:
        builder.build_mep_and_lighting = original_lighting
    for obj in list(bpy.data.objects):
        if obj.get("semantic_id") in (4, 5) or obj.name == "ofci_switchgear_root":
            bpy.data.objects.remove(obj, do_unlink=True)

    scene = bpy.context.scene
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.cycles.use_denoising = False
    scene.cycles.seed = 214
    for view, x, height, fov in (
        ("survey-west", 4.8, 14.0, 84.0),
        ("survey-east", 19.2, 14.0, 84.0),
        ("survey-west-local", 6.0, 11.0, 65.0),
        ("survey-east-local", 18.0, 11.0, 65.0),
    ):
        spec = CameraViewpoint(
            view,
            "Supplemental pre-delivery survey",
            (x, 8, height),
            (x + 0.4, 8.2, 0),
            (0, 1, 0),
            width_px=640,
            height_px=480,
            fov_horizontal_deg=fov,
        )
        camera = builder.setup_blender_camera(spec)
        directory = output / SURVEY / view
        directory.mkdir(parents=True, exist_ok=True)
        rgb = directory / "rgb.png"
        depth_path = directory / "depth.npy"
        scene.render.filepath = str(rgb)
        bpy.ops.render.render(write_still=True)
        w2c, c2w, h = spec.compute_matrices()
        intrinsics = np.array(spec.intrinsics_matrix())
        # Image pixel centers use the Blender raster's half-pixel convention.
        ray_rotation = np.asarray(c2w)[:3, :3] @ np.linalg.inv(intrinsics)
        deps = bpy.context.evaluated_depsgraph_get()
        center = camera.matrix_world.translation
        forward = mathutils.Vector(tuple(np.asarray(c2w)[:3, 2]))
        depth = np.zeros((spec.height_px, spec.width_px), dtype=np.float32)
        for v in range(spec.height_px):
            for u in range(spec.width_px):
                ray = mathutils.Vector(tuple(ray_rotation @ (u + 0.5, v + 0.5, 1)))
                hit, position, *_ = scene.ray_cast(deps, center, ray, distance=60)
                if hit:
                    depth[v, u] = (position - center).dot(forward)
        np.save(depth_path, depth, allow_pickle=False)
        # Report calibration in integer array-index coordinates.
        intrinsics[:2, 2] -= 0.5
        hmat = np.array(h) @ np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
        metadata = {
            "observation_id": f"{SURVEY}__{view}",
            "scene_id": SURVEY,
            "camera_id": view,
            "captured_at_utc": STAMP,
            "synthetic_notice": "Supplemental pre-delivery Blender sensor simulation.",
            "depth_provenance": "idealized_synthetic_raycast_z_depth",
            "coordinate_frame": "site_z_up_right_handed_si_m",
            "camera_optical_frame": "opencv_pinhole (+X right, +Y down, +Z forward)",
            "units": {"length": "m", "depth": "m (NPY float32 optical axis Z)"},
            "resolution_px": {"width": spec.width_px, "height": spec.height_px},
            "intrinsics_matrix_K": intrinsics.tolist(),
            "world_to_camera": w2c,
            "camera_to_world": c2w,
            "pixel_to_floor_homography": (hmat / hmat[2, 2]).tolist(),
            "perturbation_params": {},
            "files": {
                key: {"path": file.name, "sha256": sha256(file.read_bytes()).hexdigest()}
                for key, file in (("rgb_png", rgb), ("depth_npy", depth_path))
            },
        }
        (directory / "observation_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Sensor export: {directory}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=6)
    options = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    export(options.output.resolve(), options.samples)
