"""Render high-res judge-facing Blender Cycles assets (Asset A Hero, Asset B Cutaway).

Run inside Blender headless mode:
    blender --background --python industrial_testbed/scripts/render_hero_and_cutaway.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
import mathutils

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from industrial_testbed.scripts.build_blender_env import build_scene_for_config  # noqa: E402
from industrial_testbed.scripts.scene_spec import CameraViewpoint, build_scenarios  # noqa: E402


def _aim_camera(
    cam_obj: bpy.types.Object,
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
    fov_deg: float,
    w: int,
    h: int,
) -> None:
    cam_spec = CameraViewpoint(
        "pres_cam", "presentation", pos, target, width_px=w, height_px=h, fov_horizontal_deg=fov_deg
    )
    _, c2w, _ = cam_spec.compute_matrices()
    cv_to_bl = mathutils.Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))
    cam_obj.matrix_world = mathutils.Matrix(c2w) @ cv_to_bl
    cam_obj.data.lens_unit = "FOV"
    cam_obj.data.angle = math.radians(fov_deg)
    scene = bpy.context.scene
    scene.camera = cam_obj
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100


def main() -> None:
    root = REPO_ROOT / "industrial_testbed"
    pres_dir = root / "presentation"
    pres_dir.mkdir(parents=True, exist_ok=True)

    sc_base = next(s for s in build_scenarios() if s.scene_id == "scene_01_baseline")
    build_scene_for_config(sc_base, samples=56, include_switchgear=True)

    cam_data = bpy.data.cameras.new("PresentationCam")
    cam_data.clip_start = 0.1
    cam_data.clip_end = 150.0
    cam_obj = bpy.data.objects.new("PresentationCam", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)

    scene = bpy.context.scene
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    # Asset A: Hero Image (2560x1440)
    _aim_camera(cam_obj, (0.55, 4.3, 1.72), (7.2, 8.3, 1.25), fov_deg=72.0, w=2560, h=1440)
    scene.render.filepath = str(pres_dir / "asset_a_hero.png")
    bpy.ops.render.render(write_still=True)
    print("[ASSET A] Rendered 2560x1440 hero image")

    # Asset B: Architectural Cutaway (1920x1080) - hide ceiling_slab for cutaway visibility
    ceil = bpy.data.objects.get("ceiling_slab")
    if ceil:
        ceil.hide_render = True
    # Also hide beams/ducts above 3.8m so corridors are crystal clear in cutaway
    for obj in bpy.data.objects:
        if obj.name.startswith(("steel_beam_", "hvac_duct_", "light_")):
            obj.hide_render = True

    scene.cycles.samples = 40
    _aim_camera(cam_obj, (12.0, -5.5, 16.5), (12.0, 8.0, 0.8), fov_deg=54.0, w=1920, h=1080)
    scene.render.filepath = str(pres_dir / "asset_b_cutaway_raw.png")
    bpy.ops.render.render(write_still=True)
    print("[ASSET B] Rendered 1920x1080 cutaway raw image")


if __name__ == "__main__":
    main()
