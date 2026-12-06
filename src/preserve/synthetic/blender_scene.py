"""Reproducible Blender (bpy) scene generator for PRESERVE synthetic construction scenes.

Run inside Blender headless mode:
    blender --background --python src/preserve/synthetic/blender_scene.py -- \
        --output assets/synthetic_scenes
"""

from __future__ import annotations

import argparse
import sys
from math import radians
from pathlib import Path
from typing import Any

from preserve.synthetic.manifest import build_manifest
from preserve.synthetic.spec import SceneStateSpec, build_scenario_family
from preserve.synthetic.topdown import render_topdown_schematic


def _clear_blender_scene(bpy_mod: Any) -> None:
    bpy = bpy_mod
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _create_material(bpy_mod: Any, name: str, rgb: tuple[int, int, int]) -> Any:
    bpy = bpy_mod
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (
            rgb[0] / 255.0,
            rgb[1] / 255.0,
            rgb[2] / 255.0,
            1.0,
        )
        bsdf.inputs["Roughness"].default_value = 0.72
    return mat


def _build_blender_state(bpy_mod: Any, spec: SceneStateSpec, scene_dir: Path) -> None:
    from mathutils import Vector  # type: ignore[import-not-found]

    bpy = bpy_mod
    _clear_blender_scene(bpy)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.resolution_x = spec.camera.width_px
    scene.render.resolution_y = spec.camera.height_px
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # Enable depth and object index passes for segmentation
    view_layer = scene.view_layers[0]
    view_layer.use_pass_z = True
    view_layer.use_pass_object_index = True

    # World ambient lighting
    world = bpy.data.worlds.new("PreserveSiteWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.78, 0.82, 0.88, 1.0)
        bg.inputs["Strength"].default_value = 0.65

    # Key directional sun + soft overhead construction area light
    sun_data = bpy.data.lights.new(name="SiteSun", type="SUN")
    sun_data.energy = 2.6
    sun_obj = bpy.data.objects.new(name="SiteSun", object_data=sun_data)
    bpy.context.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (radians(38.0), radians(16.0), radians(25.0))

    area_data = bpy.data.lights.new(name="SiteOverhead", type="AREA")
    area_data.energy = 220.0
    area_data.size = 4.0
    area_obj = bpy.data.objects.new(name="SiteOverhead", object_data=area_data)
    bpy.context.collection.objects.link(area_obj)
    area_obj.location = (4.0, 3.0, 4.6)

    # Create procedural box primitives
    for obj_spec in spec.objects:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=obj_spec.center_m)
        obj = bpy.context.active_object
        obj.name = obj_spec.object_id
        obj.scale = obj_spec.size_m
        obj.rotation_euler = (0.0, 0.0, obj_spec.yaw_rad)
        obj.pass_index = obj_spec.semantic_id
        mat = _create_material(bpy, f"mat_{obj_spec.object_id}", obj_spec.color_rgb)
        obj.data.materials.append(mat)

    # Camera setup matching CameraSpec
    cam_data = bpy.data.cameras.new(name=spec.camera.camera_id)
    cam_data.lens_unit = "FOV"
    cam_data.angle = radians(spec.camera.fov_horizontal_deg)
    cam_data.clip_start = 0.05
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new(name=spec.camera.camera_id, object_data=cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = spec.camera.position_m
    direction = Vector(spec.camera.target_m) - Vector(spec.camera.position_m)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    # Compositor outputs for RGB, depth, and object-index segmentation
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    rl = tree.nodes.new("CompositorNodeRLayers")

    rgb_out = tree.nodes.new("CompositorNodeOutputFile")
    rgb_out.base_path = str(scene_dir)
    rgb_out.file_slots[0].path = "rgb"
    tree.links.new(rl.outputs["Image"], rgb_out.inputs[0])

    scene.render.filepath = str(scene_dir / "rgb.png")
    bpy.ops.render.render(write_still=True)


def generate_with_blender(output_dir: Path, states: tuple[str, ...] | None = None) -> list[Path]:
    """Generate synthetic scenes using Blender's bpy engine."""
    import bpy  # type: ignore[import-not-found]

    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for spec in build_scenario_family():
        if states is not None and spec.state_id.value not in states:
            continue
        scene_dir = output_dir / spec.state_id.value
        scene_dir.mkdir(parents=True, exist_ok=True)
        _build_blender_state(bpy, spec, scene_dir)
        render_topdown_schematic(spec, scene_dir / "topdown.png")
        manifest = build_manifest(spec, render_backend="blender")
        manifest_path = scene_dir / "manifest.json"
        manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        generated.append(scene_dir)
    return generated


def main(argv: list[str] | None = None) -> None:
    if argv is None:
        raw = sys.argv
        argv = raw[raw.index("--") + 1 :] if "--" in raw else raw[1:]
    parser = argparse.ArgumentParser(description="Generate PRESERVE synthetic scenes in Blender.")
    parser.add_argument("--output", type=Path, default=Path("assets/synthetic_scenes"))
    parser.add_argument("--states", nargs="*", default=None)
    args = parser.parse_args(argv)
    generate_with_blender(args.output, tuple(args.states) if args.states else None)


if __name__ == "__main__":
    main()
