"""Photorealistic Blender (bpy) scene generator for PRESERVE synthetic construction scenes.

Executed inside Blender headless mode via ``generate.py`` or directly:
    blender --background --python src/preserve/synthetic/blender_scene.py -- --spec-json <path>

Preserves exact mathematical geometry, obstacle bounds, and pinhole camera calibration
while rendering photorealistic architectural materials, switchgear details, and daylighting.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from math import radians
from pathlib import Path
from typing import Any


def _configure_cycles_device(bpy_mod: Any, scene: Any) -> str:
    """Prefer GPU (OPTIX/CUDA) when available, falling back cleanly to CPU."""
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3

    prefs = bpy_mod.context.preferences.addons["cycles"].preferences
    for backend_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend_type
            prefs.get_devices()
            gpu_devices = [d for d in prefs.devices if d.type == backend_type]
            if gpu_devices:
                for dev in prefs.devices:
                    dev.use = dev.type in (backend_type, "CPU")
                scene.cycles.device = "GPU"
                return f"{backend_type}:{gpu_devices[0].name}"
        except Exception:
            continue

    scene.cycles.device = "CPU"
    return "CPU"


def _configure_color_management(scene: Any) -> None:
    """Apply natural photographic tone mapping (AgX preferred, Filmic fallback)."""
    view = scene.view_settings
    for transform in ("AgX", "Filmic"):
        try:
            view.view_transform = transform
            break
        except Exception:
            continue
    for look in ("AgX - Medium High Contrast", "Medium High Contrast", "None"):
        try:
            view.look = look
            break
        except Exception:
            continue
    view.exposure = 0.0


def _new_material(bpy_mod: Any, name: str) -> tuple[Any, Any, Any, Any]:
    mat = bpy_mod.data.materials.new(name=name)
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = tree.nodes
    links = tree.links
    bsdf = nodes.get("Principled BSDF")
    return mat, nodes, links, bsdf


def _make_concrete_floor_material(bpy_mod: Any) -> Any:
    mat, nodes, links, bsdf = _new_material(bpy_mod, "mat_concrete_floor")
    tex_coord = nodes.new("ShaderNodeTexCoord")

    # Macro concrete pour/dust variation
    noise_macro = nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 1.8
    noise_macro.inputs["Detail"].default_value = 8.0
    noise_macro.inputs["Roughness"].default_value = 0.65
    links.new(tex_coord.outputs["Object"], noise_macro.inputs["Vector"])

    # Fine aggregate grain
    noise_fine = nodes.new("ShaderNodeTexNoise")
    noise_fine.inputs["Scale"].default_value = 28.0
    noise_fine.inputs["Detail"].default_value = 10.0
    links.new(tex_coord.outputs["Object"], noise_fine.inputs["Vector"])

    # 1m slab expansion joints via Brick texture
    brick = nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Brick Width"].default_value = 1.0
    brick.inputs["Row Height"].default_value = 1.0
    brick.inputs["Mortar Size"].default_value = 0.008
    brick.inputs["Mortar Smooth"].default_value = 0.2
    brick.inputs["Color1"].default_value = (0.34, 0.33, 0.31, 1.0)
    brick.inputs["Color2"].default_value = (0.38, 0.37, 0.35, 1.0)
    brick.inputs["Mortar"].default_value = (0.16, 0.16, 0.15, 1.0)
    links.new(tex_coord.outputs["Object"], brick.inputs["Vector"])

    mix_col = nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["Factor"].default_value = 0.35
    links.new(brick.outputs["Color"], mix_col.inputs["A"])

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.28
    ramp.color_ramp.elements[0].color = (0.27, 0.26, 0.24, 1.0)
    ramp.color_ramp.elements[1].position = 0.72
    ramp.color_ramp.elements[1].color = (0.44, 0.42, 0.39, 1.0)
    links.new(noise_macro.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], mix_col.inputs["B"])
    links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])

    rough_ramp = nodes.new("ShaderNodeValToRGB")
    rough_ramp.color_ramp.elements[0].position = 0.2
    rough_ramp.color_ramp.elements[0].color = (0.58, 0.58, 0.58, 1.0)
    rough_ramp.color_ramp.elements[1].position = 0.8
    rough_ramp.color_ramp.elements[1].color = (0.88, 0.88, 0.88, 1.0)
    links.new(noise_macro.outputs["Fac"], rough_ramp.inputs["Fac"])
    links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])

    bump_joint = nodes.new("ShaderNodeBump")
    bump_joint.inputs["Strength"].default_value = 0.28
    bump_joint.inputs["Distance"].default_value = 0.01
    links.new(brick.outputs["Fac"], bump_joint.inputs["Height"])

    bump_grain = nodes.new("ShaderNodeBump")
    bump_grain.inputs["Strength"].default_value = 0.12
    bump_grain.inputs["Distance"].default_value = 0.004
    links.new(noise_fine.outputs["Fac"], bump_grain.inputs["Height"])
    links.new(bump_joint.outputs["Normal"], bump_grain.inputs["Normal"])
    links.new(bump_grain.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _make_concrete_structure_material(
    bpy_mod: Any, name: str, tint: tuple[float, float, float]
) -> Any:
    mat, nodes, links, bsdf = _new_material(bpy_mod, name)
    tex_coord = nodes.new("ShaderNodeTexCoord")

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.5
    noise.inputs["Detail"].default_value = 9.0
    noise.inputs["Roughness"].default_value = 0.65
    links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

    # Formwork panel lines
    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Z"
    wave.inputs["Scale"].default_value = 1.2
    wave.inputs["Distortion"].default_value = 0.4
    links.new(tex_coord.outputs["Object"], wave.inputs["Vector"])

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (tint[0] * 0.78, tint[1] * 0.78, tint[2] * 0.78, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (tint[0] * 1.12, tint[1] * 1.12, tint[2] * 1.12, 1.0)
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.80
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.16
    bump.inputs["Distance"].default_value = 0.008
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _make_masonry_material(
    bpy_mod: Any,
    name: str,
    block_col_a: tuple[float, float, float],
    block_col_b: tuple[float, float, float],
) -> Any:
    mat, nodes, links, bsdf = _new_material(bpy_mod, name)
    tex_coord = nodes.new("ShaderNodeTexCoord")

    brick = nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.5
    brick.inputs["Scale"].default_value = 2.5
    brick.inputs["Brick Width"].default_value = 0.40
    brick.inputs["Row Height"].default_value = 0.20
    brick.inputs["Mortar Size"].default_value = 0.016
    brick.inputs["Mortar Smooth"].default_value = 0.12
    brick.inputs["Color1"].default_value = (*block_col_a, 1.0)
    brick.inputs["Color2"].default_value = (*block_col_b, 1.0)
    brick.inputs["Mortar"].default_value = (0.24, 0.23, 0.22, 1.0)

    # Map XYZ to XY-like brick projection on vertical faces (X+Y, Z)
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(tex_coord.outputs["Object"], sep.inputs["Vector"])
    add_xy = nodes.new("ShaderNodeMath")
    add_xy.operation = "ADD"
    links.new(sep.outputs["X"], add_xy.inputs[0])
    links.new(sep.outputs["Y"], add_xy.inputs[1])
    comb = nodes.new("ShaderNodeCombineXYZ")
    links.new(add_xy.outputs["Value"], comb.inputs["X"])
    links.new(sep.outputs["Z"], comb.inputs["Y"])
    links.new(comb.outputs["Vector"], brick.inputs["Vector"])

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 14.0
    noise.inputs["Detail"].default_value = 8.0
    links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.22
    links.new(brick.outputs["Color"], mix.inputs["A"])
    links.new(noise.outputs["Color"], mix.inputs["B"])
    links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.88

    bump_mortar = nodes.new("ShaderNodeBump")
    bump_mortar.inputs["Strength"].default_value = 0.45
    bump_mortar.inputs["Distance"].default_value = 0.012
    links.new(brick.outputs["Fac"], bump_mortar.inputs["Height"])

    bump_grain = nodes.new("ShaderNodeBump")
    bump_grain.inputs["Strength"].default_value = 0.14
    bump_grain.inputs["Distance"].default_value = 0.005
    links.new(noise.outputs["Fac"], bump_grain.inputs["Height"])
    links.new(bump_mortar.outputs["Normal"], bump_grain.inputs["Normal"])
    links.new(bump_grain.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _make_metal_material(
    bpy_mod: Any,
    name: str,
    color: tuple[float, float, float],
    metallic: float,
    roughness: float,
    emission_strength: float = 0.0,
) -> Any:
    mat, nodes, links, bsdf = _new_material(bpy_mod, name)
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _add_box(
    bpy_mod: Any,
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    material: Any,
    pass_index: int = 0,
) -> Any:
    bpy_mod.ops.mesh.primitive_cube_add(size=1.0, location=center)
    obj = bpy_mod.context.active_object
    obj.name = name
    obj.scale = size
    obj.pass_index = pass_index
    obj.data.materials.append(material)
    return obj


def _build_switchgear_cabinet(
    bpy_mod: Any,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    semantic_id: int,
) -> None:
    """Build a detailed industrial switchgear cabinet strictly inside its declared envelope."""
    cx, cy, cz = center
    sx, sy, sz = size  # (0.8, 0.6, 1.8)
    z0 = cz - sz / 2.0  # 0.0

    mat_body = _make_metal_material(bpy_mod, "mat_switchgear_body", (0.09, 0.25, 0.32), 0.30, 0.36)
    mat_door = _make_metal_material(bpy_mod, "mat_switchgear_door", (0.12, 0.30, 0.38), 0.28, 0.34)
    mat_steel = _make_metal_material(bpy_mod, "mat_brushed_steel", (0.62, 0.64, 0.66), 0.90, 0.26)
    mat_dark = _make_metal_material(bpy_mod, "mat_vent_louver", (0.05, 0.06, 0.07), 0.55, 0.45)
    mat_warn = _make_metal_material(bpy_mod, "mat_warning_yellow", (0.85, 0.62, 0.04), 0.05, 0.35)
    mat_led_g = _make_metal_material(
        bpy_mod, "mat_led_green", (0.10, 0.85, 0.30), 0.0, 0.2, emission_strength=3.0
    )
    mat_led_a = _make_metal_material(
        bpy_mod, "mat_led_amber", (0.95, 0.58, 0.05), 0.0, 0.2, emission_strength=3.0
    )

    # Steel base plinth (0.0 .. 0.10 m)
    _add_box(
        bpy_mod,
        "switchgear_plinth",
        (cx, cy, z0 + 0.05),
        (sx - 0.04, sy - 0.04, 0.10),
        mat_dark,
        semantic_id,
    )
    # Main steel enclosure (0.10 .. 1.78 m)
    _add_box(
        bpy_mod,
        "switchgear_cabinet",
        (cx, cy, z0 + 0.94),
        (sx - 0.02, sy - 0.02, sz - 0.12),
        mat_body,
        semantic_id,
    )
    # Top rain/dust hood cap (1.78 .. 1.80 m)
    _add_box(
        bpy_mod,
        "switchgear_cap",
        (cx, cy, z0 + sz - 0.01),
        (sx, sy, 0.02),
        mat_steel,
        semantic_id,
    )

    # Door panels & detailing on both -Y side (facing overview camera) and +X front face
    y_front = cy - sy / 2.0 + 0.008
    for door_idx, dx in enumerate((-0.18, 0.18)):
        _add_box(
            bpy_mod,
            f"sg_door_y_{door_idx}",
            (cx + dx, y_front, z0 + 0.94),
            (0.34, 0.014, 1.56),
            mat_door,
            semantic_id,
        )
        # Hinges
        for hz in (0.35, 0.94, 1.52):
            _add_box(
                bpy_mod,
                f"sg_hinge_{door_idx}_{hz}",
                (cx + dx - 0.16, y_front - 0.005, z0 + hz),
                (0.02, 0.012, 0.06),
                mat_steel,
                semantic_id,
            )
        # Door handle
        _add_box(
            bpy_mod,
            f"sg_handle_{door_idx}",
            (cx + dx + 0.13, y_front - 0.008, z0 + 0.92),
            (0.022, 0.016, 0.14),
            mat_steel,
            semantic_id,
        )
        # Louvered vent slats (lower & upper)
        for vz_base in (0.28, 1.46):
            for s_i in range(4):
                _add_box(
                    bpy_mod,
                    f"sg_louver_{door_idx}_{vz_base}_{s_i}",
                    (cx + dx, y_front - 0.004, z0 + vz_base + s_i * 0.028),
                    (0.22, 0.01, 0.012),
                    mat_dark,
                    semantic_id,
                )

    # Control/metering panel & warning placard on left -Y door
    _add_box(
        bpy_mod,
        "sg_control_panel",
        (cx - 0.18, y_front - 0.005, z0 + 1.18),
        (0.22, 0.012, 0.18),
        mat_dark,
        semantic_id,
    )
    _add_box(
        bpy_mod,
        "sg_led_run",
        (cx - 0.24, y_front - 0.010, z0 + 1.22),
        (0.018, 0.006, 0.018),
        mat_led_g,
        semantic_id,
    )
    _add_box(
        bpy_mod,
        "sg_led_warn",
        (cx - 0.20, y_front - 0.010, z0 + 1.22),
        (0.018, 0.006, 0.018),
        mat_led_a,
        semantic_id,
    )
    _add_box(
        bpy_mod,
        "sg_warning_placard",
        (cx + 0.18, y_front - 0.005, z0 + 1.18),
        (0.12, 0.010, 0.09),
        mat_warn,
        semantic_id,
    )

    # +X face detailing (visible from corridor / lower-corridor cameras)
    x_front = cx + sx / 2.0 - 0.008
    _add_box(
        bpy_mod,
        "sg_door_x",
        (x_front, cy, z0 + 0.94),
        (0.014, sy - 0.06, 1.56),
        mat_door,
        semantic_id,
    )
    _add_box(
        bpy_mod,
        "sg_handle_x",
        (x_front + 0.008, cy + 0.20, z0 + 0.92),
        (0.016, 0.022, 0.14),
        mat_steel,
        semantic_id,
    )
    _add_box(
        bpy_mod,
        "sg_placard_x",
        (x_front + 0.005, cy, z0 + 1.22),
        (0.010, 0.12, 0.09),
        mat_warn,
        semantic_id,
    )


def _add_architectural_framing(bpy_mod: Any, mat_concrete: Any) -> None:
    """Add non-blocking industrial concrete columns and overhead beams (z >= 2.85 m)."""
    # Structural columns at north-west, north-east, south-east, and north mid-span
    for idx, (col_x, col_y) in enumerate(((0.15, 5.85), (7.85, 5.85), (7.85, 0.15), (4.0, 5.85))):
        _add_box(
            bpy_mod,
            f"arch_column_{idx}",
            (col_x, col_y, 1.50),
            (0.30, 0.30, 3.00),
            mat_concrete,
        )
    # Overhead perimeter header beams (north & east) + single interior ceiling beam
    # Staggered in Z so there is zero coplanar overlap and zero foreground occlusion.
    _add_box(bpy_mod, "arch_beam_north", (4.0, 5.85, 2.98), (8.0, 0.28, 0.32), mat_concrete)
    _add_box(bpy_mod, "arch_beam_east", (7.85, 3.0, 2.98), (0.28, 5.70, 0.32), mat_concrete)
    _add_box(bpy_mod, "arch_beam_mid", (4.0, 3.0, 3.18), (0.26, 5.60, 0.28), mat_concrete)


def _setup_lighting(bpy_mod: Any, scene: Any) -> None:
    """Configure physically plausible construction-site daylight and soft indirect bounce."""
    world = bpy_mod.data.worlds.new("PreserveDaylightWorld")
    scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputWorld")
    bg = nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.75
    sky = nodes.new("ShaderNodeTexSky")
    for sky_type in ("NISHITA", "PREETHAM"):
        try:
            sky.sky_type = sky_type
            break
        except Exception:
            continue
    if hasattr(sky, "sun_elevation"):
        sky.sun_elevation = radians(38.0)
    if hasattr(sky, "sun_rotation"):
        sky.sun_rotation = radians(32.0)
    links.new(sky.outputs["Color"], bg.inputs["Color"])
    links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Key directional sun
    sun_data = bpy_mod.data.lights.new(name="SiteDaylightSun", type="SUN")
    sun_data.energy = 3.0
    sun_data.angle = radians(2.8)
    sun_obj = bpy_mod.data.objects.new(name="SiteDaylightSun", object_data=sun_data)
    bpy_mod.context.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (radians(42.0), radians(18.0), radians(28.0))

    # Soft construction-bay skylight / bounce area lights
    for name, loc, energy in (
        ("SkyBounceWest", (1.6, 3.0, 4.2), 140.0),
        ("SkyBounceEast", (6.2, 2.6, 4.2), 110.0),
    ):
        area_data = bpy_mod.data.lights.new(name=name, type="AREA")
        area_data.energy = energy
        area_data.size = 3.2
        area_obj = bpy_mod.data.objects.new(name=name, object_data=area_data)
        bpy_mod.context.collection.objects.link(area_obj)
        area_obj.location = loc


def _create_camera(bpy_mod: Any, cam_spec: dict[str, Any]) -> Any:
    from mathutils import Vector  # type: ignore[import-not-found]

    cam_data = bpy_mod.data.cameras.new(name=cam_spec["camera_id"])
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.lens_unit = "FOV"
    cam_data.angle = radians(float(cam_spec["fov_horizontal_deg"]))
    cam_data.clip_start = 0.05
    cam_data.clip_end = 60.0
    cam_obj = bpy_mod.data.objects.new(name=cam_spec["camera_id"], object_data=cam_data)
    bpy_mod.context.collection.objects.link(cam_obj)
    pos = Vector(cam_spec["position_m"])
    target = Vector(cam_spec["target_m"])
    cam_obj.location = pos
    cam_obj.rotation_euler = (target - pos).to_track_quat("-Z", "Y").to_euler()
    return cam_obj


def render_state_in_blender(
    spec_dict: dict[str, Any],
    scene_dir: Path,
    *,
    samples: int = 48,
) -> dict[str, Any]:
    """Build one complete photorealistic scene state in Blender and render configured views."""
    import bpy  # type: ignore[import-not-found]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    device_label = _configure_cycles_device(bpy, scene)
    scene.cycles.samples = samples
    _configure_color_management(scene)

    cam_primary = spec_dict["camera"]
    scene.render.resolution_x = int(cam_primary["width_px"])
    scene.render.resolution_y = int(cam_primary["height_px"])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    mat_floor = _make_concrete_floor_material(bpy)
    mat_core = _make_concrete_structure_material(bpy, "mat_concrete_core", (0.34, 0.35, 0.36))
    mat_perim = _make_concrete_structure_material(bpy, "mat_concrete_perim", (0.40, 0.39, 0.37))
    mat_wall_a = _make_masonry_material(
        bpy, "mat_masonry_wall_a", (0.44, 0.34, 0.27), (0.38, 0.29, 0.23)
    )
    mat_wall_b = _make_masonry_material(
        bpy, "mat_masonry_wall_b", (0.42, 0.24, 0.22), (0.36, 0.20, 0.18)
    )
    mat_target = _make_metal_material(bpy, "mat_delivery_target", (0.14, 0.50, 0.28), 0.0, 0.45)

    for obj in spec_dict["objects"]:
        oid = obj["object_id"]
        cat = obj["category"]
        center = tuple(obj["center_m"])
        size = tuple(obj["size_m"])
        sem_id = int(obj["semantic_id"])

        if oid == "switchgear_cabinet":
            _build_switchgear_cabinet(bpy, center, size, sem_id)
        elif cat == "floor":
            _add_box(bpy, oid, center, size, mat_floor, sem_id)
        elif cat == "structural_divider":
            _add_box(bpy, oid, center, size, mat_core, sem_id)
        elif cat == "perimeter_wall":
            _add_box(bpy, oid, center, size, mat_perim, sem_id)
        elif oid == "wall_a":
            _add_box(bpy, oid, center, size, mat_wall_a, sem_id)
        elif oid == "wall_b":
            _add_box(bpy, oid, center, size, mat_wall_b, sem_id)
        elif cat == "goal_marker":
            _add_box(bpy, oid, center, size, mat_target, sem_id)

    _add_architectural_framing(bpy, mat_perim)
    _setup_lighting(bpy, scene)

    scene_dir.mkdir(parents=True, exist_ok=True)
    primary_cam_obj = _create_camera(bpy, cam_primary)
    scene.camera = primary_cam_obj

    # Save .blend file before rendering
    blend_path = scene_dir / "scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    t0 = time.perf_counter()
    scene.render.filepath = str(scene_dir / "rgb.png")
    bpy.ops.render.render(write_still=True)

    # Render optional engineering overview & smartphone perspective views
    overview_spec = spec_dict.get("overview_camera")
    if overview_spec:
        if overview_spec["camera_id"] == cam_primary["camera_id"]:
            (scene_dir / "overview.png").write_bytes((scene_dir / "rgb.png").read_bytes())
        else:
            scene.camera = _create_camera(bpy, overview_spec)
            scene.render.filepath = str(scene_dir / "overview.png")
            bpy.ops.render.render(write_still=True)

    smartphone_spec = spec_dict.get("smartphone_camera")
    if smartphone_spec:
        if smartphone_spec["camera_id"] == cam_primary["camera_id"]:
            (scene_dir / "smartphone_view.png").write_bytes((scene_dir / "rgb.png").read_bytes())
        else:
            scene.camera = _create_camera(bpy, smartphone_spec)
            scene.render.filepath = str(scene_dir / "smartphone_view.png")
            bpy.ops.render.render(write_still=True)

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "state_id": spec_dict["state_id"],
        "render_device": device_label,
        "render_time_s": elapsed,
        "samples": samples,
    }


def main(argv: list[str] | None = None) -> None:
    if argv is None:
        raw = sys.argv
        argv = raw[raw.index("--") + 1 :] if "--" in raw else raw[1:]
    parser = argparse.ArgumentParser(description="Render PRESERVE synthetic scenes in Blender.")
    parser.add_argument("--spec-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--results-json", type=Path, required=True)
    args = parser.parse_args(argv)

    specs = json.loads(args.spec_json.read_text(encoding="utf-8"))
    results = []
    for spec_dict in specs:
        res = render_state_in_blender(
            spec_dict,
            args.output / spec_dict["state_id"],
            samples=args.samples,
        )
        results.append(res)
        print(
            f"[blender] {res['state_id']:24s} device={res['render_device']} "
            f"time={res['render_time_s']:.2f}s"
        )
    args.results_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
