"""Procedural Blender 5.2 Cycles industrial data-center testbed generator.

Run inside Blender headless mode:
    blender --background --python industrial_testbed/scripts/build_blender_env.py -- --help
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import sys
import time
import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import bpy
import mathutils
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from industrial_testbed.scripts.scene_spec import (  # noqa: E402
    SEMANTIC_CLASSES,
    BoxObject,
    CameraViewpoint,
    ScenarioConfig,
    build_cameras,
    build_scenarios,
    build_static_objects,
    wall_a_object,
    wall_b_object,
)

DEPTH_UNITS_PER_M = 2000
EPOCH = datetime(2026, 12, 1, 7, 0, 0, tzinfo=UTC)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0


def configure_cycles(samples: int = 36) -> str:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 2
    scene.cycles.sample_clamp_indirect = 4.0

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0
    return "CPU:Ryzen7"


def _new_mat(name: str) -> tuple[Any, Any, Any, Any]:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    return mat, nodes, links, bsdf


def build_materials() -> dict[str, Any]:
    mats: dict[str, Any] = {}

    # 1. Unfinished concrete floor with 1.5m saw-cut joints and dust
    mat, nodes, links, bsdf = _new_mat("mat_concrete_floor")
    tc = nodes.new("ShaderNodeTexCoord")
    brick = nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Brick Width"].default_value = 1.5
    brick.inputs["Row Height"].default_value = 1.5
    brick.inputs["Mortar Size"].default_value = 0.012
    brick.inputs["Color1"].default_value = (0.31, 0.30, 0.28, 1.0)
    brick.inputs["Color2"].default_value = (0.35, 0.34, 0.32, 1.0)
    brick.inputs["Mortar"].default_value = (0.14, 0.14, 0.13, 1.0)
    links.new(tc.outputs["Object"], brick.inputs["Vector"])

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.5
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65
    links.new(tc.outputs["Object"], noise.inputs["Vector"])

    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["Factor"].default_value = 0.35
    links.new(brick.outputs["Color"], mix.inputs["A"])
    links.new(noise.outputs["Color"], mix.inputs["B"])
    links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    ramp_r = nodes.new("ShaderNodeValToRGB")
    ramp_r.color_ramp.elements[0].color = (0.58, 0.58, 0.58, 1.0)
    ramp_r.color_ramp.elements[1].color = (0.86, 0.86, 0.86, 1.0)
    links.new(noise.outputs["Fac"], ramp_r.inputs["Fac"])
    links.new(ramp_r.outputs["Color"], bsdf.inputs["Roughness"])

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.15
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mats["floor"] = mat

    # 2. Cast concrete columns & core
    mat, nodes, links, bsdf = _new_mat("mat_concrete_wall")
    tc = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.2
    noise.inputs["Detail"].default_value = 7.0
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.28, 0.28, 0.27, 1.0)
    ramp.color_ramp.elements[1].color = (0.40, 0.39, 0.38, 1.0)
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.82
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mats["concrete"] = mat

    # 3. Structural steel / galvanized MEP
    mat, nodes, links, bsdf = _new_mat("mat_galv_steel")
    bsdf.inputs["Base Color"].default_value = (0.48, 0.50, 0.52, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.85
    bsdf.inputs["Roughness"].default_value = 0.36
    mats["steel"] = mat

    # 4. Switchgear ANSI-61 powder-coated gray
    mat, nodes, links, bsdf = _new_mat("mat_switchgear_ansi61")
    bsdf.inputs["Base Color"].default_value = (0.34, 0.37, 0.39, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.35
    bsdf.inputs["Roughness"].default_value = 0.42
    mats["switchgear"] = mat

    # 5. Switchgear dark trim / louvers / handles
    mat, nodes, links, bsdf = _new_mat("mat_switchgear_dark")
    bsdf.inputs["Base Color"].default_value = (0.08, 0.09, 0.10, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.70
    bsdf.inputs["Roughness"].default_value = 0.35
    mats["switchgear_dark"] = mat

    # 6. Safety yellow (bollards, lifting lugs, warning placards)
    mat, nodes, links, bsdf = _new_mat("mat_safety_yellow")
    bsdf.inputs["Base Color"].default_value = (0.85, 0.58, 0.04, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.15
    bsdf.inputs["Roughness"].default_value = 0.38
    mats["safety_yellow"] = mat

    # 7. Gypsum drywall (partition walls)
    mat, nodes, links, bsdf = _new_mat("mat_gypsum")
    tc = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 5.0
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.64, 0.63, 0.59, 1.0)
    ramp.color_ramp.elements[1].color = (0.74, 0.72, 0.68, 1.0)
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.85
    mats["gypsum"] = mat

    # 8. Fire-stop orange stripe on partition walls
    mat, nodes, links, bsdf = _new_mat("mat_fire_stripe")
    bsdf.inputs["Base Color"].default_value = (0.72, 0.22, 0.06, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.65
    mats["fire_stripe"] = mat

    # 9. Pallet wood
    mat, nodes, links, bsdf = _new_mat("mat_wood")
    bsdf.inputs["Base Color"].default_value = (0.45, 0.31, 0.17, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.80
    mats["wood"] = mat

    # 10. HV Orange cable jacket
    mat, nodes, links, bsdf = _new_mat("mat_cable_orange")
    bsdf.inputs["Base Color"].default_value = (0.75, 0.25, 0.04, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.45
    mats["cable_orange"] = mat

    # 11. Goal pad green accent
    mat, nodes, links, bsdf = _new_mat("mat_goal_green")
    bsdf.inputs["Base Color"].default_value = (0.12, 0.48, 0.26, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.60
    mats["goal_green"] = mat

    # 12. Worklight emitter
    mat, nodes, links, bsdf = _new_mat("mat_worklight_emit")
    bsdf.inputs["Base Color"].default_value = (1.0, 0.96, 0.88, 1.0)
    bsdf.inputs["Emission Color"].default_value = (1.0, 0.95, 0.85, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 18.0
    mats["worklight_emit"] = mat

    return mats


def add_box(
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    mat: Any,
    semantic_id: int,
    instance_id: int,
    collection: Any,
    yaw_rad: float = 0.0,
) -> Any:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    obj.rotation_euler = (0.0, 0.0, yaw_rad)
    obj.data.materials.append(mat)
    obj["semantic_id"] = int(semantic_id)
    obj["instance_id"] = int(instance_id)
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    collection.objects.link(obj)
    return obj


def build_switchgear_assembly(
    center_xy: tuple[float, float],
    yaw_rad: float,
    mats: dict[str, Any],
    instance_id: int,
    collection: Any,
) -> None:
    """Build a detailed 2.4m x 1.2m x 2.2m OFCI switchgear strictly within its footprint."""
    cx, cy = center_xy
    parent = bpy.data.objects.new("ofci_switchgear_root", None)
    parent.location = (cx, cy, 0.0)
    parent.rotation_euler = (0.0, 0.0, yaw_rad)
    collection.objects.link(parent)

    def part(
        name: str, loc: tuple[float, float, float], sz: tuple[float, float, float], mat: Any
    ) -> None:
        obj = add_box(
            name, loc, sz, mat, semantic_id=4, instance_id=instance_id, collection=collection
        )
        obj.parent = parent

    # Heavy steel transport skid (z in [0.0, 0.14])
    part("sg_skid_long_n", (0.0, 0.50, 0.07), (2.38, 0.16, 0.14), mats["switchgear_dark"])
    part("sg_skid_long_s", (0.0, -0.50, 0.07), (2.38, 0.16, 0.14), mats["switchgear_dark"])
    for x_cross in (-1.05, 0.0, 1.05):
        part(
            f"sg_skid_cross_{x_cross}",
            (x_cross, 0.0, 0.07),
            (0.14, 1.16, 0.12),
            mats["switchgear_dark"],
        )
    # Yellow lifting lugs at 4 corners (within 2.4 x 1.2)
    for lx in (-1.12, 1.12):
        for ly in (-0.54, 0.54):
            part(f"sg_lug_{lx}_{ly}", (lx, ly, 0.16), (0.08, 0.06, 0.08), mats["safety_yellow"])

    # 3-bay NEMA 1 cabinet sections (x in [-1.18, 1.18], y in [-0.56, 0.56], z in [0.14, 2.18])
    for idx, bx in enumerate((-0.78, 0.0, 0.78)):
        part(f"sg_bay_{idx}", (bx, 0.0, 1.15), (0.76, 1.10, 2.02), mats["switchgear"])
        # Front & back door panels (slightly proud, still inside [-0.6, 0.6])
        for side, sy in (("front", -0.565), ("back", 0.565)):
            part(f"sg_door_{idx}_{side}", (bx, sy, 1.15), (0.70, 0.03, 1.88), mats["switchgear"])
            # Door latch handle
            part(
                f"sg_handle_{idx}_{side}",
                (bx + 0.25, sy + (-0.02 if sy < 0 else 0.02), 1.10),
                (0.04, 0.02, 0.18),
                mats["switchgear_dark"],
            )
            # Top & bottom ventilation louvers
            part(
                f"sg_louver_top_{idx}_{side}",
                (bx, sy + (-0.018 if sy < 0 else 0.018), 1.92),
                (0.52, 0.01, 0.18),
                mats["switchgear_dark"],
            )
            part(
                f"sg_louver_bot_{idx}_{side}",
                (bx, sy + (-0.018 if sy < 0 else 0.018), 0.36),
                (0.52, 0.01, 0.18),
                mats["switchgear_dark"],
            )
            # High-voltage warning placard
            part(
                f"sg_placard_{idx}_{side}",
                (bx - 0.12, sy + (-0.018 if sy < 0 else 0.018), 1.48),
                (0.18, 0.008, 0.12),
                mats["safety_yellow"],
            )

    # Top busway hood (z in [2.16, 2.20])
    part("sg_top_hood", (0.0, 0.0, 2.18), (2.34, 1.06, 0.04), mats["switchgear_dark"])


def build_partition_wall_detail(
    obj_spec: BoxObject,
    mats: dict[str, Any],
    instance_id: int,
    collection: Any,
) -> None:
    """Build a realistic metal-stud + gypsum partition wall within exact BoxObject bounds."""
    cx, cy, cz = obj_spec.center_m
    sx, sy, sz = obj_spec.size_m
    sem_id = obj_spec.semantic_id
    # Core gypsum assembly
    add_box(
        f"{obj_spec.object_id}_gypsum",
        (cx, cy, cz),
        (sx * 0.85, sy, sz - 0.08),
        mats["gypsum"],
        sem_id,
        instance_id,
        collection,
    )
    # Galvanized steel top and bottom U-tracks
    add_box(
        f"{obj_spec.object_id}_track_bot",
        (cx, cy, 0.025),
        (sx, sy, 0.05),
        mats["steel"],
        sem_id,
        instance_id,
        collection,
    )
    add_box(
        f"{obj_spec.object_id}_track_top",
        (cx, cy, sz - 0.025),
        (sx, sy, 0.05),
        mats["steel"],
        sem_id,
        instance_id,
        collection,
    )
    # Fire-stop safety stripe at mid-height
    add_box(
        f"{obj_spec.object_id}_fire_stripe",
        (cx, cy, 1.35),
        (sx, sy, 0.14),
        mats["fire_stripe"],
        sem_id,
        instance_id,
        collection,
    )


def build_staging_pallet_detail(
    obj_spec: BoxObject,
    mats: dict[str, Any],
    instance_id: int,
    collection: Any,
) -> None:
    """Build a realistic wooden pallet + stacked supplies within exact BoxObject bounds."""
    cx, cy, _ = obj_spec.center_m
    sx, sy, sz = obj_spec.size_m
    sem_id = obj_spec.semantic_id
    # Wooden pallet base (0.15m tall)
    add_box(
        f"{obj_spec.object_id}_pallet",
        (cx, cy, 0.075),
        (sx, sy, 0.15),
        mats["wood"],
        sem_id,
        instance_id,
        collection,
    )
    # Stacked supply crates / drywall bundles
    add_box(
        f"{obj_spec.object_id}_stack1",
        (cx, cy, 0.15 + (sz - 0.15) * 0.45),
        (sx * 0.92, sy * 0.92, (sz - 0.15) * 0.90),
        mats["gypsum"],
        sem_id,
        instance_id,
        collection,
    )
    # Strapping / orange cable wrap accent
    add_box(
        f"{obj_spec.object_id}_strap",
        (cx, cy, 0.15 + (sz - 0.15) * 0.5),
        (sx * 0.94, 0.06, (sz - 0.15) * 0.92),
        mats["cable_orange"],
        sem_id,
        instance_id,
        collection,
    )


def build_mep_and_lighting(mats: dict[str, Any], collection: Any) -> None:
    """Add ceiling deck, steel beams, cable trays, HVAC ducts, bollards, and work lights."""
    # Industrial corrugated/concrete ceiling slab at z = 4.55 m
    add_box(
        "ceiling_slab", (12.0, 8.0, 4.58), (24.0, 16.0, 0.16), mats["concrete"], 3, 899, collection
    )

    # Structural steel I-beams spanning Y at X = 6, 12, 18 (z = 4.15 m, well above 2.2m switchgear)
    for bx in (6.0, 12.0, 18.0):
        add_box(
            f"steel_beam_x{bx}",
            (bx, 8.0, 4.20),
            (0.28, 15.5, 0.35),
            mats["steel"],
            8,
            900,
            collection,
        )

    # Overhead cable trays along Corridor A (y=12.8) and Corridor B (y=3.2) at z = 3.55 m
    for label, ty in (("corridor_a", 12.8), ("corridor_b", 3.2)):
        add_box(
            f"cable_tray_{label}",
            (12.0, ty, 3.55),
            (20.0, 0.65, 0.08),
            mats["steel"],
            8,
            901,
            collection,
        )
        add_box(
            f"cable_bundle_{label}",
            (12.0, ty, 3.62),
            (19.8, 0.42, 0.08),
            mats["cable_orange"],
            8,
            901,
            collection,
        )

    # Overhead HVAC main duct in East Switchgear Room & West Bay (z = 3.75 m)
    add_box(
        "hvac_duct_west", (4.5, 8.0, 3.80), (6.0, 0.90, 0.55), mats["steel"], 8, 902, collection
    )
    add_box(
        "hvac_duct_east", (19.5, 8.0, 3.80), (6.5, 0.90, 0.55), mats["steel"], 8, 902, collection
    )

    # West entrance roll-up door shutter (z = 3.9 m) + side guide tracks + bollards
    add_box(
        "rollup_door_hood", (0.20, 8.0, 4.05), (0.40, 4.6, 0.70), mats["steel"], 10, 903, collection
    )
    add_box(
        "bollard_south",
        (0.65, 5.45, 0.55),
        (0.22, 0.22, 1.10),
        mats["safety_yellow"],
        10,
        904,
        collection,
    )
    add_box(
        "bollard_north",
        (0.65, 10.55, 0.55),
        (0.22, 0.22, 1.10),
        mats["safety_yellow"],
        10,
        905,
        collection,
    )

    # Exposed EMT electrical conduits & junction boxes on Central Core west/north/south faces
    for cz in (2.55, 2.75, 2.95):
        add_box(
            f"conduit_core_w_{cz}",
            (8.01, 8.0, cz),
            (0.04, 5.1, 0.04),
            mats["steel"],
            8,
            906,
            collection,
        )
        add_box(
            f"conduit_core_n_{cz}",
            (11.75, 10.74, cz),
            (7.1, 0.04, 0.04),
            mats["steel"],
            8,
            907,
            collection,
        )
        add_box(
            f"conduit_core_s_{cz}",
            (11.75, 5.26, cz),
            (7.1, 0.04, 0.04),
            mats["steel"],
            8,
            908,
            collection,
        )
    add_box("jbox_core_w", (8.02, 7.2, 2.75), (0.08, 0.35, 0.35), mats["steel"], 8, 909, collection)
    # Safety yellow corner guards on Central Core west corners
    add_box(
        "core_guard_nw",
        (8.02, 10.72, 0.75),
        (0.06, 0.08, 1.50),
        mats["safety_yellow"],
        2,
        911,
        collection,
    )
    add_box(
        "core_guard_sw",
        (8.02, 5.28, 0.75),
        (0.06, 0.08, 1.50),
        mats["safety_yellow"],
        2,
        912,
        collection,
    )

    # World sky / daylight through west roll-up bay
    world = bpy.data.worlds.new("ConstructionWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.55, 0.65, 0.78, 1.0)
    bg.inputs["Strength"].default_value = 1.8

    # Sun light angled into West Roll-Up Door
    sun_data = bpy.data.lights.new(name="SunDaylight", type="SUN")
    sun_data.energy = 3.5
    sun_data.angle = math.radians(2.5)
    sun_obj = bpy.data.objects.new(name="SunDaylight", object_data=sun_data)
    sun_obj.rotation_euler = (math.radians(52), math.radians(-18), math.radians(15))
    collection.objects.link(sun_obj)

    # Temporary construction LED area lights hung at z = 3.65 m
    light_positions = [
        ("light_bay", (3.2, 8.0, 3.65), 320.0),
        ("light_turn", (6.5, 8.0, 3.65), 260.0),
        ("light_corr_a1", (9.5, 12.8, 3.45), 220.0),
        ("light_corr_a2", (14.5, 12.8, 3.45), 220.0),
        ("light_corr_b1", (9.5, 3.2, 3.45), 220.0),
        ("light_corr_b2", (14.5, 3.2, 3.45), 220.0),
        ("light_east_room", (19.5, 8.0, 3.65), 340.0),
    ]
    for lname, lpos, energy in light_positions:
        ldata = bpy.data.lights.new(name=lname, type="AREA")
        ldata.energy = energy
        ldata.size = 1.8
        ldata.color = (1.0, 0.95, 0.88)
        lobj = bpy.data.objects.new(name=lname, object_data=ldata)
        lobj.location = lpos
        collection.objects.link(lobj)
        # Physical fixture housing
        add_box(
            f"{lname}_fixture",
            (lpos[0], lpos[1], lpos[2] + 0.08),
            (0.6, 0.25, 0.06),
            mats["worklight_emit"],
            8,
            910,
            collection,
        )


def build_scene_for_config(
    sc: ScenarioConfig,
    samples: int = 36,
    *,
    include_switchgear: bool = False,
) -> dict[str, Any]:
    clear_scene()
    device_name = configure_cycles(samples=samples)
    mats = build_materials()

    col = bpy.data.collections.new("IndustrialSite")
    bpy.context.scene.collection.children.link(col)

    static_objs = build_static_objects()
    all_objs: list[BoxObject] = [
        o for o in static_objs if include_switchgear or o.object_id != "ofci_switchgear_sub108"
    ]
    if sc.wall_a_installed:
        all_objs.append(wall_a_object())
    if sc.wall_b_installed:
        all_objs.append(wall_b_object())

    instance_legend: dict[int, str] = {}
    for idx, obj in enumerate(all_objs, start=1):
        instance_legend[idx] = obj.object_id
        if obj.object_id == "ofci_switchgear_sub108":
            build_switchgear_assembly(
                (sc.switchgear_pose[0], sc.switchgear_pose[1]),
                sc.switchgear_pose[2],
                mats,
                idx,
                col,
            )
        elif obj.object_id == "delivery_pad_goal":
            add_box(
                obj.object_id, obj.center_m, obj.size_m, mats["concrete"], obj.semantic_id, idx, col
            )
            add_box(
                "delivery_pad_trim",
                (obj.center_m[0], obj.center_m[1], 0.082),
                (2.56, 1.36, 0.004),
                mats["goal_green"],
                obj.semantic_id,
                idx,
                col,
            )
        elif obj.category == "partition_wall":
            build_partition_wall_detail(obj, mats, idx, col)
        elif obj.category == "staging":
            build_staging_pallet_detail(obj, mats, idx, col)
        elif obj.category == "floor":
            add_box(
                obj.object_id, obj.center_m, obj.size_m, mats["floor"], obj.semantic_id, idx, col
            )
        else:
            add_box(
                obj.object_id, obj.center_m, obj.size_m, mats["concrete"], obj.semantic_id, idx, col
            )

    build_mep_and_lighting(mats, col)
    return {
        "device": device_name,
        "objects": all_objs,
        "instance_legend": instance_legend,
    }


def setup_blender_camera(cam_spec: CameraViewpoint) -> Any:
    cam_data = bpy.data.cameras.new(cam_spec.camera_id)
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(cam_spec.fov_horizontal_deg)
    cam_data.clip_start = 0.1
    cam_data.clip_end = 100.0

    cam_obj = bpy.data.objects.new(cam_spec.camera_id, cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)

    _, c2w, _ = cam_spec.compute_matrices()
    # Convert OpenCV (+X right, +Y down, +Z forward) to Blender (+X right, +Y up, -Z forward)
    cv_to_bl = mathutils.Matrix(
        (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, -1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
    )
    mat_c2w = mathutils.Matrix(c2w) @ cv_to_bl
    cam_obj.matrix_world = mat_c2w

    scene = bpy.context.scene
    scene.camera = cam_obj
    scene.render.resolution_x = cam_spec.width_px
    scene.render.resolution_y = cam_spec.height_px
    scene.render.resolution_percentage = 100
    scene.view_settings.exposure = cam_spec.exposure_ev
    return cam_obj


def write_grayscale_png(path: Path, arr: np.ndarray) -> None:
    """Write a 2D uint8 or uint16 numpy array as a lossless grayscale PNG."""
    h, w = arr.shape
    bit_depth = 16 if arr.dtype == np.uint16 else 8
    raw = arr.astype(">u2" if bit_depth == 16 else "u1", copy=False)
    rows = b"".join(b"\x00" + raw[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, 0, 0, 0, 0)
    idat = zlib.compress(rows, level=6)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def render_rgb_and_depth(
    cam_spec: CameraViewpoint, out_dir: Path
) -> tuple[Path, Path, Path, Path | None]:
    """Render RGB PNG and metric Z-depth (float32 NPY, EXR, and 16-bit PNG)."""
    scene = bpy.context.scene
    scene.use_nodes = True
    scene.view_layers[0].use_pass_z = True

    ng = bpy.data.node_groups.new("PreserveComp", "CompositorNodeTree")
    scene.compositing_node_group = ng
    nodes = ng.nodes
    links = ng.links

    rl = nodes.new("CompositorNodeRLayers")
    comp = nodes.new("NodeGroupOutput")
    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    links.new(rl.outputs["Image"], comp.inputs["Image"])

    depth_exr_dir = out_dir / "_depth_tmp"
    depth_exr_dir.mkdir(parents=True, exist_ok=True)
    fout = nodes.new("CompositorNodeOutputFile")
    fout.directory = str(depth_exr_dir)
    fout.format.media_type = "IMAGE"
    fout.format.file_format = "OPEN_EXR"
    fout.format.color_depth = "32"
    fout.file_output_items.clear()
    fout.file_output_items.new("FLOAT", "depth")
    links.new(rl.outputs["Depth"], fout.inputs["depth"])

    rgb_path = out_dir / "rgb.png"
    scene.render.filepath = str(rgb_path)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    bpy.ops.render.render(write_still=True)

    exr_files = sorted(depth_exr_dir.glob("*.exr"))
    depth_exr_final = out_dir / "depth.exr"
    depth_npy_final = out_dir / "depth.npy"
    depth_png_final = out_dir / "depth.png"
    if exr_files:
        exr_files[0].replace(depth_exr_final)
        _convert_exr_to_npy_and_png16(depth_exr_final, depth_npy_final, depth_png_final)
    for p in depth_exr_dir.glob("*"):
        p.unlink(missing_ok=True)
    depth_exr_dir.rmdir()
    return (
        rgb_path,
        depth_npy_final,
        depth_png_final,
        depth_exr_final if depth_exr_final.is_file() else None,
    )


def _convert_exr_to_npy_and_png16(exr_path: Path, npy_path: Path, png_path: Path) -> None:
    """Read Blender EXR Z-depth via bpy.data.images and save float32 NPY (m) + 16-bit PNG."""
    img = bpy.data.images.load(str(exr_path))
    w, h = img.size
    arr = np.asarray(img.pixels[:], dtype=np.float32).reshape((h, w, 4))[:, :, 0]
    arr = np.flipud(arr)
    bpy.data.images.remove(img)

    valid = np.isfinite(arr) & (arr > 0.0) & (arr < 100.0)
    depth_m = np.zeros((h, w), dtype=np.float32)
    depth_m[valid] = arr[valid]
    np.save(npy_path, depth_m)

    scaled = np.zeros((h, w), dtype=np.uint16)
    scaled[valid] = np.clip(np.round(depth_m[valid] * DEPTH_UNITS_PER_M), 1, 65535).astype(
        np.uint16
    )
    write_grayscale_png(png_path, scaled)


def render_segmentation_masks(cam_spec: CameraViewpoint, ref_dir: Path) -> tuple[Path, Path]:
    """Render pixel-aligned semantic (8-bit) and instance (16-bit) masks via 1-sample Cycles."""
    scene = bpy.context.scene
    orig_samples = scene.cycles.samples
    orig_denoise = scene.cycles.use_denoising
    orig_vt = scene.view_settings.view_transform
    orig_look = scene.view_settings.look
    orig_exp = scene.view_settings.exposure
    orig_dither = scene.render.dither_intensity
    orig_use_nodes = scene.use_nodes
    orig_comp_ng = scene.compositing_node_group
    orig_world_bg = scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value

    scene.use_nodes = False
    scene.compositing_node_group = None
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.render.dither_intensity = 0.0
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0

    # Store original materials
    saved_mats: list[tuple[Any, list[Any]]] = []
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            saved_mats.append((obj, list(obj.data.materials)))

    def _render_id_pass(attr_name: str, out_png: Path, is_16bit: bool) -> None:
        id_mats: dict[int, Any] = {}
        for obj, _ in saved_mats:
            val = int(obj.get(attr_name, 0))
            if val not in id_mats:
                m = bpy.data.materials.new(name=f"__id_{attr_name}_{val}")
                m.use_nodes = True
                nodes = m.node_tree.nodes
                links = m.node_tree.links
                nodes.clear()
                emit = nodes.new("ShaderNodeEmission")
                # Encode integer in R (low byte) and G (high byte) for up to 65535 IDs
                r = (val & 0xFF) / 255.0
                g = ((val >> 8) & 0xFF) / 255.0
                emit.inputs["Color"].default_value = (r, g, 0.0, 1.0)
                emit.inputs["Strength"].default_value = 1.0
                out = nodes.new("ShaderNodeOutputMaterial")
                links.new(emit.outputs["Emission"], out.inputs["Surface"])
                id_mats[val] = m
            obj.data.materials.clear()
            obj.data.materials.append(id_mats[val])

        tmp_png = ref_dir / f"_tmp_{attr_name}.png"
        scene.render.filepath = str(tmp_png)
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
        bpy.ops.render.render(write_still=True)

        img = bpy.data.images.load(str(tmp_png))
        w, h = img.size
        rgba = np.asarray(img.pixels[:], dtype=np.float32).reshape((h, w, 4))
        rgba = np.flipud(rgba)
        bpy.data.images.remove(img)
        tmp_png.unlink(missing_ok=True)
        r_u8 = np.clip(np.round(rgba[:, :, 0] * 255.0), 0, 255).astype(np.uint16)
        g_u8 = np.clip(np.round(rgba[:, :, 1] * 255.0), 0, 255).astype(np.uint16)
        ids = r_u8 + (g_u8 << 8)
        if is_16bit:
            write_grayscale_png(out_png, ids)
        else:
            write_grayscale_png(out_png, np.clip(ids, 0, 255).astype(np.uint8))

    sem_path = ref_dir / "segmentation_semantic.png"
    inst_path = ref_dir / "segmentation_instance.png"
    _render_id_pass("semantic_id", sem_path, is_16bit=False)
    _render_id_pass("instance_id", inst_path, is_16bit=True)

    # Restore original materials and render settings
    for obj, mats in saved_mats:
        obj.data.materials.clear()
        for m in mats:
            obj.data.materials.append(m)
    scene.cycles.samples = orig_samples
    scene.cycles.use_denoising = orig_denoise
    scene.view_settings.view_transform = orig_vt
    scene.view_settings.look = orig_look
    scene.view_settings.exposure = orig_exp
    scene.render.dither_intensity = orig_dither
    scene.use_nodes = orig_use_nodes
    scene.compositing_node_group = orig_comp_ng
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = orig_world_bg
    return sem_path, inst_path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_scenario_bundle(
    sc: ScenarioConfig,
    cameras: dict[str, CameraViewpoint],
    root_dir: Path,
    samples: int = 36,
    save_blend: bool = False,
    render_cache: dict[tuple[bool, bool, str], tuple[Path, Path]] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    info = build_scene_for_config(sc, samples=samples, include_switchgear=False)
    if save_blend:
        blend_path = root_dir / "blender" / f"{sc.scene_id}.blend"
        blend_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    cam_ids = list(sc.camera_ids)

    ref_dir = root_dir / "reference" / sc.scene_id
    ref_dir.mkdir(parents=True, exist_ok=True)

    obs_records = []
    for idx, cid in enumerate(cam_ids):
        cam = cameras[cid]
        obs_dir = root_dir / "observations" / sc.scene_id / cid
        obs_dir.mkdir(parents=True, exist_ok=True)
        ref_cam_dir = ref_dir / cid
        ref_cam_dir.mkdir(parents=True, exist_ok=True)

        cache_key = (sc.wall_a_installed, sc.wall_b_installed, cid)
        if render_cache is not None and cache_key in render_cache:
            src_obs, src_ref = render_cache[cache_key]
            for fname in ("rgb.png", "depth.npy", "depth.png"):
                if (src_obs / fname).is_file():
                    shutil.copy2(src_obs / fname, obs_dir / fname)
            for fname in ("segmentation_semantic.png", "segmentation_instance.png"):
                shutil.copy2(src_ref / fname, ref_cam_dir / fname)
            rgb_path = obs_dir / "rgb.png"
            depth_npy_path = obs_dir / "depth.npy"
            depth_png_path = obs_dir / "depth.png"
            depth_exr_path = None
        else:
            setup_blender_camera(cam)
            rgb_path, depth_npy_path, depth_png_path, depth_exr_path = render_rgb_and_depth(
                cam, obs_dir
            )
            render_segmentation_masks(cam, ref_cam_dir)
            if render_cache is not None:
                render_cache[cache_key] = (obs_dir, ref_cam_dir)

        w2c, c2w, h_p2f = cam.compute_matrices()
        obs_id = f"{sc.scene_id}__{cid}"
        obs_meta = {
            "observation_id": obs_id,
            "scene_id": sc.scene_id,
            "camera_id": cid,
            "captured_at_utc": (EPOCH + timedelta(hours=idx * 2)).isoformat(),
            "synthetic_notice": (
                "Synthetic Blender Cycles observation (not a physical site photograph)."
            ),
            "depth_provenance": "idealized_synthetic_raycast_z_depth",
            "coordinate_frame": "site_z_up_right_handed_si_m",
            "camera_optical_frame": "opencv_pinhole (+X right, +Y down, +Z forward)",
            "units": {
                "length": "m",
                "depth": f"m (float32 NPY primary; PNG uint16 = {DEPTH_UNITS_PER_M} units/m)",
            },
            "resolution_px": {"width": cam.width_px, "height": cam.height_px},
            "intrinsics_matrix_K": cam.intrinsics_matrix(),
            "world_to_camera": w2c,
            "camera_to_world": c2w,
            "pixel_to_floor_homography": h_p2f,
            "perturbation_params": {
                "sensor_noise_sigma": cam.sensor_noise_sigma,
                "exposure_ev": cam.exposure_ev,
                "motion_blur_shutter": cam.motion_blur_shutter,
            },
            "files": {
                "rgb_png": {"path": "rgb.png", "sha256": sha256_file(rgb_path)},
                "depth_npy": {"path": "depth.npy", "sha256": sha256_file(depth_npy_path)},
                "depth_png": {"path": "depth.png", "sha256": sha256_file(depth_png_path)},
                "depth_exr": (
                    {"path": "depth.exr", "sha256": sha256_file(depth_exr_path)}
                    if depth_exr_path
                    else None
                ),
            },
        }
        (obs_dir / "observation_metadata.json").write_text(
            json.dumps(obs_meta, indent=2) + "\n", encoding="utf-8"
        )
        obs_records.append(obs_meta)

    ref_payload = {
        "scene_id": sc.scene_id,
        "title": sc.title,
        "wall_a_installed": sc.wall_a_installed,
        "wall_b_installed": sc.wall_b_installed,
        "expected_outcome": sc.expected_outcome,
        "uncertainty_status": sc.uncertainty_status,
        "semantic_classes": SEMANTIC_CLASSES,
        "instance_legend": info["instance_legend"],
        "objects": [
            {
                "object_id": o.object_id,
                "category": o.category,
                "center_m": o.center_m,
                "size_m": o.size_m,
                "semantic_id": o.semantic_id,
                "is_obstacle": o.is_obstacle,
                "footprint_polygon_m": o.footprint_polygon_m,
            }
            for o in info["objects"]
        ],
        "reference_masks": {
            cid: {
                "semantic_png": f"{cid}/segmentation_semantic.png",
                "semantic_sha256": sha256_file(ref_dir / cid / "segmentation_semantic.png"),
                "instance_png": f"{cid}/segmentation_instance.png",
                "instance_sha256": sha256_file(ref_dir / cid / "segmentation_instance.png"),
            }
            for cid in cam_ids
        },
        "render_time_s": round(time.perf_counter() - t0, 3),
        "render_device": info["device"],
    }
    (ref_dir / "reference_scene.json").write_text(
        json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8"
    )
    return ref_payload


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "industrial_testbed")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--states", nargs="*", default=None)
    parser.add_argument("--save-blend", action="store_true")
    args = parser.parse_args(argv)

    cameras = build_cameras()
    scenarios = build_scenarios()
    selected = [s for s in scenarios if not args.states or s.scene_id in args.states]
    results = []
    render_cache: dict[tuple[bool, bool, str], tuple[Path, Path]] = {}
    for sc in selected:
        save_blend = args.save_blend or (sc.scene_id == "scene_01_baseline")
        res = export_scenario_bundle(
            sc,
            cameras,
            args.root,
            samples=args.samples,
            save_blend=save_blend,
            render_cache=render_cache,
        )
        results.append({"scene_id": sc.scene_id, "render_time_s": res["render_time_s"]})
        print(f"[RENDERED] {sc.scene_id} in {res['render_time_s']}s")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
