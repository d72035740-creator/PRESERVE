"""Photorealistic industrial architectural visualization renderer for PRESERVE presentation assets.

Presentation-only visual enhancements (beveled switchgear louvers/hinges/handles,
flanged HVAC ducts, ladder cable trays, I-beams, floor aisle markings, softbox lighting)
are strictly separated from calibrated experimental observations under `observations/`.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import bpy
import mathutils

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from industrial_testbed.scripts.build_blender_env import (  # noqa: E402
    add_box,
    build_materials,
    clear_scene,
    configure_cycles,
)
from industrial_testbed.scripts.scene_spec import (  # noqa: E402
    CameraViewpoint,
    build_static_objects,
)


def _bevel_obj(obj: bpy.types.Object, width: float = 0.008, segments: int = 2) -> None:
    mod = obj.modifiers.new(name="Bevel", type="BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"


def _enhance_materials(mats: dict[str, Any]) -> dict[str, Any]:
    """Upgrade base materials for crisp architectural visualization highlights."""
    # Sealed industrial concrete floor with subtle specular sheen
    floor_bsdf = mats["floor"].node_tree.nodes.get("Principled BSDF")
    if floor_bsdf:
        floor_bsdf.inputs["Specular IOR Level"].default_value = 0.55

    # Switchgear ANSI-61 metallic paint
    sg_bsdf = mats["switchgear"].node_tree.nodes.get("Principled BSDF")
    if sg_bsdf:
        sg_bsdf.inputs["Base Color"].default_value = (0.31, 0.35, 0.38, 1.0)
        sg_bsdf.inputs["Metallic"].default_value = 0.45
        sg_bsdf.inputs["Roughness"].default_value = 0.36
        sg_bsdf.inputs["Coat Weight"].default_value = 0.15

    # Chrome / brushed stainless for handles & fasteners
    m_chrome = bpy.data.materials.new("mat_chrome")
    m_chrome.use_nodes = True
    bsdf = m_chrome.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.78, 0.80, 0.82, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.96
    bsdf.inputs["Roughness"].default_value = 0.18
    mats["chrome"] = m_chrome

    # Dark polycarbonate busbar window
    m_glass = bpy.data.materials.new("mat_tinted_glass")
    m_glass.use_nodes = True
    bsdf = m_glass.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.04, 0.06, 0.08, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.1
    bsdf.inputs["Roughness"].default_value = 0.08
    bsdf.inputs["Coat Weight"].default_value = 0.8
    mats["tinted_glass"] = m_glass

    # Hazard red for HV placards & Wall B accent
    m_red = bpy.data.materials.new("mat_hazard_red")
    m_red.use_nodes = True
    bsdf = m_red.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.76, 0.09, 0.09, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.38
    mats["hazard_red"] = m_red

    # Floor aisle safety tape (amber/yellow)
    m_tape = bpy.data.materials.new("mat_floor_tape")
    m_tape.use_nodes = True
    bsdf = m_tape.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.85, 0.62, 0.04, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.48
    mats["floor_tape"] = m_tape

    return mats


def _build_detailed_switchgear(
    center_xy: tuple[float, float], mats: dict[str, Any], col: Any
) -> None:
    """High-detail 2.4m x 1.2m x 2.2m OFCI switchgear strictly within collision bounds."""
    cx, cy = center_xy
    root = bpy.data.objects.new("archviz_switchgear_root", None)
    root.location = (cx, cy, 0.0)
    col.objects.link(root)

    def part(
        name: str,
        loc: tuple[float, float, float],
        sz: tuple[float, float, float],
        mat: Any,
        bevel: float = 0.0,
    ) -> None:
        obj = add_box(name, loc, sz, mat, 4, 1, col)
        obj.parent = root
        if bevel > 0.0:
            _bevel_obj(obj, width=bevel, segments=2)

    # Heavy C-channel steel transport skid (z in [0.0, 0.14])
    part("skid_rail_n", (0.0, 0.50, 0.07), (2.38, 0.14, 0.14), mats["switchgear_dark"], 0.005)
    part("skid_rail_s", (0.0, -0.50, 0.07), (2.38, 0.14, 0.14), mats["switchgear_dark"], 0.005)
    for x_c in (-1.06, -0.35, 0.35, 1.06):
        part(f"skid_cross_{x_c}", (x_c, 0.0, 0.065), (0.10, 1.14, 0.11), mats["switchgear_dark"])
    for lx in (-1.12, 1.12):
        for ly in (-0.54, 0.54):
            part(
                f"skid_lug_{lx}_{ly}",
                (lx, ly, 0.165),
                (0.09, 0.06, 0.09),
                mats["safety_yellow"],
                0.004,
            )

    # 3-bay NEMA 1 enclosures
    for idx, bx in enumerate((-0.78, 0.0, 0.78)):
        part(f"bay_body_{idx}", (bx, 0.0, 1.15), (0.76, 1.08, 2.02), mats["switchgear"], 0.008)
        for side, sy, sgn in (("front", -0.555, -1.0), ("back", 0.555, 1.0)):
            part(
                f"door_{idx}_{side}", (bx, sy, 1.15), (0.71, 0.03, 1.88), mats["switchgear"], 0.004
            )
            # Chrome 3-point latch handle
            part(
                f"handle_base_{idx}_{side}",
                (bx + 0.27, sy + sgn * 0.018, 1.08),
                (0.045, 0.015, 0.20),
                mats["chrome"],
                0.002,
            )
            part(
                f"handle_lever_{idx}_{side}",
                (bx + 0.27, sy + sgn * 0.032, 1.06),
                (0.025, 0.018, 0.12),
                mats["chrome"],
            )
            # Door hinges
            for hz in (0.45, 1.15, 1.85):
                part(
                    f"hinge_{idx}_{side}_{hz}",
                    (bx - 0.34, sy + sgn * 0.015, hz),
                    (0.02, 0.02, 0.07),
                    mats["chrome"],
                )
            # Real horizontal louver slats (top and bottom)
            for l_i in range(6):
                part(
                    f"louver_t_{idx}_{side}_{l_i}",
                    (bx, sy + sgn * 0.018, 1.83 + l_i * 0.032),
                    (0.50, 0.012, 0.016),
                    mats["switchgear_dark"],
                )
                part(
                    f"louver_b_{idx}_{side}_{l_i}",
                    (bx, sy + sgn * 0.018, 0.28 + l_i * 0.032),
                    (0.50, 0.012, 0.016),
                    mats["switchgear_dark"],
                )
            # Tinted polycarbonate viewing window
            part(
                f"window_{idx}_{side}",
                (bx - 0.04, sy + sgn * 0.018, 1.54),
                (0.34, 0.008, 0.22),
                mats["tinted_glass"],
            )
            # Layered ANSI HV placard (yellow + red header)
            part(
                f"placard_y_{idx}_{side}",
                (bx - 0.12, sy + sgn * 0.018, 1.24),
                (0.18, 0.006, 0.11),
                mats["safety_yellow"],
            )
            part(
                f"placard_r_{idx}_{side}",
                (bx - 0.12, sy + sgn * 0.021, 1.28),
                (0.17, 0.004, 0.03),
                mats["hazard_red"],
            )
            # Corner fasteners
            for fx in (-0.31, 0.31):
                for fz in (0.24, 2.04):
                    part(
                        f"bolt_{idx}_{side}_{fx}_{fz}",
                        (bx + fx, sy + sgn * 0.018, fz),
                        (0.015, 0.008, 0.015),
                        mats["chrome"],
                    )

    # Side access panel & top busway hood
    part("top_hood", (0.0, 0.0, 2.18), (2.34, 1.04, 0.04), mats["switchgear_dark"], 0.004)


def _build_archviz_scene(samples: int, *, hide_ceiling: bool, denoise: bool) -> None:
    clear_scene()
    configure_cycles(samples=samples)
    scene = bpy.context.scene
    scene.cycles.use_denoising = denoise
    scene.cycles.adaptive_threshold = 0.01
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.sample_clamp_indirect = 5.0

    mats = _enhance_materials(build_materials())
    col = bpy.data.collections.new("ArchVizSite")
    scene.collection.children.link(col)

    for idx, obj in enumerate(build_static_objects(), start=1):
        if obj.object_id == "ofci_switchgear_sub108":
            _build_detailed_switchgear((obj.center_m[0], obj.center_m[1]), mats, col)
        elif obj.object_id == "delivery_pad_goal":
            pad = add_box(
                obj.object_id, obj.center_m, obj.size_m, mats["concrete"], obj.semantic_id, idx, col
            )
            _bevel_obj(pad, 0.01, 2)
            add_box(
                "pad_trim",
                (obj.center_m[0], obj.center_m[1], 0.082),
                (2.56, 1.36, 0.004),
                mats["goal_green"],
                obj.semantic_id,
                idx,
                col,
            )
        elif obj.category == "floor":
            add_box(
                obj.object_id, obj.center_m, obj.size_m, mats["floor"], obj.semantic_id, idx, col
            )
        elif obj.category == "column":
            c_obj = add_box(
                obj.object_id, obj.center_m, obj.size_m, mats["concrete"], obj.semantic_id, idx, col
            )
            _bevel_obj(c_obj, 0.015, 2)
            add_box(
                f"{obj.object_id}_guard",
                (obj.center_m[0], obj.center_m[1], 0.65),
                (0.52, 0.52, 1.30),
                mats["safety_yellow"],
                2,
                idx,
                col,
            )
        elif obj.category == "staging":
            cx, cy, _ = obj.center_m
            sx, sy, sz = obj.size_m
            add_box(
                f"{obj.object_id}_pal", (cx, cy, 0.075), (sx, sy, 0.15), mats["wood"], 9, idx, col
            )
            add_box(
                f"{obj.object_id}_box",
                (cx, cy, 0.15 + (sz - 0.15) * 0.45),
                (sx * 0.92, sy * 0.92, (sz - 0.15) * 0.90),
                mats["gypsum"],
                9,
                idx,
                col,
            )
            add_box(
                f"{obj.object_id}_strap",
                (cx, cy, 0.15 + (sz - 0.15) * 0.5),
                (sx * 0.94, 0.06, (sz - 0.15) * 0.92),
                mats["cable_orange"],
                9,
                idx,
                col,
            )
        else:
            sz = obj.size_m
            cz = obj.center_m[2]
            if hide_ceiling and obj.category in ("perimeter_wall", "structural_core"):
                # Architectural section-cut at 2.6m for unobstructed cutaway visibility
                sz = (sz[0], sz[1], 2.6)
                cz = 1.3
            b = add_box(
                obj.object_id,
                (obj.center_m[0], obj.center_m[1], cz),
                sz,
                mats["concrete"],
                obj.semantic_id,
                idx,
                col,
            )
            if obj.object_id == "central_core":
                _bevel_obj(b, 0.015, 2)

    # Floor safety corridor markings (2mm flat decals)
    for y_line in (11.1, 14.4, 1.6, 4.9):
        add_box(
            f"aisle_line_{y_line}",
            (11.75, y_line, 0.002),
            (14.0, 0.08, 0.004),
            mats["floor_tape"],
            1,
            950,
            col,
        )

    # Central Core exposed conduits, unistrut & corner guards
    for cz in (2.45, 2.68, 2.91):
        add_box(f"conduit_w_{cz}", (8.01, 8.0, cz), (0.04, 5.1, 0.04), mats["chrome"], 8, 906, col)
        add_box(
            f"conduit_n_{cz}", (11.75, 10.74, cz), (7.1, 0.04, 0.04), mats["chrome"], 8, 907, col
        )
        add_box(
            f"conduit_s_{cz}", (11.75, 5.26, cz), (7.1, 0.04, 0.04), mats["chrome"], 8, 908, col
        )
    add_box("jbox_w", (8.02, 7.2, 2.68), (0.09, 0.40, 0.40), mats["steel"], 8, 909, col)
    add_box(
        "core_guard_nw", (8.02, 10.72, 0.75), (0.07, 0.09, 1.50), mats["safety_yellow"], 2, 911, col
    )
    add_box(
        "core_guard_sw", (8.02, 5.28, 0.75), (0.07, 0.09, 1.50), mats["safety_yellow"], 2, 912, col
    )

    # West entrance roll-up hood & bollards
    add_box("rollup_hood", (0.20, 8.0, 4.05), (0.42, 4.6, 0.72), mats["steel"], 10, 903, col)
    for by in (5.45, 10.55):
        add_box(
            f"bollard_{by}",
            (0.65, by, 0.55),
            (0.22, 0.22, 1.10),
            mats["safety_yellow"],
            10,
            904,
            col,
        )

    # Overhead MEP (hidden in cutaway so corridors are clear)
    if not hide_ceiling:
        add_box(
            "ceiling_slab", (12.0, 8.0, 4.58), (24.0, 16.0, 0.16), mats["concrete"], 3, 899, col
        )
        for bx in (6.0, 12.0, 18.0):
            # Real I-beam flanges + web
            add_box(
                f"ibeam_web_{bx}", (bx, 8.0, 4.20), (0.03, 15.5, 0.34), mats["steel"], 8, 900, col
            )
            add_box(
                f"ibeam_top_{bx}", (bx, 8.0, 4.37), (0.28, 15.5, 0.03), mats["steel"], 8, 900, col
            )
            add_box(
                f"ibeam_bot_{bx}", (bx, 8.0, 4.03), (0.28, 15.5, 0.03), mats["steel"], 8, 900, col
            )

        # Ladder cable trays + rungs + HV orange cables
        for label, ty in (("a", 12.8), ("b", 3.2)):
            add_box(
                f"tray_rail1_{label}",
                (12.0, ty - 0.30, 3.55),
                (20.0, 0.03, 0.10),
                mats["steel"],
                8,
                901,
                col,
            )
            add_box(
                f"tray_rail2_{label}",
                (12.0, ty + 0.30, 3.55),
                (20.0, 0.03, 0.10),
                mats["steel"],
                8,
                901,
                col,
            )
            for rx in range(3, 22, 1):
                add_box(
                    f"tray_rung_{label}_{rx}",
                    (float(rx), ty, 3.52),
                    (0.04, 0.60, 0.02),
                    mats["steel"],
                    8,
                    901,
                    col,
                )
            add_box(
                f"cable_1_{label}",
                (12.0, ty - 0.10, 3.58),
                (19.8, 0.14, 0.07),
                mats["cable_orange"],
                8,
                901,
                col,
            )
            add_box(
                f"cable_2_{label}",
                (12.0, ty + 0.12, 3.58),
                (19.8, 0.12, 0.07),
                mats["switchgear_dark"],
                8,
                901,
                col,
            )

        # Flanged HVAC ducts
        for name, dx, dlen in (("west", 4.5, 6.0), ("east", 19.5, 6.5)):
            add_box(f"hvac_{name}", (dx, 8.0, 3.78), (dlen, 0.90, 0.54), mats["steel"], 8, 902, col)
            for fx in range(int(dx - dlen / 2) + 1, int(dx + dlen / 2), 2):
                add_box(
                    f"hvac_flange_{name}_{fx}",
                    (float(fx), 8.0, 3.78),
                    (0.05, 0.96, 0.60),
                    mats["chrome"],
                    8,
                    902,
                    col,
                )
    else:
        # In cutaway mode, add translucent ghosted Wall A (amber) and Wall B (red) indicators?
        # Keep raw cutaway clean of fake walls; add subtle perimeter & pad detail only.
        pass

    # World & Daylight + Warm/Cool Industrial Lighting
    world = bpy.data.worlds.new("ArchVizWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if hide_ceiling:
        bg.inputs["Color"].default_value = (0.06, 0.08, 0.11, 1.0)
        bg.inputs["Strength"].default_value = 0.6
    else:
        bg.inputs["Color"].default_value = (0.48, 0.58, 0.72, 1.0)
        bg.inputs["Strength"].default_value = 1.1

    sun_data = bpy.data.lights.new("SunDaylight", type="SUN")
    sun_data.energy = 2.8
    sun_data.angle = math.radians(2.2)
    sun_obj = bpy.data.objects.new("SunDaylight", sun_data)
    sun_obj.rotation_euler = (math.radians(48), math.radians(-22), math.radians(24))
    col.objects.link(sun_obj)

    lights = [
        ("key_bay", (2.8, 6.2, 3.55), 420.0, (1.0, 0.96, 0.90), 2.4),
        ("fill_turn", (6.5, 8.0, 3.55), 340.0, (0.92, 0.96, 1.0), 2.6),
        ("corr_a1", (10.0, 12.8, 3.45), 280.0, (1.0, 0.96, 0.90), 2.2),
        ("corr_a2", (15.0, 12.8, 3.45), 280.0, (1.0, 0.96, 0.90), 2.2),
        ("corr_b1", (10.0, 3.2, 3.45), 280.0, (1.0, 0.96, 0.90), 2.2),
        ("corr_b2", (15.0, 3.2, 3.45), 280.0, (1.0, 0.96, 0.90), 2.2),
        ("east_room", (19.5, 8.0, 3.55), 380.0, (1.0, 0.96, 0.90), 2.6),
    ]
    for lname, lpos, energy, lcol, lsz in lights:
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy = energy
        ld.size = lsz
        ld.color = lcol
        lo = bpy.data.objects.new(lname, ld)
        lo.location = lpos
        col.objects.link(lo)
        if not hide_ceiling:
            add_box(
                f"{lname}_fix",
                (lpos[0], lpos[1], lpos[2] + 0.08),
                (0.8, 0.30, 0.06),
                mats["worklight_emit"],
                8,
                910,
                col,
            )


def _aim_and_render(
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
    fov_deg: float,
    w: int,
    h: int,
    out_path: Path,
) -> None:
    cam_spec = CameraViewpoint(
        "archviz_cam", "archviz", pos, target, width_px=w, height_px=h, fov_horizontal_deg=fov_deg
    )
    _, c2w, _ = cam_spec.compute_matrices()
    cv_to_bl = mathutils.Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))

    cam_data = bpy.data.cameras.new("ArchVizCam")
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(fov_deg)
    cam_data.clip_start = 0.1
    cam_data.clip_end = 150.0
    cam_obj = bpy.data.objects.new("ArchVizCam", cam_data)
    cam_obj.matrix_world = mathutils.Matrix(c2w) @ cv_to_bl
    bpy.context.scene.collection.objects.link(cam_obj)

    scene = bpy.context.scene
    scene.camera = cam_obj
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.filepath = str(out_path)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    bpy.ops.render.render(write_still=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preview", "final"), default="preview")
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "industrial_testbed/presentation"
    )
    parser.add_argument("--no-denoise", action="store_true", help="For Blender without OIDN.")
    args = parser.parse_args(argv)

    pres_dir = args.output.resolve()
    pres_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "preview":
        _build_archviz_scene(samples=24, hide_ceiling=False, denoise=not args.no_denoise)
        _aim_and_render(
            (0.55, 4.1, 1.62), (7.8, 8.2, 1.25), 72.0, 960, 540, pres_dir / "_preview_hero.png"
        )
        _build_archviz_scene(samples=20, hide_ceiling=True, denoise=not args.no_denoise)
        _aim_and_render(
            (12.0, -10.5, 19.5), (12.0, 8.0, 0.5), 48.0, 960, 540, pres_dir / "_preview_cutaway.png"
        )
    else:
        _build_archviz_scene(samples=96, hide_ceiling=False, denoise=not args.no_denoise)
        _aim_and_render(
            (0.55, 4.1, 1.62), (7.8, 8.2, 1.25), 72.0, 2560, 1440, pres_dir / "asset_a_hero.png"
        )
        _build_archviz_scene(samples=72, hide_ceiling=True, denoise=not args.no_denoise)
        _aim_and_render(
            (12.0, -10.5, 19.5),
            (12.0, 8.0, 0.5),
            48.0,
            1920,
            1080,
            pres_dir / "asset_b_cutaway_raw.png",
        )


if __name__ == "__main__":
    main()
