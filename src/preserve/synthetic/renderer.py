"""Pure-Python vectorized 3D ray-box fallback renderer for synthetic scenes.

Produces shaded RGB images (with directional shadows and procedural floor grid),
16-bit OpenCV-convention metric depth maps, and semantic segmentation masks
without requiring external 3D binaries or downloads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .manifest import build_manifest
from .spec import BoxObjectSpec, SceneManifest, SceneStateSpec, compute_camera_matrices
from .topdown import render_topdown_schematic

DEPTH_UNITS_PER_M = 5000
MAX_RANGE_M = 40.0


def _ray_box_intersect(
    origins: NDArray[np.float64],
    dirs: NDArray[np.float64],
    bmin: NDArray[np.float64],
    bmax: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized slab ray-AABB intersection. Returns (t_hit, normals) with inf on miss."""
    inv_d = np.where(np.abs(dirs) > 1e-12, 1.0 / np.where(np.abs(dirs) > 1e-12, dirs, 1.0), 1e12)
    t0 = (bmin - origins) * inv_d
    t1 = (bmax - origins) * inv_d

    tmin_vec = np.minimum(t0, t1)
    tmax_vec = np.maximum(t0, t1)

    t_enter = np.max(tmin_vec, axis=-1)
    t_exit = np.min(tmax_vec, axis=-1)

    hit_mask = (t_exit >= np.maximum(t_enter, 1e-4)) & (t_enter < MAX_RANGE_M)
    t_hit = np.where(hit_mask, np.maximum(t_enter, 1e-4), np.inf)

    # Identify which axis slab was entered for surface normal
    enter_axis = np.argmax(tmin_vec, axis=-1)
    normals = np.zeros_like(dirs)
    for axis in range(3):
        mask = hit_mask & (enter_axis == axis)
        normals[mask, axis] = -np.sign(dirs[mask, axis])
    return t_hit, normals


def render_gt_depth_and_segmentation(
    spec: SceneStateSpec,
    scene_dir: Path,
) -> None:
    """Compute exact pixel-aligned 16-bit GT depth, semantic segmentation, and topdown schematic."""
    scene_dir.mkdir(parents=True, exist_ok=True)
    w, h = spec.camera.width_px, spec.camera.height_px
    _, c2w, _ = compute_camera_matrices(spec.camera)

    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x_cam = (u_grid - spec.camera.cx) / spec.camera.fx
    y_cam = (v_grid - spec.camera.cy) / spec.camera.fy
    dirs_cam = np.stack((x_cam, y_cam, np.ones_like(x_cam)), axis=-1)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)

    rot_c2w = c2w[:3, :3]
    dirs_world = dirs_cam.reshape(-1, 3) @ rot_c2w.T
    cam_pos = np.asarray(spec.camera.position_m, dtype=np.float64)
    origins = np.broadcast_to(cam_pos, dirs_world.shape)

    n_rays = dirs_world.shape[0]
    best_t = np.full(n_rays, np.inf, dtype=np.float64)
    best_sem = np.zeros(n_rays, dtype=np.uint8)

    for obj in spec.objects:
        bmin = np.asarray(obj.bounds_min_m, dtype=np.float64)
        bmax = np.asarray(obj.bounds_max_m, dtype=np.float64)
        t_hit, _ = _ray_box_intersect(origins, dirs_world, bmin, bmax)
        closer = t_hit < best_t
        if np.any(closer):
            best_t[closer] = t_hit[closer]
            best_sem[closer] = obj.semantic_id

    hit_any = np.isfinite(best_t)
    forward_world = rot_c2w[:, 2]
    cos_theta = dirs_world @ forward_world
    z_depth_m = np.where(hit_any, best_t * cos_theta, 0.0)
    depth_u16 = np.clip(z_depth_m * DEPTH_UNITS_PER_M, 0, 65535).astype(np.uint16).reshape(h, w)
    seg_u8 = best_sem.reshape(h, w)

    Image.fromarray(depth_u16).save(scene_dir / "depth.png", format="PNG")
    Image.fromarray(seg_u8, mode="L").save(scene_dir / "segmentation.png", format="PNG")
    render_topdown_schematic(spec, scene_dir / "topdown.png")


def render_scene_software(
    spec: SceneStateSpec,
    scene_dir: Path,
) -> SceneManifest:
    """Render RGB, 16-bit depth, semantic segmentation, top-down schematic, and manifest."""
    scene_dir.mkdir(parents=True, exist_ok=True)
    w, h = spec.camera.width_px, spec.camera.height_px
    _, c2w, _ = compute_camera_matrices(spec.camera)

    # Build camera rays in world coordinates (OpenCV camera: +X right, +Y down, +Z forward)
    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x_cam = (u_grid - spec.camera.cx) / spec.camera.fx
    y_cam = (v_grid - spec.camera.cy) / spec.camera.fy
    dirs_cam = np.stack((x_cam, y_cam, np.ones_like(x_cam)), axis=-1)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)

    rot_c2w = c2w[:3, :3]
    dirs_world = dirs_cam.reshape(-1, 3) @ rot_c2w.T
    cam_pos = np.asarray(spec.camera.position_m, dtype=np.float64)
    origins = np.broadcast_to(cam_pos, dirs_world.shape)

    n_rays = dirs_world.shape[0]
    best_t = np.full(n_rays, np.inf, dtype=np.float64)
    best_normal = np.zeros((n_rays, 3), dtype=np.float64)
    best_color = np.zeros((n_rays, 3), dtype=np.float64)
    best_sem = np.zeros(n_rays, dtype=np.uint8)
    best_obj_idx = np.full(n_rays, -1, dtype=np.int32)

    objects: tuple[BoxObjectSpec, ...] = spec.objects
    for idx, obj in enumerate(objects):
        bmin = np.asarray(obj.bounds_min_m, dtype=np.float64)
        bmax = np.asarray(obj.bounds_max_m, dtype=np.float64)
        t_hit, normals = _ray_box_intersect(origins, dirs_world, bmin, bmax)
        closer = t_hit < best_t
        if np.any(closer):
            best_t[closer] = t_hit[closer]
            best_normal[closer] = normals[closer]
            best_color[closer] = np.asarray(obj.color_rgb, dtype=np.float64) / 255.0
            best_sem[closer] = obj.semantic_id
            best_obj_idx[closer] = idx

    hit_any = np.isfinite(best_t)
    hit_points = origins + dirs_world * np.where(hit_any, best_t, 0.0)[:, None]

    # Procedural textures on floor (1m grid lines) & switchgear front panel
    floor_mask = hit_any & (best_sem == 1)
    if np.any(floor_mask):
        fx = hit_points[floor_mask, 0]
        fy = hit_points[floor_mask, 1]
        grid_line = (np.abs(fx - np.round(fx)) < 0.025) | (np.abs(fy - np.round(fy)) < 0.025)
        best_color[floor_mask] = np.where(
            grid_line[:, None],
            best_color[floor_mask] * 0.78,
            best_color[floor_mask],
        )

    # Hard directional shadow ray test toward sun
    sun_dir = np.array([0.48, 0.36, 0.80], dtype=np.float64)
    sun_dir /= np.linalg.norm(sun_dir)
    in_shadow = np.zeros(n_rays, dtype=bool)
    if np.any(hit_any):
        shadow_origins = hit_points[hit_any] + best_normal[hit_any] * 1e-3
        shadow_dirs = np.broadcast_to(sun_dir, shadow_origins.shape)
        shadow_hit = np.zeros(shadow_origins.shape[0], dtype=bool)
        for obj in objects:
            if obj.category in {"floor", "goal_marker"}:
                continue
            bmin = np.asarray(obj.bounds_min_m, dtype=np.float64)
            bmax = np.asarray(obj.bounds_max_m, dtype=np.float64)
            t_sh, _ = _ray_box_intersect(shadow_origins, shadow_dirs, bmin, bmax)
            shadow_hit |= np.isfinite(t_sh)
        in_shadow[hit_any] = shadow_hit

    # Lighting: ambient hemisphere + directional sun diffuse
    ndotl = np.clip(np.sum(best_normal * sun_dir[None, :], axis=-1), 0.0, 1.0)
    hemi = 0.42 + 0.14 * best_normal[:, 2]
    sun_contrib = np.where(in_shadow, 0.0, 0.58 * ndotl)
    shading = np.clip(hemi + sun_contrib, 0.18, 1.05)

    # Sky/background gradient for missed rays
    sky_t = np.clip(0.5 * (1.0 - dirs_world[:, 2]), 0.0, 1.0)
    sky_rgb = (1.0 - sky_t[:, None]) * np.array([0.74, 0.82, 0.90]) + sky_t[:, None] * np.array(
        [0.88, 0.90, 0.92]
    )
    rgb_float = np.where(hit_any[:, None], best_color * shading[:, None], sky_rgb)
    rgb_u8 = np.clip(rgb_float * 255.0, 0.0, 255.0).astype(np.uint8).reshape(h, w, 3)

    # OpenCV metric Z-depth (optical axis projection)
    forward_world = rot_c2w[:, 2]
    cos_theta = dirs_world @ forward_world
    z_depth_m = np.where(hit_any, best_t * cos_theta, 0.0)
    depth_u16 = np.clip(z_depth_m * DEPTH_UNITS_PER_M, 0, 65535).astype(np.uint16).reshape(h, w)

    # Segmentation mask (single-channel class ID PNG)
    seg_u8 = best_sem.reshape(h, w)

    Image.fromarray(rgb_u8, mode="RGB").save(scene_dir / "rgb.png", format="PNG")
    Image.fromarray(depth_u16).save(scene_dir / "depth.png", format="PNG")
    Image.fromarray(seg_u8, mode="L").save(scene_dir / "segmentation.png", format="PNG")
    render_topdown_schematic(spec, scene_dir / "topdown.png")

    manifest = build_manifest(
        spec,
        render_backend="python_software_3d",
        depth_units_per_m=DEPTH_UNITS_PER_M,
    )
    (scene_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest
