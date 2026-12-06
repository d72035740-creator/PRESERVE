"""Shared manifest construction and validation for synthetic scenes."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .spec import (
    CameraExtrinsics,
    CameraIntrinsicsSpec,
    Matrix3,
    Matrix4,
    PlacedObjectRecord,
    SceneArtifacts,
    SceneManifest,
    SceneStateMetadata,
    SceneStateSpec,
    compute_camera_matrices,
)

SEGMENTATION_LEGEND: dict[str, int] = {
    "background": 0,
    "floor": 1,
    "structural_divider": 2,
    "perimeter_wall": 3,
    "equipment": 4,
    "goal_marker": 5,
    "wall_a": 6,
    "wall_b": 7,
}


def _to_matrix3(arr: NDArray[np.float64]) -> Matrix3:
    return (
        (float(arr[0, 0]), float(arr[0, 1]), float(arr[0, 2])),
        (float(arr[1, 0]), float(arr[1, 1]), float(arr[1, 2])),
        (float(arr[2, 0]), float(arr[2, 1]), float(arr[2, 2])),
    )


def _to_matrix4(arr: NDArray[np.float64]) -> Matrix4:
    return (
        (float(arr[0, 0]), float(arr[0, 1]), float(arr[0, 2]), float(arr[0, 3])),
        (float(arr[1, 0]), float(arr[1, 1]), float(arr[1, 2]), float(arr[1, 3])),
        (float(arr[2, 0]), float(arr[2, 1]), float(arr[2, 2]), float(arr[2, 3])),
        (float(arr[3, 0]), float(arr[3, 1]), float(arr[3, 2]), float(arr[3, 3])),
    )


def build_manifest(
    spec: SceneStateSpec,
    *,
    render_backend: str,
    render_device: str = "CPU",
    render_time_s: float | None = None,
    overview_image: str | None = None,
    smartphone_image: str | None = None,
    blend_file: str | None = None,
    depth_units_per_m: int = 5000,
) -> SceneManifest:
    """Build a validated SceneManifest from a SceneStateSpec."""
    w2c, c2w, pixel_to_floor = compute_camera_matrices(spec.camera)
    k_mat = np.array(
        [
            [spec.camera.fx, 0.0, spec.camera.cx],
            [0.0, spec.camera.fy, spec.camera.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    placed = tuple(
        PlacedObjectRecord(
            object_id=obj.object_id,
            category=obj.category,
            label=obj.label,
            semantic_id=obj.semantic_id,
            center_m=obj.center_m,
            size_m=obj.size_m,
            bounds_min_m=obj.bounds_min_m,
            bounds_max_m=obj.bounds_max_m,
            footprint_m=obj.footprint_polygon_m,
            yaw_rad=obj.yaw_rad,
            color_rgb=obj.color_rgb,
            is_obstacle=obj.is_obstacle,
            blocks_corridor=obj.blocks_corridor,
        )
        for obj in spec.objects
    )
    obstacles = tuple(item for item in placed if item.is_obstacle)

    return SceneManifest(
        scenario_family_id=spec.scenario_family_id,
        scenario_id=spec.scenario_id,
        render_backend=render_backend,
        render_device=render_device,
        render_time_s=render_time_s,
        camera_intrinsics=CameraIntrinsicsSpec(
            width_px=spec.camera.width_px,
            height_px=spec.camera.height_px,
            fx=round(spec.camera.fx, 6),
            fy=round(spec.camera.fy, 6),
            cx=round(spec.camera.cx, 6),
            cy=round(spec.camera.cy, 6),
            fov_horizontal_deg=spec.camera.fov_horizontal_deg,
            fov_vertical_deg=round(spec.camera.fov_vertical_deg, 6),
            matrix=_to_matrix3(k_mat),
        ),
        camera_extrinsics=CameraExtrinsics(
            camera_id=spec.camera.camera_id,
            position_m=spec.camera.position_m,
            target_m=spec.camera.target_m,
            up_m=spec.camera.up_m,
            world_to_camera=_to_matrix4(w2c),
            camera_to_world=_to_matrix4(c2w),
            pixel_to_floor_homography=_to_matrix3(pixel_to_floor),
        ),
        objects=placed,
        obstacles=obstacles,
        scene_state=SceneStateMetadata(
            state_id=spec.state_id,
            accessible=spec.expected_accessible,
            uncertainty_status=spec.uncertainty_status,
            collective_blocking=spec.collective_blocking,
            corridor_status=dict(spec.corridor_status),
            occluded_regions=spec.occluded_regions,
            description=spec.description,
            notes=spec.notes,
        ),
        artifacts=SceneArtifacts(
            rgb_image="rgb.png",
            depth_map="depth.png",
            segmentation_mask="segmentation.png",
            topdown_schematic="topdown.png",
            overview_image=overview_image,
            smartphone_image=smartphone_image,
            blend_file=blend_file,
            depth_units_per_m=depth_units_per_m,
            segmentation_legend=dict(SEGMENTATION_LEGEND),
        ),
    )
