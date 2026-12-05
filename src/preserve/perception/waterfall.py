"""Rejection waterfall instrumentation and exact camera/floor geometric conventions."""

from typing import Any, Literal

import numpy as np
from pydantic import Field

from preserve.schemas.base import Contract, Nonnegative, Text


class WaterfallStage(Contract):
    """Single stage in the neural-to-occupancy acceptance waterfall."""

    name: Text
    input_count: int = Field(ge=0)
    surviving_count: int = Field(ge=0)
    rejected_count: int = Field(ge=0)
    retention_ratio: Nonnegative
    reason: Text


class RejectionWaterfall(Contract):
    """Complete 11-stage rejection waterfall from raw image pixels to accepted voxels."""

    total_pixels: int = Field(ge=0)
    valid_depth_pixels: int = Field(ge=0)
    confidence_filtered: int = Field(ge=0)
    discontinuity_filtered: int = Field(ge=0)
    semantic_floor_filtered: int = Field(ge=0)
    surface_normal_filtered: int = Field(ge=0)
    ground_plane_support: int = Field(ge=0)
    scale_alignment_accepted: int = Field(ge=0)
    camera_pose_consistent: int = Field(ge=0)
    ray_traversal_supported: int = Field(ge=0)
    voxel_evidence_accepted: int = Field(ge=0)
    stages: tuple[WaterfallStage, ...] = ()

    @classmethod
    def from_counts(
        cls,
        *,
        total_pixels: int,
        valid_depth_pixels: int,
        confidence_filtered: int,
        discontinuity_filtered: int,
        semantic_floor_filtered: int,
        surface_normal_filtered: int,
        ground_plane_support: int,
        scale_alignment_accepted: int,
        camera_pose_consistent: int,
        ray_traversal_supported: int,
        voxel_evidence_accepted: int,
    ) -> "RejectionWaterfall":
        ordered = (
            (
                "valid_depth_pixels",
                total_pixels,
                valid_depth_pixels,
                "finite depth > 0 within range",
            ),
            (
                "confidence_filtered",
                valid_depth_pixels,
                confidence_filtered,
                "model confidence/mask threshold",
            ),
            (
                "discontinuity_filtered",
                confidence_filtered,
                discontinuity_filtered,
                "relative depth gradient <= max_rel_grad",
            ),
            (
                "semantic_floor_filtered",
                discontinuity_filtered,
                semantic_floor_filtered,
                "floor semantic probability >= min_floor_prob",
            ),
            (
                "surface_normal_filtered",
                semantic_floor_filtered,
                surface_normal_filtered,
                "surface normal aligned with upward floor normal",
            ),
            (
                "ground_plane_support",
                surface_normal_filtered,
                ground_plane_support,
                "height within floor plane band",
            ),
            (
                "scale_alignment_accepted",
                ground_plane_support,
                scale_alignment_accepted,
                "metric scale alignment residual within tolerance",
            ),
            (
                "camera_pose_consistent",
                scale_alignment_accepted,
                camera_pose_consistent,
                "multi-view w2c/c2w reprojection consistency",
            ),
            (
                "ray_traversal_supported",
                camera_pose_consistent,
                ray_traversal_supported,
                "unoccluded camera-to-floor ray traversal",
            ),
            (
                "voxel_evidence_accepted",
                ray_traversal_supported,
                voxel_evidence_accepted,
                "minimum voxel support without conflict",
            ),
        )
        stages = tuple(
            WaterfallStage(
                name=name,
                input_count=inp,
                surviving_count=surv,
                rejected_count=max(0, inp - surv),
                retention_ratio=(surv / inp) if inp > 0 else 0.0,
                reason=reason,
            )
            for name, inp, surv, reason in ordered
        )
        return cls(
            total_pixels=total_pixels,
            valid_depth_pixels=valid_depth_pixels,
            confidence_filtered=confidence_filtered,
            discontinuity_filtered=discontinuity_filtered,
            semantic_floor_filtered=semantic_floor_filtered,
            surface_normal_filtered=surface_normal_filtered,
            ground_plane_support=ground_plane_support,
            scale_alignment_accepted=scale_alignment_accepted,
            camera_pose_consistent=camera_pose_consistent,
            ray_traversal_supported=ray_traversal_supported,
            voxel_evidence_accepted=voxel_evidence_accepted,
            stages=stages,
        )


def scale_intrinsics(
    intrinsics: np.ndarray[Any, np.dtype[np.float64]],
    src_hw: tuple[int, int],
    dst_hw: tuple[int, int],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Scale 3x3 camera intrinsics from src_hw (H, W) to dst_hw (H, W)."""
    src_h, src_w = src_hw
    dst_h, dst_w = dst_hw
    if src_h <= 0 or src_w <= 0 or dst_h <= 0 or dst_w <= 0:
        raise ValueError("image dimensions must be positive")
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    k = np.array(intrinsics, dtype=np.float64, copy=True)
    k[0, 0] *= sx
    k[0, 2] *= sx
    k[1, 1] *= sy
    k[1, 2] *= sy
    return k


def euclidean_range_to_optical_depth(
    range_m: np.ndarray[Any, np.dtype[np.float64]],
    intrinsics: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Convert Euclidean ray distance r = ||X_cam|| to optical-axis Z = r / ||K^-1 [u, v, 1]^T||."""
    h, w = range_m.shape
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    ray_norm = np.sqrt(((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 + 1.0)
    return np.asarray(range_m / ray_norm, dtype=np.float64)


def unproject_depth_to_camera(
    depth_m: np.ndarray[Any, np.dtype[np.float64]],
    intrinsics: np.ndarray[Any, np.dtype[np.float64]],
    *,
    depth_type: Literal["optical_z", "euclidean_r"] = "optical_z",
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Unproject (H, W) depth map into OpenCV camera-frame (H, W, 3) points."""
    h, w = depth_m.shape
    z = (
        euclidean_range_to_optical_depth(depth_m, intrinsics)
        if depth_type == "euclidean_r"
        else np.asarray(depth_m, dtype=np.float64)
    )
    fx = float(intrinsics[0, 0])
    fy = float(intrinsics[1, 1])
    cx = float(intrinsics[0, 2])
    cy = float(intrinsics[1, 2])
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    x = ((u - cx) / fx) * z
    y = ((v - cy) / fy) * z
    return np.stack((x, y, z), axis=-1)


def w2c_to_c2w(
    extrinsic_w2c: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Convert a 3x4 or 4x4 world-to-camera (w2c) matrix [R | t] to camera-to-world (c2w) 4x4."""
    mat = np.asarray(extrinsic_w2c, dtype=np.float64)
    if mat.shape not in ((3, 4), (4, 4)):
        raise ValueError("extrinsic must have shape (3, 4) or (4, 4)")
    rot = mat[:3, :3]
    trans = mat[:3, 3]
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rot.T
    c2w[:3, 3] = -(rot.T @ trans)
    return c2w


def apply_extrinsic(
    points_cam: np.ndarray[Any, np.dtype[np.float64]],
    extrinsic: np.ndarray[Any, np.dtype[np.float64]],
    *,
    convention: Literal["w2c", "c2w"] = "w2c",
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Transform (..., 3) camera points to world frame with explicit w2c or c2w."""
    c2w = (
        w2c_to_c2w(extrinsic)
        if convention == "w2c"
        else (
            np.vstack((extrinsic, [0.0, 0.0, 0.0, 1.0]))
            if extrinsic.shape == (3, 4)
            else np.asarray(extrinsic, dtype=np.float64)
        )
    )
    rot = c2w[:3, :3]
    trans = c2w[:3, 3]
    return np.asarray(points_cam @ rot.T + trans, dtype=np.float64)


def orient_floor_normal_up(
    normal: np.ndarray[Any, np.dtype[np.float64]],
    camera_up_hint: tuple[float, float, float] = (0.0, -1.0, 0.0),
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Ensure a unit floor normal points toward +up (opposite OpenCV +Y down by default)."""
    n = np.asarray(normal, dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm <= 1e-12:
        raise ValueError("floor normal cannot be zero")
    n = n / norm
    if float(np.dot(n, np.asarray(camera_up_hint, dtype=np.float64))) < 0.0:
        n = -n
    return n


def align_camera_to_site_frame(
    points_cam: np.ndarray[Any, np.dtype[np.float64]],
    floor_normal_cam: np.ndarray[Any, np.dtype[np.float64]],
    floor_offset_m: float,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Rotate camera points so upward floor normal maps to +Z_site and floor is z=0."""
    n = orient_floor_normal_up(floor_normal_cam)
    z_site = n
    # OpenCV +X right projected orthogonal to floor normal forms site +X.
    x_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(x_hint, z_site))) > 0.95:
        x_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_site = x_hint - float(np.dot(x_hint, z_site)) * z_site
    x_site = x_site / float(np.linalg.norm(x_site))
    y_site = np.cross(z_site, x_site)
    y_site = y_site / float(np.linalg.norm(y_site))
    rot_cam_to_site = np.stack((x_site, y_site, z_site), axis=0)  # rows are site basis in cam
    pts_site = points_cam @ rot_cam_to_site.T
    # Shift z so floor plane n . p + d = 0 sits at z = 0 (z_site = n . p = -d -> add d).
    pts_site[..., 2] += floor_offset_m
    return np.asarray(pts_site, dtype=np.float64)
