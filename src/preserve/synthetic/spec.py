"""Scenario specifications and manifest contracts for synthetic construction scenes.

Coordinate convention:
- Right-handed site frame ``site`` in SI metres (Z-up).
- Floor top surface lies on ``z = 0.0``, spanning ``x in [0.0, 8.0]`` and ``y in [0.0, 6.0]``.
- Camera optical frame follows OpenCV convention (+X right, +Y down, +Z forward).
"""

from __future__ import annotations

from enum import StrEnum
from math import atan, degrees, tan
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

SCENARIO_FAMILY_ID = "two_corridor_switchgear"
COORDINATE_FRAME = "site_z_up_right_handed_si_m"
MANIFEST_SCHEMA_VERSION = "1.0.0"

Vec3 = tuple[float, float, float]
RGB = tuple[int, int, int]
Matrix3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]
Matrix4 = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]


class SceneStateId(StrEnum):
    """Canonical 6-state collective-blocking and active-perception scenario family."""

    BASELINE_ACCESSIBLE = "baseline_accessible"
    WALL_A_ONLY = "wall_a_only"
    WALL_B_ONLY = "wall_b_only"
    WALL_A_AND_B_BLOCKED = "wall_a_and_b_blocked"
    OCCLUDED_VIEW_UNKNOWN = "occluded_view_unknown"
    RESOLVED_ADDITIONAL_VIEW = "resolved_additional_view"


class BoxObjectSpec(BaseModel):
    """Axis-aligned or yaw-rotated 3D box primitive in the site frame."""

    model_config = ConfigDict(frozen=True)

    object_id: str
    category: Literal[
        "floor",
        "structural_divider",
        "perimeter_wall",
        "partition_wall",
        "equipment",
        "goal_marker",
    ]
    label: str
    center_m: Vec3
    size_m: Vec3
    yaw_rad: float = 0.0
    color_rgb: RGB
    semantic_id: int = Field(ge=1, le=255)
    is_obstacle: bool
    blocks_corridor: str | None = None

    @property
    def bounds_min_m(self) -> Vec3:
        cx, cy, cz = self.center_m
        sx, sy, sz = self.size_m
        return (round(cx - sx / 2.0, 6), round(cy - sy / 2.0, 6), round(cz - sz / 2.0, 6))

    @property
    def bounds_max_m(self) -> Vec3:
        cx, cy, cz = self.center_m
        sx, sy, sz = self.size_m
        return (round(cx + sx / 2.0, 6), round(cy + sy / 2.0, 6), round(cz + sz / 2.0, 6))

    @property
    def footprint_polygon_m(self) -> tuple[tuple[float, float], ...]:
        x0, y0, _ = self.bounds_min_m
        x1, y1, _ = self.bounds_max_m
        return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


class CameraSpec(BaseModel):
    """Pinhole camera pose and intrinsics specification."""

    model_config = ConfigDict(frozen=True)

    camera_id: str
    position_m: Vec3
    target_m: Vec3
    up_m: Vec3 = (0.0, 0.0, 1.0)
    width_px: int = 1280
    height_px: int = 720
    fov_horizontal_deg: float = 65.0

    @property
    def fx(self) -> float:
        return (self.width_px / 2.0) / tan(np.deg2rad(self.fov_horizontal_deg / 2.0))

    @property
    def fy(self) -> float:
        return self.fx

    @property
    def cx(self) -> float:
        return self.width_px / 2.0

    @property
    def cy(self) -> float:
        return self.height_px / 2.0

    @property
    def fov_vertical_deg(self) -> float:
        return float(degrees(2.0 * atan((self.height_px / 2.0) / self.fy)))


class SceneStateSpec(BaseModel):
    """Complete deterministic specification of one synthetic scene state."""

    model_config = ConfigDict(frozen=True)

    scenario_id: str
    scenario_family_id: str = SCENARIO_FAMILY_ID
    state_id: SceneStateId
    description: str
    camera: CameraSpec
    overview_camera: CameraSpec | None = None
    smartphone_camera: CameraSpec | None = None
    objects: tuple[BoxObjectSpec, ...]
    expected_accessible: bool | None
    uncertainty_status: Literal["resolved", "occluded_unknown"]
    collective_blocking: bool
    corridor_status: dict[str, str]
    occluded_regions: tuple[str, ...] = ()
    notes: str = ""


class CameraIntrinsicsSpec(BaseModel):
    """Serialized pinhole camera intrinsics."""

    model_config = ConfigDict(frozen=True)

    width_px: int
    height_px: int
    fx: float
    fy: float
    cx: float
    cy: float
    fov_horizontal_deg: float
    fov_vertical_deg: float
    matrix: Matrix3
    distortion: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)


class CameraExtrinsics(BaseModel):
    """Serialized OpenCV-convention camera extrinsics and floor homography."""

    model_config = ConfigDict(frozen=True)

    camera_id: str
    position_m: Vec3
    target_m: Vec3
    up_m: Vec3
    world_to_camera: Matrix4
    camera_to_world: Matrix4
    pixel_to_floor_homography: Matrix3


class PlacedObjectRecord(BaseModel):
    """Machine-readable placed object metadata in the manifest."""

    model_config = ConfigDict(frozen=True)

    object_id: str
    category: str
    label: str
    semantic_id: int
    center_m: Vec3
    size_m: Vec3
    bounds_min_m: Vec3
    bounds_max_m: Vec3
    footprint_m: tuple[tuple[float, float], ...]
    yaw_rad: float
    color_rgb: RGB
    is_obstacle: bool
    blocks_corridor: str | None = None


class SceneStateMetadata(BaseModel):
    """Semantic reachability & uncertainty state for PRESERVE demos."""

    model_config = ConfigDict(frozen=True)

    state_id: SceneStateId
    accessible: bool | None
    uncertainty_status: Literal["resolved", "occluded_unknown"]
    collective_blocking: bool
    corridor_status: dict[str, str]
    occluded_regions: tuple[str, ...]
    description: str
    notes: str


class SceneArtifacts(BaseModel):
    """Relative paths and encoding metadata for exported scene files."""

    model_config = ConfigDict(frozen=True)

    rgb_image: str
    depth_map: str
    segmentation_mask: str
    topdown_schematic: str
    overview_image: str | None = None
    smartphone_image: str | None = None
    blend_file: str | None = None
    depth_units_per_m: int = 5000
    segmentation_legend: dict[str, int]


class SceneManifest(BaseModel):
    """Top-level manifest JSON schema for each generated synthetic scene."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = MANIFEST_SCHEMA_VERSION
    scenario_family_id: str
    scenario_id: str
    coordinate_frame: str = COORDINATE_FRAME
    render_backend: str
    render_device: str = "CPU"
    render_time_s: float | None = None
    data_provenance: dict[str, str] = Field(
        default_factory=lambda: {
            "rgb_image": "synthetic_rendered_observation",
            "geometry": "ground_truth_parametric_spec",
            "depth_map": "ground_truth_raycast_z_depth",
            "segmentation_mask": "ground_truth_semantic_ids",
            "neural_predictions": "none",
        }
    )
    camera_intrinsics: CameraIntrinsicsSpec
    camera_extrinsics: CameraExtrinsics
    objects: tuple[PlacedObjectRecord, ...]
    obstacles: tuple[PlacedObjectRecord, ...]
    scene_state: SceneStateMetadata
    artifacts: SceneArtifacts


def compute_camera_matrices(
    camera: CameraSpec,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute OpenCV world_to_camera (4x4), camera_to_world (4x4), and pixel_to_floor H (3x3).

    OpenCV camera frame: +X right, +Y down, +Z forward (optical axis toward target).
    """
    pos = np.asarray(camera.position_m, dtype=np.float64)
    target = np.asarray(camera.target_m, dtype=np.float64)
    world_up = np.asarray(camera.up_m, dtype=np.float64)

    forward = target - pos
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    down = down / np.linalg.norm(down)

    rotation_c2w = np.column_stack((right, down, forward))
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rotation_c2w
    c2w[:3, 3] = pos

    w2c = np.asarray(np.linalg.inv(c2w), dtype=np.float64)

    k_mat = np.array(
        [
            [camera.fx, 0.0, camera.cx],
            [0.0, camera.fy, camera.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Floor plane z = 0: [X, Y, 1]^T -> pixel u_h = K [r1, r2, t] [X, Y, 1]^T
    r_mat = w2c[:3, :3]
    t_vec = w2c[:3, 3:4]
    floor_to_pixel = k_mat @ np.hstack((r_mat[:, :2], t_vec))
    inverse = np.linalg.inv(floor_to_pixel)
    pixel_to_floor: NDArray[np.float64] = np.empty((3, 3), dtype=np.float64)
    pixel_to_floor[:, :] = inverse / inverse[2, 2]
    return w2c, c2w, pixel_to_floor


def _base_objects() -> tuple[BoxObjectSpec, ...]:
    """Static unfinished construction interior shared across all 6 scenario states."""
    return (
        BoxObjectSpec(
            object_id="floor_slab",
            category="floor",
            label="Unfinished concrete floor slab",
            center_m=(4.0, 3.0, -0.075),
            size_m=(8.0, 6.0, 0.15),
            color_rgb=(176, 174, 168),
            semantic_id=1,
            is_obstacle=False,
        ),
        BoxObjectSpec(
            object_id="central_divider",
            category="structural_divider",
            label="Central structural core / divider",
            center_m=(4.0, 3.0, 1.4),
            size_m=(2.0, 3.0, 2.8),
            color_rgb=(128, 132, 138),
            semantic_id=2,
            is_obstacle=True,
        ),
        BoxObjectSpec(
            object_id="perimeter_wall_north",
            category="perimeter_wall",
            label="North unfinished concrete wall",
            center_m=(4.0, 6.1, 1.4),
            size_m=(8.2, 0.2, 2.8),
            color_rgb=(148, 146, 140),
            semantic_id=3,
            is_obstacle=True,
        ),
        BoxObjectSpec(
            object_id="perimeter_wall_east",
            category="perimeter_wall",
            label="East unfinished concrete wall",
            center_m=(8.1, 3.0, 1.4),
            size_m=(0.2, 6.0, 2.8),
            color_rgb=(142, 140, 134),
            semantic_id=3,
            is_obstacle=True,
        ),
        BoxObjectSpec(
            object_id="switchgear_cabinet",
            category="equipment",
            label="Switchgear cabinet delivery unit",
            center_m=(1.0, 3.0, 0.9),
            size_m=(0.8, 0.6, 1.8),
            color_rgb=(42, 118, 142),
            semantic_id=4,
            is_obstacle=False,
        ),
        BoxObjectSpec(
            object_id="delivery_target",
            category="goal_marker",
            label="Switchgear installation pad",
            center_m=(7.0, 3.0, 0.015),
            size_m=(1.0, 0.8, 0.03),
            color_rgb=(54, 168, 108),
            semantic_id=5,
            is_obstacle=False,
        ),
    )


def _wall_a() -> BoxObjectSpec:
    return BoxObjectSpec(
        object_id="wall_a",
        category="partition_wall",
        label="Partition Wall A (upper corridor)",
        center_m=(3.25, 5.25, 1.2),
        size_m=(0.5, 1.5, 2.4),
        color_rgb=(208, 124, 64),
        semantic_id=6,
        is_obstacle=True,
        blocks_corridor="upper_corridor",
    )


def _wall_b() -> BoxObjectSpec:
    return BoxObjectSpec(
        object_id="wall_b",
        category="partition_wall",
        label="Partition Wall B (lower corridor)",
        center_m=(4.75, 0.75, 1.2),
        size_m=(0.5, 1.5, 2.4),
        color_rgb=(196, 86, 72),
        semantic_id=7,
        is_obstacle=True,
        blocks_corridor="lower_corridor",
    )


def build_scenario_family() -> tuple[SceneStateSpec, ...]:
    """Return the 6 canonical scene states for the two-corridor collective-blocking story."""
    base = _base_objects()
    elevated_overview = CameraSpec(
        camera_id="cam_site_elevated",
        position_m=(-1.1, -1.0, 5.2),
        target_m=(4.1, 3.1, 0.5),
        fov_horizontal_deg=66.0,
    )
    smartphone_overview = CameraSpec(
        camera_id="cam_smartphone_site",
        position_m=(0.15, 1.05, 1.65),
        target_m=(3.9, 3.2, 0.85),
        fov_horizontal_deg=68.0,
    )
    occluded_upper = CameraSpec(
        camera_id="cam_corridor_occluded",
        position_m=(0.6, 5.2, 1.65),
        target_m=(4.2, 2.8, 0.85),
        fov_horizontal_deg=64.0,
    )
    lower_corridor_resolve = CameraSpec(
        camera_id="cam_lower_corridor_resolve",
        position_m=(1.2, 0.65, 1.65),
        target_m=(4.8, 1.05, 0.9),
        fov_horizontal_deg=64.0,
    )

    return (
        SceneStateSpec(
            scenario_id=f"{SCENARIO_FAMILY_ID}__{SceneStateId.BASELINE_ACCESSIBLE.value}",
            state_id=SceneStateId.BASELINE_ACCESSIBLE,
            description="Baseline unfinished interior with both upper and lower corridors clear.",
            camera=elevated_overview,
            overview_camera=elevated_overview,
            smartphone_camera=smartphone_overview,
            objects=base,
            expected_accessible=True,
            uncertainty_status="resolved",
            collective_blocking=False,
            corridor_status={"upper_corridor": "FREE", "lower_corridor": "FREE"},
            notes="Switchgear cabinet can reach installation pad via either corridor.",
        ),
        SceneStateSpec(
            scenario_id=f"{SCENARIO_FAMILY_ID}__{SceneStateId.WALL_A_ONLY.value}",
            state_id=SceneStateId.WALL_A_ONLY,
            description=(
                "Partition Wall A installed in upper corridor; lower corridor remains clear."
            ),
            camera=elevated_overview,
            overview_camera=elevated_overview,
            smartphone_camera=smartphone_overview,
            objects=(*base, _wall_a()),
            expected_accessible=True,
            uncertainty_status="resolved",
            collective_blocking=False,
            corridor_status={"upper_corridor": "OCCUPIED", "lower_corridor": "FREE"},
            notes="Wall A alone does not block delivery because the lower corridor is open.",
        ),
        SceneStateSpec(
            scenario_id=f"{SCENARIO_FAMILY_ID}__{SceneStateId.WALL_B_ONLY.value}",
            state_id=SceneStateId.WALL_B_ONLY,
            description=(
                "Partition Wall B installed in lower corridor; upper corridor remains clear."
            ),
            camera=elevated_overview,
            overview_camera=elevated_overview,
            smartphone_camera=smartphone_overview,
            objects=(*base, _wall_b()),
            expected_accessible=True,
            uncertainty_status="resolved",
            collective_blocking=False,
            corridor_status={"upper_corridor": "FREE", "lower_corridor": "OCCUPIED"},
            notes="Wall B alone does not block delivery because the upper corridor is open.",
        ),
        SceneStateSpec(
            scenario_id=f"{SCENARIO_FAMILY_ID}__{SceneStateId.WALL_A_AND_B_BLOCKED.value}",
            state_id=SceneStateId.WALL_A_AND_B_BLOCKED,
            description=(
                "Both Wall A and Wall B installed, collectively blocking all delivery routes."
            ),
            camera=elevated_overview,
            overview_camera=elevated_overview,
            smartphone_camera=smartphone_overview,
            objects=(*base, _wall_a(), _wall_b()),
            expected_accessible=False,
            uncertainty_status="resolved",
            collective_blocking=True,
            corridor_status={"upper_corridor": "OCCUPIED", "lower_corridor": "OCCUPIED"},
            notes=(
                "Minimal blocking cut-set {wall_a, wall_b}: "
                "neither blocks alone, both block together."
            ),
        ),
        SceneStateSpec(
            scenario_id=f"{SCENARIO_FAMILY_ID}__{SceneStateId.OCCLUDED_VIEW_UNKNOWN.value}",
            state_id=SceneStateId.OCCLUDED_VIEW_UNKNOWN,
            description=(
                "Upper-corridor camera sees Wall A, while central divider occludes "
                "the lower corridor."
            ),
            camera=occluded_upper,
            overview_camera=elevated_overview,
            smartphone_camera=occluded_upper,
            objects=(*base, _wall_a(), _wall_b()),
            expected_accessible=None,
            uncertainty_status="occluded_unknown",
            collective_blocking=True,
            corridor_status={"upper_corridor": "OCCUPIED", "lower_corridor": "UNKNOWN"},
            occluded_regions=("lower_corridor",),
            notes=(
                "Wall B is physically present in the 3D scene but occluded by central_divider; "
                "reachability must remain UNKNOWN rather than optimistically FREE."
            ),
        ),
        SceneStateSpec(
            scenario_id=f"{SCENARIO_FAMILY_ID}__{SceneStateId.RESOLVED_ADDITIONAL_VIEW.value}",
            state_id=SceneStateId.RESOLVED_ADDITIONAL_VIEW,
            description=(
                "Additional lower-corridor viewpoint directly observes Wall B, "
                "resolving uncertainty."
            ),
            camera=lower_corridor_resolve,
            overview_camera=elevated_overview,
            smartphone_camera=lower_corridor_resolve,
            objects=(*base, _wall_a(), _wall_b()),
            expected_accessible=False,
            uncertainty_status="resolved",
            collective_blocking=True,
            corridor_status={"upper_corridor": "OCCUPIED", "lower_corridor": "OCCUPIED"},
            occluded_regions=(),
            notes=(
                "Combining cam_corridor_occluded (Wall A) with cam_lower_corridor_resolve (Wall B) "
                "confirms collective blocking."
            ),
        ),
    )


def get_scene_spec(state_id: SceneStateId | str) -> SceneStateSpec:
    """Look up a single scene specification by state ID."""
    target = SceneStateId(state_id)
    for spec in build_scenario_family():
        if spec.state_id == target:
            return spec
    raise KeyError(f"Unknown scene state: {state_id}")
