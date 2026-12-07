"""Deterministic scenario, geometry, and camera specification for the PRESERVE Industrial Testbed.

Pure-Python module (no Blender bpy dependency) so it can be imported by both
Blender headless scripts and PRESERVE's Python validation/planning pipeline.

Coordinate convention:
- Right-handed site frame ``site`` in SI metres (Z-up).
- Floor top surface at ``z = 0.0``, spanning ``x in [0.0, 24.0]``, ``y in [0.0, 16.0]``.
- Camera optical frame follows OpenCV convention (+X right, +Y down, +Z forward).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SITE_LENGTH_M = 24.0
SITE_WIDTH_M = 16.0
SITE_HEIGHT_M = 4.5
GRID_RESOLUTION_M = 0.5
GRID_WIDTH_CELLS = 48
GRID_HEIGHT_CELLS = 32

SWITCHGEAR_LENGTH_M = 2.4
SWITCHGEAR_WIDTH_M = 1.2
SWITCHGEAR_HEIGHT_M = 2.2
SWITCHGEAR_START = (2.5, 8.0, 0.0)
SWITCHGEAR_GOAL = (20.0, 8.0, 0.0)

SEMANTIC_CLASSES: dict[int, str] = {
    0: "background_or_sky",
    1: "floor_slab",
    2: "structural_core_and_columns",
    3: "perimeter_wall",
    4: "equipment_switchgear",
    5: "installation_pad_goal",
    6: "partition_wall_a",
    7: "partition_wall_b",
    8: "mep_infrastructure",
    9: "staging_materials_and_pallets",
    10: "industrial_door_and_bollards",
}


@dataclass(frozen=True)
class BoxObject:
    object_id: str
    category: str
    label: str
    center_m: tuple[float, float, float]
    size_m: tuple[float, float, float]
    semantic_id: int
    is_obstacle: bool
    yaw_rad: float = 0.0
    blocks_corridor: str | None = None

    @property
    def footprint_polygon_m(self) -> tuple[tuple[float, float], ...]:
        cx, cy, _ = self.center_m
        sx, sy, _ = self.size_m
        hx, hy = sx / 2.0, sy / 2.0
        c = math.cos(self.yaw_rad)
        s = math.sin(self.yaw_rad)
        corners = ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
        return tuple(
            (round(cx + dx * c - dy * s, 6), round(cy + dx * s + dy * c, 6)) for dx, dy in corners
        )


@dataclass(frozen=True)
class CameraViewpoint:
    camera_id: str
    role: str
    position_m: tuple[float, float, float]
    target_m: tuple[float, float, float]
    up_m: tuple[float, float, float] = (0.0, 0.0, 1.0)
    width_px: int = 1280
    height_px: int = 720
    fov_horizontal_deg: float = 70.0
    sensor_noise_sigma: float = 0.006
    exposure_ev: float = 0.0
    motion_blur_shutter: float = 0.0

    def intrinsics_matrix(self) -> list[list[float]]:
        fx = (self.width_px / 2.0) / math.tan(math.radians(self.fov_horizontal_deg / 2.0))
        fy = fx
        cx = self.width_px / 2.0
        cy = self.height_px / 2.0
        return [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]

    def compute_matrices(self) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
        """Return (world_to_camera 4x4, camera_to_world 4x4, pixel_to_floor 3x3)."""
        px, py, pz = self.position_m
        tx, ty, tz = self.target_m
        ux, uy, uz = self.up_m

        fx, fy, fz = tx - px, ty - py, tz - pz
        fn = math.sqrt(fx * fx + fy * fy + fz * fz)
        fx, fy, fz = fx / fn, fy / fn, fz / fn

        # right = forward x up
        rx = fy * uz - fz * uy
        ry = fz * ux - fx * uz
        rz = fx * uy - fy * ux
        rn = math.sqrt(rx * rx + ry * ry + rz * rz)
        rx, ry, rz = rx / rn, ry / rn, rz / rn

        # down = forward x right (OpenCV +Y down)
        dx = fy * rz - fz * ry
        dy = fz * rx - fx * rz
        dz = fx * ry - fy * rx
        dn = math.sqrt(dx * dx + dy * dy + dz * dz)
        dx, dy, dz = dx / dn, dy / dn, dz / dn

        c2w = [
            [rx, dx, fx, px],
            [ry, dy, fy, py],
            [rz, dz, fz, pz],
            [0.0, 0.0, 0.0, 1.0],
        ]
        # R^T and -R^T * t
        r_t = [
            [rx, ry, rz],
            [dx, dy, dz],
            [fx, fy, fz],
        ]
        t_inv = [
            -(r_t[0][0] * px + r_t[0][1] * py + r_t[0][2] * pz),
            -(r_t[1][0] * px + r_t[1][1] * py + r_t[1][2] * pz),
            -(r_t[2][0] * px + r_t[2][1] * py + r_t[2][2] * pz),
        ]
        w2c = [
            [r_t[0][0], r_t[0][1], r_t[0][2], t_inv[0]],
            [r_t[1][0], r_t[1][1], r_t[1][2], t_inv[1]],
            [r_t[2][0], r_t[2][1], r_t[2][2], t_inv[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]

        k = self.intrinsics_matrix()
        # floor_to_pixel = K * [r1, r2, t]
        m = [
            [w2c[0][0], w2c[0][1], w2c[0][3]],
            [w2c[1][0], w2c[1][1], w2c[1][3]],
            [w2c[2][0], w2c[2][1], w2c[2][3]],
        ]
        h_f2p = [[sum(k[i][t] * m[t][j] for t in range(3)) for j in range(3)] for i in range(3)]
        h_p2f = _invert_3x3(h_f2p)
        scale = h_p2f[2][2]
        h_p2f = [[h_p2f[i][j] / scale for j in range(3)] for i in range(3)]
        return w2c, c2w, h_p2f


def _invert_3x3(m: list[list[float]]) -> list[list[float]]:
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        raise ValueError("Singular 3x3 matrix")
    inv_det = 1.0 / det
    return [
        [(e * i - f * h) * inv_det, (c * h - b * i) * inv_det, (b * f - c * e) * inv_det],
        [(f * g - d * i) * inv_det, (a * i - c * g) * inv_det, (c * d - a * f) * inv_det],
        [(d * h - e * g) * inv_det, (b * g - a * h) * inv_det, (a * e - b * d) * inv_det],
    ]


def build_static_objects() -> tuple[BoxObject, ...]:
    """Static hyperscale data center structure, columns, staging, and equipment."""
    objs: list[BoxObject] = [
        BoxObject(
            "floor_slab",
            "floor",
            "Unfinished concrete floor slab",
            (12.0, 8.0, -0.10),
            (24.0, 16.0, 0.20),
            1,
            False,
        ),
        BoxObject(
            "central_core",
            "structural_core",
            "Central Electrical/Mechanical Core",
            (11.75, 8.0, 2.25),
            (7.5, 5.5, 4.5),
            2,
            True,
        ),
        # Perimeter walls
        BoxObject(
            "perimeter_north",
            "perimeter_wall",
            "North Concrete Perimeter Wall",
            (12.0, 15.875, 2.25),
            (24.0, 0.25, 4.5),
            3,
            True,
        ),
        BoxObject(
            "perimeter_south",
            "perimeter_wall",
            "South Concrete Perimeter Wall",
            (12.0, 0.125, 2.25),
            (24.0, 0.25, 4.5),
            3,
            True,
        ),
        BoxObject(
            "perimeter_east",
            "perimeter_wall",
            "East Concrete Perimeter Wall",
            (23.875, 8.0, 2.25),
            (0.25, 16.0, 4.5),
            3,
            True,
        ),
        BoxObject(
            "perimeter_west_south",
            "perimeter_wall",
            "West Wall South Wing",
            (0.125, 2.875, 2.25),
            (0.25, 5.75, 4.5),
            3,
            True,
        ),
        BoxObject(
            "perimeter_west_north",
            "perimeter_wall",
            "West Wall North Wing",
            (0.125, 13.125, 2.25),
            (0.25, 5.75, 4.5),
            3,
            True,
        ),
        # Structural concrete columns (0.5m x 0.5m) on 6m grid
        BoxObject(
            "col_6_1", "column", "Concrete Column C1-S", (6.0, 1.0, 2.25), (0.5, 0.5, 4.5), 2, True
        ),
        BoxObject(
            "col_12_1",
            "column",
            "Concrete Column C2-S",
            (12.0, 1.0, 2.25),
            (0.5, 0.5, 4.5),
            2,
            True,
        ),
        BoxObject(
            "col_18_1",
            "column",
            "Concrete Column C3-S",
            (18.0, 1.0, 2.25),
            (0.5, 0.5, 4.5),
            2,
            True,
        ),
        BoxObject(
            "col_6_15",
            "column",
            "Concrete Column C1-N",
            (6.0, 15.0, 2.25),
            (0.5, 0.5, 4.5),
            2,
            True,
        ),
        BoxObject(
            "col_12_15",
            "column",
            "Concrete Column C2-N",
            (12.0, 15.0, 2.25),
            (0.5, 0.5, 4.5),
            2,
            True,
        ),
        BoxObject(
            "col_18_15",
            "column",
            "Concrete Column C3-N",
            (18.0, 15.0, 2.25),
            (0.5, 0.5, 4.5),
            2,
            True,
        ),
        # Realistic staging pallets (positioned outside main rigging swept paths)
        BoxObject(
            "staging_pallet_nw_1",
            "staging",
            "Drywall & Conduit Pallet NW-1",
            (2.2, 13.6, 0.65),
            (1.4, 1.2, 1.3),
            9,
            True,
        ),
        BoxObject(
            "staging_pallet_nw_2",
            "staging",
            "Cable Reel Pallet NW-2",
            (4.0, 13.8, 0.55),
            (1.2, 1.1, 1.1),
            9,
            True,
        ),
        BoxObject(
            "staging_pallet_sw_1",
            "staging",
            "Electrical Supply Pallet SW-1",
            (2.4, 2.2, 0.65),
            (1.4, 1.2, 1.3),
            9,
            True,
        ),
        BoxObject(
            "staging_pallet_sw_2",
            "staging",
            "Tool & Framing Rack SW-2",
            (4.3, 2.0, 0.70),
            (1.3, 1.0, 1.4),
            9,
            True,
        ),
        BoxObject(
            "staging_east_transformer",
            "staging",
            "Pre-staged Auxiliary Transformer",
            (21.5, 13.2, 0.90),
            (1.8, 1.4, 1.8),
            9,
            True,
        ),
        # Equipment & Goal Pad
        BoxObject(
            "ofci_switchgear_sub108",
            "equipment",
            "OFCI Main Switchgear Assembly (SUB-108)",
            (2.5, 8.0, 1.10),
            (2.4, 1.2, 2.2),
            4,
            False,
        ),
        BoxObject(
            "delivery_pad_goal",
            "goal_marker",
            "Switchgear Housekeeping Pad",
            (20.0, 8.0, 0.04),
            (2.6, 1.4, 0.08),
            5,
            False,
        ),
    ]
    return tuple(objs)


def wall_a_object() -> BoxObject:
    return BoxObject(
        object_id="wall_a",
        category="partition_wall",
        label="Fire-Rated Partition Wall A (Corridor A)",
        center_m=(11.675, 13.25, 1.9),
        size_m=(0.35, 5.0, 3.8),
        semantic_id=6,
        is_obstacle=True,
        blocks_corridor="corridor_a_north",
    )


def wall_b_object() -> BoxObject:
    return BoxObject(
        object_id="wall_b",
        category="partition_wall",
        label="Fire-Rated Partition Wall B (Corridor B)",
        center_m=(12.675, 2.75, 1.9),
        size_m=(0.35, 5.0, 3.8),
        semantic_id=7,
        is_obstacle=True,
        blocks_corridor="corridor_b_south",
    )


def build_cameras() -> dict[str, CameraViewpoint]:
    return {
        "cam_01_delivery_entrance": CameraViewpoint(
            camera_id="cam_01_delivery_entrance",
            role="Equipment delivery entrance (superintendent smartphone)",
            position_m=(-1.2, 8.0, 1.72),
            target_m=(3.8, 8.0, 0.2),
            fov_horizontal_deg=78.0,
        ),
        "cam_02_corridor_a_inspection": CameraViewpoint(
            camera_id="cam_02_corridor_a_inspection",
            role="Corridor A inspection position",
            position_m=(7.0, 12.75, 1.62),
            target_m=(14.5, 12.75, 1.25),
            fov_horizontal_deg=70.0,
        ),
        "cam_03_corridor_b_inspection": CameraViewpoint(
            camera_id="cam_03_corridor_b_inspection",
            role="Corridor B inspection position",
            position_m=(7.0, 3.25, 1.62),
            target_m=(14.5, 3.25, 1.25),
            fov_horizontal_deg=70.0,
        ),
        "cam_04_occluded_viewpoint": CameraViewpoint(
            camera_id="cam_04_occluded_viewpoint",
            role="Occluded viewpoint (sees Wall A; Wall B occluded by core & staging)",
            position_m=(5.6, 12.4, 1.65),
            target_m=(12.2, 11.4, 1.15),
            fov_horizontal_deg=70.0,
            sensor_noise_sigma=0.008,
            exposure_ev=-0.1,
        ),
        "cam_05_resolving_viewpoint": CameraViewpoint(
            camera_id="cam_05_resolving_viewpoint",
            role="Resolving viewpoint (inspects Corridor B to resolve UNKNOWN)",
            position_m=(6.2, 3.5, 1.62),
            target_m=(11.5, 4.2, 1.35),
            fov_horizontal_deg=76.0,
            sensor_noise_sigma=0.007,
            exposure_ev=0.05,
        ),
        "cam_06_mechanical_room_entrance": CameraViewpoint(
            camera_id="cam_06_mechanical_room_entrance",
            role="East switchgear / mechanical room entrance",
            position_m=(23.4, 11.2, 1.72),
            target_m=(19.2, 7.6, 0.15),
            fov_horizontal_deg=78.0,
        ),
        "cam_07_turning_region": CameraViewpoint(
            camera_id="cam_07_turning_region",
            role="Equipment turning region overview",
            position_m=(5.2, 5.8, 1.68),
            target_m=(9.5, 9.8, 1.1),
            fov_horizontal_deg=74.0,
        ),
        "cam_08_corridor_a_east": CameraViewpoint(
            camera_id="cam_08_corridor_a_east",
            role="Corridor A east exit inspection",
            position_m=(12.2, 12.75, 1.62),
            target_m=(19.5, 9.5, 1.1),
            fov_horizontal_deg=74.0,
        ),
        "cam_09_corridor_b_east": CameraViewpoint(
            camera_id="cam_09_corridor_b_east",
            role="Corridor B east exit inspection",
            position_m=(12.2, 3.25, 1.62),
            target_m=(19.5, 6.5, 1.1),
            fov_horizontal_deg=74.0,
        ),
        "cam_10_west_apron_south": CameraViewpoint(
            camera_id="cam_10_west_apron_south",
            role="West turning apron looking into Corridor B",
            position_m=(4.5, 3.5, 1.68),
            target_m=(11.5, 4.2, 1.35),
            fov_horizontal_deg=76.0,
        ),
        "cam_11_west_apron_north": CameraViewpoint(
            camera_id="cam_11_west_apron_north",
            role="West turning apron looking into Corridor A",
            position_m=(2.5, 10.2, 1.68),
            target_m=(10.5, 12.8, 1.0),
            fov_horizontal_deg=74.0,
        ),
    }


@dataclass(frozen=True)
class ScenarioConfig:
    scene_id: str
    title: str
    wall_a_installed: bool
    wall_b_installed: bool
    camera_ids: tuple[str, ...]
    expected_outcome: str
    uncertainty_status: str
    switchgear_pose: tuple[float, float, float] = SWITCHGEAR_START


def build_scenarios() -> tuple[ScenarioConfig, ...]:
    return (
        ScenarioConfig(
            scene_id="scene_01_baseline",
            title="Baseline - Both Corridors Clear",
            wall_a_installed=False,
            wall_b_installed=False,
            camera_ids=(
                "cam_01_delivery_entrance",
                "cam_07_turning_region",
                "cam_04_occluded_viewpoint",
                "cam_02_corridor_a_inspection",
                "cam_10_west_apron_south",
                "cam_03_corridor_b_inspection",
                "cam_09_corridor_b_east",
                "cam_06_mechanical_room_entrance",
            ),
            expected_outcome="FEASIBLE_UNDER_MODEL",
            uncertainty_status="resolved",
        ),
        ScenarioConfig(
            scene_id="scene_02_wall_a_only",
            title="Wall A Installed - Corridor B Navigable",
            wall_a_installed=True,
            wall_b_installed=False,
            camera_ids=(
                "cam_01_delivery_entrance",
                "cam_07_turning_region",
                "cam_02_corridor_a_inspection",
                "cam_10_west_apron_south",
                "cam_03_corridor_b_inspection",
                "cam_09_corridor_b_east",
                "cam_06_mechanical_room_entrance",
            ),
            expected_outcome="FEASIBLE_UNDER_MODEL",
            uncertainty_status="resolved",
        ),
        ScenarioConfig(
            scene_id="scene_03_wall_b_only",
            title="Wall B Installed - Corridor A Navigable",
            wall_a_installed=False,
            wall_b_installed=True,
            camera_ids=(
                "cam_01_delivery_entrance",
                "cam_07_turning_region",
                "cam_03_corridor_b_inspection",
                "cam_11_west_apron_north",
                "cam_02_corridor_a_inspection",
                "cam_08_corridor_a_east",
                "cam_06_mechanical_room_entrance",
            ),
            expected_outcome="FEASIBLE_UNDER_MODEL",
            uncertainty_status="resolved",
        ),
        ScenarioConfig(
            scene_id="scene_04_collective_blocking",
            title="Collective Blocking - Both Walls Installed",
            wall_a_installed=True,
            wall_b_installed=True,
            camera_ids=(
                "cam_01_delivery_entrance",
                "cam_07_turning_region",
                "cam_04_occluded_viewpoint",
                "cam_11_west_apron_north",
                "cam_02_corridor_a_inspection",
                "cam_10_west_apron_south",
                "cam_03_corridor_b_inspection",
                "cam_06_mechanical_room_entrance",
            ),
            expected_outcome="CERTIFIED_INFEASIBLE_UNDER_MODEL",
            uncertainty_status="resolved",
        ),
        ScenarioConfig(
            scene_id="scene_05_occluded_observation",
            title="Occluded Observation - Corridor B Unresolved",
            wall_a_installed=True,
            wall_b_installed=True,
            camera_ids=(
                "cam_01_delivery_entrance",
                "cam_07_turning_region",
                "cam_04_occluded_viewpoint",
                "cam_06_mechanical_room_entrance",
            ),
            expected_outcome="UNKNOWN",
            uncertainty_status="occluded_unknown",
        ),
        ScenarioConfig(
            scene_id="scene_06_resolving_observation",
            title="Resolving Observation - Evidence Fusion Reassessment",
            wall_a_installed=True,
            wall_b_installed=True,
            camera_ids=(
                "cam_01_delivery_entrance",
                "cam_07_turning_region",
                "cam_04_occluded_viewpoint",
                "cam_06_mechanical_room_entrance",
                "cam_05_resolving_viewpoint",
            ),
            expected_outcome="CERTIFIED_INFEASIBLE_UNDER_MODEL",
            uncertainty_status="resolved",
        ),
        ScenarioConfig(
            scene_id="scene_07_verified_schedule_repair",
            title="Verified Schedule Repair - Wall B Deferred After Delivery",
            wall_a_installed=True,
            wall_b_installed=False,
            camera_ids=(
                "cam_01_delivery_entrance",
                "cam_07_turning_region",
                "cam_02_corridor_a_inspection",
                "cam_10_west_apron_south",
                "cam_03_corridor_b_inspection",
                "cam_09_corridor_b_east",
                "cam_06_mechanical_room_entrance",
            ),
            expected_outcome="FEASIBLE_UNDER_MODEL",
            uncertainty_status="resolved",
        ),
    )


def export_scenarios_config(path: Path) -> None:
    cameras = build_cameras()
    payload: dict[str, Any] = {
        "site": {
            "length_m": SITE_LENGTH_M,
            "width_m": SITE_WIDTH_M,
            "height_m": SITE_HEIGHT_M,
            "grid_resolution_m": GRID_RESOLUTION_M,
            "grid_width_cells": GRID_WIDTH_CELLS,
            "grid_height_cells": GRID_HEIGHT_CELLS,
        },
        "semantic_classes": SEMANTIC_CLASSES,
        "cameras": {cid: asdict(cam) for cid, cam in cameras.items()},
        "scenarios": [asdict(sc) for sc in build_scenarios()],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "configs" / "scenarios.json"
    export_scenarios_config(out)
    print(f"Wrote {out}")
