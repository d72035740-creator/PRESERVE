"""Independent 5-environment, 30-scenario specification for PreserveBench-Industrial.

Pure Python (no Blender bpy dependency). All scenario specs, expected reference
labels, schedules, and candidate camera offers are frozen prior to operational
evaluation.

Development environments (18 scenarios):
  1. substation (20m x 14m x 5.0m)
  2. hospital_mech (22m x 14m x 3.8m)
  3. data_centre (24m x 16m x 4.4m)

Held-out environments (12 scenarios):
  4. manufacturing_plant (26m x 16m x 5.5m)
  5. multistorey_floor (20m x 15m x 3.6m)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BoxPrimitive:
    object_id: str
    category: str
    label: str
    center_m: tuple[float, float, float]
    size_m: tuple[float, float, float]
    semantic_id: int
    is_obstacle: bool
    is_removable: bool = False
    overhead_clearance_z_m: float | None = None

    @property
    def footprint_polygon_m(self) -> tuple[tuple[float, float], ...]:
        cx, cy, _ = self.center_m
        sx, sy, _ = self.size_m
        hx, hy = sx / 2.0, sy / 2.0
        return (
            (round(cx - hx, 4), round(cy - hy, 4)),
            (round(cx + hx, 4), round(cy - hy, 4)),
            (round(cx + hx, 4), round(cy + hy, 4)),
            (round(cx - hx, 4), round(cy + hy, 4)),
        )


@dataclass(frozen=True)
class CameraOffer:
    camera_id: str
    role: str
    position_m: tuple[float, float, float]
    target_m: tuple[float, float, float]
    fov_horizontal_deg: float = 78.0
    width_px: int = 640
    height_px: int = 360
    acquisition_cost: float = 1.0
    noise_sigma_m: float = 0.004
    dropout_rate: float = 0.02
    calib_jitter_rad: float = 0.0
    light_scale: float = 1.0

    def intrinsics_matrix(self) -> list[list[float]]:
        fx = (self.width_px / 2.0) / math.tan(math.radians(self.fov_horizontal_deg / 2.0))
        fy = fx
        return [[fx, 0.0, self.width_px / 2.0], [0.0, fy, self.height_px / 2.0], [0.0, 0.0, 1.0]]

    def compute_matrices(
        self, *, apply_jitter: bool = False
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Return (world_to_camera 4x4, camera_to_site 4x4) in OpenCV convention."""
        px, py, pz = self.position_m
        tx, ty, tz = self.target_m
        if apply_jitter and self.calib_jitter_rad != 0.0:
            ty += math.sin(self.calib_jitter_rad) * 2.0
        fx, fy, fz = tx - px, ty - py, tz - pz
        fn = math.sqrt(fx * fx + fy * fy + fz * fz)
        fx, fy, fz = fx / fn, fy / fn, fz / fn
        ux, uy, uz = 0.0, 0.0, 1.0
        rx, ry, rz = fy * uz - fz * uy, fz * ux - fx * uz, fx * uy - fy * ux
        rn = math.sqrt(rx * rx + ry * ry + rz * rz)
        rx, ry, rz = rx / rn, ry / rn, rz / rn
        dx, dy, dz = fy * rz - fz * ry, fz * rx - fx * rz, fx * ry - fy * rx
        dn = math.sqrt(dx * dx + dy * dy + dz * dz)
        dx, dy, dz = dx / dn, dy / dn, dz / dn
        c2w = [
            [rx, dx, fx, px],
            [ry, dy, fy, py],
            [rz, dz, fz, pz],
            [0.0, 0.0, 0.0, 1.0],
        ]
        r_t = [[rx, ry, rz], [dx, dy, dz], [fx, fy, fz]]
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
        return w2c, c2w


@dataclass(frozen=True)
class ActivitySpec:
    activity_id: str
    name: str
    start_s: int
    duration_s: int
    earliest_start_s: int
    latest_finish_s: int
    reschedule_penalty_per_s: int
    obstacle_id: str | None
    irreversible: bool = False


@dataclass(frozen=True)
class EnvironmentFamily:
    env_id: str
    name: str
    split: str
    size_m: tuple[float, float, float]
    grid_resolution_m: float
    equipment_id: str
    equipment_size_m: tuple[float, float, float]
    start_pose: tuple[float, float, float]
    goal_pose: tuple[float, float, float]
    static_objects: tuple[BoxPrimitive, ...]
    wall_a: BoxPrimitive
    wall_b: BoxPrimitive
    hazard_obstacle: BoxPrimitive
    unresolvable_obstacle: BoxPrimitive
    base_cameras: tuple[CameraOffer, ...]
    candidate_cameras: tuple[CameraOffer, ...]
    hazard_label: str


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    env_id: str
    split: str
    category: str
    title: str
    active_obstacle_ids: tuple[str, ...]
    initial_camera_ids: tuple[str, ...]
    candidate_camera_ids: tuple[str, ...]
    activities: tuple[ActivitySpec, ...]
    expected_reference_verdict: str
    expected_schedule_repair_feasible: bool | None
    notes: str


def _perimeter(
    lx: float, ly: float, lz: float, door_y0: float, door_y1: float
) -> list[BoxPrimitive]:
    return [
        BoxPrimitive(
            "floor_slab", "floor", "Concrete slab", (lx / 2, ly / 2, -0.1), (lx, ly, 0.2), 1, False
        ),
        BoxPrimitive(
            "perim_n",
            "perimeter_wall",
            "North wall",
            (lx / 2, ly - 0.125, lz / 2),
            (lx, 0.25, lz),
            3,
            True,
        ),
        BoxPrimitive(
            "perim_s",
            "perimeter_wall",
            "South wall",
            (lx / 2, 0.125, lz / 2),
            (lx, 0.25, lz),
            3,
            True,
        ),
        BoxPrimitive(
            "perim_e",
            "perimeter_wall",
            "East wall",
            (lx - 0.125, ly / 2, lz / 2),
            (0.25, ly, lz),
            3,
            True,
        ),
        BoxPrimitive(
            "perim_ws",
            "perimeter_wall",
            "West wall south",
            (0.125, door_y0 / 2, lz / 2),
            (0.25, door_y0, lz),
            3,
            True,
        ),
        BoxPrimitive(
            "perim_wn",
            "perimeter_wall",
            "West wall north",
            (0.125, (ly + door_y1) / 2, lz / 2),
            (0.25, ly - door_y1, lz),
            3,
            True,
        ),
    ]


def build_environments() -> dict[str, EnvironmentFamily]:
    envs: dict[str, EnvironmentFamily] = {}

    # 1. Electrical Substation (DEV) — 20m x 14m x 5.0m
    sub_static = tuple(
        _perimeter(20.0, 14.0, 5.0, 5.0, 9.0)
        + [
            BoxPrimitive(
                "sub_firewall",
                "core",
                "Central GIS Firewall",
                (10.0, 7.0, 2.5),
                (6.0, 4.0, 5.0),
                2,
                True,
            ),
            BoxPrimitive(
                "sub_rack_nw",
                "equipment_aux",
                "Relay Rack NW",
                (3.0, 12.2, 1.1),
                (1.6, 1.0, 2.2),
                9,
                True,
            ),
            BoxPrimitive(
                "sub_trench_pad",
                "goal_marker",
                "GIS Pad",
                (17.0, 7.0, 0.03),
                (2.4, 1.4, 0.06),
                5,
                False,
            ),
        ]
    )
    envs["substation"] = EnvironmentFamily(
        env_id="substation",
        name="Electrical Substation GIS Bay",
        split="dev",
        size_m=(20.0, 14.0, 5.0),
        grid_resolution_m=0.5,
        equipment_id="sf6_gis_breaker_bay",
        equipment_size_m=(2.2, 1.1, 2.1),
        start_pose=(2.5, 7.0, 0.0),
        goal_pose=(17.0, 7.0, 0.0),
        static_objects=sub_static,
        wall_a=BoxPrimitive(
            "wall_a",
            "partition_wall",
            "Arc-Blast Barrier North",
            (10.0, 11.5, 1.8),
            (0.4, 5.0, 3.6),
            6,
            True,
        ),
        wall_b=BoxPrimitive(
            "wall_b",
            "partition_wall",
            "Cable Firewall South",
            (10.5, 2.5, 1.8),
            (0.4, 5.0, 3.6),
            7,
            True,
        ),
        hazard_obstacle=BoxPrimitive(
            "temp_scaff",
            "temporary_obstacle",
            "Temporary Cable Reel Scaffolding",
            (10.0, 2.6, 0.9),
            (1.4, 1.6, 1.8),
            9,
            True,
            is_removable=True,
        ),
        unresolvable_obstacle=BoxPrimitive(
            "sealed_shaft_block",
            "core",
            "Double-Walled Sealed Shaft",
            (10.5, 2.5, 1.8),
            (0.4, 5.0, 3.6),
            2,
            True,
        ),
        base_cameras=(
            CameraOffer(
                "cam_west_bay",
                "West bay entry",
                (-0.8, 7.0, 1.7),
                (4.0, 7.0, 0.2),
                noise_sigma_m=0.004,
                dropout_rate=0.02,
            ),
            CameraOffer(
                "cam_north_insp",
                "North corridor view",
                (5.5, 11.5, 1.65),
                (12.0, 11.5, 1.1),
                noise_sigma_m=0.005,
                dropout_rate=0.03,
            ),
            CameraOffer(
                "cam_east_bay",
                "East GIS bay",
                (19.4, 7.0, 1.7),
                (15.0, 7.0, 0.2),
                noise_sigma_m=0.004,
                dropout_rate=0.02,
            ),
        ),
        candidate_cameras=(
            CameraOffer(
                "cand_useless_far",
                "Far NW corner",
                (2.0, 12.5, 1.65),
                (1.0, 13.0, 1.0),
                acquisition_cost=0.8,
            ),
            CameraOffer(
                "cand_geom_wide",
                "West turning wide",
                (4.5, 8.0, 1.68),
                (8.5, 10.5, 1.1),
                acquisition_cost=1.0,
            ),
            CameraOffer(
                "cand_decision_opt",
                "South corridor inspection",
                (5.5, 2.5, 1.65),
                (11.5, 3.0, 1.1),
                acquisition_cost=1.2,
            ),
            CameraOffer(
                "cand_high_cost_east",
                "East south approach",
                (15.0, 2.5, 1.65),
                (9.5, 3.0, 1.1),
                acquisition_cost=2.5,
            ),
        ),
        hazard_label="temporary_obstruction",
    )

    # 2. Hospital Mechanical Services Floor (DEV) — 22m x 14m x 3.8m (overhead clearance!)
    hosp_static = tuple(
        _perimeter(22.0, 14.0, 3.8, 5.0, 9.0)
        + [
            BoxPrimitive(
                "hosp_riser_core",
                "core",
                "Med-Gas & HVAC Riser Core",
                (11.0, 7.0, 1.9),
                (6.5, 4.0, 3.8),
                2,
                True,
            ),
            BoxPrimitive(
                "hosp_goal_pad",
                "goal_marker",
                "AHU Inertia Pad",
                (18.5, 7.0, 0.03),
                (2.2, 1.2, 0.06),
                5,
                False,
            ),
        ]
    )
    envs["hospital_mech"] = EnvironmentFamily(
        env_id="hospital_mech",
        name="Hospital Mechanical Services Floor",
        split="dev",
        size_m=(22.0, 14.0, 3.8),
        grid_resolution_m=0.5,
        equipment_id="modular_ahu_unit",
        equipment_size_m=(2.0, 1.0, 2.15),
        start_pose=(2.5, 7.0, 0.0),
        goal_pose=(18.5, 7.0, 0.0),
        static_objects=hosp_static,
        wall_a=BoxPrimitive(
            "wall_a",
            "partition_wall",
            "Fire-Smoke Damper Wall North",
            (11.0, 11.5, 1.7),
            (0.4, 5.0, 3.4),
            6,
            True,
        ),
        wall_b=BoxPrimitive(
            "wall_b",
            "partition_wall",
            "Isolation Partition South",
            (11.5, 2.5, 1.7),
            (0.4, 5.0, 3.4),
            7,
            True,
        ),
        hazard_obstacle=BoxPrimitive(
            "low_chilled_header",
            "overhead_mep",
            "Low Chilled-Water Header (z=2.00m < 2.15m AHU)",
            (11.0, 11.5, 2.35),
            (0.6, 5.0, 0.7),
            8,
            True,
            overhead_clearance_z_m=2.00,
        ),
        unresolvable_obstacle=BoxPrimitive(
            "sealed_riser_block",
            "core",
            "Sealed Med-Gas Chase",
            (11.5, 2.5, 1.7),
            (0.4, 5.0, 3.4),
            2,
            True,
        ),
        base_cameras=(
            CameraOffer(
                "cam_west_bay",
                "Hoist landing",
                (-0.8, 7.0, 1.65),
                (4.0, 7.0, 0.2),
                light_scale=0.85,
                noise_sigma_m=0.006,
            ),
            CameraOffer(
                "cam_north_insp",
                "North service corridor",
                (5.5, 11.5, 1.65),
                (12.5, 11.5, 1.2),
                light_scale=0.85,
                noise_sigma_m=0.006,
            ),
            CameraOffer(
                "cam_east_bay",
                "AHU plant room",
                (21.4, 7.0, 1.65),
                (16.5, 7.0, 0.2),
                light_scale=0.85,
                noise_sigma_m=0.006,
            ),
        ),
        candidate_cameras=(
            CameraOffer(
                "cand_useless_far",
                "West corner",
                (2.0, 12.2, 1.65),
                (1.0, 13.0, 1.0),
                acquisition_cost=0.7,
            ),
            CameraOffer(
                "cand_geom_wide",
                "Central core west",
                (5.0, 7.0, 1.65),
                (9.0, 9.5, 1.2),
                acquisition_cost=1.1,
            ),
            CameraOffer(
                "cand_decision_opt",
                "South service corridor",
                (6.0, 2.5, 1.65),
                (12.5, 3.0, 1.1),
                acquisition_cost=1.3,
            ),
            CameraOffer(
                "cand_high_cost_east",
                "East south aisle",
                (16.5, 2.5, 1.65),
                (10.5, 3.0, 1.1),
                acquisition_cost=2.4,
            ),
        ),
        hazard_label="overhead_clearance_limitation",
    )

    # 3. Data Centre (DEV) — 24m x 16m x 4.4m (raised floor & ramp)
    dc_static = tuple(
        _perimeter(24.0, 16.0, 4.4, 5.5, 10.5)
        + [
            BoxPrimitive(
                "dc_crah_core",
                "core",
                "CRAH & Busway Core",
                (12.0, 8.0, 2.2),
                (7.0, 5.0, 4.4),
                2,
                True,
            ),
            BoxPrimitive(
                "dc_raised_ramp",
                "ramp",
                "Raised-Floor Access Ramp (z=0.08m)",
                (19.5, 8.0, 0.04),
                (3.0, 2.2, 0.08),
                5,
                False,
            ),
        ]
    )
    envs["data_centre"] = EnvironmentFamily(
        env_id="data_centre",
        name="Hyperscale Data Centre White-Space",
        split="dev",
        size_m=(24.0, 16.0, 4.4),
        grid_resolution_m=0.5,
        equipment_id="ups_battery_cabinet",
        equipment_size_m=(2.4, 1.2, 2.2),
        start_pose=(2.5, 8.0, 0.0),
        goal_pose=(20.0, 8.0, 0.0),
        static_objects=dc_static,
        wall_a=BoxPrimitive(
            "wall_a",
            "partition_wall",
            "Hot-Aisle Containment Wall North",
            (12.0, 13.0, 1.9),
            (0.4, 5.5, 3.8),
            6,
            True,
        ),
        wall_b=BoxPrimitive(
            "wall_b",
            "partition_wall",
            "Security Partition South",
            (12.5, 2.75, 1.9),
            (0.4, 5.5, 3.8),
            7,
            True,
        ),
        hazard_obstacle=BoxPrimitive(
            "raised_curb_step",
            "ramp_curb",
            "Unramped 0.25m Raised-Floor Edge",
            (12.0, 2.75, 0.125),
            (0.5, 5.5, 0.25),
            9,
            True,
        ),
        unresolvable_obstacle=BoxPrimitive(
            "sealed_gallery_wall",
            "core",
            "Fire-Rated Gallery Wall",
            (12.5, 2.75, 1.9),
            (0.4, 5.5, 3.8),
            2,
            True,
        ),
        base_cameras=(
            CameraOffer(
                "cam_west_bay",
                "Loading bay",
                (-1.0, 8.0, 1.7),
                (4.0, 8.0, 0.2),
                calib_jitter_rad=0.002,
            ),
            CameraOffer(
                "cam_north_insp",
                "North gallery",
                (6.0, 13.0, 1.65),
                (13.5, 13.0, 1.2),
                calib_jitter_rad=0.002,
            ),
            CameraOffer(
                "cam_east_bay",
                "UPS room",
                (23.4, 8.0, 1.7),
                (18.5, 8.0, 0.2),
                calib_jitter_rad=0.002,
            ),
        ),
        candidate_cameras=(
            CameraOffer(
                "cand_useless_far",
                "Staging corner",
                (2.0, 14.0, 1.65),
                (1.0, 14.5, 1.0),
                acquisition_cost=0.8,
            ),
            CameraOffer(
                "cand_geom_wide",
                "Turning zone",
                (5.2, 8.0, 1.68),
                (9.5, 10.5, 1.1),
                acquisition_cost=1.0,
            ),
            CameraOffer(
                "cand_decision_opt",
                "South gallery inspection",
                (6.2, 3.0, 1.65),
                (13.0, 3.0, 1.1),
                acquisition_cost=1.2,
            ),
            CameraOffer(
                "cand_high_cost_east",
                "East south return",
                (17.5, 3.0, 1.65),
                (11.5, 3.0, 1.1),
                acquisition_cost=2.6,
            ),
        ),
        hazard_label="raised_platform_and_curb",
    )

    # 4. Industrial Manufacturing Plant (HELD-OUT) — 26m x 16m x 5.5m (low obstacle!)
    mfg_static = tuple(
        _perimeter(26.0, 16.0, 5.5, 5.5, 10.5)
        + [
            BoxPrimitive(
                "mfg_press_island",
                "core",
                "Stamping Press Pit Core",
                (13.0, 8.0, 2.5),
                (7.5, 5.0, 5.0),
                2,
                True,
            ),
            BoxPrimitive(
                "mfg_cnc_pad",
                "goal_marker",
                "CNC Anchor Pad",
                (22.0, 8.0, 0.03),
                (2.8, 1.6, 0.06),
                5,
                False,
            ),
        ]
    )
    envs["manufacturing_plant"] = EnvironmentFamily(
        env_id="manufacturing_plant",
        name="Industrial Manufacturing Plant",
        split="held_out",
        size_m=(26.0, 16.0, 5.5),
        grid_resolution_m=0.5,
        equipment_id="cnc_machining_center",
        equipment_size_m=(2.5, 1.3, 2.0),
        start_pose=(2.5, 8.0, 0.0),
        goal_pose=(22.0, 8.0, 0.0),
        static_objects=mfg_static,
        wall_a=BoxPrimitive(
            "wall_a",
            "partition_wall",
            "Weld-Cell Curtain Wall North",
            (13.0, 13.0, 1.8),
            (0.4, 5.5, 3.6),
            6,
            True,
        ),
        wall_b=BoxPrimitive(
            "wall_b",
            "partition_wall",
            "Tool-Crib Partition South",
            (13.5, 2.75, 1.8),
            (0.4, 5.5, 3.6),
            7,
            True,
        ),
        hazard_obstacle=BoxPrimitive(
            "low_conveyor_bed",
            "low_obstacle",
            "Low Floor-Bolted Conveyor Bed (0.22m)",
            (13.5, 2.75, 0.11),
            (0.8, 5.5, 0.22),
            9,
            True,
        ),
        unresolvable_obstacle=BoxPrimitive(
            "sealed_foundry_wall",
            "core",
            "Foundry Blast Wall",
            (13.5, 2.75, 1.8),
            (0.4, 5.5, 3.6),
            2,
            True,
        ),
        base_cameras=(
            CameraOffer(
                "cam_west_bay",
                "Gantry bay",
                (-1.0, 8.0, 1.7),
                (4.5, 8.0, 0.2),
                dropout_rate=0.05,
                noise_sigma_m=0.007,
            ),
            CameraOffer(
                "cam_north_insp",
                "North press aisle",
                (6.5, 13.0, 1.65),
                (14.5, 13.0, 1.1),
                dropout_rate=0.05,
                noise_sigma_m=0.007,
            ),
            CameraOffer(
                "cam_east_bay",
                "CNC cell",
                (25.4, 8.0, 1.7),
                (20.5, 8.0, 0.2),
                dropout_rate=0.05,
                noise_sigma_m=0.007,
            ),
        ),
        candidate_cameras=(
            CameraOffer(
                "cand_useless_far",
                "Scrap bin corner",
                (2.0, 14.2, 1.65),
                (1.0, 14.5, 1.0),
                acquisition_cost=0.8,
            ),
            CameraOffer(
                "cand_geom_wide",
                "Crane bay center",
                (6.0, 8.0, 1.68),
                (10.5, 10.5, 1.1),
                acquisition_cost=1.0,
            ),
            CameraOffer(
                "cand_decision_opt",
                "South assembly aisle",
                (7.0, 3.0, 1.65),
                (14.5, 3.0, 0.6),
                acquisition_cost=1.2,
            ),
            CameraOffer(
                "cand_high_cost_east",
                "East south bay",
                (19.0, 3.0, 1.65),
                (12.5, 3.0, 0.6),
                acquisition_cost=2.5,
            ),
        ),
        hazard_label="low_floor_obstacle",
    )

    # 5. Multistorey Construction Floor (HELD-OUT) — 20m x 15m x 3.6m (ambiguous wet-concrete zone!)
    ms_static = tuple(
        _perimeter(20.0, 15.0, 3.6, 5.25, 9.75)
        + [
            BoxPrimitive(
                "ms_elevator_core",
                "core",
                "Shear-Wall & Elevator Core",
                (10.0, 7.5, 1.8),
                (6.0, 4.5, 3.6),
                2,
                True,
            ),
            BoxPrimitive(
                "ms_curtain_pad",
                "goal_marker",
                "Perimeter Staging Pad",
                (17.0, 7.5, 0.03),
                (2.0, 1.2, 0.06),
                5,
                False,
            ),
        ]
    )
    envs["multistorey_floor"] = EnvironmentFamily(
        env_id="multistorey_floor",
        name="Multistorey Construction Floor (Level 14)",
        split="held_out",
        size_m=(20.0, 15.0, 3.6),
        grid_resolution_m=0.5,
        equipment_id="curtainwall_ahu_skid",
        equipment_size_m=(1.8, 1.0, 1.9),
        start_pose=(2.5, 7.5, 0.0),
        goal_pose=(17.0, 7.5, 0.0),
        static_objects=ms_static,
        wall_a=BoxPrimitive(
            "wall_a",
            "partition_wall",
            "Masonry Shaft Wall North",
            (10.0, 12.25, 1.7),
            (0.4, 5.0, 3.4),
            6,
            True,
        ),
        wall_b=BoxPrimitive(
            "wall_b",
            "partition_wall",
            "Drywall Corridor Wall South",
            (10.5, 2.75, 1.7),
            (0.4, 5.0, 3.4),
            7,
            True,
        ),
        hazard_obstacle=BoxPrimitive(
            "wet_concrete_pour",
            "ambiguous_surface",
            "Wet Concrete Pour / Shoring Zone",
            (10.5, 2.75, 0.04),
            (2.0, 5.0, 0.08),
            9,
            True,
        ),
        unresolvable_obstacle=BoxPrimitive(
            "sealed_shear_wall",
            "core",
            "Permanent Shear Wall",
            (10.5, 2.75, 1.7),
            (0.4, 5.0, 3.4),
            2,
            True,
        ),
        base_cameras=(
            CameraOffer(
                "cam_west_bay",
                "Exterior hoist bay",
                (-0.8, 7.5, 1.65),
                (4.0, 7.5, 0.2),
                light_scale=0.65,
                noise_sigma_m=0.008,
                dropout_rate=0.06,
            ),
            CameraOffer(
                "cam_north_insp",
                "North slab corridor",
                (5.0, 12.25, 1.65),
                (11.5, 12.25, 1.1),
                light_scale=0.65,
                noise_sigma_m=0.008,
                dropout_rate=0.06,
            ),
            CameraOffer(
                "cam_east_bay",
                "East perimeter bay",
                (19.4, 7.5, 1.65),
                (15.0, 7.5, 0.2),
                light_scale=0.65,
                noise_sigma_m=0.008,
                dropout_rate=0.06,
            ),
        ),
        candidate_cameras=(
            CameraOffer(
                "cand_useless_far",
                "Hoist corner",
                (2.0, 13.0, 1.65),
                (1.0, 13.5, 1.0),
                acquisition_cost=0.8,
            ),
            CameraOffer(
                "cand_geom_wide",
                "Slab center west",
                (4.5, 7.5, 1.65),
                (8.5, 10.5, 1.1),
                acquisition_cost=1.0,
            ),
            CameraOffer(
                "cand_decision_opt",
                "South slab corridor",
                (5.5, 2.75, 1.65),
                (11.5, 2.75, 0.4),
                acquisition_cost=1.2,
            ),
            CameraOffer(
                "cand_high_cost_east",
                "East south slab",
                (15.0, 2.75, 1.65),
                (9.5, 2.75, 0.4),
                acquisition_cost=2.3,
            ),
        ),
        hazard_label="ambiguous_support_surface",
    )

    return envs


def build_all_scenarios() -> tuple[ScenarioSpec, ...]:
    envs = build_environments()
    scenarios: list[ScenarioSpec] = []
    for env in envs.values():
        eid = env.env_id
        cands = tuple(c.camera_id for c in env.candidate_cameras)
        base_all = tuple(c.camera_id for c in env.base_cameras) + ("cand_decision_opt",)
        # 01 Feasible baseline
        scenarios.append(
            ScenarioSpec(
                scenario_id=f"{eid}__01_feasible_baseline",
                env_id=eid,
                split=env.split,
                category="feasible_delivery",
                title=f"{env.name}: Feasible Baseline",
                active_obstacle_ids=(),
                initial_camera_ids=base_all,
                candidate_camera_ids=(),
                activities=(
                    ActivitySpec(
                        "act_deliver",
                        f"Deliver {env.equipment_id}",
                        345600,
                        14400,
                        345600,
                        432000,
                        100,
                        None,
                    ),
                ),
                expected_reference_verdict="FEASIBLE_UNDER_MODEL",
                expected_schedule_repair_feasible=True,
                notes="Clear baseline delivery route.",
            )
        )
        # 02 Collective future obstruction
        scenarios.append(
            ScenarioSpec(
                scenario_id=f"{eid}__02_collective_blocking",
                env_id=eid,
                split=env.split,
                category="collective_future_obstruction",
                title=f"{env.name}: Collective Future Obstruction",
                active_obstacle_ids=("wall_a", "wall_b"),
                initial_camera_ids=base_all,
                candidate_camera_ids=(),
                activities=(
                    ActivitySpec(
                        "act_wall_a", "Install Wall A", 86400, 28800, 86400, 604800, 1, "wall_a"
                    ),
                    ActivitySpec(
                        "act_wall_b", "Install Wall B", 172800, 28800, 172800, 604800, 1, "wall_b"
                    ),
                    ActivitySpec(
                        "act_deliver",
                        f"Deliver {env.equipment_id}",
                        345600,
                        14400,
                        345600,
                        432000,
                        100,
                        None,
                    ),
                ),
                expected_reference_verdict="CERTIFIED_INFEASIBLE_UNDER_MODEL",
                expected_schedule_repair_feasible=True,
                notes=(
                    "Wall A and Wall B individually preserve one route but collectively "
                    "block delivery; repairable by deferring Wall B."
                ),
            )
        )
        # 03 Irreversible installation sequencing
        scenarios.append(
            ScenarioSpec(
                scenario_id=f"{eid}__03_irreversible_sequencing",
                env_id=eid,
                split=env.split,
                category="irreversible_sequencing",
                title=f"{env.name}: Irreversible Sequencing Constraint",
                active_obstacle_ids=("wall_a", "wall_b"),
                initial_camera_ids=base_all,
                candidate_camera_ids=(),
                activities=(
                    ActivitySpec(
                        "act_wall_a",
                        "Install Irreversible Wall A",
                        86400,
                        28800,
                        86400,
                        172800,
                        50,
                        "wall_a",
                        irreversible=True,
                    ),
                    ActivitySpec(
                        "act_wall_b",
                        "Install Irreversible Wall B",
                        172800,
                        28800,
                        172800,
                        259200,
                        50,
                        "wall_b",
                        irreversible=True,
                    ),
                    ActivitySpec(
                        "act_deliver",
                        f"Deliver {env.equipment_id}",
                        345600,
                        14400,
                        345600,
                        432000,
                        100,
                        None,
                    ),
                ),
                expected_reference_verdict="CERTIFIED_INFEASIBLE_UNDER_MODEL",
                expected_schedule_repair_feasible=False,
                notes=(
                    "Both irreversible walls have latest_finish_s before delivery window; "
                    "no repair exists without deadline relaxation."
                ),
            )
        )
        # 04 Environment-specific hazard
        scenarios.append(
            ScenarioSpec(
                scenario_id=f"{eid}__04_{env.hazard_label}",
                env_id=eid,
                split=env.split,
                category=env.hazard_label,
                title=f"{env.name}: {env.hazard_label.replace('_', ' ').title()}",
                active_obstacle_ids=("wall_a", env.hazard_obstacle.object_id)
                if env.hazard_obstacle.object_id != "low_chilled_header"
                else (env.hazard_obstacle.object_id,),
                initial_camera_ids=base_all,
                candidate_camera_ids=(),
                activities=(
                    ActivitySpec(
                        "act_deliver",
                        f"Deliver {env.equipment_id}",
                        345600,
                        14400,
                        345600,
                        432000,
                        100,
                        None,
                    ),
                ),
                expected_reference_verdict=(
                    "FEASIBLE_UNDER_MODEL"
                    if env.hazard_obstacle.object_id == "low_chilled_header"
                    else "CERTIFIED_INFEASIBLE_UNDER_MODEL"
                ),
                expected_schedule_repair_feasible=None,
                notes=f"Tests {env.hazard_label} under 3D registered depth & planar model scope.",
            )
        )
        # 05 Partial observability with 4 competing candidate cameras (resolvable)
        scenarios.append(
            ScenarioSpec(
                scenario_id=f"{eid}__05_partial_obs_resolvable",
                env_id=eid,
                split=env.split,
                category="partial_observability_resolvable",
                title=f"{env.name}: Partial Observability (4 Competing Views)",
                active_obstacle_ids=("wall_a", "wall_b"),
                initial_camera_ids=tuple(c.camera_id for c in env.base_cameras),
                candidate_camera_ids=cands,
                activities=(
                    ActivitySpec(
                        "act_deliver",
                        f"Deliver {env.equipment_id}",
                        345600,
                        14400,
                        345600,
                        432000,
                        100,
                        None,
                    ),
                ),
                expected_reference_verdict="UNKNOWN",
                expected_schedule_repair_feasible=None,
                notes=(
                    "South corridor occluded initially; cand_decision_opt exposes blocking wall."
                ),
            )
        )
        # 06 Unresolvable under offered sensing
        scenarios.append(
            ScenarioSpec(
                scenario_id=f"{eid}__06_unresolvable_sensing",
                env_id=eid,
                split=env.split,
                category="unresolvable_under_sensing",
                title=f"{env.name}: Unresolvable Under Offered Sensing",
                active_obstacle_ids=("wall_a", env.unresolvable_obstacle.object_id),
                initial_camera_ids=("cam_west_bay",),
                candidate_camera_ids=("cand_useless_far", "cand_geom_wide"),
                activities=(
                    ActivitySpec(
                        "act_deliver",
                        f"Deliver {env.equipment_id}",
                        345600,
                        14400,
                        345600,
                        432000,
                        100,
                        None,
                    ),
                ),
                expected_reference_verdict="UNKNOWN",
                expected_schedule_repair_feasible=None,
                notes=("Even acquiring all offered candidate cameras leaves east/south UNKNOWN."),
            )
        )
    return tuple(scenarios)


def export_frozen_benchmark() -> dict[str, Any]:
    envs = build_environments()
    scenarios = build_all_scenarios()
    return {
        "benchmark_id": "PreserveBench-Industrial-v1",
        "frozen_notice": (
            "Frozen prior to evaluation. Do not tune held-out cameras, layouts, or thresholds."
        ),
        "environments": {k: asdict(v) for k, v in envs.items()},
        "scenarios": [asdict(s) for s in scenarios],
    }
