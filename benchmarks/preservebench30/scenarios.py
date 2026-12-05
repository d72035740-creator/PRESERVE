"""Deterministic generator of 30 parameterized construction scenarios (PreserveBench-30)."""

from dataclasses import dataclass
from math import pi

from preserve.optimization import Resource, Settings, TemporaryOpening
from preserve.schemas import (
    ConstructionActivity,
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    MetricGrid,
    MetricPoint,
    MitigationOption,
    OccupancyState,
    Polygon2D,
    PoseSE2,
    ReachabilityVerdict,
    Schedule,
    ScheduledActivity,
    SpatialWorldState,
    UncertaintyReport,
    WorldObstacle,
)

FRAME_ID = "site"

CATEGORIES = (
    "narrow_corridor_rotation",
    "collective_blocking",
    "unknown_occluded",
    "swept_collision",
    "schedule_repair",
)


@dataclass(frozen=True)
class BenchmarkScenario:
    """One parameterized evaluation scenario in PreserveBench-30."""

    scenario_id: str
    category: str
    description: str
    world: SpatialWorldState
    operation: EquipmentOperation
    expected_verdict: ReachabilityVerdict
    schedule: Schedule | None = None
    mitigations: tuple[MitigationOption, ...] = ()
    settings: Settings | None = None
    max_order: int = 2
    expected_cut_sets: tuple[tuple[str, ...], ...] = ()
    expected_repair_valid: bool | None = None
    targeted_baselines: tuple[str, ...] = ()


def rect(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    """Create an axis-aligned rectangular Polygon2D."""
    return Polygon2D(
        exterior=(
            MetricPoint(x_m=x0, y_m=y0),
            MetricPoint(x_m=x1, y_m=y0),
            MetricPoint(x_m=x1, y_m=y1),
            MetricPoint(x_m=x0, y_m=y1),
        )
    )


def _make_grid(
    width_m: float,
    height_m: float,
    resolution_m: float = 0.5,
    unknown_rects: tuple[tuple[float, float, float, float], ...] = (),
) -> MetricGrid:
    w_cells = round(width_m / resolution_m)
    h_cells = round(height_m / resolution_m)
    rows: list[tuple[OccupancyState, ...]] = []
    for r in range(h_cells):
        cy = (r + 0.5) * resolution_m
        row: list[OccupancyState] = []
        for c in range(w_cells):
            cx = (c + 0.5) * resolution_m
            is_unk = any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in unknown_rects)
            row.append(OccupancyState.UNKNOWN if is_unk else OccupancyState.FREE)
        rows.append(tuple(row))
    return MetricGrid(
        frame_id=FRAME_ID,
        origin=MetricPoint(x_m=0.0, y_m=0.0),
        resolution_m=resolution_m,
        width_cells=w_cells,
        height_cells=h_cells,
        cells=tuple(rows),
    )


def _make_world(
    world_id: str,
    width_m: float,
    height_m: float,
    obstacles: tuple[tuple[str, float, float, float, float], ...],
    *,
    resolution_m: float = 0.5,
    unknown_rects: tuple[tuple[float, float, float, float], ...] = (),
    description: str = "Synthetic PreserveBench-30 site layout",
) -> SpatialWorldState:
    return SpatialWorldState(
        world_id=world_id,
        version=1,
        occupancy=_make_grid(width_m, height_m, resolution_m, unknown_rects),
        obstacles=tuple(
            WorldObstacle(obstacle_id=obs_id, footprint=rect(x0, y0, x1, y1))
            for obs_id, x0, y0, x1, y1 in obstacles
        ),
        evidence=(
            EvidenceReference(
                evidence_id=f"ev-{world_id}",
                source_uri=f"urn:preserve:bench30:{world_id}",
                description=description,
            ),
        ),
        uncertainty=UncertaintyReport(assumptions=("Planar synthetic benchmark geometry.",)),
    )


def _make_operation(
    op_id: str,
    length_m: float,
    width_m: float,
    start: tuple[float, float, float],
    goal: tuple[float, float, float],
    *,
    activity_id: str = "delivery",
) -> EquipmentOperation:
    return EquipmentOperation(
        operation_id=op_id,
        activity_id=activity_id,
        equipment=EquipmentSpec(
            equipment_id=f"equip-{op_id}",
            footprint=rect(-length_m / 2, -width_m / 2, length_m / 2, width_m / 2),
        ),
        frame_id=FRAME_ID,
        start=PoseSE2(position=MetricPoint(x_m=start[0], y_m=start[1]), yaw_rad=start[2]),
        goal=PoseSE2(position=MetricPoint(x_m=goal[0], y_m=goal[1]), yaw_rad=goal[2]),
    )


def _corridor_scenarios() -> list[BenchmarkScenario]:
    """6 scenarios: narrow corridor & doorway rotation cases."""
    specs = [
        # (id, desc, doorway_gap_m, equip_len, equip_w, start_yaw, goal_yaw, expected, targeted)
        (
            "corridor-01",
            "Wide equipment must rotate in-place at goal after passing doorway",
            1.4,
            1.2,
            0.5,
            0.0,
            pi / 2,
            ReachabilityVerdict.FEASIBLE_UNDER_MODEL,
            ("no_rotation",),
        ),
        (
            "corridor-02",
            "Elongated switchgear starts sideways and must rotate to pass narrow doorway",
            1.0,
            1.6,
            0.5,
            pi / 2,
            0.0,
            ReachabilityVerdict.FEASIBLE_UNDER_MODEL,
            ("no_rotation",),
        ),
        (
            "corridor-03",
            "Corridor doorway narrower than equipment width (0.7m gap vs 0.9m width)",
            0.7,
            1.4,
            0.9,
            0.0,
            0.0,
            ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
            ("point_proxy",),
        ),
        (
            "corridor-04",
            "Doorway 1.1m with 1.5m x 0.45m cart: passable lengthwise with 90-deg turn at goal",
            1.1,
            1.5,
            0.45,
            0.0,
            pi / 2,
            ReachabilityVerdict.FEASIBLE_UNDER_MODEL,
            ("no_rotation",),
        ),
        (
            "corridor-05",
            "Tight 0.8m doorway with 1.2m x 0.95m transformer: both axes exceed gap",
            0.8,
            1.2,
            0.95,
            0.0,
            0.0,
            ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
            ("point_proxy",),
        ),
        (
            "corridor-06",
            "180-deg reversal through 1.3m portal for asymmetric-clearance turn",
            1.3,
            1.4,
            0.5,
            pi / 2,
            -pi / 2,
            ReachabilityVerdict.FEASIBLE_UNDER_MODEL,
            ("no_rotation",),
        ),
    ]
    scenarios: list[BenchmarkScenario] = []
    for sid, desc, gap, elen, ew, syaw, gyaw, expected, targeted in specs:
        y_mid = 3.0
        half_gap = gap / 2.0
        obstacles = (
            ("wall-top", 4.0, y_mid + half_gap, 4.6, 6.0),
            ("wall-bot", 4.0, 0.0, 4.6, y_mid - half_gap),
        )
        world = _make_world(sid, 9.0, 6.0, obstacles, resolution_m=0.5, description=desc)
        op = _make_operation(f"op-{sid}", elen, ew, (1.5, y_mid, syaw), (7.0, y_mid, gyaw))
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category="narrow_corridor_rotation",
                description=desc,
                world=world,
                operation=op,
                expected_verdict=expected,
                targeted_baselines=targeted,
            )
        )
    return scenarios


def _collective_blocking_scenarios() -> list[BenchmarkScenario]:
    """6 scenarios: order-2 (3x) and order-3 (3x) collective blocking cut-sets."""
    scenarios: list[BenchmarkScenario] = []

    # 3 Order-2 scenarios (two parallel corridors)
    order2_params = [
        ("collective-01", "Two-corridor staggered wall blocking (order-2)", 0.8, 0.6, 1.5),
        ("collective-02", "Two-corridor wide-body scaffold blocking (order-2)", 1.0, 0.7, 1.4),
        ("collective-03", "Two-corridor asymmetric staging blocking (order-2)", 0.9, 0.5, 1.6),
    ]
    for idx, (sid, desc, elen, ew, wall_h) in enumerate(order2_params):
        world = _make_world(
            sid,
            8.0,
            6.0,
            (("divider", 3.0, wall_h, 5.0, 6.0 - wall_h),),
            resolution_m=0.5,
            description=desc,
        )
        a_act = ScheduledActivity(
            activity=ConstructionActivity(
                activity_id="blocker-A",
                name="Install Upper Wall",
                duration_s=10,
                completion_effects=(
                    GeometryTransformation(
                        effect=GeometryEffect.ADD,
                        frame_id=FRAME_ID,
                        obstacle_id="block-A",
                        footprint=rect(3.0, 6.0 - wall_h, 3.6, 6.0),
                    ),
                ),
            ),
            start_s=0,
        )
        b_act = ScheduledActivity(
            activity=ConstructionActivity(
                activity_id="blocker-B",
                name="Install Lower Wall",
                duration_s=10,
                completion_effects=(
                    GeometryTransformation(
                        effect=GeometryEffect.ADD,
                        frame_id=FRAME_ID,
                        obstacle_id="block-B",
                        footprint=rect(4.4, 0.0, 5.0, wall_h),
                    ),
                ),
            ),
            start_s=10 + idx,
        )
        delivery = ScheduledActivity(
            activity=ConstructionActivity(
                activity_id="delivery",
                name="Deliver Equipment",
                duration_s=5,
            ),
            start_s=25,
        )
        schedule = Schedule(schedule_id=f"sched-{sid}", activities=(a_act, b_act, delivery))
        op = _make_operation(f"op-{sid}", elen, ew, (1.0, 3.0, 0.0), (7.0, 3.0, 0.0))
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category="collective_blocking",
                description=desc,
                world=world,
                operation=op,
                expected_verdict=ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
                schedule=schedule,
                max_order=2,
                expected_cut_sets=(("blocker-A", "blocker-B"),),
                targeted_baselines=("single_activity_blocking",),
            )
        )

    # 3 Order-3 scenarios (three parallel corridors: top, middle, bottom)
    order3_params = [
        ("collective-04", "Three-corridor partition blocking (order-3)", 0.6, 0.5),
        ("collective-05", "Three-corridor MEP rack blocking (order-3)", 0.7, 0.5),
        ("collective-06", "Three-corridor switchgear bay blocking (order-3)", 0.8, 0.45),
    ]
    for sid, desc, elen, ew in order3_params:
        # 9m x 9m site with 2 horizontal dividers creating 3 corridors:
        # bottom: y in [0, 2.0], mid: y in [3.5, 5.5], top: y in [7.0, 9.0]
        world = _make_world(
            sid,
            9.0,
            9.0,
            (
                ("div-lower", 3.5, 2.0, 5.5, 3.5),
                ("div-upper", 3.5, 5.5, 5.5, 7.0),
            ),
            resolution_m=0.5,
            description=desc,
        )
        acts = (
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="blocker-A",
                    name="Block Top Corridor",
                    duration_s=5,
                    completion_effects=(
                        GeometryTransformation(
                            effect=GeometryEffect.ADD,
                            frame_id=FRAME_ID,
                            obstacle_id="block-A",
                            footprint=rect(4.0, 7.0, 5.0, 9.0),
                        ),
                    ),
                ),
                start_s=0,
            ),
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="blocker-B",
                    name="Block Middle Corridor",
                    duration_s=5,
                    completion_effects=(
                        GeometryTransformation(
                            effect=GeometryEffect.ADD,
                            frame_id=FRAME_ID,
                            obstacle_id="block-B",
                            footprint=rect(4.0, 3.5, 5.0, 5.5),
                        ),
                    ),
                ),
                start_s=5,
            ),
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="blocker-C",
                    name="Block Bottom Corridor",
                    duration_s=5,
                    completion_effects=(
                        GeometryTransformation(
                            effect=GeometryEffect.ADD,
                            frame_id=FRAME_ID,
                            obstacle_id="block-C",
                            footprint=rect(4.0, 0.0, 5.0, 2.0),
                        ),
                    ),
                ),
                start_s=10,
            ),
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="delivery",
                    name="Deliver Equipment",
                    duration_s=5,
                ),
                start_s=20,
            ),
        )
        schedule = Schedule(schedule_id=f"sched-{sid}", activities=acts)
        op = _make_operation(f"op-{sid}", elen, ew, (1.5, 4.5, 0.0), (7.5, 4.5, 0.0))
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category="collective_blocking",
                description=desc,
                world=world,
                operation=op,
                expected_verdict=ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
                schedule=schedule,
                max_order=3,
                expected_cut_sets=(("blocker-A", "blocker-B", "blocker-C"),),
                targeted_baselines=("single_activity_blocking",),
            )
        )
    return scenarios


def _unknown_occluded_scenarios() -> list[BenchmarkScenario]:
    """6 scenarios: unknown-region / occluded-goal cases (Invariant 3)."""
    specs = [
        (
            "unknown-01",
            "Goal inside occluded unknown pocket behind column",
            ((5.5, 1.5, 8.0, 4.5),),
            (("pillar", 4.5, 2.0, 5.2, 4.0),),
            (1.5, 3.0, 0.0),
            (6.8, 3.0, 0.0),
        ),
        (
            "unknown-02",
            "Full-height unknown curtain separating start and goal bays",
            ((3.5, 0.0, 5.5, 6.0),),
            (),
            (1.5, 3.0, 0.0),
            (7.0, 3.0, 0.0),
        ),
        (
            "unknown-03",
            "Upper corridor free-observed? No, upper blocked and lower corridor unknown",
            ((3.5, 0.0, 5.5, 2.5),),
            (("upper-wall", 3.5, 2.5, 5.5, 6.0),),
            (1.5, 1.5, 0.0),
            (7.0, 1.5, 0.0),
        ),
        (
            "unknown-04",
            "Occluded corner bay where goal pose overlaps unknown cells",
            ((6.0, 3.5, 8.5, 6.0),),
            (("screen", 5.2, 3.5, 5.8, 6.0),),
            (1.5, 2.0, 0.0),
            (7.2, 4.8, 0.0),
        ),
        (
            "unknown-05",
            "Narrow doorway leads into unobserved staging zone",
            ((5.0, 0.0, 8.5, 6.0),),
            (("door-top", 4.0, 4.0, 4.5, 6.0), ("door-bot", 4.0, 0.0, 4.5, 2.0)),
            (1.5, 3.0, 0.0),
            (7.0, 3.0, 0.0),
        ),
        (
            "unknown-06",
            "Start bay observed, mid-corridor unknown band, goal bay observed",
            ((3.0, 1.5, 5.0, 4.5),),
            (("top-block", 3.0, 4.5, 5.0, 6.0), ("bot-block", 3.0, 0.0, 5.0, 1.5)),
            (1.5, 3.0, 0.0),
            (7.0, 3.0, 0.0),
        ),
    ]
    scenarios: list[BenchmarkScenario] = []
    for sid, desc, unk_rects, obstacles, start, goal in specs:
        world = _make_world(
            sid,
            8.5,
            6.0,
            obstacles,
            resolution_m=0.5,
            unknown_rects=unk_rects,
            description=desc,
        )
        op = _make_operation(f"op-{sid}", 0.8, 0.5, start, goal)
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category="unknown_occluded",
                description=desc,
                world=world,
                operation=op,
                expected_verdict=ReachabilityVerdict.UNKNOWN,
                targeted_baselines=("unknown_as_free",),
            )
        )
    return scenarios


def _swept_collision_scenarios() -> list[BenchmarkScenario]:
    """6 scenarios: intermediate-pose swept-collision cases (Invariant 2)."""
    scenarios: list[BenchmarkScenario] = []

    # Case 1-3: Endpoints are clear, but a mid-corridor obstacle/baffle blocks straight-line
    # motion, and tight gaps make full-body swept motion infeasible (point_proxy falsely passes!).
    swept_infeasible = [
        (
            "swept-01",
            "Endpoint poses clear; mid-corridor baffle leaves 0.4m gap (< 0.8m body width)",
            1.2,
            0.8,
            (("baffle-top", 4.0, 3.2, 4.6, 6.0), ("baffle-bot", 4.0, 0.0, 4.6, 2.8)),
            (1.5, 3.0, 0.0),
            (7.0, 3.0, 0.0),
            ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
            ("point_proxy",),
        ),
        (
            "swept-02",
            "Endpoint poses clear; 1.2m L-bend corridor blocks 2.4m x 1.0m skid turn",
            2.4,
            1.0,
            (
                ("left-wall", 0.0, 0.0, 1.0, 6.0),
                ("inner-corner", 2.2, 0.0, 8.5, 3.2),
                ("outer-wall", 0.0, 4.4, 8.5, 6.0),
            ),
            (1.6, 1.5, pi / 2),
            (4.5, 3.8, 0.0),
            ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
            ("point_proxy",),
        ),
        (
            "swept-03",
            "Endpoint poses clear; twin pillars create 0.5m gap blocking 0.9m-wide cart",
            1.1,
            0.9,
            (("pillar-n", 4.0, 3.25, 4.6, 6.0), ("pillar-s", 4.0, 0.0, 4.6, 2.75)),
            (1.5, 3.0, 0.0),
            (7.0, 3.0, 0.0),
            ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
            ("point_proxy",),
        ),
    ]
    for sid, desc, elen, ew, obs, start, goal, expected, targeted in swept_infeasible:
        world = _make_world(sid, 8.5, 6.0, obs, resolution_m=0.5, description=desc)
        op = _make_operation(f"op-{sid}", elen, ew, start, goal)
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category="swept_collision",
                description=desc,
                world=world,
                operation=op,
                expected_verdict=expected,
                targeted_baselines=targeted,
            )
        )

    # Case 4-6: Endpoints are clear, direct line collides with central column/baffle,
    # feasible detour/rotation exists and must pass SweptMotionVerifier!
    swept_feasible = [
        (
            "swept-04",
            "Endpoints clear; central column blocks direct path, wide detour is swept-feasible",
            1.2,
            0.6,
            (("center-col", 3.8, 2.2, 4.8, 3.8),),
            (1.5, 3.0, 0.0),
            (7.0, 3.0, 0.0),
            ReachabilityVerdict.FEASIBLE_UNDER_MODEL,
            (),
        ),
        (
            "swept-05",
            "Endpoints clear; chicane requires yaw rotation to avoid swept corner collision",
            1.6,
            0.5,
            (("chicane-1", 3.0, 0.0, 3.6, 2.8), ("chicane-2", 5.2, 3.2, 5.8, 6.0)),
            (1.5, 1.5, pi / 2),
            (7.0, 4.5, pi / 2),
            ReachabilityVerdict.FEASIBLE_UNDER_MODEL,
            ("no_rotation",),
        ),
        (
            "swept-06",
            "Endpoints clear; S-bend corridor requires continuous SE(2) sweep around piers",
            1.4,
            0.5,
            (("pier-1", 2.8, 2.2, 3.4, 6.0), ("pier-2", 5.2, 0.0, 5.8, 3.8)),
            (1.4, 1.2, 0.0),
            (7.2, 4.8, pi / 2),
            ReachabilityVerdict.FEASIBLE_UNDER_MODEL,
            ("no_rotation",),
        ),
    ]
    for sid, desc, elen, ew, obs, start, goal, expected, targeted in swept_feasible:
        world = _make_world(sid, 8.5, 6.0, obs, resolution_m=0.5, description=desc)
        op = _make_operation(f"op-{sid}", elen, ew, start, goal)
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category="swept_collision",
                description=desc,
                world=world,
                operation=op,
                expected_verdict=expected,
                targeted_baselines=targeted,
            )
        )
    return scenarios


def _schedule_repair_scenarios() -> list[BenchmarkScenario]:
    """6 scenarios: schedule repair with deferrals, mitigations, and time windows (Invariant 6)."""
    scenarios: list[BenchmarkScenario] = []

    # 1 & 2: Deferral repair within resource/window constraints
    for sid, desc, horizon, delivery_window in (
        (
            "repair-01",
            "Defer blocker-B after delivery to preserve corridor access",
            40,
            None,
        ),
        (
            "repair-02",
            "Defer blocker-B with constrained equipment delivery window [15, 30]",
            45,
            ((15, 30),),
        ),
    ):
        world = _make_world(
            sid,
            8.0,
            6.0,
            (("divider", 3.0, 1.5, 5.0, 4.5),),
            resolution_m=0.5,
            description=desc,
        )
        acts = (
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="wall-A",
                    name="Install Wall A",
                    duration_s=10,
                    completion_effects=(
                        GeometryTransformation(
                            effect=GeometryEffect.ADD,
                            frame_id=FRAME_ID,
                            obstacle_id="wall-A",
                            footprint=rect(3.0, 4.5, 3.5, 6.0),
                        ),
                    ),
                ),
                start_s=0,
            ),
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="wall-B",
                    name="Install Wall B",
                    duration_s=10,
                    completion_effects=(
                        GeometryTransformation(
                            effect=GeometryEffect.ADD,
                            frame_id=FRAME_ID,
                            obstacle_id="wall-B",
                            footprint=rect(4.5, 0.0, 5.0, 1.5),
                        ),
                    ),
                ),
                start_s=10,
            ),
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="delivery",
                    name="Deliver Switchgear",
                    duration_s=5,
                ),
                start_s=20,
            ),
        )
        schedule = Schedule(schedule_id=f"sched-{sid}", activities=acts)
        op = _make_operation(f"op-{sid}", 0.8, 0.6, (1.0, 3.0, 0.0), (7.0, 3.0, 0.0))
        eq_win = {op.operation_id: delivery_window} if delivery_window else {}
        settings = Settings(
            horizon_s=horizon,
            fixed_activity_ids=("wall-A", "delivery"),
            equipment_windows=eq_win,
            resources=(
                Resource(
                    capacity=1,
                    demands={"wall-A": 1, "wall-B": 1, "delivery": 1},
                ),
            ),
        )
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category="schedule_repair",
                description=desc,
                world=world,
                operation=op,
                expected_verdict=ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
                schedule=schedule,
                settings=settings,
                max_order=2,
                expected_cut_sets=(("wall-A", "wall-B"),),
                expected_repair_valid=True,
                targeted_baselines=("scheduling_only",),
            )
        )

    # 3 & 4: MitigationOption (temporary opening & restoration) when wall-B cannot be deferred
    for sid, desc, restore_deadline in (
        (
            "repair-03",
            "Fixed walls require temporary-opening mitigation and restoration",
            35,
        ),
        (
            "repair-04",
            "Tight restoration deadline with temporary-opening mitigation",
            30,
        ),
    ):
        world = _make_world(
            sid,
            8.0,
            6.0,
            (("divider", 3.0, 1.5, 5.0, 4.5),),
            resolution_m=0.5,
            description=desc,
        )
        wall_b_effect = GeometryTransformation(
            effect=GeometryEffect.ADD,
            frame_id=FRAME_ID,
            obstacle_id="wall-B",
            footprint=rect(4.5, 0.0, 5.0, 1.5),
        )
        acts = (
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="wall-A",
                    name="Install Wall A",
                    duration_s=5,
                    completion_effects=(
                        GeometryTransformation(
                            effect=GeometryEffect.ADD,
                            frame_id=FRAME_ID,
                            obstacle_id="wall-A",
                            footprint=rect(3.0, 4.5, 3.5, 6.0),
                        ),
                    ),
                ),
                start_s=0,
            ),
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="wall-B",
                    name="Install Wall B",
                    duration_s=5,
                    completion_effects=(wall_b_effect,),
                ),
                start_s=5,
            ),
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="delivery",
                    name="Deliver Switchgear",
                    duration_s=5,
                ),
                start_s=20,
            ),
        )
        mitigations = (
            MitigationOption(
                mitigation_id="open-wall-B",
                description="Create temporary opening in Wall B for delivery",
                addresses_activity_ids=("wall-B",),
                activity=ConstructionActivity(
                    activity_id="act-open-wall-B",
                    name="Open Wall B",
                    duration_s=3,
                    predecessor_ids=("wall-B",),
                    latest_finish_s=18,
                    completion_effects=(
                        GeometryTransformation(
                            effect=GeometryEffect.REMOVE,
                            frame_id=FRAME_ID,
                            obstacle_id="wall-B",
                        ),
                    ),
                ),
            ),
            MitigationOption(
                mitigation_id="restore-wall-B",
                description="Restore Wall B after delivery",
                addresses_activity_ids=("wall-B",),
                activity=ConstructionActivity(
                    activity_id="act-restore-wall-B",
                    name="Restore Wall B",
                    duration_s=3,
                    predecessor_ids=("act-open-wall-B",),
                    latest_finish_s=restore_deadline,
                    completion_effects=(wall_b_effect,),
                ),
            ),
        )
        schedule = Schedule(schedule_id=f"sched-{sid}", activities=acts)
        op = _make_operation(f"op-{sid}", 0.8, 0.6, (1.0, 3.0, 0.0), (7.0, 3.0, 0.0))
        settings = Settings(
            horizon_s=40,
            fixed_activity_ids=("wall-A", "wall-B", "delivery"),
            mitigation_costs={"open-wall-B": 2, "restore-wall-B": 0},
            mitigation_dependencies={"open-wall-B": ("restore-wall-B",)},
            temporary_openings=(
                TemporaryOpening(
                    opening_mitigation_id="open-wall-B",
                    restoration_mitigation_id="restore-wall-B",
                    obstacle_id="wall-B",
                    operation_ids=(op.operation_id,),
                ),
            ),
        )
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category="schedule_repair",
                description=desc,
                world=world,
                operation=op,
                expected_verdict=ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
                schedule=schedule,
                mitigations=mitigations,
                settings=settings,
                max_order=2,
                expected_cut_sets=(("wall-A", "wall-B"),),
                expected_repair_valid=True,
                targeted_baselines=("scheduling_only",),
            )
        )

    # 5 & 6: Time-window / corridor-blocking repair (deferring staging after delivery)
    for sid, desc, deliv_start, eq_win_range in [
        (
            "repair-05",
            "Defer corridor staging past delivery window [15, 30]",
            15,
            ((15, 30),),
        ),
        (
            "repair-06",
            "Order-1 staging conflict repaired by deferring staging after delivery",
            12,
            ((12, 25),),
        ),
    ]:
        world = _make_world(
            sid,
            8.0,
            6.0,
            (("side-pillar", 3.5, 4.0, 4.5, 6.0),),
            resolution_m=0.5,
            description=desc,
        )
        acts = (
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="stage-pallet",
                    name="Stage Pallet in Corridor",
                    duration_s=10,
                    earliest_start_s=0,
                    latest_finish_s=45,
                    completion_effects=(
                        GeometryTransformation(
                            effect=GeometryEffect.ADD,
                            frame_id=FRAME_ID,
                            obstacle_id="staged-pallet",
                            footprint=rect(3.5, 0.0, 4.5, 4.0),
                        ),
                    ),
                ),
                start_s=0,
            ),
            ScheduledActivity(
                activity=ConstructionActivity(
                    activity_id="delivery",
                    name="Deliver Equipment",
                    duration_s=5,
                    earliest_start_s=deliv_start,
                    latest_finish_s=45,
                ),
                start_s=deliv_start,
            ),
        )
        schedule = Schedule(schedule_id=f"sched-{sid}", activities=acts)
        op = _make_operation(f"op-{sid}", 0.8, 0.5, (1.5, 3.0, 0.0), (7.0, 3.0, 0.0))
        settings = Settings(
            horizon_s=45,
            fixed_activity_ids=("delivery",),
            equipment_windows={op.operation_id: eq_win_range},
            resources=(
                Resource(
                    capacity=1,
                    demands={"stage-pallet": 1, "delivery": 1},
                ),
            ),
        )
        scenarios.append(
            BenchmarkScenario(
                scenario_id=sid,
                category="schedule_repair",
                description=desc,
                world=world,
                operation=op,
                expected_verdict=ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
                schedule=schedule,
                settings=settings,
                max_order=1,
                expected_cut_sets=(("stage-pallet",),),
                expected_repair_valid=True,
                targeted_baselines=("scheduling_only",),
            )
        )

    return scenarios


def build_scenarios() -> tuple[BenchmarkScenario, ...]:
    """Return the deterministic 30-scenario PreserveBench-30 suite."""
    scenarios = (
        *_corridor_scenarios(),
        *_collective_blocking_scenarios(),
        *_unknown_occluded_scenarios(),
        *_swept_collision_scenarios(),
        *_schedule_repair_scenarios(),
    )
    if len(scenarios) != 30:
        raise RuntimeError(f"Expected 30 scenarios, built {len(scenarios)}")
    return scenarios
