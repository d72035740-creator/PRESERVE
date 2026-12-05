"""Higher-order (orders 1..4) physical dependency discovery regression tests."""

import pytest

from preserve.schemas import (
    ConstructionActivity,
    EquipmentOperation,
    EquipmentSpec,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    MetricGrid,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    PoseSE2,
    Schedule,
    ScheduledActivity,
    SpatialWorldState,
    UncertaintyReport,
)
from preserve.temporal import BlockingSetDiscovery

EVIDENCE = EvidenceReference(
    evidence_id="higher-order-test",
    source_uri="urn:test:higher-order",
    description="Synthetic multi-corridor order 1..4 blocking fixture.",
)


def _box(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        exterior=(
            MetricPoint(x_m=x0, y_m=y0),
            MetricPoint(x_m=x1, y_m=y0),
            MetricPoint(x_m=x1, y_m=y1),
            MetricPoint(x_m=x0, y_m=y1),
        )
    )


def _make_n_corridor_world(n_corridors: int) -> tuple[SpatialWorldState, list[tuple[float, float]]]:
    """Build a world with n_corridors horizontal lanes separated by walls."""
    height = 2 * n_corridors
    cells = []
    lane_ys: list[float] = []
    for lane in range(n_corridors):
        y_free = 2 * lane + 0.5
        lane_ys.append(y_free)
    for r in range(height):
        row = []
        for c in range(6):
            # Odd rows have dividers at middle columns so lanes are independent.
            if r % 2 == 1 and c in (2, 3):
                row.append(OccupancyState.OCCUPIED)
            else:
                row.append(OccupancyState.FREE)
        cells.append(tuple(row))
    grid = MetricGrid(
        frame_id="site",
        origin=MetricPoint(x_m=0.0, y_m=0.0),
        resolution_m=1.0,
        width_cells=6,
        height_cells=height,
        cells=tuple(cells),
    )
    world = SpatialWorldState(
        world_id=f"corridors-{n_corridors}",
        version=1,
        occupancy=grid,
        obstacles=(),
        evidence=(EVIDENCE,),
        uncertainty=UncertaintyReport(assumptions=("Synthetic grid.",), evidence=(EVIDENCE,)),
    )
    return world, [(0.5, y) for y in lane_ys]


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_minimal_blocking_cut_set_orders_1_to_4(order: int) -> None:
    """Discover exact order-k minimal blocking cut-set with all proper-subset witnesses."""
    world, _ = _make_n_corridor_world(order)
    activities = []
    scheduled = []
    for idx in range(order):
        y0 = float(2 * idx)
        act = ConstructionActivity(
            activity_id=f"wall-{idx + 1}",
            name=f"Wall {idx + 1}",
            duration_s=2,
            earliest_start_s=0,
            latest_finish_s=20,
            completion_effects=(
                GeometryTransformation(
                    effect=GeometryEffect.ADD,
                    frame_id="site",
                    obstacle_id=f"obs-wall-{idx + 1}",
                    footprint=_box(2.0, y0, 4.0, y0 + 1.0),
                ),
            ),
        )
        activities.append(act)
        scheduled.append(ScheduledActivity(activity=act, start_s=0))

    delivery = ConstructionActivity(
        activity_id="delivery",
        name="Delivery",
        duration_s=2,
        earliest_start_s=5,
        latest_finish_s=20,
    )
    scheduled.append(ScheduledActivity(activity=delivery, start_s=5))
    schedule = Schedule(schedule_id=f"sched-order-{order}", activities=tuple(scheduled))
    op = EquipmentOperation(
        operation_id="op-delivery",
        activity_id="delivery",
        frame_id="site",
        equipment=EquipmentSpec(
            equipment_id="cart",
            footprint=_box(-0.2, -0.2, 0.2, 0.2),
            height_m=1.2,
        ),
        start=PoseSE2(position=MetricPoint(x_m=0.5, y_m=0.5), yaw_rad=0.0),
        goal=PoseSE2(position=MetricPoint(x_m=5.5, y_m=0.5), yaw_rad=0.0),
    )

    from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier

    planner = LatticeMotionPlanner(verifier=SweptMotionVerifier())
    discovery = BlockingSetDiscovery(
        planner,
        model_id="holonomic-se2-v1",
        max_candidates=256,
    )
    assessment = discovery.discover(world, schedule, (op,), max_order=order, timeout_s=15.0)
    assert assessment.completed is True
    assert len(assessment.cut_sets) == 1
    cut = assessment.cut_sets[0]
    assert len(cut.activity_ids) == order
    assert set(cut.activity_ids) == {f"wall-{idx + 1}" for idx in range(order)}
    # Verify every proper subset (2^order - 2 non-empty proper subsets + empty) has a witness.
    expected_proper_subsets = (2**order) - 1
    assert len(cut.proper_subset_checks) == expected_proper_subsets
    assert all(
        chk.result.verdict.value == "FEASIBLE_UNDER_MODEL" for chk in cut.proper_subset_checks
    )
