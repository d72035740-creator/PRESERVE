"""Tests for counterfactual schedule-aware DV-NBV and evidence fusion loop."""

from datetime import UTC, datetime

import pytest

pytest.importorskip("ortools")

from preserve.active_perception import (  # noqa: E402
    CounterfactualDVNBV,
    fuse_and_recompute_decision,
)
from preserve.interfaces import RepairStatus  # noqa: E402
from preserve.schemas import (  # noqa: E402
    CalibrationEvidence,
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
    SpatialObservation,
    SpatialWorldState,
    UncertaintyReport,
    WorldObstacle,
)
from preserve.world_model.evidence import GATE_ASSUMPTION  # noqa: E402
from preserve.world_model.scene import scene_assumption  # noqa: E402

EVIDENCE = EvidenceReference(
    evidence_id="cf-nbv-test",
    source_uri="urn:test:cf-nbv",
    description="Counterfactual DV-NBV synthetic two-corridor fixture.",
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


def _corridor_world_with_unknown_doorway() -> SpatialWorldState:
    # 8x6 grid at 1m resolution: central divider at x in [3,4), y in [2,4).
    # Top doorway (row 4,5) is UNKNOWN; bottom doorway (row 0,1) is FREE (or closed by wall-B).
    cells = []
    for r in range(6):
        row = []
        for c in range(8):
            if c in (3, 4) and r in (2, 3):
                row.append(OccupancyState.OCCUPIED)
            elif c in (3, 4) and r in (4, 5):
                row.append(OccupancyState.UNKNOWN)
            else:
                row.append(OccupancyState.FREE)
        cells.append(tuple(row))
    grid = MetricGrid(
        frame_id="site",
        origin=MetricPoint(x_m=0.0, y_m=0.0),
        resolution_m=1.0,
        width_cells=8,
        height_cells=6,
        cells=tuple(cells),
    )
    return SpatialWorldState(
        world_id="cf-corridor",
        version=1,
        occupancy=grid,
        obstacles=(WorldObstacle(obstacle_id="divider", footprint=_box(3.0, 2.0, 5.0, 4.0)),),
        evidence=(EVIDENCE,),
        uncertainty=UncertaintyReport(
            assumptions=("Top doorway is UNKNOWN.",),
            unknown_region_ids=("unknown:4:3:5", "unknown:5:3:5"),
            evidence=(EVIDENCE,),
        ),
    )


def test_counterfactual_dv_nbv_and_fusion_loop() -> None:
    initial = _corridor_world_with_unknown_doorway()
    # wall-bottom closes the bottom corridor at t=2; delivery runs at t=2..4 unless deferred.
    # If top doorway is FREE, delivery can use top doorway at t=2 (cost=0).
    # If top doorway is OCCUPIED, delivery must be moved before wall-bottom or wall-bottom delayed.
    wall_bottom = ConstructionActivity(
        activity_id="wall-bottom",
        name="Bottom Screen",
        duration_s=2,
        earliest_start_s=0,
        latest_finish_s=6,
        reschedule_penalty_per_s=8,
        completion_effects=(
            GeometryTransformation(
                effect=GeometryEffect.ADD,
                frame_id="site",
                obstacle_id="screen-b",
                footprint=_box(3.0, 0.0, 5.0, 2.0),
            ),
        ),
    )
    delivery = ConstructionActivity(
        activity_id="delivery-0",
        name="Switchgear Delivery",
        duration_s=2,
        earliest_start_s=2,
        latest_finish_s=8,
    )
    baseline = Schedule(
        schedule_id="base-cf",
        activities=(
            ScheduledActivity(activity=wall_bottom, start_s=0),
            ScheduledActivity(activity=delivery, start_s=2),
        ),
    )
    op = EquipmentOperation(
        operation_id="deliver-sg",
        activity_id="delivery-0",
        frame_id="site",
        equipment=EquipmentSpec(
            equipment_id="cart",
            footprint=_box(-0.25, -0.25, 0.25, 0.25),
            height_m=1.2,
        ),
        start=PoseSE2(position=MetricPoint(x_m=1.5, y_m=1.5), yaw_rad=0.0),
        goal=PoseSE2(position=MetricPoint(x_m=6.5, y_m=1.5), yaw_rad=0.0),
    )

    report = CounterfactualDVNBV().analyze(
        initial,
        baseline,
        (op,),
        human_safe_positions=(MetricPoint(x_m=2.0, y_m=4.5),),
    )
    assert report.optimistic_trajectory_count >= 1
    assert len(report.clusters) >= 1
    assert len(report.consequences) == len(report.clusters)
    assert report.has_useful_viewpoint is True
    assert any(req.is_human_safe_location for req in report.ranked_requests)
    assert report.ranked_requests[0].net_decision_value > 0
    # Original world evidence is untouched.
    assert initial.occupancy.cells[4][3] is OccupancyState.UNKNOWN

    # Now fuse a new observation confirming the top doorway is FREE.
    obs_cells = tuple(
        tuple(
            OccupancyState.FREE if (c in (3, 4) and r in (4, 5)) else cell
            for c, cell in enumerate(row)
        )
        for r, row in enumerate(initial.occupancy.cells)
    )
    obs = SpatialObservation(
        observation_id="obs-doorway-clear",
        captured_at=datetime(2026, 12, 6, 9, 0, tzinfo=UTC),
        frame_id="site",
        image=EVIDENCE,
        calibration=CalibrationEvidence(
            calibration_id="cal-doorway",
            frame_id="site",
            floor_plane_id="floor-z0",
            pixel_to_floor_homography=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            evidence=(EVIDENCE,),
            uncertainty=UncertaintyReport(
                assumptions=("Synthetic identity homography.",),
                empirical_error_m=0.01,
                sample_count=4,
                evidence=(EVIDENCE,),
            ),
        ),
        floor_occupancy=initial.occupancy.model_copy(update={"cells": obs_cells}),
        uncertainty=UncertaintyReport(
            assumptions=(
                "Reviewed clear doorway.",
                GATE_ASSUMPTION,
                scene_assumption("cf-corridor-v2"),
            ),
            evidence=(EVIDENCE,),
        ),
    )
    updated_world, post_nbv, repair_status = fuse_and_recompute_decision(
        initial, obs, baseline, (op,)
    )
    assert updated_world.version > initial.version
    assert repair_status is RepairStatus.VERIFIED_REPAIR
    assert post_nbv.has_useful_viewpoint is False

    other_scene = obs.model_copy(
        update={
            "uncertainty": obs.uncertainty.model_copy(
                update={
                    "assumptions": (GATE_ASSUMPTION, scene_assumption("different-static-scene")),
                }
            ),
        }
    )
    with pytest.raises(ValueError, match="matching static scene"):
        fuse_and_recompute_decision(updated_world, other_scene, baseline, (op,))
