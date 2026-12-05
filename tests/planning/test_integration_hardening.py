from dataclasses import replace
from math import nextafter

import pytest
from pydantic import ValidationError

from examples.two_corridor_integration import WALLS, run
from preserve.planning import LatticeMotionPlanner, PlanarModel, SweptMotionVerifier
from preserve.schemas import (
    OccupancyState,
    Polygon2D,
    UncertaintyReport,
    WorldObstacle,
)
from preserve.schemas import PlanningTerminationReason as Reason
from preserve.schemas import ReachabilityVerdict as Verdict

from .scenarios import point, pose, query, rectangle, rotation_collision, trajectory


def test_two_corridor_replay_and_staggered_wall_certificate() -> None:
    example = run()
    assert len(example.cut_set.proper_subset_checks) == 3
    assert example.cut_set.obstruction.method == "known-occupied-connected-crosscut-v1"
    assert {plan.candidate.schedule_id for plan in example.repairs} == {
        "delay-wall-A",
        "delay-wall-B",
    }

    verifier = SweptMotionVerifier()
    for subset, (motion, result) in example.assessments.items():
        if subset == WALLS:
            assert result.verdict is Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL
            assert result.trajectory is None
            early = LatticeMotionPlanner().assess_detailed(motion, timeout_s=5)
            assert early.conservative is None and early.optimistic is None
            continue
        assert result.verdict is Verdict.FEASIBLE_UNDER_MODEL
        assert result.trajectory is not None
        report = verifier.verify(motion, result.trajectory)
        assert report.swept_motion_verified
        assert report.context.world_version == motion.world.version


def test_verified_cache_keys_cover_all_spatial_and_policy_changes() -> None:
    planner = LatticeMotionPlanner()
    motion = query(pose(1, 1), pose(7, 1), size=(16, 4))
    first = planner.assess_detailed(motion, timeout_s=5)
    assert not first.cache_hit and first.result.verification is not None
    warm = planner.assess_detailed(motion, timeout_s=5)
    assert warm.cache_hit and warm.result == first.result
    assert warm.conservative is None and warm.optimistic is None
    assert planner.assess(motion, timeout_s=0).reason is Reason.TIMEOUT

    occlusion = tuple(
        (*row[:6], OccupancyState.UNKNOWN, *row[7:]) for row in motion.world.occupancy.cells
    )
    world, operation = motion.world, motion.operation
    survey = UncertaintyReport(
        unknown_region_ids=("new-uncertainty",), assumptions=("Survey uncertainty changed.",)
    )
    variants = (
        (
            world.model_copy(
                update={
                    "obstacles": (
                        WorldObstacle(obstacle_id="new-wall", footprint=rectangle(3, 0, 3.5, 2)),
                    )
                }
            ),
            operation,
            Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
        ),
        (
            world.model_copy(
                update={
                    "occupancy": world.occupancy.model_copy(
                        update={
                            "cells": occlusion,
                        }
                    )
                }
            ),
            operation,
            Verdict.UNKNOWN,
        ),
        (world.model_copy(update={"uncertainty": survey}), operation, Verdict.FEASIBLE_UNDER_MODEL),
        (
            world.model_copy(update={"version": world.version + 1}),
            operation,
            Verdict.FEASIBLE_UNDER_MODEL,
        ),
        (world, operation.model_copy(update={"start": pose(0.1, 1)}), Verdict.UNKNOWN),
        (world, operation.model_copy(update={"goal": pose(7.9, 1)}), Verdict.UNKNOWN),
        (
            world,
            operation.model_copy(
                update={
                    "equipment": operation.equipment.model_copy(
                        update={
                            "footprint": rectangle(-1.1, -1.1, 1.1, 1.1),
                        }
                    )
                }
            ),
            Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL,
        ),
    )
    for changed_world, changed_operation, expected in variants:
        variant = motion.model_copy(update={"world": changed_world, "operation": changed_operation})
        assessment = planner.assess_detailed(variant, timeout_s=5)
        assert not assessment.cache_hit
        assert assessment.result.verdict is expected
        assert assessment.result.uncertainty.unknown_region_ids == (
            changed_world.uncertainty.unknown_region_ids
        )

    planner.model = PlanarModel(clearance_m=1)
    assert planner.assess_detailed(motion, timeout_s=5).result.verdict is Verdict.UNKNOWN
    planner.model = PlanarModel()
    planner.config = replace(planner.config, translation_step_m=0.5)
    assert not planner.assess_detailed(motion, timeout_s=5).cache_hit
    planner.config = replace(planner.config, translation_step_m=0.25)
    assert planner.assess_detailed(motion, timeout_s=5).cache_hit


def test_cache_is_bounded_and_unknown_is_never_cached() -> None:
    first = query(pose(1, 1), pose(7, 1))
    second = query(pose(1, 2), pose(7, 2))
    planner = LatticeMotionPlanner(cache_capacity=1)
    for motion in (first, second, first):
        assert not planner.assess_detailed(motion, timeout_s=5).cache_hit
    invalid = query(pose(0.1, 1), pose(7, 1))
    for _ in range(2):
        result = planner.assess_detailed(invalid, timeout_s=5)
        assert not result.cache_hit and result.result.verdict is Verdict.UNKNOWN


@pytest.mark.parametrize(
    ("upper", "expected"),
    (
        (nextafter(1.25, 1.0), Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL),
        (1.25, Verdict.UNKNOWN),
        (nextafter(1.25, 2.0), Verdict.UNKNOWN),
    ),
)
def test_sub_guard_aperture_does_not_become_a_verified_route(
    upper: float,
    expected: Verdict,
) -> None:
    motion = query(
        pose(1, 1),
        pose(7, 1),
        size=(16, 4),
        footprint=(-0.25, -0.25, 0.25, 0.25),
        obstacles=((2, 0, 6, 0.75), (2, upper, 6, 2)),
    )
    verifier = SweptMotionVerifier()
    assert not verifier.verify(motion, trajectory(motion)).swept_motion_verified
    result = LatticeMotionPlanner().assess(motion, timeout_s=5)
    assert result.verdict is expected


def test_invalid_geometry_and_rotation_collision_rejected_at_ingestion_and_verification() -> None:
    with pytest.raises(ValidationError, match="polygon must be simple"):
        Polygon2D(exterior=(point(0, 0), point(1, 1), point(0, 1), point(1, 0)))
    motion = rotation_collision()
    assert not SweptMotionVerifier().verify(motion, trajectory(motion)).swept_motion_verified
