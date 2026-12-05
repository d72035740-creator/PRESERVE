from itertools import pairwise
from math import hypot, pi

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from preserve.planning import LatticeMotionPlanner, PlanarModel, SearchConfig, SweptMotionVerifier
from preserve.planning.geometry import footprint_at, polygon
from preserve.planning.verifier import trajectory_evidence
from preserve.schemas import PlanningTerminationReason as Reason
from preserve.schemas import ReachabilityVerdict as Verdict

from .scenarios import Scenario, pose, query, rotation_collision, scenarios, trajectory, tunneling


@pytest.mark.parametrize("case", scenarios(), ids=lambda case: case.name)
def test_benchmark_scenario(case: Scenario) -> None:
    report = LatticeMotionPlanner().assess_detailed(case.motion, timeout_s=case.timeout_s)
    result = report.result
    assert result.verdict is case.verdict
    assert result.reason is case.reason
    if result.trajectory is not None:
        assert result.verification is not None
        assert trajectory_evidence(result.trajectory) in result.verification.evidence
        assert SweptMotionVerifier().verify(case.motion, result.trajectory).swept_motion_verified
    if case.name == "occluded corridor":
        assert report.optimistic_route_found
        assert result.trajectory is None
        assert result.uncertainty.unknown_region_ids == ("occlusion",)
        assert all(a in result.uncertainty.assumptions for a in case.motion.world.assumptions)
    if case.name == "L-shaped turn":
        assert result.trajectory is not None
        assert report.conservative is not None and report.conservative.expanded > 0
        assert any(a.yaw_rad != b.yaw_rad for a, b in pairwise(result.trajectory.poses))
        assert (
            SweptMotionVerifier()
            .verify(case.motion, trajectory(case.motion, pose(4.25, 1), pose(4.25, 1, pi / 2)))
            .swept_motion_verified
        )
    if case.name.startswith("narrow"):
        assert result.obstruction is not None
        assert result.obstruction.context == result.context


@pytest.mark.parametrize("make_query", (rotation_collision, tunneling))
def test_endpoint_fit_does_not_imply_safe_sweep(make_query) -> None:
    motion = make_query()
    verifier = SweptMotionVerifier()
    for p in (motion.operation.start, motion.operation.goal):
        stationary = motion.model_copy(
            update={
                "operation": motion.operation.model_copy(update={"start": p, "goal": p}),
            }
        )
        assert verifier.verify(stationary, trajectory(stationary)).swept_motion_verified
    assert not verifier.verify(motion, trajectory(motion)).swept_motion_verified


def test_alternative_route_witnesses_and_determinism() -> None:
    motion = next(case.motion for case in scenarios() if case.name == "alternative routes")
    verifier = SweptMotionVerifier()
    for y in (0.75, 5.25):
        assert verifier.verify(
            motion, trajectory(motion, pose(1, y), pose(7, y))
        ).swept_motion_verified
    planner = LatticeMotionPlanner(cache_capacity=0)
    first = planner.assess_detailed(motion, timeout_s=10)
    second = planner.assess_detailed(motion, timeout_s=10)
    assert first.result == second.result
    assert first.conservative is not None and second.conservative is not None
    assert first.conservative.expanded == second.conservative.expanded
    assert first.conservative.checked_edges == second.conservative.checked_edges


def test_limits_remain_unknown() -> None:
    case = next(case for case in scenarios() if case.name == "alternative routes")
    planner = LatticeMotionPlanner(config=SearchConfig(max_expansions=0))
    assert planner.assess(case.motion, timeout_s=10).reason is Reason.DISCRETIZATION_LIMIT
    too_coarse = LatticeMotionPlanner(config=SearchConfig(translation_step_m=10.0))
    result = too_coarse.assess(case.motion, timeout_s=10)
    assert result.reason is Reason.SEARCH_EXHAUSTED
    assert result.verdict is Verdict.UNKNOWN and result.obstruction is None


def test_rotation_disabled_and_vehicle_model_unsupported() -> None:
    motion = query(pose(3, 3), pose(3, 3, pi / 2))
    model = PlanarModel(allow_rotation=False)
    assert not SweptMotionVerifier(model).verify(motion, trajectory(motion)).swept_motion_verified
    # A coarse finite lattice keeps this negative case short.
    planner = LatticeMotionPlanner(model, SearchConfig(translation_step_m=1))
    assert planner.assess(motion, timeout_s=5).verdict is Verdict.UNKNOWN
    vehicle = motion.operation.equipment.model_copy(update={"min_turn_radius_m": 1.0})
    restricted = motion.model_copy(
        update={"operation": motion.operation.model_copy(update={"equipment": vehicle})}
    )
    assert planner.assess(restricted, timeout_s=5).reason is Reason.UNSUPPORTED_GEOMETRY


def test_clearance_and_closed_unknown_regions() -> None:
    motion = query(pose(1, 0.5), pose(7, 0.5))
    candidate = trajectory(motion)
    default = SweptMotionVerifier().verify(motion, candidate)
    assert default.swept_motion_verified
    assert default.minimum_clearance_m is not None
    assert 0 < default.minimum_clearance_m <= 0.2
    assert (
        not SweptMotionVerifier(PlanarModel(clearance_m=0.21))
        .verify(motion, candidate)
        .swept_motion_verified
    )
    occluded = query(pose(1, 1), pose(7, 1), unknown_column=5)
    assert not SweptMotionVerifier().verify(occluded, trajectory(occluded)).swept_motion_verified


def test_report_needs_exact_candidate_and_context() -> None:
    motion = query(pose(1, 1), pose(7, 1))
    verifier = SweptMotionVerifier()
    wrong_frame = trajectory(motion).model_copy(update={"frame_id": "other"})
    assert not verifier.verify(motion, wrong_frame).swept_motion_verified

    class DifferentCandidateVerifier:
        def verify(self, query, candidate):
            modified = candidate.model_copy(
                update={"poses": (query.operation.start, pose(3, 2), query.operation.goal)}
            )
            return verifier.verify(query, modified)

    planner = LatticeMotionPlanner(verifier=DifferentCandidateVerifier())
    assert planner.assess(motion, timeout_s=5).reason is Reason.VERIFICATION_FAILED


def test_subdivision_limit_fails_closed() -> None:
    motion = query(pose(1, 1), pose(7, 1), size=(16, 4))
    report = SweptMotionVerifier(max_depth=0).verify(motion, trajectory(motion))
    assert not report.swept_motion_verified
    assert "Subdivision limit" in report.explanation


def test_search_deadline_during_expansion(monkeypatch) -> None:
    import preserve.planning.planner as implementation

    calls = iter(range(10_000))
    monkeypatch.setattr(implementation, "monotonic", lambda: next(calls) * 0.001)
    case = next(case for case in scenarios() if case.name == "alternative routes")
    result = LatticeMotionPlanner().assess_detailed(case.motion, timeout_s=0.03)
    assert result.result.reason is Reason.TIMEOUT
    assert result.conservative is not None
    assert result.conservative.expanded > 0


@given(
    x=st.floats(min_value=1.5, max_value=6.5),
    y=st.floats(min_value=1.5, max_value=4.5),
    yaw=st.floats(min_value=-pi, max_value=pi - 1e-12),
)
@settings(max_examples=35, deadline=None)
def test_rigid_transform_preserves_area_and_reference_radius(
    x: float, y: float, yaw: float
) -> None:
    motion = query(pose(x, y, yaw), pose(x, y, yaw))
    body = polygon(motion.operation.equipment.footprint)
    transformed = footprint_at(body, motion.operation.start)
    assert transformed.area == pytest.approx(body.area)
    for (a, b), (u, v) in zip(body.exterior.coords, transformed.exterior.coords, strict=True):
        assert hypot(a, b) == pytest.approx(hypot(u - x, v - y))


@given(
    x=st.floats(min_value=1.6, max_value=6.4),
    thickness=st.floats(min_value=1e-6, max_value=0.04),
)
@settings(max_examples=40, deadline=None)
def test_randomized_intermediate_wall_cannot_be_tunneled(x: float, thickness: float) -> None:
    motion = query(
        pose(1, 3),
        pose(7, 3),
        footprint=(-0.1, -0.1, 0.1, 0.1),
        obstacles=((x, 2.8, x + thickness, 3.2),),
    )
    # The moving footprint's reference point crosses the wall at y=3.
    assert not SweptMotionVerifier().verify(motion, trajectory(motion)).swept_motion_verified


@given(gap=st.floats(min_value=0.1, max_value=0.9))
@settings(max_examples=25, deadline=None)
def test_randomized_crosscut_is_sound_for_centered_disk(gap: float) -> None:
    motion = query(
        pose(1, 2),
        pose(7, 2),
        footprint=(-0.5, -0.5, 0.5, 0.5),
        obstacles=((2, 0, 6, 2 - gap / 2), (2, 2 + gap / 2, 6, 6)),
    )
    result = LatticeMotionPlanner().assess(motion, timeout_s=5)
    assert result.verdict is Verdict.CERTIFIED_INFEASIBLE_UNDER_MODEL
    assert result.obstruction is not None
    assert result.obstruction.method == "known-occupied-center-crosscut-v1"


def test_half_turn_uses_negative_rotation() -> None:
    motion = query(
        pose(3, 3),
        pose(3, 3, -pi),
        footprint=(0.0, -0.1, 1.4, 0.1),
        obstacles=((2.9, 1.9, 3.1, 2.1),),
    )
    # Only the negative half-turn passes through the obstacle south of the reference.
    verifier = SweptMotionVerifier()
    assert not verifier.verify(motion, trajectory(motion)).swept_motion_verified
    assert verifier.verify(motion, trajectory(motion, pose(3, 3, pi / 2))).swept_motion_verified


def test_off_center_reference_can_be_outside_workspace() -> None:
    motion = query(
        pose(-0.75, 3),
        pose(-0.75, 4),
        footprint=(1.0, -0.2, 1.6, 0.2),
    )
    result = LatticeMotionPlanner().assess(motion, timeout_s=5)
    assert result.verdict is Verdict.FEASIBLE_UNDER_MODEL


def test_centered_disk_does_not_fill_a_footprint_hole() -> None:
    from preserve.schemas import Polygon2D

    from .scenarios import rectangle

    motion = query(
        pose(2, 2),
        pose(2, 2),
        footprint=(-1, -1, 1, 1),
        obstacles=((1.9, 1.9, 2.1, 2.1),),
    )
    spec = motion.operation.equipment
    body = Polygon2D(
        exterior=spec.footprint.exterior, holes=(rectangle(-0.5, -0.5, 0.5, 0.5).exterior,)
    )
    op = motion.operation.model_copy(
        update={"equipment": spec.model_copy(update={"footprint": body})}
    )
    motion = motion.model_copy(update={"operation": op})
    assert SweptMotionVerifier().verify(motion, trajectory(motion)).swept_motion_verified
    assert (
        LatticeMotionPlanner().assess(motion, timeout_s=5).verdict is Verdict.FEASIBLE_UNDER_MODEL
    )
