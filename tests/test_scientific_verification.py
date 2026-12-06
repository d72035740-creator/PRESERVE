"""Regressions for failures found by the scientific verification sprint."""

from pathlib import Path
from time import monotonic

import pytest

from benchmarks.preservebench30.scenarios import FRAME_ID, build_scenarios
from benchmarks.scientific_verification.run import (
    activity,
    collective,
    partial_observation,
    rotation_cases,
)
from preserve.active_perception import CounterfactualDVNBV, DecisionValueNBV
from preserve.active_perception.counterfactual_nbv import _decision_risks
from preserve.interfaces import MotionQuery, RepairStatus
from preserve.mcp.store import ProjectStore
from preserve.optimization import (
    Blocker,
    BlockingRule,
    CpSatScheduleOptimizer,
    ReplayScheduleVerifier,
    Settings,
)
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import (
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    PlanningTerminationReason,
    ReachabilityVerdict,
    Schedule,
)
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator

MODEL = "holonomic-se2-v1"


def test_real_l_bend_needs_orientation_certificate() -> None:
    case = next(s for s in build_scenarios() if s.scenario_id == "swept-02")
    query = MotionQuery(world=case.world, operation=case.operation, model_id=MODEL)
    planner = LatticeMotionPlanner()
    blocked = planner.assess(query, timeout_s=1.0)
    assert blocked.verdict is ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL
    assert blocked.obstruction is not None
    assert blocked.obstruction.method == "known-occupied-diagonal-orientation-barrier-v1"
    clear = query.model_copy(update={"world": case.world.model_copy(update={"obstacles": ()})})
    assert planner.assess(clear, timeout_s=1.0).verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL


def test_missing_transport_entry_is_unresolved() -> None:
    case = partial_observation()
    replay = ReplayScheduleVerifier(
        TemporalSimulator(), LatticeMotionPlanner(), SweptMotionVerifier(), model_id=MODEL
    )
    schedule = Schedule(schedule_id="no-delivery", activities=(activity("other", 0),))
    report = replay.revalidate(case.world, schedule, (case.operation,))
    assert report.results[0].reason is PlanningTerminationReason.MISSING_EVIDENCE


def test_independent_sweep_receives_replay_deadline() -> None:
    _, case = rotation_cases()
    sweep = SweptMotionVerifier()
    verify = sweep.verify
    deadlines = []

    class RecordingSweep(SweptMotionVerifier):
        def verify(self, query, trajectory, *, deadline=float("inf")):
            deadlines.append(deadline)
            return verify(query, trajectory, deadline=deadline)

    replay = ReplayScheduleVerifier(
        TemporalSimulator(), LatticeMotionPlanner(), RecordingSweep(), model_id=MODEL
    )
    schedule = Schedule(schedule_id="turn", activities=(activity("delivery", 0),))
    deadline = monotonic() + 5.0
    report = replay.revalidate_until(case.world, schedule, (case.operation,), deadline)
    assert report.results[0].verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL
    assert deadlines == [deadline]


def test_removal_of_initial_geometry_defeats_cut_generalization() -> None:
    case = collective(1)
    assert case.schedule is not None
    plan = Schedule(
        schedule_id="remove-pier",
        activities=(
            *case.schedule.activities,
            activity(
                "remove-pier",
                8,
                GeometryTransformation(
                    effect=GeometryEffect.REMOVE, frame_id=FRAME_ID, obstacle_id="pier-0"
                ),
            ),
        ),
    )
    planner = LatticeMotionPlanner()
    replay = ReplayScheduleVerifier(
        TemporalSimulator(), planner, SweptMotionVerifier(), model_id=MODEL
    )
    debt = BlockingSetDiscovery(planner, model_id=MODEL).discover(
        case.world, plan, (case.operation,), max_order=1, timeout_s=5.0
    )
    (cut,) = debt.cut_sets
    rule = BlockingRule(
        initial_world_version=case.world.version,
        cut=cut,
        blockers=(Blocker(activity_id="install-0"),),
    )
    optimizer = CpSatScheduleOptimizer(
        replay, Settings(horizon_s=10, fixed_activity_ids=("install-0", "delivery")), (rule,)
    )
    run = optimizer.repair_with_trace(case.world, plan, (case.operation,), debt, (), timeout_s=5.0)
    assert run.outcome.status is RepairStatus.VERIFIED_REPAIR
    assert run.outcome.plan is not None
    removal = run.outcome.plan.candidate.activities[-1]
    assert removal.activity.activity_id == "remove-pier"
    assert removal.finish_s <= 5


def test_decision_value_uses_cross_verified_actions_and_scope() -> None:
    assert _decision_risks(10.0, None, False, False, 0.5, 100.0) == (100.0, 55.0)
    assert _decision_risks(10.0, 20.0, True, False, 0.5, 100.0) == (10.0, 10.0)
    case = partial_observation()
    query = MotionQuery(world=case.world, operation=case.operation, model_id=MODEL)
    result = LatticeMotionPlanner().assess(query, timeout_s=1.0)
    (top, *_) = DecisionValueNBV().rank_views(query, result)
    assert "visibility_score" in top.model_dump()
    assert "information_gain_bits" not in top.model_dump()
    legacy = top.model_dump()
    legacy["information_gain_bits"] = legacy.pop("visibility_score")
    assert type(top).model_validate(legacy) == top
    revised = query.model_copy(update={"world": case.world.model_copy(update={"version": 2})})
    with pytest.raises(ValueError, match="does not match"):
        DecisionValueNBV().rank_views(revised, result)
    schedule = Schedule(schedule_id="observe", activities=(activity("delivery", 1),))
    report = CounterfactualDVNBV().analyze(case.world, schedule, (case.operation,))
    assert report.has_useful_viewpoint
    assert report.ranked_requests[0].full_cluster_visibility
    assert report.ranked_requests[0].net_decision_value > 0


def test_store_requires_project_and_publishes_immutable_artifacts(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    with pytest.raises(KeyError):
        store.save_artifact("missing", "report", "{}")
    assert not (tmp_path / "missing").exists()
    store.create_project("first", "First")
    store.create_project("second", "Second")
    _, report = store.save_artifact("first", "report", '{"revision": 1}')
    with pytest.raises(FileExistsError):
        store.save_artifact("first", "report", '{"revision": 2}')
    with pytest.raises(FileNotFoundError):
        store.load_artifact("second", "report")
    with pytest.raises(ValueError):
        store.save_artifact("../first", "report", "{}")
    assert store.load_artifact("first", "report") == '{"revision": 1}'
    assert report.is_file()
    report.write_text('{"revision": 3}')
    with pytest.raises(ValueError, match="registered digest"):
        store.load_artifact("first", "report")


def test_invalid_evidence_preserves_project_revision(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    store.create_project("project", "Project")
    case = partial_observation()
    evidence = EvidenceReference(
        evidence_id="bad-reference",
        source_uri=f"urn:sha256:{'0' * 64}",
        sha256="1" * 64,
        description="Digest and URI disagree.",
    )
    world = case.world.model_copy(update={"evidence": (evidence,)})
    with pytest.raises(ValueError, match="SHA-256"):
        store.update_world("project", world)
    assert store.get_project("project").revision == 1
