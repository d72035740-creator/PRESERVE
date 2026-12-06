from examples.competition_demo import ASSETS, run_engineering, run_scene
from preserve.interfaces import RepairStatus
from preserve.schemas import ReachabilityVerdict
from preserve.synthetic.loader import load_scene
from preserve.synthetic.spec import SceneStateId


def test_resolving_view_is_fused_before_the_reference_repair() -> None:
    before = load_scene(ASSETS / SceneStateId.OCCLUDED_VIEW_UNKNOWN)
    after = load_scene(ASSETS / SceneStateId.RESOLVED_ADDITIONAL_VIEW)
    observed = run_scene(after, before)
    assert observed.rgb_only.verdict is ReachabilityVerdict.UNKNOWN
    assert observed.assisted.verdict is ReachabilityVerdict.CERTIFIED_INFEASIBLE_UNDER_MODEL
    assert observed.assisted_world.observation_ids == tuple(
        observation.observation_id for observation in observed.assisted_observations
    )
    assert len(observed.assisted_world.observation_ids) == 2

    engineering = run_engineering(load_scene(ASSETS / SceneStateId.WALL_A_AND_B_BLOCKED))
    assert [cut.activity_ids for cut in engineering.access_debt.cut_sets] == [("wall-A", "wall-B")]
    assert engineering.repair.status is RepairStatus.VERIFIED_REPAIR
    assert engineering.approval == "pending"
    assert engineering.verification is not None
    assert engineering.verification.results[0].verdict is ReachabilityVerdict.FEASIBLE_UNDER_MODEL
