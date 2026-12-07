"""Scaled schedule optimization may only generalize cuts under an exclusive crew."""

from examples.two_corridor_integration import MODEL_ID, fixture
from preserve.optimization import Resource, Settings
from preserve.optimization.crew_rules import crew_scoped_rules
from preserve.planning import LatticeMotionPlanner
from preserve.temporal import BlockingSetDiscovery


def test_exclusive_crew_enables_verified_cut_and_unshared_crew_disables_it():
    world, schedule, op = fixture()
    found = BlockingSetDiscovery(LatticeMotionPlanner(), model_id=MODEL_ID).discover(
        world,
        schedule,
        (op,),
        max_order=2,
        timeout_s=20,
    )
    assert len(found.cut_sets) == 1 and len(found.cut_sets[0].activity_ids) == 2
    covered = {a.activity.activity_id: 1 for a in schedule.activities}
    single = Settings(horizon_s=200, resources=(Resource(capacity=1, demands=covered),))
    double = Settings(horizon_s=200, resources=(Resource(capacity=2, demands=covered),))
    (rule,) = crew_scoped_rules(world, schedule, (op,), found, single)
    assert rule.cut == found.cut_sets[0]
    assert crew_scoped_rules(world, schedule, (op,), found, double) == ()
