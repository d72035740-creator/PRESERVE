# Temporal replay and physical access debt

Create a `preserve.temporal.BlockingSetDiscovery` with the concrete
`preserve.interfaces.MotionPlanner` and its versioned model ID. Configure the
motion planner with its independent trajectory verifier. Use the canonical
`SpatialWorldState`, `Schedule`, and `EquipmentOperation` inputs.

```python
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator

simulator = TemporalSimulator()
snapshot = simulator.snapshot(initial_world, schedule, operations[0])

discovery = BlockingSetDiscovery(planner, model_id=model_id, max_candidates=10_000)
report = discovery.analyze(initial_world, schedule, operations, max_order=2, timeout_s=30.0)
wire_json = report.model_dump_json()
```

`TemporalSimulator.before_operation` and `BlockingSetDiscovery.discover` implement
the structural interfaces for schedule replay and optimizer input. Use
`snapshot` and `analyze` for the event trace, per-operation comparison, physical
states, counterexample records, and search statistics. The engine checks planner
context and trajectory endpoints before accepting a result.

## Timing and state

Effects apply at activity completion. An addition occupies its polygon at that
instant, and a removal drops that obstacle from the polygon layer at that
instant. An operation starting at the same time sees the effect. Finishes
strictly inside the operation interval require time-dependent verification and
leave the scheduled reachability unresolved. A completion at the operation's
finish is outside its half-open transport interval.

Completions are replayed by finish time, activity ID, and obstacle ID. Distinct
obstacle IDs at the same instant commute. Multiple effects on the same ID at the
same instant, invalid adds or removes, and mismatched effect frames cause replay
errors and unresolved assessments. Replay preserves the baseline and carries
forward its grid, uncertainty, and observation references. A removal only
affects the polygon layer. Independently observed occupied or unknown grid
cells retain their classifications.

Each snapshot records the schedule ID, operation start, and ordered
activity-to-obstacle event records. Transformed worlds include replay evidence
references and a deterministic revision derived from a SHA-256 digest of the
initial world and ordered event history. This revision is a Python integer.
Transport it losslessly when linking it to a planner certificate or witness
from clients with bounded integer precision.

## Assessment and mitigation

A verified baseline path paired with scheduled certified obstruction is
confirmed access debt. A loss that depends on an unresolved reachability
verdict is a possible conflict. A verified scheduled path or a certified
baseline obstruction rules out a modeled loss. A confirmed scheduled loss can
exist while the set responsible for it still has unresolved minimality.

A counterfactual applies only its selected completion effects, at their
original times, to the baseline. It retains the operation's original start and
duration. The subset expresses an intervention on geometry. Evaluate actual
rescheduling, including mandatory predecessors and availability, on a complete
candidate schedule. A cut can describe a counterfactual loss even when other
scheduled activities prevent that loss in the full schedule.

A blocking record includes the operation, full replay state and obstruction,
all proper-subset checks including the empty subset, and their replay states
in the same order. Candidate deferrals identify activities whose individual
effect omission yielded a verified path within the cut counterfactual.
Consider delaying a candidate completion until the operation finishes, then
replay and verify the whole schedule. No unconditional precedence is emitted.

## Search and complexity

For an operation with *n* eligible activities and order cap *k*, at most
*M* = Σ C(*n*, *i*) candidate tuples are visited for *i* from 1 through
min(*n*, *k*). Sorted activity IDs give canonical cache keys. The per-operation
cache bounds planner calls by *M* + 2, including the baseline and full scheduled
state, which can be shared with a candidate. Across *m* operations with a visit
budget of *B*, there are at most *B* + 2*m* planner calls. Wall-clock time also
depends on planner cost, the schedule scan and event sort per replay, and
serializing the baseline and selected effects for transformed revisions.

Checking all proper subsets costs O(2^*i* · *i*) per certified candidate of
order *i*, including tuple generation and hashing. Each emitted cut includes
2^*i* − 1 witnesses. The per-operation cache stores up to *M* + 2 snapshots and
results until that operation's search ends. Output storage scales with emitted
evidence, and serialization repeats the physical states carried by witnesses.

By default the engine evaluates subsets without monotone pruning. Enable
`assume_monotone=True` only for a planner model with fixed motion constraints and
collision validity that cannot improve on addition of occupied polygons. The
engine also checks that relevant effects are additions with fresh, distinct
obstacle IDs in the operation's frame and that there are no during-transport
events. A certified blocked subset then excludes its supersets from minimality.
Unknown verdicts never prune, and every emitted cut still carries all proper
witnesses. Pruned tuples count as visits, so pruning reduces assessment calls
without changing the enumeration bound.

The report distinguishes candidate budget or deadline exhaustion from visited
but unresolved cases. `assessment.completed` denotes no budget exhaustion in
the supported search scope. Inspect `unresolved_cases` even when it is true.
The deadline is cooperative. A planner that ignores its remaining timeout can
delay return. Transport-time changes and invalid replay histories can leave
analysis unresolved. The planar model does not assess overhead clearance,
structural loading, or lifting.

## Corridor scenario

Run `python -m pytest -q tests/temporal -k common_corridors`. The synthetic
fixture uses a closed 10 m × 6 m workspace, a central obstacle at
[3, 7] × [2, 4], walls A and B at [4.8, 5.2] × [0, 2] and
[4.8, 5.2] × [4, 6], and a 1.2 m × 0.8 m rectangle moving from (1.5, 3)
to (8.5, 3). Both wall activities finish before delivery and delivery has
no mandatory predecessor.

The unit test injects a geometry-computing assessor. It checks continuous
axis-aligned rectangular sweeps for candidate paths and certifies obstruction
when the union of obstacles covers a vertical cross-section from boundary to
boundary, which even a point cannot cross. The baseline and the two singleton
worlds yield verified routes and the pair yields a certificate. This assessor
is test-only. To run the same fixture through the independently developed
planner, inject its concrete implementation and use its configured model ID
with closed workspace bounds.
