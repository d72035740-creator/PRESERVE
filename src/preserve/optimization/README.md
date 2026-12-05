# Schedule repair

Install with `python -m pip install -e '.[dev,optimization]'`. The optimizer implements
`ScheduleOptimizer` and accepts any independent `ScheduleVerifier`. Use
`repair_with_trace` for the exact candidates, solver statuses, objective components,
revalidation results, certificates, cut types and measured durations.

## Composition

```python
from preserve.optimization import CpSatScheduleOptimizer, ReplayScheduleVerifier, Settings

# Supply the site's independent temporal, planning, and trajectory implementations.
verifier = ReplayScheduleVerifier(temporal, planner, independent_sweep, model_id="site-model-v1")
optimizer = CpSatScheduleOptimizer(
    verifier,
    Settings(
        horizon_s=7200,
        fixed_activity_ids=("delivery",),
        equipment_windows={"required-transport": ((1800, 3600),)},
        mitigation_costs={"preserve-opening": 500},
    ),
    rules=validated_blocking_rules,
)
run = optimizer.repair_with_trace(
    initial_world, baseline, required_operations, assessment, mitigations, timeout_s=30.0
)
```

Activity IDs identify scheduled tasks. Equipment availability uses operation IDs and
allows an operation to fit entirely in any one declared window. A supplied empty window
list makes the operation infeasible. Omitted windows leave canonical activity bounds
in force. Fixed activities keep their baseline starts. Resource demands apply for the
whole interval and may be used for shared crews, equipment or workspace. Predecessors,
durations, execution windows and the planning horizon are mandatory.

The weighted objective adds project delay, baseline movement cost and mitigation cost.
Delay is `max(0, candidate makespan - baseline makespan)` in integer seconds. Movement
cost sums each original activity's absolute start shift in seconds times its penalty
per second. Mitigation cost sums the explicitly configured costs of selected options.
The three positive integer weights default to 1. Use weights that convert seconds and
the chosen integer cost units into a common score. Makespan includes selected
mitigation tasks. With equal scores, CP-SAT may return any tied solution.

## Physical evidence and mitigation

A `BlockingCutSet` certifies obstruction for a specific counterfactual and carries
proper-subset witnesses. A `BlockingRule` additionally binds the initial world revision
and declares the stronger scheduling guarantee that simultaneous blocker presence
during transport makes execution impossible across permitted placements without
mitigation. Provide it only with a model that supports that guarantee. A permanent
blocker activated at construction start yields the ordering
`start_A >= delivery_end OR start_B >= delivery_end`, and the same disjunction extends
to more blockers. Completion-based effects activate at finish by default. A removal
ends the blocker interval at the removal activity's finish. A temporary cut requires
the common intersection of the blockage and transport intervals to be empty, which
can be achieved by removing a blocker early or by separating the relevant intervals.

A rule is added only after revalidation confirms an obstruction for the operation and
model and the candidate violates the disjunction. A supplied cut set alone cannot
extrapolate to a new schedule. When generalization lacks scope, the optimizer excludes
only the admitted activity starts and option selections of a candidate with a
certified obstruction. A rule permits any selected mitigation through its pruning
constraint because that option can change its premises. The candidate still needs
complete independent physical revalidation.

Mitigation options use canonical activities with duration, windows, predecessors and
typed add/remove effects. Specify explicit costs, including zero-cost options.
Use `mitigation_dependencies` to require companion options, such as restoring a
temporary opening after delivery. A relocation can remove the old obstacle and add
its new footprint with a distinct obstacle ID. A route option uses an optional setup
activity and an `AlternateRoute` bound to that activity and a required operation.
Setup must finish before delivery and the declared trajectory must pass the independent
sweep in the replayed state. Activity start changes provide the rescheduling alternative.
Approvals apply to the complete proposal and all selected mitigations before any
external schedule is changed.

The replay verifier checks the full modeled event timeline and independently checks
each required transport against its replayed world revision. For a successful repair
the report includes the exact candidate and all required operation IDs, and it attaches
a digest of the serialized revision. The built-in adapter returns UNKNOWN for geometry
completion strictly inside transport because canonical replay supplies only a
start-of-operation snapshot. A custom verifier can support a richer model through the
existing protocol. Non-modeled physical constraints such as structural loads, lifting,
and overhead clearances require separate verification.

## Outcome and budget

The canonical outcome distinguishes verified repair, encoded solver infeasibility,
timeout and unresolved. The trace records CP-SAT's `OPTIMAL` and `FEASIBLE` statuses
separately. `OPTIMAL` applies to the encoded objective and the supplied sound cuts.
Verification failures with unknown reachability leave the repair unresolved unless
another required operation independently certifies a conflict with the candidate.
Iteration exhaustion is unresolved. The wall-clock deadline is shared with CP-SAT
and the built-in planner. Replay, trajectory verification and third-party verifier
calls are synchronous, so an overrun can be reported on return but cannot interrupt
a blocking component.

## Runnable synthetic integration

```sh
python -m pytest tests/optimization/test_schedule_repair.py -q
```

The two-corridor example computes the baseline obstruction and all proper-subset
witnesses using synthetic corridor geometry. Independent replay and continuous
axis-aligned rectangle sweeps verify the proposal. With a delivery from second 3 to 5,
wall penalties 2 and 3 points per second, the optimizer postpones wall 1 to second 5
for a score of 11. With two deliveries and a temporary opening priced at 2 points,
the optimizer keeps the walls at their assigned starts, opens the modeled corridor,
and restores the wall after both deliveries. The extra second of makespan gives a
score of 3. Both results are compared with exhaustive enumeration.

Measured on x86-64 Cloud, Python 3.12.14, OR-Tools 9.15.6755, one solver worker.
Thirty warm runs per synthetic case, excluding scenario setup and exhaustive
enumeration. Times are milliseconds. End-to-end includes model building, solve,
cut generation and independent verification.

| Scenario | Median | p95 | Median CP-SAT | Median verification | Iterations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single wall | 2.664 | 2.969 | 1.022 | 0.703 | 2 |
| Two corridors | 3.293 | 4.697 | 1.567 | 0.835 | 2 |
| Three corridors | 4.199 | 5.083 | 1.980 | 1.181 | 2 |
| Temporary opening | 8.321 | 14.188 | 5.567 | 1.638 | 2 |
| Opening with declared route | 7.295 | 8.407 | 4.633 | 1.408 | 2 |
