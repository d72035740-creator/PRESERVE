# PreserveBench-30

**PreserveBench-30** is a deterministic, 30-scenario CPU benchmark suite evaluating PRESERVE's end-to-end physical reachability, access-debt discovery, and schedule-repair pipeline against five targeted ablations/baselines.

## Scenario Categories (6 scenarios each, 30 total)

1. **`narrow_corridor_rotation` (`corridor-01`..`corridor-06`)**: Narrow doorways and corridors requiring rigid-body SE(2) yaw rotation or certifying infeasibility when equipment width exceeds portal clearance.
2. **`collective_blocking` (`collective-01`..`collective-06`)**: Multi-route collective blocking with order-2 (two-corridor) and order-3 (three-corridor) minimal cut-sets.
3. **`unknown_occluded` (`unknown-01`..`unknown-06`)**: Occluded goals and unobserved corridor bands testing Invariant 3 (`FREE` vs. `OCCUPIED` vs. `UNKNOWN`).
4. **`swept_collision` (`swept-01`..`swept-06`)**: Endpoint-clear scenarios where intermediate-pose swept collisions determine feasibility (Invariant 2).
5. **`schedule_repair` (`repair-01`..`repair-06`)**: Schedule repair with activity deferrals, `MitigationOption` temporary openings/restorations, and `equipment_windows` testing Invariant 6 (scheduling-only vs. independently revalidated repair).

## Methods Compared

- **`production`**: `LatticeMotionPlanner` (SE(2) with rotation) + `SweptMotionVerifier` + `BlockingSetDiscovery` (order-2/order-3) + `CpSatScheduleOptimizer` + `ReplayScheduleVerifier`.
- **`point_proxy`**: Shrinks equipment footprint to a `0.1 mm` square and ignores heading; trajectories are audited against the original equipment and world.
- **`unknown_as_free`**: Rewrites `OccupancyState.UNKNOWN` cells to `FREE` before planning; trajectories are audited against the original world.
- **`no_rotation`**: Disables in-place yaw rotation (`allow_rotation=False`).
- **`single_activity_blocking`**: Limits `BlockingSetDiscovery` to `max_order=1`.
- **`scheduling_only`**: Solves `SchedulingModel` with OR-Tools CP-SAT without physical reachability cuts or independent replay verification.

## Reproduce

Run the full 30-scenario suite on CPU:

```sh
python -m benchmarks.preservebench30.run --output benchmarks/preservebench30/artifacts
```

Run a subset by scenario ID or category:

```sh
python -m benchmarks.preservebench30.run --output /tmp/pb30-subset --scenarios corridor-01,unknown-01,repair-01
python -m benchmarks.preservebench30.run --output /tmp/pb30-repair --category schedule_repair
```

Run the PreserveBench-30 test suite:

```sh
python -m pytest tests/evaluation/test_preservebench30.py -q
```

## Committed Artifacts

- [SUMMARY.md](artifacts/SUMMARY.md)
- [results.json](artifacts/results.json)
- [results.csv](artifacts/results.csv)

## Honest Scope Disclosures

- All 30 scenarios are synthetic planar SE(2) construction layouts using SI meter and second units.
- Overhead clearance, structural floor loading, and crane/lifting dynamics are outside the planar model scope.
- Reported timings reflect single-threaded CPU execution (`num_search_workers=1`, planning cache disabled) on the recorded hardware/software environment in `results.json`.
- No LLM/VLM calls or GPU-dependent perception models are executed in this CPU suite.
