# Sprint 1B planar reachability

Use `LatticeMotionPlanner.assess(query, timeout_s=...)` with the canonical
`MotionQuery`. Use `assess_detailed` for per-search counts, elapsed time,
diagnostics, and an optimistic route indicator. `SweptMotionVerifier.verify`
also accepts a separately supplied canonical trajectory. The default model ID
is `holonomic-se2-v1`. Use the same `PlanarModel` in both components and
assign a distinct versioned ID when defining a different policy for downstream
consumers. An injected verifier is a trusted implementation of the same policy.
It must include the exact trajectory evidence produced by
`preserve.planning.verifier.trajectory_evidence`.

## Motion and occupancy

The pose translates the footprint's local origin and rotates its polygon
counterclockwise. The reference point may lie outside the material, including
in a hole. Polygon holes are preserved. The world is static throughout the
move. Its rectangular workspace is the occupancy grid extent. Both occupied
cells and polygon obstacles are closed sets. A footprint must stay strictly
inside the workspace and strictly farther than the configured clearance from
the boundary, known obstacles and unknown cells. Unknown cells are permitted
only during optional optimistic search. The returned result preserves source
assumptions, unknown region IDs and empirical uncertainty. The detailed
assessment reports whether optimistic search found a candidate route. Such a
candidate cannot accompany a feasible verdict.

The planar model assumes holonomic translations in either direction, including
sideways relative to yaw. At each lattice node the search can translate along
either world axis in either direction, or rotate in place by one angular bin
when enabled. The start anchors the lattice. The requested angular step is an
upper bound on the bin width, rounded to a full circle with at least three
bins to avoid ambiguous half-turn primitives. Exact goal connectors allow
straight translations at arbitrary headings and, when enabled, in-place
rotations. Search can try translation and rotation in either order. The
independent verifier supports the canonical linear translation plus shortest
signed yaw interpolation, including simultaneous movement if rotation is
enabled. A half-turn interpolates in the negative direction.

A* orders lattice nodes using a translation lower bound and shortest yaw
distance scaled by the maximum footprint radius. The translation bound is
the larger of Euclidean distance and Manhattan distance minus the maximum
saving from the final diagonal connector. That connector has length at most
1.5 lattice steps, so it can save at most `(sqrt(2) - 1) * 1.5 * step` relative
to Manhattan motion. The search cost adds translation and scaled rotation. The planner takes the first accepted exact
goal connector and may attempt a direct connection before lattice search, so
it makes no optimality or completeness claim. Search screens an interval
when the sum of its two endpoint gaps above the required margin exceeds the
maximum material-point displacement across it. A violation anywhere in the
interval would require the sum of the two gaps above the margin to be at
most that displacement. If this test is inconclusive, search uses a swept
convex hull for fixed-yaw translation or subdivides the remaining interval
to a bounded depth. Search caches placed-body gaps, directed edge decisions,
and orientation-dependent footprint transforms within each occupancy mode.
Shapely STRtree provides exact-geometry nearest-distance candidates. An expansion budget is shared by both occupancy modes and a
monotonic deadline applies to the whole assessment. Deadline checks are
cooperative. A geometry build, individual GEOS operation, or injected
verification call can overrun the deadline before control returns.

The model covers planar rigid-body handling. The engine reports a declared
minimum turning radius as unsupported. Overhead clearance,
structural loading, lifting, traction, and temporal interactions are outside
the model.

## Independent swept verification

The verifier rebuilds geometry from the source query. It checks the frame,
exact start and goal, every pose, and every swept segment. It uses its own
adaptive midpoint subdivision without the planner's acceptance decisions or
cached geometry. For a normalized segment parameter, let `d` be the total
translation, `a` the signed yaw change, and `R` the maximum distance from the
local origin to the footprint. Every material point moves by at most
`(d + R |a|) |t - s|` between parameter values `t` and `s`, by the triangle
inequality and the rotational arc length. On an interval of width `h`, all
material points remain within `(d + R |a|) h/2` of their midpoint positions.

The verifier measures the midpoint footprint's gap to forbidden geometry
and the workspace boundary. Subtracting the displacement bound gives a lower
bound on clearance throughout the interval. For containment, the midpoint
body must be inside the workspace and material points cannot reach its
boundary under that bound. An interval is accepted only when the lower bound
after the numeric guard strictly exceeds the required margin. Otherwise the
verifier subdivides or rejects the sweep if it cannot prove it within the
depth or time limit. The reported minimum is a lower bound under this model. Reports include a SHA-256 of their
literal canonical trajectory JSON in addition to the canonical identifiers.

The displacement argument is conservative in real arithmetic. Implementation
uses IEEE floating point and GEOS with an added guard of at least 1 nm or 64
ULPs of the scene scale. The guard is a practical tolerance. Formal error
bounds for GEOS predicates are outside this implementation. Unrepresentable grid edges and
unsupported numeric scales are rejected. Use well-conditioned metre-scale
inputs. Survey or calibration error must be accounted for in the modeled
inputs and clearance. Reported empirical uncertainty is carried through
without conversion to a guaranteed error bound.

## Obstruction and unresolved outcomes

Certification uses a permissive continuous problem. It discards unknown
occupancy, required clearance, nonrectangular obstacles, and transport
restrictions. When the footprint contains its local origin in its interior,
the exact squared distance to the nearest ring gives the squared radius of a
centered disk contained in every rotated footprint. Rational arithmetic
checks ring containment and the squared length comparisons on the
represented coordinates.

A disk diameter strictly exceeding a workspace span proves no placement can
fit. Alternatively, the reference point must cross any axis-aligned slice
strictly between its start and goal coordinates. On a selected slice, the
checker subtracts the closed intervals of known occupied rectangles from
the workspace span. If every remaining interval is shorter than the disk
diameter, even this relaxed motion is impossible. The check considers the
midpoint slice and can use a full-span known rectangle elsewhere between the
endpoints. A further test clips known occupied rectangles to the endpoint
slab. It uses an STRtree to find a chain of touching or overlapping closed
rectangles from one perpendicular workspace boundary to the other. Such a
chain contains a continuous crosscut of the workspace separating the two
endpoint sides. A reference point in the interior of the equipment cannot
cross it while avoiding those rectangles. The certificate records the clipped
chain for replay. These are sufficient tests and can miss barriers formed by
other arrangements or footprints without a centered disk.
Endpoint rejection, bounded lattice exhaustion, unsupported geometry,
verification failure, and timeout remain unresolved in the absence of a
certificate.

## Reproduce

After installing `.[dev]`, run from the repository root.

```sh
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m mypy
PYTHONPATH=tests python benchmarks/sprint_1b_planning.py --repeats 3
```

The benchmark uses synthetic geometries in `tests/planning/scenarios.py`.
Analytic obstructions and independently specified waypoints provide ground
truth for selected scenarios. Property tests vary translations, orientations,
thin obstacle locations and aperture widths.

### Sprint 1B reference measurements at `0adef01`

Median wall-clock time from three runs on an x86-64 AMD EPYC 7763 Cloud
executor with Python 3.12.14, Shapely 2.2.0, and GEOS 3.14.1. Planner times
include geometry setup and independent verification when a candidate is found.
Expansion and edge counts are from the first run.

| Planner scenario | Termination | Median ms | Conservative expansions / edges | Optimistic expansions / edges |
| --- | --- | ---: | ---: | ---: |
| Wide straight | Verified path | 2.248 | 0 / 1 | — |
| Narrow workspace | Verified obstruction | 0.254 | — | — |
| Narrow polygon corridor | Verified obstruction | 0.466 | — | — |
| L-shaped turn | Verified path | 91.612 | 145 / 436 | — |
| Alternative routes | Verified path | 3237.818 | 2510 / 4532 | — |
| Only lower alternative | Verified path | 2461.847 | 2268 / 3979 | — |
| Fully blocked | Verified obstruction | 0.307 | — | — |
| Occluded corridor | Missing evidence | 2055.816 | 1076 / 2012 | 0 / 1 |
| Invalid start | Verification failed | 0.514 | 0 / 0 | — |
| Invalid goal | Verification failed | 0.431 | 0 / 0 | — |
| Zero-second budget | Timeout | 0.012 | — | — |

The standalone verifier rejected intermediate rotation collision in a median
0.498 ms and translation tunneling in a median 0.521 ms. The test suite also
uses a controlled clock to trigger timeout during lattice expansion.


## Evidence reuse and integration

The planner has a bounded per-instance LRU cache for independently verified
trajectories and certified obstructions. Its key is the complete canonical
query serialization plus the model and search settings. The query includes
all world fields, occupied and unknown cells, obstacle polygons, provenance
and uncertainty, equipment dimensions, operation poses, frame and revision.
This also invalidates evidence when a producer supplies changed data under
the same revision. A cache hit returns the original matching evidence and
records lookup latency with no search counts. Unresolved verdicts are
evaluated afresh. Calls with a custom verifier bypass the cache. Set
`cache_capacity=0` to disable reuse.

Sprint 1A producers supply their validated `SpatialWorldState` directly as
`MotionQuery.world`. The planner consumes the canonical occupancy grid,
polygons, frame and uncertainty from that snapshot. A producer can also
exchange it using the canonical JSON schema. The example uses a synthetic
producer snapshot to demonstrate this boundary and avoids dependencies on a
specific Sprint 1A backend.

Run `python -m examples.two_corridor_integration` from the repository root.
The example gives Sprint 1C a typed `BlockingCutSet` with independent
witnesses for baseline and both singleton subsets. Its staggered walls form
a continuous crosscut only when both are in place. It gives Sprint 1D two
candidate `ScheduleRepairPlan` values. Each delays one wall until after
delivery and replays completed additions at the operation start before
independent swept-motion verification. Replay is specific to these additive
fixture effects.

To reproduce the alternative-route profile and compare cold and warm
execution against the predecessor in the same Python environment:

```sh
old_checkout=$(mktemp -d /tmp/preserve-sprint-1b.XXXXXX)
git archive 0adef01 | tar -x -C "$old_checkout"
PYTHONPATH="$old_checkout/src:$old_checkout/tests" python benchmarks/sprint_1b1_planning.py --profile
PYTHONPATH=tests python benchmarks/sprint_1b1_planning.py --profile
```

Cold samples construct a fresh planner per call. Warm samples repeat the
exact query on a primed planner. At `0adef01` the primed planner still
performs a full search on each call. The optional profile is a separate cold
call and its timings include profiler overhead.

### Sprint 1B.1 performance

Five repeats per mode on the same Cloud executor with Python 3.12.14,
Shapely 2.2.0 and GEOS 3.14.1. Latency is the unprofiled median. Search
counts are from the first run of each mode.

| Alternative-route benchmark | Cold median | Warm median | Cold expansions / edge checks |
| --- | ---: | ---: | ---: |
| `0adef01` | 2595.774 ms | 2668.027 ms | 2510 / 4532 |
| Sprint 1B.1 | 350.609 ms | 0.043 ms | 1454 / 2423 |

The predecessor's cold profile spent 4.114 of 4.367 profiled seconds
in edge checks. Footprint transforms took 2.144 cumulative seconds and
scene gap queries took 1.228. In the updated cold profile, STRtree nearest
queries fell from 25,875 to 3,188 and affine transforms fell from 49,074
to 3,611. The updated cold call took 0.571 seconds with profiling enabled.
The five updated warm calls all hit the exact-query cache and performed
zero search or verification work. Warm latency applies to an in-process
cache hit and includes serialization and lookup. Changed snapshots still
require cold evaluation.
