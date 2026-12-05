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

A* orders lattice nodes using translation distance and shortest yaw distance
scaled by the maximum footprint radius. The search cost adds translation and
scaled rotation. These terms lower-bound the corresponding costs under the
continuous interpolation model. The planner takes the first accepted exact
goal connector and may attempt a direct connection before lattice search, so
it makes no optimality or completeness claim. Search checks translation with
a swept convex hull when it can and screens other edges with bounded uniform
samples. An expansion budget is shared by both occupancy modes and a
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
endpoints. Together these are sufficient obstruction tests. They can miss
barriers formed by other arrangements or footprints without a centered disk.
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

### Measured synthetic scenarios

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
