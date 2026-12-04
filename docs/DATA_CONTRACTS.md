# Data contracts

Public wire models are exported from `preserve.schemas`. Models reject extra fields, non-finite numeric input, and scalar coercion. Python constructors expect tuples, enum instances, and timezone-aware datetimes. Use `model_dump_json()` and `model_validate_json()` for JSON round trips. JSON expresses tuples as arrays, enums as strings, and datetimes as ISO 8601 strings with an offset. Use `model_json_schema()` for adapter definitions. Pydantic cross-field validators also run at ingestion because JSON Schema alone cannot express every invariant.

## Coordinate and time conventions

- Site frames are right-handed, with +x and +y on the floor and +z up. Use metres. Yaw increases counterclockwise from +x and is normalized to radians in `[-π, π)`.
- Polygon rings have implicit closure and distinct vertices. Winding is unrestricted. Holes must lie within the exterior and obey polygon validity. Equipment footprint coordinates are local to the pose reference point, which need not be the centroid.
- A grid's origin is the lower-left corner of cell `[0][0]`. Columns advance in +x and rows in +y. Cell `[row][col]` has centre `origin + resolution × (col + 0.5, row + 0.5)`. Out-of-grid space has no evidence of being free.
- Image pixel coordinates are `(u,v)`, increasing right and down. The documented homography maps undistorted points on the named floor plane to site metres. Apply it only where homogeneous normalization is defined and the point lies on that plane.
- A trajectory is an ordered pose sequence. Each segment uses linear translation and shortest signed yaw interpolation, with a rotation of exactly π resolved as −π. A one-pose trajectory describes a stationary configuration. Represent a longer planned rotation with intermediate poses.
- Schedule times are integer seconds from a shared project epoch. Entries occupy half-open intervals `[start_s, finish_s)`. An activity's effects apply at completion, including before an operation starting at that same instant. Simultaneous noncommuting effects and geometry changes during transport need separate handling or an unresolved verdict. Report telemetry latency in seconds, API cost in USD, and empirical calibration error in metres.

## Public contract groups

| Group | Types and semantics |
| --- | --- |
| Geometry | `MetricPoint`, `PoseSE2`, `Polygon2D`, `EquipmentSpec` with footprint and optional height and turning radius. A recorded height is an input to future clearance verification. |
| Observations | `OccupancyState` records FREE, OCCUPIED, or UNKNOWN. `MetricGrid` has explicit resolution and shape. `SpatialObservation` identifies capture and calibration. `CalibrationEvidence` records the plane, transform, source, and empirical uncertainty. |
| World | `SpatialWorldState` carries world ID, positive revision, grid, optional polygon obstacles with stable IDs, supporting observation IDs, and provenance. The producing module assigns unique revisions for distinct states of the same world. |
| Reachability | `EquipmentOperation` links equipment, poses, frame, and activity. `PlanningContext` binds operation, world revision, frame, and model. `ReachabilityResult` combines `ReachabilityVerdict` and `PlanningTerminationReason` with a `Trajectory` and `TrajectoryVerificationReport`, an `ObstructionCertificate`, or an unresolved reason. |
| Activities | `ConstructionActivity` declares duration, predecessors, availability, penalties, and completion effects. `GeometryTransformation` adds a polygon or removes an obstacle by ID. `Schedule` validates the placed activities, references, windows, and temporal precedence. |
| Conflicts and repairs | `BlockingCutSet` includes a certificate for the full set and `BlockingSubsetCheck` evidence for every proper subset. `MitigationOption` supplies a named additional activity. `ScheduleRepairPlan` includes original and candidate schedules plus `ScheduleRevalidationReport` for the exact candidate and all declared operations. |
| Evidence | `EvidenceReference` identifies and describes a source with optional SHA-256. `UncertaintyReport` records assumptions, unknown regions, and optional evidence-backed empirical error and sample count. `ToolTelemetry` records timestamp and elapsed time with optional model and usage fields. |

## Verdicts

| Verdict | Required evidence |
| --- | --- |
| `FEASIBLE_UNDER_MODEL` | `VERIFIED_PATH`, a trajectory and a successful independent swept-motion report with matching trajectory ID and planning context. |
| `CERTIFIED_INFEASIBLE_UNDER_MODEL` | `VERIFIED_OBSTRUCTION` and a matching certificate with evidence, assumptions, method, and proof summary. |
| `UNKNOWN` | A specific unresolved reason such as timeout, exhaustion, discretization, missing evidence, unsupported geometry, or failed verification. |
