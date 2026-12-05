# PRESERVE Shared Integration Contract

This contract governs all parallel engineering workstreams (`A1`–`A5`) branched from `common/takeover`.
No workstream may invent competing canonical schemas; all wire models live in `src/preserve/schemas/` and protocol boundaries in `src/preserve/interfaces.py`.

## 1. Canonical World-Model Interfaces

- **Schemas**: `preserve.schemas` (`SpatialObservation`, `SpatialWorldState`, `MetricGrid`, `OccupancyState`, `Polygon2D`, `EquipmentSpec`, `EquipmentOperation`, `Trajectory`, `TrajectoryVerificationReport`, `ReachabilityResult`, `ObstructionCertificate`, `ConstructionActivity`, `Schedule`, `BlockingCutSet`, `MitigationOption`, `ScheduleRepairPlan`, `ScheduleRevalidationReport`, `EvidenceReference`, `UncertaintyReport`, `ToolTelemetry`).
- **Protocols** (`preserve.interfaces`):
  - `PerceptionBackend.observe(source, calibration) -> SpatialObservation`
  - `ObservationFusion.fuse(observations, prior=None) -> SpatialWorldState`
  - `MotionPlanner.assess(query, *, timeout_s) -> ReachabilityResult`
  - `TrajectoryVerifier.verify(query, trajectory) -> TrajectoryVerificationReport`
  - `TemporalSimulator.before_operation(initial, schedule, operation) -> SpatialWorldState`
  - `BlockingSetDiscovery.discover(initial, schedule, operations, *, max_order, timeout_s) -> AccessDebtAssessment`
  - `ScheduleOptimizer.repair(initial, baseline, operations, access_debt, mitigations, *, timeout_s) -> RepairOutcome`
  - `ScheduleVerifier.revalidate(initial, candidate, operations) -> ScheduleRevalidationReport`
  - `ActivePerception.rank_views(query, result) -> tuple[CameraViewCandidate, ...]`

## 2. Scene and Schedule Versioning

- Every `SpatialObservation` carries `observation_id`, `captured_at` (aware UTC/offset datetime), and `calibration` / `scene_version` provenance.
- Every `SpatialWorldState` carries `world_id` and a strictly positive `revision` integer (`PositiveInt`). Distinct states of the same world (including counterfactual replays from `TemporalSimulator.before_operation`) must assign distinct `revision` values and preserve `supporting_observation_ids`.
- `MotionQuery` binds `world`, `operation`, and `model_id` (`Identifier`), enforcing `operation.frame_id == world.occupancy.frame_id`.
- `Schedule` validates placed `ConstructionActivity` entries, unique IDs, time windows `[start_s, finish_s)`, and temporal precedence.

## 3. Public Service Methods

- **Perception**: `preserve.perception.backend.OpenCVPerceptionBackend` (CPU baseline) and `preserve.perception.geo3d.Geo3DPerceptionBackend` (A1), both implementing `PerceptionBackend`.
- **World Model**: `preserve.world_model.fusion.ConservativeObservationFusion` implementing `ObservationFusion`.
- **Planning & Verification**: `preserve.planning.HybridAStarPlanner` (`MotionPlanner`) and `preserve.planning.SweptTrajectoryVerifier` (`TrajectoryVerifier`).
- **Temporal & Access Debt**: `preserve.temporal.TimelineSimulator` (`TemporalSimulator`) and `preserve.temporal.MinimalBlockingSetDiscovery` (`BlockingSetDiscovery`).
- **Optimization & Schedule Replay**: `preserve.optimization.CPSATScheduleOptimizer` (`ScheduleOptimizer`) and `preserve.optimization.IndependentScheduleVerifier` (`ScheduleVerifier`).
- **Active Perception (A2)**: `preserve.active_perception.dv_nbv.DecisionValueNBV` implementing `ActivePerception`.
- **Contextual AI**: `preserve.ai.service.ContextualService.evaluate(request, *, timeout_s, cancelled)`.
- **Unified MCP Server (A3)**: `preserve.mcp.server` (`python -m preserve.mcp`) exposing `ingest_site_observation`, `check_equipment_reachability`, `discover_access_debt`, `repair_schedule`, `evaluate_construction`, and `rank_next_best_views`.

## 4. Evidence Provenance

- Every input source, image, calibration, observation, world revision, trajectory check, cut-set witness, and schedule replay must be traceable via `EvidenceReference` (with `source_id`, `kind`, `uri`/`summary`, and optional `sha256`).
- `preserve.ai.contracts.EvidenceJob` enforces non-empty `sources` provenance for every populated `JobField`.
- `BlockingCutSet` must carry an `ObstructionCertificate` for the full set and `BlockingSubsetCheck` witnesses for every proper subset.

## 5. Optional Capability Detection

- Core CPU paths (`pydantic`, `shapely`, `numpy`, `scipy`, `ortools`, `opencv-contrib-python-headless`) must run without GPU or network credentials.
- Optional capabilities (`torch`/CUDA for Geo3D neural depth/segmentation, `openai` + `PRESERVE_MODEL_URL` for LLM/VLM, `fastmcp` for MCP, `streamlit`/`plotly` for UI) must be detected cleanly at runtime via explicit capability probes without import-time crashes when extras are absent.
- Unconfigured or unavailable optional capabilities must report explicit capability status rather than fabricating results.

## 6. Geometry Hypotheses vs. Evidence-Supported Geometry

- Unreviewed or model-inferred geometry (`inferred_footprints`, `Proposal(kind="hypothesis")`) must NEVER be promoted directly to navigable `FREE` space or `OCCUPIED` obstacles without explicit human/evidence review (`reviewed_footprints`, `CaptureReview`, or canonical `EvidenceJob` attachment).
- `OccupancyState.FREE`, `OccupancyState.OCCUPIED`, and `OccupancyState.UNKNOWN` must remain strictly distinct.
- Planar homography applies only to verified floor-plane points; occluded and unobserved regions remain `UNKNOWN`.

## 7. Artifact Locations

- Deployable Python modules: `src/preserve/<module>/`
- Unit & integration tests: `tests/<module>/test_<workstream>.py` (distinct filenames per workstream)
- Benchmarks & evaluation scripts/artifacts: `benchmarks/<suite>/`
- Runnable examples: `examples/`
- Streamlit engineering app entry point: `ui/app.py` (with testable helpers in `src/preserve/ui/`)
- Runtime traces (gitignored): `contextual-traces/` or `PRESERVE_TRACE_DIR`

## 8. Runtime Telemetry

- Use `preserve.schemas.ToolTelemetry` (timestamp, `elapsed_s`, optional `model_id`, token/cost/device fields) and `preserve.ai.contracts.ModelCall` / `TraceEvent`.
- Report actual measured wall-clock latency, model IDs, token counts, and estimated USD cost (or `None` when pricing/usage is unavailable). Never fabricate telemetry.

## 9. Human Approval

- Optimization and Contextual AI are strictly advisory / read-only with respect to external schedules.
- `Report.approval` uses `"pending"` when a `VERIFIED_REPAIR` candidate is ready for human review, and `"not_requested"` otherwise.
- No MCP tool or UI action may mutate an external schedule without explicit human approval recorded in the workflow.

## 10. Mathematical Verdict Semantics

- `FEASIBLE_UNDER_MODEL` (`VERIFIED_PATH`): requires a `Trajectory` and a passing `TrajectoryVerificationReport` from `TrajectoryVerifier.verify` with matching `trajectory_id` and `PlanningContext`.
- `CERTIFIED_INFEASIBLE_UNDER_MODEL` (`VERIFIED_OBSTRUCTION`): requires a sound `ObstructionCertificate` (not merely discrete search exhaustion).
- `UNKNOWN`: must report the specific `PlanningTerminationReason` (timeout, search exhaustion, discretization limit, missing evidence, unsupported geometry, or failed verification).
- `RepairStatus.VERIFIED_REPAIR`: requires `ScheduleRevalidationReport` from `ScheduleVerifier.revalidate` confirming every required `EquipmentOperation` against its counterfactual world revision. Solver timeout (`TIMEOUT`) and proven model infeasibility (`SOLVER_INFEASIBLE`) must remain distinct.
