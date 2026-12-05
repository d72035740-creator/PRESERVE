# PRESERVE — Presentation Source Material (9 Slides)

Kaya AI Grand Challenge 2026 — Track 02 (Contextual Intelligence)

---

## Slide 1: Title — PRESERVE
- **PRESERVE**: Predictive Reachability Engine for Spatial Execution, Risk and Verified Environments
- *Tagline*: **Don't build yourself into a dead end.**
- *Track*: Kaya AI Grand Challenge 2026, Track 02 — Contextual Intelligence

## Slide 2: The Physical Access Debt Problem
- Construction schedules track time, cost, and precedence—but ignore evolving 2D/3D physical access.
- **Collective Blocking**: Partition Wall A alone leaves a route; Partition Wall B alone leaves a route; together they trap switchgear delivery (**order-2 access debt**).
- Standard schedulers and point-robot proxies miss swept-footprint collisions, rotation constraints, and unverified `UNKNOWN` space.

## Slide 3: System Architecture & Mathematical Invariants
- **Pipeline**: Evidence-Gated Perception (`OpenCVBackend` / `Geo3DPerceptionBackend`) → Conservative World Fusion → SE(2) Lattice Planner + Independent Swept-Motion Verifier → Temporal Replay & Minimal Cut-Set Discovery → CP-SAT Repair + Independent Schedule Revalidation → Human Approval Gate.
- **Core Invariants**:
  1. Failed search = `UNKNOWN` (never fabricated as obstruction).
  2. Continuous SE(2) swept-footprint verification required for feasibility.
  3. `FREE`, `OCCUPIED`, and `UNKNOWN` strictly distinct; unreviewed hypotheses never become `FREE`.
  4. Inclusion-minimal blocking cut-sets with proper-subset feasibility witnesses.

## Slide 4: Evidence-Gated & Geo3D Perception + DV-NBV
- `Geo3DPerceptionBackend` implements `PerceptionBackend` with runtime `torch`/CUDA capability detection and CPU deterministic fallback.
- Unreviewed neural/monocular hypotheses (`inferred_footprints`) map to `UNKNOWN` until `CaptureReview`.
- **DV-NBV (`DecisionValueNBV`)**: Ranks obstacle-free camera viewpoints by expected reduction in decision-relevant `UNKNOWN` reachability uncertainty.

## Slide 5: Collective Blocking & Independently Revalidated Repair
- `BlockingSetDiscovery` enumerates order-1, order-2, and bounded higher-order cut-sets with counterfactual world-revision provenance.
- `CpSatScheduleOptimizer` encodes disjunctive conflicts and mitigation options, then `ReplayScheduleVerifier` independently replays every required operation before returning `VERIFIED_REPAIR`.

## Slide 6: Unified FastMCP Server & Contextual Intelligence
- `python -m preserve.mcp` exposes **6 typed FastMCP tools**: `ingest_site_observation`, `check_equipment_reachability`, `discover_access_debt`, `repair_schedule`, `evaluate_construction`, `rank_next_best_views`.
- LLMs/VLMs are strictly bounded to structured field extraction (`Proposal`) and grounded explanation—never setting solver constraints or bypassing verification.
- Every tool emits `ToolTelemetry` and `EvidenceReference` provenance; external schedules require explicit human approval.

## Slide 7: Interactive Engineering Workbench
- Streamlit + Plotly application (`streamlit run ui/app.py`):
  - Metric Occupancy & Provenance Map
  - SE(2) Trajectory & Swept-Path Audit
  - Minimal Blocking Cut-Set Graph
  - Before/After Gantt & Session-Local Human Approval Gate
  - PreserveBench & Contextual Report Explorer

## Slide 8: PreserveBench-30 Empirical Results (CPU, 17.34 s)
- **Production PRESERVE**: 96.7% verdict accuracy, **0.0% false-feasibility**, **100.0% cut-set recall**, **100.0% repair validity**.
- **Why Baselines Fail**:
  - `point_proxy`: 40.0% false-feasibility
  - `unknown_as_free`: 20.0% false-feasibility
  - `single_activity_blocking`: 16.7% cut-set recall
  - `scheduling_only`: 100.0% false-feasibility, 0.0% repair validity

## Slide 9: Scope, Disclosures & Readiness
- **Honest Scope**: Planar SE(2) reachability; overhead clearance, structural loading, and crane lifting are explicitly reported as unresolved.
- **Verification**: `181 passed, 1 skipped` (`pytest`), `ruff` clean, `mypy --strict` clean across 50 source files, reproducible CPU benchmarks, and ready-to-run `mcp.json`.
