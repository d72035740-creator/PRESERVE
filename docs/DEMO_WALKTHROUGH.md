# PRESERVE — Sub-5-Minute Demonstration Walkthrough (4:30)

Target duration: **4 minutes 30 seconds** (strictly under the 5-minute Kaya AI Grand Challenge 2026 Track 02 limit).

## 0:00 – 0:45 | Problem & Core Invariant ("Don't Build Yourself Into a Dead End")
- **Show**: Slide 1–2 (`docs/PRESENTATION_SLIDES.md`) and the two-corridor switchgear layout in the Streamlit UI (`streamlit run ui/app.py`).
- **Narrate**: Construction schedules often treat activities as independent of physical delivery corridors. Installing Partition Wall A alone leaves Corridor B open; installing Wall B alone leaves Corridor A open. Installing both before the switchgear delivery creates an **order-2 physical access debt**.
- **Point out**: `FREE`, `OCCUPIED`, and `UNKNOWN` remain strictly distinct; unreviewed visual hypotheses never become navigable `FREE` space.

## 0:45 – 1:45 | Live Collective-Blocking & CP-SAT Schedule Repair
- **Run**:
  ```sh
  python -m examples.signature_demo
  ```
- **Show**:
  - `Baseline FEASIBLE_UNDER_MODEL`
  - `Scheduled CERTIFIED_INFEASIBLE_UNDER_MODEL`
  - `Minimal blocking set ['wall-A', 'wall-B']` (with proper-subset feasibility witnesses)
  - `Revalidated FEASIBLE_UNDER_MODEL` (Wall B deferred, switchgear delivered safely, independently replayed)
- **Show in UI**: Before/After Gantt tab and SE(2) swept-footprint trajectory tab, plus the **session-local Human Approval Gate** (`approval="pending"` -> explicit human review; external schedules are never mutated automatically).

## 1:45 – 2:45 | Evidence Gating, Geo3D Perception & DV-NBV Active Perception
- **Show**:
  - `Geo3DPerceptionBackend` (`src/preserve/perception/geo3d.py`) capability probe (`cpu-deterministic` vs `torch-neural`) and evidence gating (`inferred_footprints` remain `UNKNOWN` until `CaptureReview`).
  - `DecisionValueNBV` (`src/preserve/active_perception/dv_nbv.py`) ranking camera viewpoints in `FREE` space toward bottleneck `UNKNOWN` cells when reachability is unresolved.

## 2:45 – 3:45 | Unified FastMCP Server & Contextual AI
- **Run**:
  ```sh
  python -m examples.contextual_switchgear --trace-dir /tmp/preserve-traces
  ```
- **Show**: `mcp.json` and the 6 typed FastMCP tools (`ingest_site_observation`, `check_equipment_reachability`, `discover_access_debt`, `repair_schedule`, `evaluate_construction`, `rank_next_best_views`) with `ToolTelemetry` and `ProvenanceAudit`.

## 3:45 – 4:30 | PreserveBench-30 Results & Honest Scope
- **Show**: `benchmarks/preservebench30/artifacts/SUMMARY.md` and the Benchmark Explorer tab in `ui/app.py`:
  - `production`: **96.7% verdict accuracy**, **0.0% false-feasibility rate**, **100.0% cut-set recall**, **100.0% repair validity** across 30 scenarios in **17.34 s** CPU.
  - Baselines fail where invariants are dropped: `point_proxy` (40.0% false-feasibility), `unknown_as_free` (20.0% false-feasibility), `scheduling_only` (100.0% false-feasibility, 0.0% repair validity), `single_activity_blocking` (16.7% cut-set recall).
- **Close**: Planar SE(2) scope (overhead clearance, lifting, and structural loading explicitly disclosed as unresolved).
