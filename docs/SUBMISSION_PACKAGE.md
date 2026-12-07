# Historical submission package

[Current industrial integration and evidence](../submission/INDUSTRIAL.md). The results below retain their original scope.

**Competition**: Kaya AI Grand Challenge 2026 — Track 02 (Contextual Intelligence)
**Repository**: `https://github.com/d72035740-creator/PRESERVE`
**Release Branch**: `round-1/release`

## 1. Competition Problem Statement
Construction schedules treat activities as independent of evolving physical access. Individual-activity checks miss **collective blocking** (physical access debt): Partition Wall A alone leaves a delivery route open, Partition Wall B alone leaves an alternate route open, but installing both before switchgear delivery eliminates all feasible SE(2) paths.

## 2. Technical Innovation
PRESERVE couples **evidence-gated spatial perception**, **SE(2) swept-footprint verification**, **counterfactual temporal replay**, **inclusion-minimal blocking cut-set discovery**, **counterexample-guided CP-SAT schedule repair**, **schedule-aware Decision-Value Next-Best-View (DV-NBV)**, and a **16-tool FastMCP server** with strict human-approval gates.

## 3. System Architecture
See [docs/ARCHITECTURE.md](ARCHITECTURE.md) and [docs/INTEGRATION_CONTRACT.md](INTEGRATION_CONTRACT.md). All modules communicate through canonical Pydantic v2 wire contracts in `src/preserve/schemas/` (`strict=True`, SI units) and structural `Protocol` boundaries in `src/preserve/interfaces.py`.

## 4. Neural Reconstruction (`antigravity/geo3d`)
- `Geo3DPerceptionBackend` (`src/preserve/perception/geo3d.py`) and `SequentialNeuralRunner` (`src/preserve/perception/neural_models.py`) for `DA3-BASE`, `DA3-SMALL`, `Ruicheng/moge-2-vitb-normal`, and `nvidia/segformer-b2-finetuned-ade-512-512`.
- `RejectionWaterfall` (`src/preserve/perception/waterfall.py`) instruments all 11 acceptance stages and fixes optical-axis $Z$ vs. Euclidean range $r$, `w2c` vs. `c2w` extrinsics, resized intrinsics, and upward floor normals.
- `reconstruct_spatial_world` (`src/preserve/perception/reconstruction.py`) separates `NeuralHypothesisMap`, `ExploratoryPlanningWorld` (`provisional=True`), and `EvidenceSupportedWorld` (with volumetric overhang conflict downgrading).

## 5. Decision-Value Active Perception (`antigravity/decision-intelligence`)
- `DecisionValueNBV` (`src/preserve/active_perception/dv_nbv.py`) and `CounterfactualDVNBV` (`src/preserve/active_perception/counterfactual_nbv.py`) generate distinct optimistic SE(2) trajectories, cluster `UNKNOWN` bottlenecks, evaluate isolated `FREE` vs. `OCCUPIED` counterfactual schedules, and rank diverse camera viewpoints without uncalibrated probabilities.

## 6. Higher-Order Access Debt (`preserve.temporal`)
- `BlockingSetDiscovery` (`src/preserve/temporal/debt.py`) discovers inclusion-minimal blocking sets (verified for orders 1–4 in `tests/temporal/test_higher_order_discovery.py`) with all $2^k - 1$ proper-subset feasibility witnesses.

## 7. Counterexample-Guided Schedule Repair (`preserve.optimization`)
- `CpSatScheduleOptimizer` + `ReplayScheduleVerifier` (`src/preserve/optimization/repair.py`) exclude unresolved mid-transport candidates without treating them as infeasible, continuing to explore later verified schedules (`PhysicalOptimality.BEST_VERIFIED_WITH_UNRESOLVED` vs. `PROVEN_OPTIMAL_UNDER_MODEL`).

## 8. Experimental Results (Actual Measured Runs)
- **PreserveBench-30** (`benchmarks/preservebench30/artifacts/SUMMARY.md`, 17.34 s CPU):
  - `production` (30 scenarios): `96.7%` verdict accuracy, `0.0%` false-feasibility rate, `100.0%` cut-set recall, `100.0%` repair validity.
  - Baselines: `point_proxy` (`40.0%` false-feasibility), `unknown_as_free` (`20.0%` false-feasibility), `no_rotation` (`80.0%` accuracy), `single_activity_blocking` (`16.7%` cut-set recall), `scheduling_only` (`100.0%` false-feasibility, `0.0%` repair validity).
- **Decision-Intelligence Comparative Eval** (`benchmarks/decision_intelligence/artifacts/SUMMARY.md`, `SYNTHETIC_ORACLE`):
  - `random`: `25.0%` resolution (`3.00` mean views); `max_unknown_coverage`, `geometric_bottleneck`, `schedule_aware_dv_nbv`: `100.0%` resolution (`2.00` mean views).
- **Geo3D Evaluation** (`benchmarks/geo3d/artifacts/geo3d_eval.json`): `0.0%` false-free rate, `14` overhang conflicts flagged, `1.0` hypothesis occupancy precision/recall at `min_confidence <= 0.5`.

## 9. MCP Integration & Command Center Application
- **Unified FastMCP Server** (`python -m preserve.mcp`, `mcp.json`): 16 typed tools with `ProjectStore` session isolation, path-traversal guards, `asyncio.Semaphore(4)`, `stdio` / `streamable-http` / `sse` transports, `GeminiProvider` + `CompatibleProvider`, remote-transmission privacy gate, and prompt-injection defense.
- **Engineering Command Center** (`streamlit run ui/app.py`): 7-tab Streamlit + Plotly workbench verified via `AppTest` and live browser QA.

## 10. Limitations & Final Technical Audit
- **Planar Scope**: SE(2) reasoning covers rigid-body floor translation and yaw; overhead clearance, structural loading, and crane lifting remain outside model scope.
- **Unresolved External Dependencies**:
  - `802280ab30be8a94074d8a33e80db1342c25349c` was absent from remote Git objects (replaced cleanly on `antigravity/geo3d`).
  - No external `GEMINI_API_KEY` or local Ollama server with weights is configured on this host (live HTTP loopback verified; deterministic fallback verified).
  - Unauthenticated HF Hub downloads throttled at `~14–35 kB/s`, so downloaded checkpoint weights (`DA3`, `MoGe-2`, `SegFormer-B2`) were not run end-to-end (`torch 2.6.0+cu124` CUDA smoke test passed on RTX 3050 Mobile).
  - `PRESERVE_TUM_FLOOR_RUN` external dataset bundle is unset (`1 skipped` test).
  - `git push` to GitHub requires interactive/configured repository credentials.
