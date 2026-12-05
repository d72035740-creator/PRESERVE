# PRESERVE

**Predictive Reachability Engine for Spatial Execution, Risk and Verified Environments**

**Don't build yourself into a dead end.**

PRESERVE connects calibrated site observations with construction schedules to detect when activities collectively eliminate physical equipment access (physical access debt) and to propose schedule repairs that are independently revalidated before human approval. Built for **Kaya AI Grand Challenge 2026 — Track 02 (Contextual Intelligence)**.

## Key Capabilities

- **Evidence-Gated Metric & Geo3D Perception** (`preserve.perception`): OpenCV ArUco/homography CPU baseline (`OpenCVBackend`) and `Geo3DPerceptionBackend` with runtime `torch`/CUDA capability detection (`geo3d_capabilities()`). Keeps `FREE`, `OCCUPIED`, and `UNKNOWN` strictly distinct; unreviewed neural/geometric hypotheses never become navigable `FREE` space without review.
- **SE(2) Motion Planning & Independent Swept-Path Verification** (`preserve.planning`): Lattice SE(2) planner (`LatticeMotionPlanner`) paired with an independent continuous swept-footprint verifier (`SweptMotionVerifier`). A failed search is reported as `UNKNOWN`, never fabricated as an obstruction.
- **Temporal Replay & Minimal Collective-Blocking Discovery** (`preserve.temporal`): Counterfactual world replay (`TemporalSimulator`) and order-bounded inclusion-minimal blocking cut-set discovery (`BlockingSetDiscovery`) with proper-subset feasibility witnesses.
- **CP-SAT Schedule Repair & Independent Revalidation** (`preserve.optimization`): Disjunctive conflict & mitigation scheduling (`CpSatScheduleOptimizer` / `CPSATScheduleOptimizer`) followed by independent full-schedule replay (`ReplayScheduleVerifier` / `IndependentScheduleVerifier`).
- **Decision-Value Next-Best-View Active Perception** (`preserve.active_perception`): `DecisionValueNBV` ranks obstacle-free camera viewpoints by expected reduction in decision-relevant `UNKNOWN` reachability uncertainty.
- **Contextual AI & Unified FastMCP Server** (`preserve.ai`, `preserve.mcp`): Typed 6-tool FastMCP stdio server (`ingest_site_observation`, `check_equipment_reachability`, `discover_access_debt`, `repair_schedule`, `evaluate_construction`, `rank_next_best_views`) with `ToolTelemetry`, `ProvenanceAudit`, and read-only human-approval gates.
- **Interactive Engineering Application** (`ui/app.py`, `preserve.ui`): Streamlit + Plotly workbench for occupancy/provenance inspection, SE(2) trajectory sweep, blocking cut-sets, before/after Gantt with session-local approval, and benchmark exploration.
- **PreserveBench-30 & Real-Dataset Evaluation** (`benchmarks/preservebench30/`, `benchmarks/evaluation/`): Reproducible 30-scenario benchmark comparing production PRESERVE against 5 baselines/ablations, plus TUM RGB-D and Rohbau3D reference evaluations.

## Installation & Quick Verification

Use Python 3.11 or 3.12:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev,cv,planning,optimization,ai,mcp,ui]'
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m mypy
```

## Reproduction Commands

```sh
# 1. Signature end-to-end collective-blocking & schedule repair demo
python -m examples.signature_demo

# 2. Contextual AI switchgear evaluation (deterministic, no API key required)
python -m examples.contextual_switchgear --trace-dir /tmp/preserve-traces

# 3. PreserveBench-30 full benchmark suite (outputs JSON, CSV, and SUMMARY.md)
python -m benchmarks.preservebench30.run --output /tmp/preservebench30-run

# 4. Unified FastMCP stdio server (6 typed tools)
python -m preserve.mcp

# 5. Interactive Streamlit + Plotly engineering application
streamlit run ui/app.py
```

## PreserveBench-30 Benchmark Results (Actual CPU Run)

Measured across 30 deterministic planar SE(2) scenarios (`17.34 s` total CPU runtime, `benchmarks/preservebench30/artifacts/SUMMARY.md`):

| Method | Scenarios | Verdict Accuracy | False-Feasibility Rate | Cut-Set Recall | Repair Validity | Mean Latency | Median Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `production` | 30 | 96.7% | 0.0% | 100.0% | 100.0% | 65.4 ms | 0.7 ms |
| `point_proxy` | 30 | 83.3% | 40.0% | — | — | 7.6 ms | 1.6 ms |
| `unknown_as_free` | 30 | 76.7% | 20.0% | — | — | 25.5 ms | 0.5 ms |
| `no_rotation` | 30 | 80.0% | 0.0% | — | — | 12.3 ms | 0.5 ms |
| `single_activity_blocking` | 12 | — | — | 16.7% | — | 445.1 ms | 405.0 ms |
| `scheduling_only` | 6 | — | 100.0% | — | 0.0% | 1.0 ms | 0.9 ms |

## Documentation

- [Architecture and integration](docs/ARCHITECTURE.md)
- [Shared integration contract](docs/INTEGRATION_CONTRACT.md)
- [Data contracts and units](docs/DATA_CONTRACTS.md)
- [Mathematical invariants](docs/MATHEMATICAL_INVARIANTS.md)
- [Model and dataset disclosures](docs/MODEL_AND_DATASET_DISCLOSURES.md)
- [Sub-5-minute demo walkthrough](docs/DEMO_WALKTHROUGH.md)
- [Presentation slides (8–10 slide deck)](docs/PRESENTATION_SLIDES.md)
- [Submission checklist](docs/SUBMISSION_CHECKLIST.md)
- [Progress manifest](docs/PROGRESS_MANIFEST.md)
- [Engineering and branch conventions](AGENTS.md)
