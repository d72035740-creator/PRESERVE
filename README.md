# PRESERVE

**Predictive Reachability Engine for Spatial Execution, Risk and Verified Environments**

**Don't build yourself into a dead end.**

PRESERVE connects calibrated site observations with construction schedules to detect when activities collectively eliminate physical equipment access (physical access debt) and to propose schedule repairs that are independently revalidated before human approval. Built for **Kaya AI Grand Challenge 2026 — Track 02 (Contextual Intelligence)**.

## Key Capabilities

- **Evidence-Gated Metric & Geo3D Perception** (`preserve.perception`): OpenCV ArUco/homography CPU baseline (`OpenCVBackend`) and `Geo3DPerceptionBackend` with runtime `torch`/CUDA capability detection (`geo3d_capabilities()`). Keeps `FREE`, `OCCUPIED`, and `UNKNOWN` strictly distinct; unreviewed neural/geometric hypotheses never become navigable `FREE` space without review.
- **SE(2) Motion Planning & Independent Swept-Path Verification** (`preserve.planning`): Lattice SE(2) planner (`LatticeMotionPlanner`) paired with an independent continuous swept-footprint verifier (`SweptMotionVerifier`). A failed search is reported as `UNKNOWN`, never fabricated as an obstruction.
- **Temporal Replay & Minimal Collective-Blocking Discovery** (`preserve.temporal`): Counterfactual world replay (`TemporalSimulator`) and order-bounded inclusion-minimal blocking cut-set discovery (`BlockingSetDiscovery`) with proper-subset feasibility witnesses.
- **CP-SAT Schedule Repair & Independent Revalidation** (`preserve.optimization`): Disjunctive conflict & mitigation scheduling (`CpSatScheduleOptimizer` / `CPSATScheduleOptimizer`) followed by independent full-schedule replay (`ReplayScheduleVerifier` / `IndependentScheduleVerifier`).
- **Decision-Value Next-Best-View Active Perception** (`preserve.active_perception`): `DecisionValueNBV` scores weighted visibility. `CounterfactualDVNBV` ranks observations by modeled changes to independently verified decisions.
- **Contextual AI & Unified FastMCP Server** (`preserve.ai`, `preserve.mcp`): Typed 19-tool FastMCP stdio server with `ToolTelemetry`, `ProvenanceAudit`, and read-only human-approval gates.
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

## Competition release

The [industrial submission guide](submission/INDUSTRIAL_P0.md) is the entry point for the
Antigravity testbed integration, measured evidence, command center and one-command reproduction.


The Amber-compatible switchgear workflow joins procurement records, a dated schedule and
registered stereo evidence. It emits a hashed decision certificate with minimal-cut witnesses,
independent replay and pending approval.
[Run the switchgear demo and evaluation](submission/AMBER_FINAL.md).
[Prepare the original tabletop capture](submission/ORIGINAL_CAPTURE.md).


The physical replay uses calibrated Middlebury stereo observations, a pinned local Depth Anything V2
checkpoint, and a durable MCP agent. Its first view establishes future obstruction. The second view
supplies the missing floor evidence for an independently verified advisory repair.
[Run the physical replay and inspect its evidence](submission/PHYSICAL_SPRINT.md).
[Judge presentation](submission/PHYSICAL_SPRINT_SLIDES.md).
[Hard-kill recovery and TUM regression](submission/RECOVERY_VERIFICATION.md).


```sh
python -m examples.competition_demo --output /tmp/preserve-competition.json
python -m examples.competition_mcp --output /tmp/preserve-competition-mcp.json
streamlit run ui/app.py
```

## Final Competition Release (P2 + P3 + P4)

- **90-Second Judge Demonstration**:
  ```sh
  ./scripts/run_judge_demo.sh
  ```
  Generates the 12-step checksummed evidence bundle (`submission/evidence/competition_demo_bundle.json`) and SQLite `ProposalReview` database (`submission/evidence/competition_demo.sqlite`), launches the authenticated Streamable HTTP MCP server (`GET /healthz`, Bearer auth on `/mcp`), and opens the **Judge 90s Demo** view in `ui/app.py`.
- **Single-Project Prototype Deployment Boundary**: The shared `PRESERVE_MCP_TOKEN` protects HTTP transport access, while `preserve.investigations.mcp` enforces role-separated `ProposalReview` credentials (`administrator`, `author`, `reviewer`) and single-project SQLite locking. Multi-tenant isolation is not implemented.
- **Reproducible Container Deployment**:
  ```sh
  PRESERVE_MCP_TOKEN=your-secret-token docker compose up --build
  ```
- **Disclosed Industrial Benchmark (`v3/`)**: 36 disclosed scenarios (`benchmarks/preservebench_industrial/v3/`) + 4 blind holdout scenarios (`v3/blind_holdout/`). Evaluated with actual P1 `external.py` + `ConservativeFusion` + `LatticeMotionPlanner` + `CounterfactualDVNBV` in [submission/RESULTS.md](submission/RESULTS.md).

The competition view compares calibrated RGB, visibility-gated synthetic review, and separate reference geometry across six published 1280×720 Blender Cycles construction scenes. The reference track presents a collective-blocking certificate, an independently verified repair, and pending human approval.

The final integration rerun produced **30/30** PreserveBench verdict agreement, **12/12** expected blocking sets, **6/6** verified repairs, and **6/6** held-out verdicts. [Results and evidence](submission/RESULTS.md).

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
