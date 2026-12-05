# Kaya AI Grand Challenge 2026 (Track 02) — Submission Checklist

- [x] **Reproducible Source Repository**: Clean branch `round-1/release` with `pyproject.toml`, pinned extras, and passing `pytest`, `ruff check`, `ruff format --check`, and `mypy --strict`.
- [x] **Canonical Contracts & Invariants**: `src/preserve/schemas/`, `src/preserve/interfaces.py`, `docs/DATA_CONTRACTS.md`, `docs/MATHEMATICAL_INVARIANTS.md`, `docs/INTEGRATION_CONTRACT.md`.
- [x] **Evidence-Gated Perception**: `OpenCVBackend` + `Geo3DPerceptionBackend` (`src/preserve/perception/geo3d.py`) with `FREE`/`OCCUPIED`/`UNKNOWN` separation and optional `torch`/CUDA probe.
- [x] **SE(2) Planning & Independent Verification**: `LatticeMotionPlanner` + `SweptMotionVerifier`.
- [x] **Temporal Replay & Minimal Access Debt**: `TemporalSimulator` + `BlockingSetDiscovery` with proper-subset witnesses.
- [x] **CP-SAT Schedule Repair & Independent Replay**: `CpSatScheduleOptimizer` + `ReplayScheduleVerifier`.
- [x] **Decision-Value Active Perception (DV-NBV)**: `DecisionValueNBV` (`src/preserve/active_perception/dv_nbv.py`) implementing `ActivePerception`.
- [x] **Unified FastMCP Server**: `python -m preserve.mcp` (`src/preserve/mcp/server.py`) + `mcp.json` exposing 6 typed tools with `ToolTelemetry` and `ProvenanceAudit`.
- [x] **Human Approval Gate**: Read-only advisory outputs (`approval="pending"` on `VERIFIED_REPAIR`); no unapproved external schedule mutation.
- [x] **Interactive Engineering Application**: `streamlit run ui/app.py` (`src/preserve/ui/` + `ui/app.py`).
- [x] **Actual Benchmark Artifacts**: `benchmarks/preservebench30/artifacts/` (`results.json`, `results.csv`, `SUMMARY.md`), `benchmarks/evaluation/artifacts/`, `benchmarks/evidence_gating/results.json`.
- [x] **Model & Dataset Disclosures**: `docs/MODEL_AND_DATASET_DISCLOSURES.md`.
- [x] **Demo Walkthrough & Presentation Material**: `docs/DEMO_WALKTHROUGH.md` (<5 min) and `docs/PRESENTATION_SLIDES.md` (9 slides).
- [ ] **Remote Branch Publication**: Push `round-1/release` (and `common/takeover`) to `https://github.com/d72035740-creator/PRESERVE` once GitHub push credentials are provided/authorized.
