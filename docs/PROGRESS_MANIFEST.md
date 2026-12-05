# PRESERVE Engineering Progress Manifest

**Release Branch**: `round-1/release` (branched from `common/takeover` at `a0c6d3b`)
**Common Base**: `common/takeover` (merged `origin/sprint-2/evaluation` + `origin/sprint-2/evidence-gating` + `origin/sprint-2/contextual-ai` + CI/FastMCP typing fix)

| Workstream | Branch | Commit SHA | Status | Tests / Checks | Notes |
| --- | --- | --- | --- | --- | --- |
| Common Base | `common/takeover` | `a0c6d3b` | Merged | `181 passed, 1 skipped`, `ruff` clean, `mypy --strict` clean | CI installs `dev,cv,planning,optimization,ai,mcp,ui`; `fastmcp>=3,<4` |
| A1: Geo3D Neural Perception | `workstream/a1-geo3d-perception` | `c83b88a` | Merged | `24 passed, 1 skipped` (`tests/perception/`) | `Geo3DPerceptionBackend`, `geo3d_capabilities()`, evidence-gated hypotheses (`torch` optional, CPU fallback verified) |
| A2: DV-NBV & Schedule Repair | `workstream/a2-dv-nbv-repair` | `4dc3f79` | Merged | `45 passed` (`tests/active_perception/`, `tests/optimization/`) | `DecisionValueNBV` (`ActivePerception`), `active_repair_cycle`, `CPSATScheduleOptimizer` / `IndependentScheduleVerifier` |
| A3: Contextual AI & Unified MCP | `workstream/a3-contextual-mcp` | `3081beb` + `a0c6d3b` | Merged | `11 passed` (`tests/mcp/`, `tests/ai/`) | Unified FastMCP server (`preserve.mcp`) with 6 tools incl. `rank_next_best_views`, `ToolTimer`, `ProvenanceAudit` |
| A4: Interactive Engineering App | `workstream/a4-engineering-ui` | `660bf1d` | Merged | `5 passed` (`tests/ui/`) | Streamlit + Plotly app (`ui/app.py`, `src/preserve/ui/`) with 5 views + session-local human approval |
| A5: Scientific Evaluation | `workstream/a5-scientific-evaluation` | `4c3c2e4` | Merged | `5 passed` (`tests/evaluation/`) | PreserveBench-30 (`benchmarks/preservebench30/`), 17.34 s CPU run, 6 methods compared |

## Executable Capabilities (Verified)

- `pytest -q`: `181 passed, 1 skipped` (the 1 skip is `PRESERVE_TUM_FLOOR_RUN` optional external dataset bundle)
- `ruff check .` & `ruff format --check .`: passing across 119 files
- `mypy` (`strict = true`): `Success: no issues found in 50 source files`
- `python -m examples.signature_demo`: executes full collective-blocking & CP-SAT revalidation slice
- `python -m examples.contextual_switchgear --trace-dir /tmp/preserve-traces`: executes `ContextualService` deterministic path
- `python -m benchmarks.preservebench30.run --output /tmp/pb30`: executes 30-scenario benchmark suite
- `python -m preserve.mcp`: starts unified FastMCP stdio server with 6 typed tools
- `streamlit run ui/app.py`: launches interactive engineering application

## Unresolved / External Items

- `802280ab30be8a94074d8a33e80db1342c25349c` (Codex Cloud unpublished neural perception commit) was not in remote Git objects; A1 implemented a clean, contract-compliant `Geo3DPerceptionBackend` replacement with optional `torch` / CUDA capability detection.
- `torch` is not installed in the local `.venv` (CPU deterministic fallback executed; optional `torch`/CUDA probe verified via unit tests).
- Hosted LLM/VLM inference requires `PRESERVE_MODEL_URL`, `PRESERVE_MODEL`, and `PRESERVE_MODEL_KEY` at runtime; credential-free runs execute the deterministic path without fabricating model telemetry.
- Remote `git push` to GitHub requires interactive/configured repository credentials.
