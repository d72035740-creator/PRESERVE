# PRESERVE Engineering Progress Manifest

**Base Branch**: `common/takeover` (merged `origin/sprint-2/evaluation` + `origin/sprint-2/evidence-gating` + `origin/sprint-2/contextual-ai` + CI/FastMCP typing fix)

| Workstream | Branch | Worktree | Status | Tests / Checks | Notes |
| --- | --- | --- | --- | --- | --- |
| Common Base | `common/takeover` | `/home/rekt/.gemini/antigravity/scratch/PRESERVE` | Ready | `155 passed, 1 skipped`, `ruff` clean, `mypy --strict` clean | CI updated to install `ai,mcp,ui`; `fastmcp>=3,<4` |
| A1: Geo3D Neural Perception | `workstream/a1-geo3d-perception` | `../PRESERVE-wt-a1` | Pending | — | `PerceptionBackend` implementation + optional torch depth/seg |
| A2: DV-NBV & Schedule Repair | `workstream/a2-dv-nbv-repair` | `../PRESERVE-wt-a2` | Pending | — | `ActivePerception` DV-NBV + repair loop |
| A3: Contextual AI & Unified MCP | `workstream/a3-contextual-mcp` | `../PRESERVE-wt-a3` | Pending | — | Unified FastMCP server (`preserve.mcp`) + telemetry/provenance |
| A4: Interactive Engineering App | `workstream/a4-engineering-ui` | `../PRESERVE-wt-a4` | Pending | — | Streamlit + Plotly app (`ui/app.py` + `src/preserve/ui/`) |
| A5: Scientific Evaluation | `workstream/a5-scientific-evaluation` | `../PRESERVE-wt-a5` | Pending | — | PreserveBench-30 suite + baselines + ablations |
