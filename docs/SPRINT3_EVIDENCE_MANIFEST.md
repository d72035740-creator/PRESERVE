# Sprint 3 Evidence Manifest (`sprint-3/live-intelligence`)

**Base**: `round-1/release` (`58fc0905940279a02f12d4a7dede8e62df1217f2`)
**Worktree**: `/home/rekt/.gemini/antigravity/scratch/PRESERVE-wt-sprint3`
**Branch**: `sprint-3/live-intelligence`

## 1. Implemented Functionality
- **Honest Geo3D Capability & Pretrained Neural Runner** ([geo3d.py](../src/preserve/perception/geo3d.py), [neural_models.py](../src/preserve/perception/neural_models.py)):
  - Fixed `geo3d_capabilities()` so `import torch` no longer sets `neural_depth_available=True` or `neural_segmentation_available=True`.
  - Added `pretrained_checkpoint_cached()` and `run_depth_anything_v2_hf()` (`depth-anything/Depth-Anything-V2-Small-hf`, `float16` CUDA autocast, `depth_is_relative=True`).
  - When pretrained weights are not cached locally, `geo3d_capabilities()` reports `fallback_mode="torch-classical-cues"` (or `"cpu-deterministic"` without `torch`), honestly stating that Sobel/Lab cues are classical.
- **End-to-End Multimodal Contextual Intelligence** ([adapters.py](../src/preserve/ai/adapters.py), [server.py](../src/preserve/mcp/server.py), [mcp.py](../src/preserve/ai/mcp.py)):
  - Added `Geo3DAttachmentAdapter`, `DynamicObservationFusion`, and `build_contextual_service(...)`.
  - Wired `Geo3DAttachmentAdapter` + `DynamicObservationFusion` + `provider_from_env()` into both `preserve.mcp.server.evaluate_construction` and `preserve.ai.mcp.evaluate_construction`.
  - Verified in [test_live_intelligence_e2e.py](../tests/mcp/test_live_intelligence_e2e.py) that uncalibrated photos trigger clarification requests, while calibrated photos flow through `Geo3D observation -> spatial fusion -> reachability -> evaluated report`.
- **Unified MCP Documentation Alignment** ([ARCHITECTURE.md](ARCHITECTURE.md)):
  - Updated MCP entry-point documentation to match all **16** exposed FastMCP tools.
- **Integrated Streamlit Application** ([state.py](../src/preserve/ui/state.py), [app.py](../ui/app.py)):
  - Connected `run_contextual_query` and `run_contextual_switchgear` to `build_contextual_service(...)` and added site photograph upload (`PNG`/`JPEG`) in Tab 5.

## 2. Actual Measured Outputs & Verification
- `pytest -q`: **`204 passed, 1 skipped`** (`PRESERVE_TUM_FLOOR_RUN` unset).
- `ruff check .`: **`All checks passed!`**
- `ruff format --check .`: **`144 files already formatted`**
- `mypy src/preserve` (`strict = true`): **`Success: no issues found in 56 source files`**
- `.venv-geo3d` GPU probe on NVIDIA GeForce RTX 3050 Laptop GPU (`torch 2.6.0+cu124`, `cuda_available=True`):
  - `fallback_mode="torch-classical-cues"`, `neural_depth_available=False`, `neural_segmentation_available=False`.

## 3. Known Limitations & Remaining External Blockers
- **Pretrained Neural Checkpoints**: Unauthenticated HuggingFace Hub downloads (`depth-anything/Depth-Anything-V2-Small-hf`, `nvidia/segformer-b2-finetuned-ade-512-512`) timed out/throttled on this network, so no pretrained forward pass completed; `Geo3DPerceptionBackend` honestly executes its classical fallback.
- **Hosted LLM/VLM & Amber Environment**: No external `GEMINI_API_KEY`, local Ollama weights, or Amber competition runtime credentials are present on this host (live HTTP loopback tests pass for `GeminiProvider` and `CompatibleProvider`; local `fastmcp.Client` smoke tests do not claim verified Amber integration).
- **External Dataset Bundle**: `PRESERVE_TUM_FLOOR_RUN` is unset (`1 skipped` test).
