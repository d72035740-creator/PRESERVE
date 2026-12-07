# Industrial Blender testbed

The native camera recordings, PO-4412, SUB-108 and construction plans are synthetic. Depth is idealized optical-axis Z in metres. Float32 NPY is authoritative for the corrected replay. The uint16 PNG is a secondary visualization at 2,000 units/m. The calibrated camera controls check internal consistency with the authored slab plane.

## Reproduce the reconciled run

Install PRESERVE and the pinned CPU ONNX checkpoint described in the [submission](../submission/INDUSTRIAL_P0.md). With Blender and FFmpeg available, run:

```sh
PRESERVE_PYTHON=.venv/bin/python industrial_testbed/run_integration.sh /path/to/model.onnx /tmp/preserve-industrial
```

The command renders the independent pre-delivery survey, stages allowlisted native and survey observations and project records, runs MCP inference and planning, compares the seven frozen native predictions to the development labels, audits the certificate and writes its bound presentation under `evidence/presentation/`. It labels the native conditional flat-support model separately from slab-height results. Any transition onto the 80 mm housekeeping pad remains unverified.

## Asset provenance

- `observations/` contains calibrated RGB, float32 depth and camera JSON. RGB captions in presentations refer to synthetic captures.
- `project_context/` contains the schedule, footprint, prospective walls and allowed camera plan. It carries no current occupancy.
- `reference/`, `blender/` and `configs/scenarios.json` belong to the renderer or post-prediction evaluation. The staged worker receives none of them.
- `presentation/` preserves Antigravity's A–G originals from `b51fec27` for archival provenance. For the reconciled demo, use the generated A–G release files. The release labels A/B as illustrative, derives its trajectories from exact verified poses, and binds its schedule and clearance overlays to the decision certificate.
- `validation/asset_manifest.json` inventories the checked-in artifacts. The original supplier validation report and trajectory in that directory are historical. The reconciled run produces current predictions, protocol traces and independent verification.

Regenerate architectural illustrations independently with the optional `--no-denoise` flag on Blender builds without OpenImageDenoise:

```sh
blender --background --python industrial_testbed/scripts/render_archviz_assets.py -- --output /tmp/archviz
python -m industrial_testbed.scripts.generate_manifest
```
