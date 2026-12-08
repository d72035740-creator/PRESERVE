# PreserveBench-Industrial v2 (Scientific Protocol Correction)

PreserveBench-Industrial v2 preserves the v1 historical baseline (`configs/`, `observations/`, `reference/`, `renders/`, `results/`) unchanged while enforcing strict operational/evaluator separation, non-circular depth/calibration auditing, staged allowlisted execution, and P1 schema compatibility.

## Directory Layout

- `v2/operational/`: Operational manifests (`manifest.json` P1-compatible, `all_scenarios_manifest.json`), `SpatialObservation` captures (`captures/<case_id>/<capture_id>.json`), declared schedules, equipment specs, and support-surface/transport-rating records. Zero reference labels or reference geometry.
- `v2/evaluator/labels.json`: Isolated evaluator-only reference verdicts, blocking cut-sets, schedule repair objectives, and support-surface expected statuses, bound by `evaluator_sha256`.
- `v2/sealed_final/`: Independent 6th environment (`offshore_skid_bay`, 6 scenarios) rendered via Blender Cycles with the same `operational/` vs `evaluator/` separation.
- `v2/results/`:
  - `calibration_depth_audit.json`: Non-circular projection of independent floor fiducials confirming `optical_axis_z_m` (`mean_optical_z_rmse_m = 0.048818` vs `mean_euclidean_ray_rmse_m = 0.826714`).
  - `evaluation_v2_report.json`: Staged allowlisted evaluation results (`14/30` post-verdict matches on v2: `8/18` dev, `6/12` held-out; `1/6` on `sealed_final`).
  - `asset_manifest.json`: SHA-256 manifest of all v2 artifacts.

## Reproduction

```bash
# 1. Run non-circular calibration & optical-axis Z depth audit
PYTHONPATH=. .venv/bin/python benchmarks/preservebench_industrial/v2/audit_calibration_and_depth.py

# 2. Export v2 operational & evaluator artifacts
PYTHONPATH=. .venv/bin/python benchmarks/preservebench_industrial/v2/export_p1.py

# 3. Render & export sealed_final (6th environment)
blender --background --python benchmarks/preservebench_industrial/v2/sealed_final_spec.py -- --render
PYTHONPATH=. .venv/bin/python benchmarks/preservebench_industrial/v2/sealed_final_spec.py --export

# 4. Run staged allowlisted evaluation
PYTHONPATH=. .venv/bin/python benchmarks/preservebench_industrial/v2/evaluate_v2.py

# 5. Run automated isolation & schema tests
PYTHONPATH=. .venv/bin/pytest -q tests/evaluation/test_preservebench_industrial_v2.py
```
