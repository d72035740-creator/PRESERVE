# PreserveBench-Industrial v3 — Final Dataset Handover

`v3/` is the final dataset handover for PreserveBench-Industrial, preserving `v1` and `v2` historical artifacts unchanged while delivering clean, leak-free operational sensor bundles, independent survey calibration controls, analytical evaluator labels, and strict P1 `external.py` compatibility.

## Structure

- `v3/operational/` (**36 disclosed scenarios**, opaque IDs `case_001`..`case_036`, `cam_01`..):
  - `manifest.json`: Strict P1-compatible `Manifest` (`6` calibrated active-perception episodes, `evaluator_sha256` bound).
  - `all_scenarios_manifest.json`: All `36` cases with SHA-256 references to `project_records/` and `raw_sensors/`.
  - `captures/<case_id>/<cam_id>.json`: `SpatialObservation` payloads derived via `observe_registered_depth` using independent floor-survey fiducial controls.
  - `raw_sensors/<case_id>/<cam_id>/`: Raw `rgb.png`, float32 optical-axis `depth.npy`, `camera_params.json`, and `calibration_controls.json` (projected from site floor survey grid without reading `depth.npy` values).
  - `project_records/<case_id>.json`: Declared `FusionConfig`, `EquipmentOperation`, `Schedule`, `surface_geometry`, `transport_rating` (preserving `"unresolved_missing_evidence"`), and `overhead_constraints`.
  - `dataset_manifest.json`: Complete SHA-256 manifest of all `757` operational files.
- `v3/evaluator/`:
  - `labels.json`: Analytical C-space `initial_reference_verdict`, `post_acquisition_reference_verdict`, `full_oracle_reference_verdict`, enumerated `expected_blocking_sets`, `repair_feasible`, and `optimal_repair_penalty`.
  - `case_mapping.json`: Opaque-to-original scenario and camera ID mapping.
- `v3/blind_holdout/`:
  - `operational/`: `4` blind scenarios (`blind_001`..`blind_004`) in `tunnel_portal_bay` (`64` checksummed files).
  - `undisclosed_evaluator/`: Retained separately until the evaluated implementation is frozen.

## Reproduction

```bash
# Export 36 disclosed cases
PYTHONPATH=. .venv/bin/python benchmarks/preservebench_industrial/v3/export_handover.py

# Render and export 4 blind holdout cases
blender --background --python benchmarks/preservebench_industrial/v3/blind_holdout_spec.py -- --render
PYTHONPATH=. .venv/bin/python benchmarks/preservebench_industrial/v3/blind_holdout_spec.py --export

# Verify checksums, zero leakage, and P1 external.py compatibility
PYTHONPATH=. .venv/bin/pytest -q tests/evaluation/test_preservebench_industrial_v3.py
```
