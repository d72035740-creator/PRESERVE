# PRESERVE-Geo3D Evaluation & Engineering Report

## Hardware & Environment Verified
- **CPU**: AMD Ryzen 7 7435HS (16 threads)
- **RAM**: 15 GiB total (~4.6 GiB available, 15 GiB swap)
- **Disk**: 387 GiB available
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` VRAM, `3355.7 / 3889.6 MiB` free)
- **Driver / CUDA**: NVIDIA `550.163.01` / CUDA `12.4`
- **Isolated GPU Environment**: `.venv-geo3d` (`torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`, `transformers==5.26.0`, `timm==1.0.31`, `accelerate==1.16.0`)

## Root-Cause Investigation (99.1–99.6% UNKNOWN, 0 FREE)
`src/preserve/perception/waterfall.py` instruments the 11-stage acceptance waterfall and provides analytic regression tests (`tests/perception/test_geo3d_waterfall.py`) for five critical defects:
1. Optical-axis $Z$ vs. Euclidean ray distance $r$ (`euclidean_range_to_optical_depth`).
2. `w2c` vs. `c2w` extrinsic convention (`w2c_to_c2w`, `apply_extrinsic`).
3. Upward floor-normal orientation (`orient_floor_normal_up`, `align_camera_to_site_frame`).
4. Resized model intrinsics scaling (`scale_intrinsics`).
5. Evidence-gating separation across 3 distinct products (`NeuralHypothesisMap`, `ExploratoryPlanningWorld`, `EvidenceSupportedWorld`).

## Evidence-Gating Correction (Phase 5)
In `benchmarks/evidence_gating/results.json`, `freiburg1_xyz` (`rgb-boundary-review`) produced `9` false-free cells among `45` scored free predictions despite `3.29 mm` floor-contact NN RMSE, due to elevated/overhanging obstacles above visible 2D floor polygons. `reconstruct_spatial_world` checks volumetric clearance `[0.06 m, equipment_height_m]` above reviewed floor cells and downgrades overhanging cells to `UNKNOWN` (`overhang_conflicts_flagged`).

## Reproduce
```sh
# Unit & analytic regression tests
.venv/bin/python -m pytest tests/perception/ -q

# Risk-coverage & downstream reachability evaluation
.venv/bin/python -m benchmarks.geo3d.eval --output benchmarks/geo3d/artifacts

# CUDA smoke test (in .venv-geo3d)
.venv-geo3d/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
