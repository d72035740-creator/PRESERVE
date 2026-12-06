# Model, Dataset, and Scope Disclosures

## 1. Models & Compute

- **Core Geometry, Planning, Temporal Replay & Optimization (CPU)**:
  - `OpenCVBackend` (`preserve.perception.backend`): OpenCV ArUco marker detection, homography estimation, and Lab color-space floor segmentation (`opencv-contrib-python-headless`).
  - `Geo3DPerceptionBackend` (`preserve.perception.geo3d`): Optional `torch` / CUDA capability probe (`geo3d_capabilities()`). When `torch` is not installed, executes a deterministic CPU monocular edge/depth-proxy estimator; unreviewed hypotheses are emitted strictly as `inferred_footprints` (`OccupancyState.UNKNOWN`) and never promoted to navigable `FREE` space without human/evidence review.
  - `LatticeMotionPlanner` & `SweptMotionVerifier` (`preserve.planning`): Deterministic SE(2) lattice search and continuous swept-polygon collision verification (`shapely`, `numpy`, `scipy`).
  - `CpSatScheduleOptimizer` & `ReplayScheduleVerifier` (`preserve.optimization`): OR-Tools CP-SAT solver (`num_search_workers=1` in benchmarks) paired with independent counterfactual replay.
- **Optional Hosted / Local LLM & VLM (`preserve.ai`)**:
  - Activated only when `PRESERVE_MODEL_URL` and `PRESERVE_MODEL` (plus `PRESERVE_MODEL_KEY` if required) are configured.
  - Credential-free runs execute the deterministic path and record `model_calls = ()` without fabricating model telemetry or cost.
  - LLMs are restricted to structured field extraction (`Proposal`) and grounded explanation; they never set solver constraints, verify geometry, or approve schedules.

## 2. Datasets & Attribution

- **PreserveBench-30** (`benchmarks/preservebench30/`): 30 synthetic planar SE(2) scenarios in SI units (metres, seconds, radians) generated deterministically by `benchmarks.preservebench30.scenarios`.
- **TUM RGB-D (`freiburg1_floor`, `freiburg1_room`)** (`benchmarks/datasets/`, `benchmarks/evaluation/`): Used via pinned SHA-256 acquisition scripts for RGB-only rejection and reference-calibrated occupancy evaluation. No raw third-party photographs or depth archives are redistributed in Git.
- **Rohbau3D (`rohbau3d_site01_scene01016`)** (`benchmarks/datasets/`, `benchmarks/evaluation/`): Rauch et al., *Scientific Data* 12, 1478 (2025), DOI `10.60776/ZWJFI4`, CC BY 4.0. Used as a scan-derived geometry reference.

## 3. Scope & Limitations

- Planar SE(2) reasoning covers rigid-body floor translation and yaw. Overhead clearance, structural loading, and crane lifting dynamics are outside the current model scope and are explicitly disclosed as unresolved.
- No real people are recorded, identified, or tracked.
- All benchmark metrics, latencies, and test counts are measured from actual local executions; no numbers are extrapolated or fabricated.

## Competition execution

The software-rendered scenes use synthetic calibration and separately identified reviewed annotations. The competition run used CPU OpenCV. Local MCP was verified over stdio. [Execution limits](../submission/LIMITATIONS.md).
