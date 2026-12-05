# Acquisition and validation

Validated December 5, 2026 on CPU with Python 3.12. Acquired 2,074,848,087 bytes from two TUM sequences and four Rohbau3D files. TUM Floor required a resumed transfer. Both TUM archives passed SHA-256 validation, selective extraction and decoding. The four Rohbau3D files matched the Dataverse v4.0 publisher MD5 values before SHA-256 pinning. All source checksums are in the [catalog](manifest.json). Local runs and archives are under the Git-ignored `assets/datasets/` directory.

| Recording | Split | Exported inputs | Acquired bytes | Reference grid FREE / OCCUPIED / UNKNOWN | Floor holdout RMSE | Synthetic schedule |
| --- | --- | --- | ---: | --- | --- | --- |
| TUM `freiburg1_floor` | Development | 13 reviewed RGB frames and 13 matched evaluator depth frames | 734,599,281 | 870 / 430 / 1,436 | 5.08 mm over 7 points | Generated |
| TUM `freiburg1_room` | Test | 7 reviewed RGB frames and 7 matched evaluator depth frames | 782,381,450 | 205 / 984 / 3,455 | 12.78 mm over 5 points | Insufficient observed floor for the configured patch |
| Rohbau3D `site_01/scene_01016` | Scan reference | One scanner-local geometry reference with 637,214 exported labeled points | 557,867,356 | 3,549 / 429 / 6,122 | 1.51 mm over 166,442 points | Generated |

The TUM Floor selection contains furniture, cables, a mobile robot and an open doorway. TUM Room contributes densely furnished and occluded viewpoints, including narrow gaps around office furniture. Rohbau3D provides independently captured construction geometry with walls, façade elements and rough door openings. The verified RGB pilot includes no construction-site photography, dedicated corridor traverse or cross-site RGB split.

Twenty-four timestamp candidates per TUM recording were generated locally. The committed selections exclude one Floor and two Room candidates with visible people, as well as one Floor and two Room candidates with uncertain content. Other candidates stayed unreviewed. Only the approved pairs entered the exports. RGB inputs contain RGB PNGs and canonical observation records without depth, calibration, poses, grids or project information.

The reference measurements describe plane fit agreement on reserved points from the same acquisition streams. They are neither RGB-only perception metrics nor survey certification. Grid counts describe reference support, including unknown coverage, at the configured resolution. No perception, reachability or schedule-repair metrics were collected.

Apple ARKitScenes, HCIC Construction VSLAM, ScanNet and Structured3D were investigated and excluded from this run. See [dataset access and reuse](README.md#dataset-access-and-reuse) for license conditions, acquisition gates and ground truth. No third-party media or scan payload is committed.

The real outputs passed canonical JSON validation, per-frame checksum verification and RGB input file allowlist checks. The complete CPU test suite passed 32 tests, including 9 dataset tests. Ruff lint and formatting checks and the foundation mypy check passed.
