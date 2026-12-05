# PreserveBench datasets

This sprint uses bounded, local TUM RGB-D sequence acquisition and a Rohbau3D construction scan reference. The canonical exports use the Sprint 0 PRESERVE spatial and schedule contracts. The catalog assigns splits by full recording and documents source, licensing and calibration. The same Kinect family and collection benchmark contribute both splits, so this pilot cannot estimate cross-site or cross-sensor generalization. The real-data pilot and the synthetic format fixture are separate from the planned PreserveBench-30 release.

## Reproduce a run

From the repository root with Python 3.11 or 3.12, install `python -m pip install -e '.[dev]' 'numpy>=1.26,<3' 'Pillow>=10,<14'`. The tools use the CPU. Each TUM archive is capped at 900 MB. Derived outputs contain at most 60 RGB views per sequence.

```sh
scene=freiburg1_floor
archive=assets/datasets/$scene.tgz
python -m scripts.data.preservebench acquire "$scene" "$archive"
python -m scripts.data.preservebench build "$scene" "$archive" \
    --review "benchmarks/datasets/reviews/$scene.json" \
    --output "assets/datasets/$scene-run"
python -m pytest tests/datasets
```

The downloader verifies SHA-256 before publishing an archive or accepting a cached copy. The catalog records the hashes of completed downloads. For any catalog entry without a pin, establish a trusted archive hash and supply it explicitly with `--sha256`. The source archives provide the RGB and depth timestamps and motion-capture trajectory. Per-frame processing reads exact regular tar members and writes only reviewed samples. Use a fresh output path to preserve earlier runs.

To review new samples, run `python -m scripts.data.preservebench candidates "$scene" "$archive" --count 24 --output "assets/datasets/$scene-review"`. This creates local RGB/depth previews and an unapproved `review.json`. Inspect full-size RGB and paired depth previews. Review each pair for visible real people, including partial figures and reflections. Set `people_free` only for clear pairs, set `person_present` or `uncertain` for exclusions, and record reviewer identity. Prefer viewpoint overlap, occlusions, traversable floor, doorways and narrow spaces. Mark distributed, unambiguous floor pixels as integer `[u,v]` coordinates in the depth image. Provide fit pixels in at least two approved views and reserve distinct pixels for holdout. Review metadata binds exact image bytes and the archive SHA-256. Keep unreviewed previews local.

The construction reference uses the system `zstd` command and four checksum-pinned files comprising one coordinate chunk, one label chunk, scene metadata and the class registry. Run it independently of the RGB split.

```sh
scene=rohbau3d_site01_scene01016
cache=assets/datasets/rohbau3d-cache
python -m scripts.data.preservebench acquire "$scene" "$cache"
python -m scripts.data.preservebench build "$scene" "$cache" \
    --output "assets/datasets/$scene-run"
```

Foundation-only test environments without the dataset extras skip the dataset tests. The install command above enables all dataset tests.

## Evaluation contract

- Mount or copy **only** `rgb_input/` into the RGB-only algorithm process. The canonical `SpatialObservation` records include timestamps, frame identifiers and RGB evidence. The evaluator alone reads the run manifest and other directories. The evidence URI is a path relative to the RGB input directory.
- `evaluator/` contains selected depth PNGs, canonical calibration and `SpatialWorldState` JSON, reviewed floor pixel annotations, metric surface points and floor contact points. Load JSON models via `model_validate_json`. The manifest carries poses, registration timestamps, source-to-site transformation, calibration parameters and checksums. Intrinsics and motion-capture poses are source data. A homography is evaluator-side calibration for undistorted registered depth pixels on the reviewed plane. Timestamp offsets make it an approximation for matched RGB. There are no marker observations.
- `project/` contains a synthetic schedule and an equipment operation, linked to the same metric frame. The generator searches an observed floor patch for space to place a hypothetical staging pallet and compact tool trolley. It emits an explicit insufficient-evidence status when a patch cannot be placed. Load generated schedule and operation with `Schedule.model_validate_json` and `EquipmentOperation.model_validate_json`. The scenario demonstrates staging, delivery, pallet removal and installation, with completion-time geometry effects. The scenario contains no motion or schedule-repair verdict.
- `manifest.json` is an evaluator artifact with source attribution, archive and review digests, per-frame checksums, calibration methods and numerical holdout diagnostics. Keep it separate from algorithm input.

The TUM adapter uses published Freiburg 1 RGB intrinsics and inverse distortion on registered depth pixel rays. The depth PNGs already include the publisher's scale correction and use 5,000 units per metre. The producer associates the nearest depth sample within 20 ms of RGB and the nearest motion-capture pose within 25 ms of depth. The SVD fit uses reviewed depth samples visible on the floor. Its holdout vertical RMSE measures agreement with the fitted plane on distinct pixels, with the same depth sensor and pose stream. This diagnostic does not measure held-out RGB homography accuracy or survey accuracy. Timing error, registration and field-of-view limits remain relevant. See [TUM file formats and published calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats).

Depth points are sampled every two pixels per axis to 8 m and fused into a local right-handed site frame with +z up. Floor-band returns within 3.5 cm of the plane support FREE at 10 cm grid resolution. Returns 6 cm to 1.8 m above the floor support OCCUPIED and take precedence. Unobserved cells remain UNKNOWN. Floor-contact output is a set of observed floor XY samples in metres. The depth-derived projection has sparse coverage and no labeled object footprints. Limit quantitative comparison to observed reference cells and report unknown coverage alongside it. Footprint support, overhead clearance, load rating and lifting require additional evidence. The run manifest and the world model preserve method and source provenance.

The Rohbau3D reference uses one scanner-local viewpoint. Scan positions have no common registration in the release. Fit and holdout samples are disjoint rows from the publisher's Floor class. Every 16th point in a scanner-local 10 m square contributes to occupancy; labeled elevated returns support OCCUPIED and unlabeled elevated returns downgrade coincident floor evidence to UNKNOWN. The export includes labeled surfaces, class IDs, observed floor contacts and the scan-to-site transform. It contains no RGB algorithm input. Door rough openings and walls are present as publisher semantic classes. This reference can drive downstream world and schedule integration independently of TUM RGB-only evaluation. See [Rohbau3D acquisition and annotation methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12378930/).

## Dataset access and reuse

| Dataset | Access and use | Available reference evidence and sprint scope |
| --- | --- | --- |
| [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) | Public per-sequence archives. TUM states CC BY 4.0 unless specified otherwise. Attribute Sturm et al., TUM and the source sequence, link [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and describe selection, projection and any other changes when redistributing. | Registered RGB and depth, published intrinsics and motion-capture trajectories. Floor and Room are the prioritized recordings. |
| [Apple ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes) | Use Apple's selective downloader and review [Apple's custom data license](https://github.com/apple-aiml-research/ARKitScenes/blob/main/LICENSE), including conditions on commercial use and redistribution. No copies packaged. | Device poses, RGB-D, surface meshes and furniture boxes. Some captures have stationary scanner depth. Candidate for subsequent furniture and occlusion coverage. |
| [Rohbau3D](https://www.nature.com/articles/s41597-025-05827-7) | The authors publish selective feature and scene downloads through [the project and data repository](https://github.com/RauchLukas/rohbau3d). The [Dataverse v4.0 record](https://doi.org/10.60776/ZWJFI4) states CC BY 4.0 and lists the four selected files as unrestricted. Attribute Rauch et al., the paper, Dataverse record and the selected scene, link the license and describe sampling and projection when redistributing. | Construction laser point clouds with geometry and semantic features. One Site 01 scan is included locally as a geometry-only reference. An RGB evaluation would require documented camera calibration and alignment. |
| [HCIC Construction VSLAM](https://github.com/WenyuLWY/HCIC-Construction-VSLAM-Dataset) | Authors link externally hosted ROS bags. Confirm dataset reuse and redistribution rights before importing a bag. | Site RGB-D, IMU, LiDAR and a LiDAR-SLAM reference workflow. The authors state that camera-to-LiDAR extrinsics are unavailable. Defer cross-sensor occupancy alignment until it can be verified. |
| [ScanNet](https://github.com/ScanNet/ScanNet) | Access requires the authors' institutional agreement workflow. The [ScanNet Terms of Use](https://kaldir.vc.in.tum.de/scannet/ScanNet_TOS.pdf) limit use to non-commercial research and education, with sharing limited to colleagues who first accept the terms. | RGB-D, poses, reconstructed meshes and segmentation. Deferred pending approved access. |
| [Structured3D](https://structured3d-dataset.org/) | Request access under the [dataset agreement](https://drive.google.com/file/d/13ZwWpU_557ZQccwOUJ8H5lvXD7MeZFMa/view). Code has a separate MIT license. Keep released data local under the dataset terms. | Rendered interiors and structural labels. Suitable only for a separately declared synthetic dataset track. |

Use source citations in the catalog when reporting results. No third-party image, depth, or geometry payload is committed. See [acquisition and validation record](RESULTS.md) for measured outcomes.
