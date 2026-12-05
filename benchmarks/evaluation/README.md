# PreserveBench Sprint 2E

This CPU pilot evaluated the production pipeline at `d776901`, the strict NumPy typing fix on top of verified integration commit `e94c3df`, with the preserved dataset release at `3e1e715`. The benchmark has one TUM development recording, one held-out TUM recording and one Rohbau3D scanner viewpoint. The test recording uses the same registered-depth sensor family. These sample counts support case-level findings.

[Protocol manifest](manifest.json) · [Results JSON and latency breakdown](artifacts/results.json) · [Results CSV](artifacts/results.csv) · [Trajectory and failure visualizations](artifacts/rohbau3d-planning.png)

## Reproduce

```sh
python -m pip install -e '.[dev,cv,planning,optimization]'
python -m benchmarks.evaluation.run --output /tmp/preserve-2e-synthetic
python -m pytest -q
```

The lightweight run uses one synthetic two-corridor case and executes the order-one and order-two discovery, scheduling-only CP-SAT and independently verified production repair pathways. It requires no dataset download. For the full run, use Python 3.11 or 3.12 and the system `zstd` command.

```sh
python -m pip install 'Pillow>=10,<14' 'matplotlib>=3.8,<4'
for scene in freiburg1_floor freiburg1_room; do
  archive="assets/datasets/$scene.tgz"
  python -m scripts.data.preservebench acquire "$scene" "$archive"
  python -m scripts.data.preservebench build "$scene" "$archive" \
    --review "benchmarks/datasets/reviews/$scene.json" --output "assets/datasets/$scene-run"
done
scene=rohbau3d_site01_scene01016
cache=assets/datasets/rohbau3d-cache
python -m scripts.data.preservebench acquire "$scene" "$cache"
python -m scripts.data.preservebench build "$scene" "$cache" --output "assets/datasets/$scene-run"
python -m benchmarks.evaluation.run --runs assets/datasets --output /tmp/preserve-2e-real
```

The catalog pins archive SHA-256 values. A fresh destination is required for each dataset build. The full benchmark reads built outputs and measures inference, geometry processing at the production API boundaries, and scoring. Acquisition and Sprint 1E preprocessing are outside the reported wall clock. CP-SAT is single-worker and planning caches are disabled. Timings are one local run, with software versions recorded in JSON. [Dataset acquisition and attribution](../datasets/README.md)

## TUM perception

The RGB-only subprocess receives a temporary copy of the reviewed RGB files and observation records. Its input loader rejects attached calibration or occupancy. It runs the production OpenCV backend with an empty correspondence set and no marker plan, floor seeds, depths, camera poses or grid labels. The evaluator files are absent from the subprocess working directory. The backend needs floor-plane calibration or a supported marker plan and emitted no metric predictions on either split. Null metrics and 20 calibration failures reflect this limitation. The RGB-only latency is time to reject the request after decode, excluding process startup and input staging.

The three separately reported tracks admit the registered-depth-camera-to-site floor homography, published intrinsics and distortion. This homography is reference-derived and the RGB and depth exposure times can differ. The calibration-only track has no floor seeds. The RGB prior track uses a fixed `(320, 420)` pixel for all views. The human track uses the pre-existing reviewed fit pixels from the paired RGB/depth previews. Those clicks are depth-informed and the track covers the three annotated views per recording. Holdout pixels never enter segmentation or the RGB-only subprocess. The same protocol runs on both splits.

| Fused track | Floor free cells / false free | Room free cells / false free | Floor / Room unknown coverage |
| --- | ---: | ---: | ---: |
| Reference calibration only | 0 / 0 | 0 / 0 | 100% / 100% |
| Reference calibration + fixed RGB seed | 0 / 0 | 51 / 35 | 100% / 98.59% |
| Reference calibration + reviewed seeds | 6 / 1 | 59 / 2 | 99.78% / 98.37% |

Of the Room fixed-seed predictions, 35 of 51 free labels have a known reference label. All 35 are occupied in the reference. This is a failure case for material-based floor segmentation. With the reviewed seeds, fusion increased Floor coverage from 1 to 6 free cells and left Room coverage at 59. Fusion also retained false frees. No track predicted any occupied cells, so occupancy precision is undefined and recall is zero where the reference has occupied cells. The scorer counts all reference occupied cells in the recall denominator, including abstentions. It reports both false frees per scored free prediction and false frees per known occupied cell.

For the reviewed-seed fusions, nearest observed floor-contact RMSE over predicted free centres was 1.36 mm on Floor and 6.83 mm on Room. For the fixed RGB seed on Room it was 468 mm. These are one-way distance scores on 6, 59 and 51 predicted cells respectively. Small values can coexist with false-free errors where the depth projection has elevated obstacles above returns close to the floor. Calibration consistency was 6.67 mm XY RMSE over 7 reserved depth points on Floor and 9.51 mm over 5 on Room. The held-out points come from the same registered-depth stream used to fit the plane. This diagnostic does not establish independent RGB calibration accuracy.

## Scan-based and reference-world planning

Rohbau3D was evaluated as a scan-derived geometry reference. The dataset adapter uses the publisher's Floor class to fit an SVD plane in scanner-local coordinates and reserved rows for a holdout residual. It samples every 16th point within a scanner-local 10 m square. A 10 cm cell is supported by observed floor returns within 3.5 cm of the plane. Labeled elevated returns from 6 cm to 1.8 m above the floor contribute occupied cells; elevated unlabeled returns can downgrade coincident floor support to unknown. No geometry is filled behind occlusions. The grid contains 3,549 free, 429 occupied and 6,122 unknown cells. These are projected returns from one viewpoint. The holonomic planar model covers rigid-body footprint translation and yaw, with overhead clearance, lifting and loading outside its scope. [Scan adapter details and source attribution](../datasets/README.md)

The three Rohbau3D cases use a synthetic 0.40 × 0.35 m cart, a synthetic 0.90 × 0.65 m body and the cart with a 90° goal rotation. TUM Floor adds a fourth scenario with a deliberately unknown goal, selected from the reference grid before the comparison. The point proxy uses a 0.1 mm square and ignores headings. It shares the same translational search and map, and its returned paths are separately audited with the original equipment and endpoints. The unknown-as-free variant explicitly rewrites unknown cells before search and the audit restores the original grid. The no-rotation ablation preserves both requested endpoint yaws.

| Comparison | Observed result |
| --- | --- |
| Production SE(2) vs point proxy | Both reference scenes verified the small cart. For the wide body, the point proxy found a route that failed the full-body audit. Production returned UNKNOWN. |
| Rotation enabled vs disabled | The rotated goal verified with production in both reference scenes. Disabling rotation left it unresolved. |
| Unknown-aware vs unknown-as-free | For the TUM Floor unknown-goal case, production returned missing evidence. The optimistic map yielded a route that failed the audit against the original grid. |
| Single-activity vs higher-order discovery | The synthetic control found zero order-one sets and one order-two set, containing Wall A and Wall B. Its three proper subsets had feasible witnesses. |
| Scheduling alone vs physical repair | The synthetic scheduling-only optimum was certified obstructed. Production deferred Wall B from 10 s to 25 s, preserving delivery at 20 s, and independently verified the exact candidate. |

The 28 real-reference planning runs include 17 feasible verdicts and 11 unresolved results across production and ablation tracks. No planning timeout occurred. Feasible variant results apply to that variant's assumptions; the full-body audit is a separate field. The figure reports one verified route and one point-proxy failure on the construction grid. The plotted raster is derived from Rohbau3D Site 01 Scene 01016, Rauch et al., Scientific Data 12, 1478 (2025), [dataset DOI](https://doi.org/10.60776/ZWJFI4), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Synthetic schedules over reference worlds

Rohbau3D's generated pallet placement allowed delivery before and after staging. The production optimizer verified the existing starts. The adverse variant moves the synthetic pallet to the delivery goal; replay then left physical reachability unresolved. TUM Floor's original and adverse cases also remained unresolved after staging. TUM Room lacks a suitable observed patch for the configured scenario. Unknown results carry their actual termination reasons and are never converted to obstructions or repaired schedules. The synthetic control isolates collective blocking in a known layout and exercises the complete repair loop.

For the revalidation ablation, the scheduling-only candidate is what would be accepted on solver status alone. A separate audit reveals what that decision would miss. The synthetic collective block is a certified counterexample; the TUM and adverse Rohbau3D cases show unresolved candidates that must not be reported as verified. No direct vision-language comparison ran because no API credentials were configured.

The recorded full run took about 8.7 s on CPU. Median RGB-only rejection latency was 5.5 ms for Floor and 6.0 ms for Room. The JSON records per-view latency, fusion latency, production planner time, independent audit time, per-order discovery time, solver time and revalidation time. No confidence intervals are reported. No third-party photographs, depth files, point clouds or raw scan archives are included in the published artifacts.
