# Historical integration results (e637201)

[Current industrial integration and evidence](INDUSTRIAL.md). The results below retain their original scope.

| Evaluation | Final integration result |
| --- | --- |
| PreserveBench-30 | 30/30 verdict agreement, 12/12 expected blocking sets, 6/6 verified repairs, 0/30 false-feasibility events |
| Six held-out scenarios | 6/6 verdicts, 3/3 independently enumerated repair objectives, 3/3 expected blocking sets |
| Six rendered scenes | RGB with synthetic calibration abstained in 6/6. Reviewed evidence changed from UNKNOWN on the occluded view to certified obstruction after fusion of the second view. |
| Reference signature | Both walls blocked access; the repair retained delivery time and moved Wall B 15 s. The independent clearance lower bound was 37.5 mm. |
| Local FastMCP | 16 tool schemas and 11 successful protocol calls. Independent verification passed and the retrieved report retained pending approval. |

See the [evidence manifest](EVIDENCE_MANIFEST.json) and the [prior real-data audit](../benchmarks/scientific_verification/REPORT.md).

## Blender asset validation

All six published 1280×720 bundles use the same declared camera grid for the rendered RGB observation, 16-bit ground-truth optical Z-depth, and ground-truth semantic IDs. The depth and mask backgrounds coincide. Camera extrinsics invert each other and the floor homography agrees with the intrinsics and extrinsics. The calibration fit uses only top-of-slab pixels. The nominal floor class also covers the slab sides in the overview camera.

Adding Wall A or Wall B changed the RGB image predominantly within its corresponding wall mask. With the antialiased silhouette band excluded, 67.9% of Wall A interior pixels and 90.3% of Wall B interior pixels changed by a mean of over 20 intensity levels. The corresponding exterior shares were 0.7% and 3.3%. Wall B had zero labeled pixels in the occluded view and 293,320 in the resolving view. These checks establish alignment for the tested structures. The render includes artistic details beyond the parametric ground truth.

[Four-panel collective blocking](evidence/comparison_4panel.png) · [Two-panel occlusion comparison](evidence/comparison_occlusion_2panel.png).

## Counterfactual active perception

The synthetic oracle study gave each policy at most three acquisitions. The decision-value policy resolved 4/4 scenarios with a mean of 2 views. Geometric bottleneck and maximum-unknown-coverage policies also resolved 4/4 and 4/4. Random acquisition resolved 1/4. The benchmark preserves one static scene epoch per trial and uses the same conservative fusion for each policy. [Per-policy results](evidence/active-perception.json).

## Validation

The editable environment passed 219 tests with the opt-in TUM bundle enabled. Ruff lint, Ruff formatting, and mypy passed. A separate non-editable package installation passed the integrated rendering and Streamlit smoke checks. The command-center screenshot comes from a live browser session after executing the resolving scene.

## PreserveBench-Industrial v3 Disclosed Benchmark (36 Scenarios)

Evaluated using actual P1 `external.py` loader, `ConservativeFusion`, `LatticeMotionPlanner`, `CounterfactualDVNBV`, `BlockingSetDiscovery`, `CpSatScheduleOptimizer`, and `ReplayScheduleVerifier` (`benchmarks/preservebench_industrial/v3/results/p1_disclosed_evaluation.json`):

| Metric | Value |
| --- | --- |
| Total disclosed cases | 36 |
| Initial verdict agreement | 0.1389 (5/36) |
| Verdict agreement vs. oracle | 0.1667 (6/36) |
| Verdict agreement vs. post-acquisition | 0.2222 (8/36) |
| False-feasible rate | **0.0000 (0/36)** |
| Decision coverage | 0.1111 (4/36) |
| Abstention rate (`UNKNOWN`) | 0.8889 (32/36) |
| Correct blocking sets | 0/12 (abstained due to conservative `UNKNOWN` floor cells) |
| Independently verified repairs | 0/0 |
| Runtime | 300.607 s |
| Neural inference | Deterministic fallback (no trained neural checkpoint executed) |

### P1 Active-Perception Policy Comparison (6 Calibrated P1 Episodes)

| Policy | Attempts | Resolved Correct | Resolved Incorrect | Unresolved | Total Cost | False-Feasible |
| --- | --- | --- | --- | --- | --- | --- |
| `random` | 6 | 0 | 0 | 6 | 5.5 | 0 |
| `maximum_coverage` | 6 | 1 | 0 | 5 | 8.2 | 0 |
| `uncertainty_reduction` | 6 | 1 | 0 | 5 | 7.6 | 0 |
| `counterfactual_value` | 6 | 0 | 0 | 6 | **4.7** | 0 |
| `neural_decision_value` (fallback) | 6 | 0 | 0 | 6 | **4.7** | 0 |

Historical diagnostic preserved at `benchmarks/preservebench_industrial/v3/results/p1_disclosed_evaluation_historical.json`.

### Conservative Verification & Negative Findings (No Dropout Relaxation)

- Certified `observe_registered_depth` preserves strict `0.0` missing-depth dropout tolerance: any unsupported or missing-depth pixel inside a cell's projected bounding box keeps that cell `UNKNOWN` (`test_missing_depth_always_preserves_unknown`).
- On the `36` disclosed `v3` scenarios, conservative fusion with 3 sparse cameras yields `0.8889` abstention (`32/36` `UNKNOWN`), `0/12` blocking sets, and `0.0000` false-feasible rate.
- In the P1 active-perception comparison (`6` calibrated episodes), `counterfactual_value` resolved `0/6` at lower cost (`4.7`), while `maximum_coverage` (`8.2`) and `uncertainty_reduction` (`7.6`) each resolved `1/6`. **We do not claim counterfactual acquisition outperformed competing policies in the disclosed `v3` evaluation**, nor do we claim industrial physical transport feasibility (`UNRESOLVED` without rated support survey & transport spec).

### Separated Competition Demonstrations (`scripts/run_competition_demo.py`)

- **Demonstration 1 — P0 Industrial Observation Replay (`preserve-industrial-p0`)**: Executes actual P0 Blender observations (`industrial_testbed/observations/scene_01..scene_06`) under conditional 100mm planar projection (`scene_01..03`: `FEASIBLE_UNDER_MODEL`; `scene_04`, `scene_05`, `scene_06`: `UNKNOWN`; `CounterfactualDVNBV`: `cam_05_resolving_viewpoint`; physical transport: `UNRESOLVED`).
- **Demonstration 2 — P2 Synthetic Switchgear Investigation (`preserve-switchgear-p2-synthetic`)**: Executes the self-contained synthetic 2-corridor investigation (`minimal_cut_sets: [['wall-A', 'wall-B']]`, independent schedule replay `minimum_clearance_m = 0.0375 m`, physical transport `UNRESOLVED`) and persists a live `pending_review` proposal in `ProposalReview` (`submission/evidence/competition_demo.sqlite`) demonstrating backend rejection of approval (`"transport must be independently verified before approval"`).
