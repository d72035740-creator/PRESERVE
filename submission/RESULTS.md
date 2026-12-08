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

### Missing-Depth Robustness (`max_cell_dropout_fraction=0.05`)

- `observe_registered_depth` preserves `max_cell_dropout_fraction=0.0` by default. With `0.05` enabled on `v3/`, isolated missing-depth pixels (`<=5%`, `>=9` floor-band pixels, `0` non-floor hits) are tolerated while thin valid obstacles and `>5%` dropouts remain rejected (`test_missing_depth_dropout_tolerance_preserves_safety_invariants`).
- On the `36` industrial scenarios, overall `abstention_rate` remained `0.8889` (`false_feasible_rate = 0.0`) because 3 sparse cameras leave occluded corridor cells unobserved.

### 12-Step Competition Demonstration Bundle

`scripts/run_competition_demo.py` executed all 12 competition steps against P0 observations and P2 `Investigations` + `ProposalReview` (`submission/evidence/competition_demo_bundle.json`, `bundle_sha256: 1100b3665356c0ad7ba43b7f41e4b16685f2486849538b188d94f0c3a1671c70`), demonstrating backend rejection of approval when physical transport is `UNRESOLVED`.
