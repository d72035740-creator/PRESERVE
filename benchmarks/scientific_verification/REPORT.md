# PRESERVE scientific verification

The sprint starts at release commit `58fc0905940279a02f12d4a7dede8e62df1217f2`. The evaluation concerns rigid holonomic equipment in a planar SE(2) model. Site use still requires reviewed evidence and human approval.

## Confirmed defects

| Finding | Change and regression coverage |
| --- | --- |
| PreserveBench-30 `swept-02` exhausted search because its centered disk relaxation fit the corridor | Added a sufficient continuous orientation obstruction. Tests verify the release L-bend and check that removing its walls restores feasibility. |
| Independent verification raised a mapping error when a requested delivery was absent and failed to pass its deadline to the built-in continuous sweep | Return missing evidence for absent transports. Pass the deadline to the sweep and report a timeout if it expires during verification. |
| An interval cut could generalize a subset obstruction across schedules that remove initial geometry used by its proof | Fall back to exact candidate exclusion if original activities can remove initial obstacles. A regression holds the blocking installation fixed and reopens access by moving the removal of an initial pier. |
| The viewpoint service presented weighted visibility as bits and could accept a result from another world revision or return an aim different from the one scored | Emit the dimensionless `visibility_score`, retain the legacy name as an input alias, bind the reachability result to the exact query context, and return the evaluated aim. The two UI displays use the updated label. |
| The observation loop bypassed conservative fusion when its static-scene metadata differed | Resume the declared scene and capture window or explicitly adopt a reference world with no prior observations. Run the same conservative fusion in both cases. The loop rejects observations from a different epoch. |
| Artifact writes could succeed for a missing project and overwrite reports. Reads accepted arbitrary files on disk under plausible project and artifact names | Require registered projects and artifacts. Publish completed reports atomically, bound payload size, reject symlink traversal in project directories and artifact files, and verify registered digests. Reject conflicting world evidence IDs and inconsistent content-addressed evidence references. |

The audit exercised the existing continuous sweep, conservative UNKNOWN handling, temporal completion semantics, non-monotonic subset checks, and CP-SAT timeout and infeasibility handling. The changes retain UNKNOWN for search failure and for geometry changes strictly inside a transport interval. The optimizer can return a verified repair after skipping a cheaper unresolved candidate, with physical optimality reported as unproven.

### The release L-bend

The outer walls constrain the whole footprint to (x \ge 1.0) and (y \le 4.4) m. The centered 2.4 × 1.0 m rectangle extends (3.4/(2\sqrt{2}) \approx 1.20208) m along each coordinate at both (\pi/4) and (3\pi/4). At either angle the reference point must satisfy (x \ge 2.20208) and (y \le 3.19792). Those bounds lie inside the known inner-corner obstacle for the relevant workspace extent. Any continuous yaw from (\pi/2) to zero crosses one of the two angles, including a yaw path that winds around the circle. The implementation uses rational outward bounds for the projections and ignores UNKNOWN cells and requested clearance in this obstruction proof.

### Observation decision model

Each cluster generates two worlds. The hypotheses set the whole cluster FREE or OCCUPIED and preserve other cells. The planner and independent replay evaluate reachability and verify candidate CP-SAT repairs. The action menu contains those candidate schedules, cross-checked in both hypotheses, plus deferral. An action can be selected only if it is verified in every state relevant to that decision. The reported net value is the minimum modeled loss before observing minus expected minimum modeled loss after observing, minus capture cost. Defaults are an illustrative 0.5 FREE prior, deferral cost 100 objective units, and observation cost 0.1 objective units per metre of range. These values are configurable and uncalibrated. The report exposes reachability, repair status, available objectives, prior and posterior losses, and projected coverage. An unresolved repair leads to deferral in this menu and carries its original status.

The coverage model checks line of sight, field of view, and range to every cluster-cell center. Partial views can still appear as guidance and receive zero modeled information benefit. Mixed occupancy, missed detections, three-dimensional occlusion, and travel to the camera pose are outside this observation model. A standpoint flagged as human-safe reflects the supplied declaration.

## Synthetic evaluation

| Metric | Release rerun | Sprint PreserveBench-30 | Held-out suite |
| --- | ---: | ---: | ---: |
| Exact verdict agreement | 29/30 | 30/30 | 6/6 |
| False-feasibility events per motion trial | 0/30 | 0/30 | 0/6 |
| False obstructions per expected feasible trial | 0/7 | 0/7 | 0/1 |
| Exact cut-set matches over predicted sets | 12/12 | 12/12 | 3/3 |
| Exact cut-set matches over expected sets | 12/12 | 12/12 | 3/3 |
| Verified repairs per repair trial | 6/6 | 6/6 | 3/3 |
| Independent enumerated repair objective matches | — | — | 3/3 |
| Planning timeouts per motion trial | 0/30 | 0/30 | 0/6 |
| Discovery budget exhaustion per discovery trial | 0/12 | 0/12 | 0/3 |
| Repair timeouts per repair trial | 0/6 | 0/6 | 0/3 |
| Total benchmark wall time | 72.41 s | 28.71 s | 6.61 s |

Exact verdict comparison includes UNKNOWN as a label. A false-feasibility event is a feasible claim for a case labeled otherwise or a proposed witness that fails the full-body audit. False obstruction measures a certified obstruction in an expected-feasible case. The six release repair objectives in order were 10, 10, 2, 2, 10, and 10 on the sprint branch.

The held-out fixtures were authored separately from PreserveBench-30. Ground truth uses positive-clearance piecewise straight witnesses through open apertures, a crosscut when all gates close, coordinate bounds at mandatory headings, and exhaustive integer enumeration of the sole movable activity in each repair. Objective and candidate validity are both checked. The three repair objectives were 5, 5, and 5. The independent oracle can establish the optimum on these fixtures even when the production solver leaves cheaper mid-transport candidates unresolved. In a concurrent run the order-four discovery exhausted its 10 s budget. A rerun with less contention recovered the cut and all 15 proper-subset witnesses. This is a wall-clock sensitivity, and the published held-out results use the latter run.

The single unknown aperture has two labeled physical outcomes. The unobserved system abstained in both. A simulated perfect reading at the top-ranked view resolved 2/2 outcomes correctly, with 0/2 false-feasibility events. This paired synthetic measurement covers decision resolution under ideal acquisition.

The production planner supports the conclusions better than the evaluated ablations on this suite. PreserveBench-30's point proxy made 12 false-feasibility claims in 30 motion trials. Treating unknown as free made six. Single-activity discovery recovered two of 12 expected collective cuts, and the scheduling-only candidates failed the physical audit in all six repair trials. These comparisons use small synthetic suites and are case-level results. The release rerun shared the CPU with other checks. Total wall times are descriptive and unsuitable for a speed comparison.

## Signature scenario

The two walls were individually permissible under the declared model. With both walls complete, the delivery changed from feasible to certified obstructed and the audit verified all three proper subsets of the cut. The repair moved Wall B by 15 s and retained the original delivery time and Wall A start. The independently verified path had a conservative clearance lower bound of 37.5 mm. The optimizer reported objective 10 and optimality under the declared shared-resource model. The demo uses synthetic, ground-truth-assisted floor images. [Measured signature results](artifacts/signature.json).

## Reproduce

```sh
python -m pip install -e '.[dev,cv,planning,optimization,ai,mcp,ui]'
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m examples.signature_demo
python -m examples.signature_demo --output /tmp/preserve-signature.json
python -m benchmarks.preservebench30.run --output /tmp/pb30-final
python -m benchmarks.scientific_verification.run --output /tmp/preserve-heldout.json
```

To rerun the release, check out the pinned commit separately and run its PreserveBench-30 command with the same environment. The measured sprint tabulations, per-case outputs and runtime denominators are in [PreserveBench-30 results](../preservebench30/artifacts/results.json) and [held-out results](artifacts/heldout.json).

## Real datasets

The acquisition command in the [dataset protocol](../evaluation/README.md#reproduce) enforces size limits and checks pinned SHA-256 values. Both TUM recordings and all four Rohbau3D source files passed those checks. The run used the catalog review files and the existing CPU benchmark.

| Recorded metric | TUM Freiburg1 Floor | TUM Freiburg1 Room |
| --- | ---: | ---: |
| RGB-only calibration unavailable | 13/13 frames | 7/7 frames |
| Reference-assisted XY RMSE | 6.67 mm / 7 held-out points | 9.51 mm / 5 held-out points |
| Fused UNKNOWN coverage, each of three assisted tracks | 2,736/2,736 cells | 3,618/3,618 cells |
| Occupied recall, each assisted track | 0/430 known occupied cells | 0/973 known occupied cells |

All six assisted fusions emitted zero FREE and zero OCCUPIED cells. A matched rerun at the release commit reproduced the same TUM measurements apart from timing. False-free rate and occupied precision have zero prediction denominators. The calibration diagnostics use reserved samples from the reference depth stream and measure within-stream consistency. The evaluator supplies seed clicks and reference calibration, while the release evidence gate requires reviewed floor or obstacle geometry for occupancy claims. Raw depth and RGB frames are excluded from the repository.

Rohbau3D Site 01 Scene 01016 had a 1.51 mm scanner-floor vertical holdout RMSE across 166,442 source points. Projection from one viewpoint yielded 3,549 FREE, 429 OCCUPIED, and 6,122 UNKNOWN cells on the 10,000-cell grid. The production planner verified the cart and its quarter-turn goal. The wide-body case was unresolved. The point proxy's proposed wide-body path failed the original-footprint audit. These are tests on scan-derived reference geometry with synthetic equipment. Independent voxel-level occupancy truth and a 3D clearance certificate would require additional measurements and modeling.

The run took 21.83 s and executed 28 planning trials over both reference worlds and their ablations. Production independently verified 4/7 reference planning cases and left 3/7 unresolved. TUM Room lacked a suitable observed patch for the reference planning scenario. See [measured per-case results](artifacts/real/results.json), [build metrics](artifacts/real/build-metrics.json), and the [Rohbau3D visualization](artifacts/real/rohbau3d-planning.png).

```sh
python -m pip install 'Pillow>=10,<14' 'matplotlib>=3.8,<4'
python -m benchmarks.evaluation.run --runs /workspace/work/preserve-data --output /tmp/preserve-real-final
PRESERVE_TUM_FLOOR_RUN=/workspace/work/preserve-data/freiburg1_floor-run \
  python -m pytest -q tests/perception/test_evidence_gate.py
```

The `--runs` path is the directory containing all three validated `*-run` bundles. Use the dataset protocol's `acquire` and `build` commands to populate that directory. The Rohbau3D preprocessing needs the system `zstd` command.

## Acceptance checks

The default pytest suite passed 210 tests and skipped the opt-in real-data test. Enabling the TUM development bundle passed all five evidence-gating tests, including that test. Ruff lint, Ruff format check, mypy, the signature demo, and PreserveBench-30 passed.

## Scope limits

The obstruction checks are sufficient certificates for particular geometric patterns. Continuous search remains incomplete. The schedule verifier abstains when geometry changes strictly during transport. A full space-time trajectory, overhead clearance, structural loading, non-holonomic motion, lifting dynamics, and authenticated multi-tenant access control are outside this sprint. Project registration is in-memory, artifact limits apply after the store receives input, and evidence digests bind contents or declared identities without authenticating the external source. The canonical output key `visibility_score` requires existing serialized-output consumers to update their field lookup.
