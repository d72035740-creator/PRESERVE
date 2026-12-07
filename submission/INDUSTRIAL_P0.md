# Industrial reconciliation and scientific scope

The reconciliation starts at Codex commit `aecd681` and imports Antigravity’s calibration, float32 captures and observation-only scenarios from `6fcfa77`, plus the updated A–G assets and Cycles renderer from `b51fec27`. The competition fallback remains `32c3452`. The six merge conflicts were limited to the supplier’s Blender, manifest, presentation and validation scripts. The merge took the supplier versions of `build_blender_env.py`, `generate_manifest.py`, `generate_presentation.py`, `render_hero_and_cutaway.py`, `scene_spec.py` and `validate_testbed.py`. The supplier generators and assets were retained. The release validation and presentation entry points were then bound to the staged MCP replay.

## Reproduce

Install PRESERVE with `.[dev,cv,planning,optimization,ai,mcp,ui]`, `onnxruntime==1.32.0`, Blender and FFmpeg. The presentation uses Lato when installed and DejaVu Sans otherwise. Use the pinned Depth Anything V2 Small ONNX checkpoint and a fresh output directory. [Checkpoint](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d)

```sh
industrial_testbed/run_integration.sh /path/to/depth-anything-v2-small.onnx /tmp/preserve-p0
```

Set `PRESERVE_PYTHON=.venv/bin/python` if needed. Open the command center with:

```sh
PYTHONPATH=. PRESERVE_INDUSTRIAL_REPORT=/tmp/preserve-p0/evidence/industrial-report.json \
PRESERVE_INDUSTRIAL_OBSERVATIONS=/tmp/preserve-p0/observations \
PRESERVE_INDUSTRIAL_ARCHVIZ=/tmp/preserve-p0/evidence/presentation/asset_a_hero.png \
streamlit run ui/app.py --browser.gatherUsageStats false
```

## Isolation and model boundaries

The staged worker receives exact allowlisted RGB PNGs, float32 NPY optical-Z captures, camera JSON and the declared project records. The worker and its MCP subprocess reject Python file reads and directory enumeration against the unstaged fixture roots. MCP receives only acquired normalized RGB/depth plus wire contracts. The stage never copies semantic masks, expected outcomes, reference occupancy, Blender scenes or the architectural asset tree. The evaluation process reads the development labels only after the worker has written its predictions. This is a reproducible scientific I/O boundary, without a claim of an operating-system sandbox against hostile native code.

`build_base_world`, `build_scenarios`, `wall_a_object` and `wall_b_object` are outside the operational replay. The Blender producer constructs a synthetic scene. The presentation code can draw illustrative reference geometry without feeding it back into perception. Its trajectory panels omit decorative geometry, validate the exact path digest and check it against the separate MCP verification response. Schedule panels bind the original project context and the candidate schedule to the sealed decision.

The corrected native scenes have an 80 mm housekeeping pad. Strict slab support uses a 25 mm floor band and preserves uncertainty for unsupported cells. The separately reported historical 100 mm floor-band projection lets the model test the horizontal plan under a flat-support assumption. A route in that projection provides no evidence that the equipment can mount the pad. The pre-delivery survey excludes the pad, cargo, roof and overhead services. The schedule certificate applies to that declared survey variant. Overhead clearance, equipment lifting, structural loading, field safety and live Amber connectivity remain outside the verified scope.

## Acquisition and decision evidence

Both policies use the same calibrated offer metadata and budget. Projected full-cell coverage, unobstructed planar rays, rays crossing UNKNOWN and rays crossing OCCUPIED are recorded separately. The half weight for an uncertain ray is a disclosed ranking heuristic. The planner still excludes UNKNOWN. Both rankings are frozen before captures are opened. The trace records observed occupancy changes after capture independently from the expected decision-value estimate. Neural priors derive from pinned CPU inference aligned to observations already acquired.

The release A–G files are generated under `evidence/presentation/`. A and B are labeled architectural illustrations. D contains annotated display copies of calibrated synthetic RGB. C, E, F and G use the verified protocol evidence with its recorded scope and pending human approval. The supplier’s original A–G assets remain accessible under `industrial_testbed/presentation/` and in the supplier commit.

## Corrected native results

| Scene | Strict slab-height support | Conditional flat projection |
| --- | --- | --- |
| Baseline | UNKNOWN | Feasible |
| Wall A only | UNKNOWN | Feasible |
| Wall B only | UNKNOWN | Feasible |
| Collective blocking | Certified infeasible | Certified infeasible |
| Occluded | UNKNOWN | UNKNOWN |
| Resolving | Certified infeasible | Certified infeasible |
| Repair-state capture | UNKNOWN | Feasible |

All seven conditional verdicts match the development labels. The four conditional feasible trajectories also passed exact independent swept-path checks on the corresponding conditional worlds. The same cases are UNKNOWN under strict slab-height support. The non-feasibility outcomes remain useful in that stricter setting. Neither profile verifies vertical transitions.

In the native equal-budget comparison, both policies selected `cam_05_resolving_viewpoint`. Of 38 bottleneck cells, 36 were inside its projected frame, two had clear planar rays, 32 had uncertain rays through UNKNOWN and two were obstructed in the planar model. The capture changed 9 cells to FREE and 11 to OCCUPIED. The remaining 18 stayed UNKNOWN. Both policies reached certified infeasibility under the conditional profile. The geometric score was 22.684 and the neural-guided score was 15.411 with 885 supported prior cells on the initial world. The alternative offer was a repeated view from the occluded camera. The two scores used the same candidates, acquired one additional view each and provide no evidence of neural superiority.

## End-to-end decision and verification

The reconciled run recorded 147 schema-checked MCP calls plus a separate two-call candidate cross-check. It executed 94 pinned Depth Anything V2 Small ONNX inferences on CPU. Median model execution was 0.622 s and the observed range was 0.479–0.975 s. No paid API was called. Local compute cost was unmeasured. The trace records model identity, revision, weight and output hashes, timing, uncertainty and comparison diagnostics for each execution.

Both supplemental policies resolved 2/2 paired episodes under the same one-view budget. They selected the same camera in each pair. The verified certificate found both partitions jointly obstructing the fixed delivery, with three feasible proper-subset witnesses. Wall B moved from 172,800 s to 360,000 s, a 52-hour deferral. Delivery retained its 345,600 s start and 360,000 s end. Under the declared exclusive crew and fixed Wall A and delivery starts, the independent objective audit matches the candidate at 216,000 weighted units. The pre-delivery survey variant yielded a planar swept-clearance lower bound of approximately 18.75 mm. The candidate remains pending human approval.

Replaying the exact candidate on the corrected native baseline produced UNKNOWN under strict slab-height support and FEASIBLE_UNDER_MODEL under conditional flat projection. This difference is why the judge demo keeps the survey certificate, native evidence and illustrative architectural view visibly distinct.
