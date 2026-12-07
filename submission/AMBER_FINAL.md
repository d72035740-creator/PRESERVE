# PRESERVE · Amber-compatible switchgear decision

## Judge walkthrough

1. Open the trace and show `ingest_project_context`. PO-DC17-4481 line 010 resolves against
   the approved SWGR-LVA-01 submittal and the noon delivery slot on 14 December 2026, IST.
   Drawing GA-A210/C03 defines the route and the schedule supplies two partition closure activities.
2. Show the calibrated archived right stereo photo, its model run and the first certificate.
   The two scheduled panels obstruct the corridor in the baseline. Missing observed start support
   prevents verified counterfactual closure diagnosis. The agent requests another view.
3. Show `rank_counterfactual_views` for the pre-closure route. The ONNX report supplies a bounded
   prior derived solely from fit and reserved stereo anchors. The actual second-view archive input is
   an operator-provided replay.
4. Show the second certificate: the two activities form an inclusion-minimal collective cut, with
   independently verified witnesses for its proper subsets. Replay verifies the recovered schedule
   and keeps the human decision pending. Read the objective, scope and clearance lower bound.
5. Verify the certificate hash and show the printed original-capture sheet. State what still depends
   on the original operator photography and real Amber deployment.

## Architecture and trust boundary

`ProjectContext` joins the exact procurement IDs, model and equipment tag, approval, milestone
timestamp, planned activity and drawing frame. It derives a conservative rectangular swept
footprint by padding approved dimensions by the declared clearance requirement. The declared
camera record fixes each observation's canonical JSON SHA-256, RGB SHA-256 and logical time.
Out-of-window captures, contradictory record IDs, ambiguous joins and missing records produce
explicit escalation. All project tools are read-only.

The new `certify_project_decision` MCP response keeps references at the record and observation
level. It fuses only bound typed observations, runs the geometric decision engines and independently
replays the exact proposed schedule. Cut-set proper subsets and full swept revalidation are included.
Confidence scores are an ordinal presence-of-evidence rubric with values 0, 40 and 80.
Statistical calibration is unavailable. The envelope SHA-256 covers its inner certificate serialized as UTF-8
JSON with sorted object keys, no insignificant whitespace, non-ASCII characters emitted directly
and nonfinite values disallowed. Verify with `canonical_sha` in `preserve.project.context`.
The source identity assertion remains the operator's responsibility. The hash carries no signature.

Depth Anything V2 is used only in next-view ranking. An affine map estimates inverse optical depth
from registered sensor anchors with trimming and a disjoint spatial residual check. Aligned model
depth at UNKNOWN cell centers contributes at most a bounded adjustment to a binary cluster
clear-state prior. Geometric bottleneck membership, estimated view availability and acquisition
cost still determine expected decision value. Unsupported cells and unreliable alignment use the
geometric policy. The world, planner, CP-SAT solver and verifier consume measured geometry.

## Reproduction

Start from the [physical replay preparation](PHYSICAL_SPRINT.md) for optical-depth files and the
pinned ONNX checkpoint. Then run the project and measurement harnesses.

```sh
python -m examples.amber_switchgear --inputs sprint-run/motorcycle \
  --checkpoint sprint-run/inputs/depth-anything-v2-small.onnx \
  --output sprint-run/evidence/amber-final.json
python -m benchmarks.grand_challenge.verify_amber sprint-run/evidence/amber-final.json \
  sprint-run/evidence/independent-amber.json
python -m benchmarks.grand_challenge.neural_acquisition \
  --input sprint-run/motorcycle/Motorcycle-view-0.json \
  --input sprint-run/motorcycle/Motorcycle-view-1.json \
  --input sprint-run/playtable/Playtable-view-0.json \
  --input sprint-run/playtable/Playtable-view-1.json \
  --checkpoint sprint-run/inputs/depth-anything-v2-small.onnx \
  --output sprint-run/evidence/neural-evaluation.json
python -m examples.perception.tabletop_kit sprint-run/evidence
```

## Recorded results

The final DC17 trace completed seven MCP calls. It requested evidence after the first view and
reached pending approval after the second. It moved the north partition from 10:00 to 13:00 IST
and retained the 12:00–13:00 delivery. The objective was 18,000 weighted units, with optimality
limited to the encoded schedule and planar model. The production swept clearance lower bound
was 20 mm in the synthetic project frame after padding the approved footprint. The independent
audit covers the two-panel crosscut, all three proper subsets and the selected crew order.

| Paired policy | Resolved of 32 | False feasible | False infeasible | Usable coverage units |
| --- | ---: | ---: | ---: | ---: |
| Maximum unknown area | 18 | 0 | 0 | 344 |
| Nearest region | 18 | 0 | 0 | 259 |
| Geometric decision value | 19 | 0 | 0 | 260 |
| Availability-aware geometry | 19 | 0 | 0 | 259 |
| Neural-guided decision value | 19 | 0 | 0 | 264 |
| Naive neural-as-truth diagnostic | 29 | 1 | 0 | 0 |

Neural guidance changed two selections relative to availability-aware geometry. Both resolved
the same 19 cases. The two-sided scene-level sign-flip test returned p = 1.00. The naive diagnostic
also emitted two unsupported decisions where the stereo reference abstained. It was run only
inside the evaluation harness.

| Model measurement | Repetitions | Median | IQR | p95 |
| --- | ---: | ---: | ---: | ---: |
| CPU load plus inference | 4 | 1.81 s | 0.95 s | 3.74 s |
| CPU warmed inference | 30 | 1.04 s | 0.25 s | 1.59 s |

The run used an AMD EPYC 7763 host, three available logical CPUs and ONNX Runtime
1.32.0 with two inference threads. Peak process RSS was 706 MiB. Hosted inference charges were
zero and local cloud compute cost was unmeasured. The checkpoint and individual RGB-derived
predictions have recorded SHA-256 values. Anchor holdout relative RMSE ranged from 4.9% to 9.6%
across the four benchmark views.

## Scientific limits

- Project records, equipment, scheduled walls and the 40× geometric transfer are synthetic.
  Source RGB and optical depth are real archived Middlebury measurements. In the project scene
  the original stereo crop serves as a scaled analogue. Its derived project coordinates cannot
  establish dimensions or clearances at an operating data center. The archive timestamps in
  certificate observations are logical capture order.
- The policy comparison freezes a common menu and one acquisition per task. Availability, costs,
  coverage units and relevance weights are simulated. Patch labels use reserved stereo pixels and a
  source-derived plane. Policies that acquire evidence use those labels and abstain if unavailable.
  Their zero false-feasibility and false-infeasibility counts follow from the oracle design.
- Only two archive scenes contribute independent clusters. Cluster intervals and the exact paired
  sign-flip test have weak power. The model's training exposure to these public archives is unknown.
  This is a target-patch replay, without real viewpoint travel or a field generalization estimate.
- 3D overhead, loading, dynamic motion during construction and field certification remain outside
  the planar proof. Replayed MCP is local stdio. Real Amber connectivity was not measured.
  [Original capture instructions](ORIGINAL_CAPTURE.md)

[Middlebury archive and calibration](https://vision.middlebury.edu/stereo/data/scenes2014/) · [Pinned model export](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d)
