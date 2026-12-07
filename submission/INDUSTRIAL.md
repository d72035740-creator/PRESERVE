# Industrial integration and submission evidence

The [P0 reconciliation](INDUSTRIAL_P0.md) supersedes this historical release report.

The verified competition fallback is commit `32c3452`. The industrial integration imports
Antigravity commits `b290764` and `941812b` and keeps the original [physical replay](PHYSICAL_SPRINT.md)
and [Amber-compatible archive replay](AMBER_FINAL.md) available.

## Reproduce

Install the project using the README and install `onnxruntime==1.32.0`. Obtain the pinned model
using the physical replay setup. Blender 4.3.2 was used for the supplemental survey. Use a fresh
output directory.

```sh
industrial_testbed/run_integration.sh /path/to/depth-anything-v2-small.onnx /tmp/industrial-run
```

The command renders four synthetic survey views, checks the published sensor inputs, runs CPU
inference and the two acquisition policies through real MCP calls, and writes
`evidence/industrial-report.json`, a protocol JSONL trace and `evidence/independent-audit.json`.
Set `PRESERVE_PYTHON=.venv/bin/python` when the environment is inactive. The program verifies
the ONNX checkpoint digest before inference. [Checkpoint export](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d)

```sh
PRESERVE_INDUSTRIAL_REPORT=/tmp/industrial-run/evidence/industrial-report.json \
PRESERVE_INDUSTRIAL_OBSERVATIONS=/tmp/industrial-run/observations streamlit run ui/app.py
```

## Judge walkthrough

1. Open **Industrial evidence**. Identify PO-4412, submittal SUB-108 and the 2.4 × 1.2 × 2.2 m
   switchgear. The dated construction schedule starts at 07:00 UTC on 1 December 2026 and uses
   integer seconds.
2. Show the first observed decision and the new view selected from the fixed acquisition menu.
   Camera metadata, capture hashes and model measurements are in the MCP trace.
3. Inspect the two-partition cut and its three proper-subset witnesses. Show the repaired
   schedule, separately replayed swept-path verdict and pending human approval.
4. Compare the geometric and neural policies and state the limits of the paired experiment.

## Measured result

| Check | Release observation |
| --- | --- |
| Native camera audit | 8 views across 7 supplied states. Depth/plane control RMSE ranged from 6.29 to 21.26 mm with 87,584 saturated samples excluded. |
| Executed model | Depth Anything V2 Small ONNX, CPU, ONNX Runtime 1.32.0. Ten actual inferences, median 0.745 s, range 0.558–0.893 s. Hosted inference charges were zero and host compute cost was unmeasured. The pinned weights digest and per-view inference timings are in the trace. |
| Policy replay | Geometric 2/2 and neural-guided 2/2 under a one-view budget. Both selected the same resolving camera in each episode. Neural evidence changed both ranking scores while preserving the selections. |
| MCP execution | 29 successful calls. Each result after acquisition passed a separate exact-candidate `verify_schedule` protocol call. |
| Obstruction | Walls A and B form an inclusion-minimal cut. All three proper subsets have feasible witnesses. |
| Repair | Wall B start moves from 172,800 s to 360,000 s. Delivery retains 345,600 s. Verified planar clearance lower bound is 18.75 mm. |
| Optimality | 216,000 weighted objective units. Under the fixed Wall A and delivery starts and one exclusive crew, Wall B must start at or after delivery ends. An independent bound matches the candidate. |
| Approval | Pending human decision. |

The first repair attempt reached the exact-candidate iteration limit after diagnosing the
collective cut. The release uses the existing interval disjunction only when the crew demands
exclude every mid-transport geometry change and completion effects add distinct obstacles.
The final forecast is independently revalidated under the encoded model.

## Evidence boundary

Production integration reads the declared RGB and metric optical-Z sensor files and camera
metadata. It stages those bytes and the converted NPY depth in a separate MCP input directory.
The adapter verifies SHA-256, shape, matrix and coordinate consistency. It treats saturated
16-bit depth as missing and uses distributed visible floor returns to check alignment.
These controls test internal agreement with an authored plane. They are not survey accuracy
measurements. PNG depth is ideal and quantized to 0.2 mm. Supplemental float depth comes from
front-surface Blender rays in the same camera as the RGB render.

Antigravity's original presentation and reference validation remain in their original directories.
Data from those tracks is excluded from operational inference, fusion, candidate ranking and
verification in this integration. The prospective partition footprints come from a labelled
synthetic drawing record. They take effect when their activities finish. Current occupancy comes
from the sensor observations. The eight original viewpoints are audited in their separate epochs.
They include cargo at the start or pad and may occlude the current route.

The supplemental survey is a specifically declared pre-delivery stage of the same industrial
layout. It excludes the temporary cargo, housekeeping pad, roof and overhead services in the
renderer. It preserves the permanent core, perimeter and floor obstacles. The overhead cameras
provide broad floor views for an idealized simulation. The fusion configuration conservatively
projects elevated returns to the floor and retains UNKNOWN where as-built support is missing.
The planner and verifier consume fused occupancy and planned effects.

## Scientific scope

The two policies share initial views, menus, availability assumptions, acquisition costs and
one additional capture per episode. Candidate RGB and depth stay unread by the ranking logic
until selection. Both policies use calibrated projected field-of-view overlap with the same
kind of decision-relevant regions. Neural guidance changes only the conditional prior using
Depth Anything V2 aligned to observed depth. Unreliable alignment falls back to geometry.
Selection, repair and verification are recorded separately. Both paired episodes belong to one
synthetic site. The study supports case-level comparisons with no field generalization.

The schedule verifier covers planar holonomic motion and the exact encoded activities, crew
resource and completion times. Overhead clearance, loading, lifting and in-progress construction
geometry remain outside scope. Approval is advisory and pending. The trace was generated through
local FastMCP stdio. Live Amber connectivity remains unverified.
