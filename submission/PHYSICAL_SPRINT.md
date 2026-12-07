# PRESERVE physical evidence sprint

## 4-minute judge walkthrough

1. **0:00–0:45.** Open `demo.html` in the evidence bundle and show the Middlebury Motorcycle right view. The archive contains physical RGB, structured-light disparity and stereo calibration. The barrier installation, delivery times and scale payload are a synthetic test scenario on that floor.
2. **0:45–1:25.** Show `capture-1` and `view-1:baseline` in `motorcycle.json`. The pinned CPU model produces relative inverse depth. Calibrated optical depth supplies the observed occupancy. The scheduled barrier certifies a future crosscut. Floor evidence at the proposed route's start is still missing.
3. **1:25–2:15.** Show the view request and state `awaiting_evidence`. Submit the second archived camera view in a new process with the same journal. The job resumes from its committed checkpoints, fuses the new observation and increments the world revision. The operator supplies the archived camera file. The replay does not simulate a physically executed camera move.
4. **2:15–3:10.** Show `view-2:debt`, `view-2:repair` and `view-2:candidate`. The barrier start moves from 0 s to 3 s. Delivery stays at 3 s. A separate MCP verification evaluates the exact proposed schedule. The independently enumerated minimum is 3 objective units among schedules with static geometry throughout transport. The 2-unit midpoint alternative remains unresolved.
5. **3:10–4:00.** Approval is pending. Show the separate Playtable result and the fixed-schedule ablation, which escalates without proposing a change. Present the calibration residuals and the modeled clearance bound together.

## Architecture and evidence boundary

| Stage | Contract and behavior |
| --- | --- |
| Local MCP entry | `ingest_registered_depth` validates input sizes and content hashes, checks encoder declarations and accepts only relative file paths inside the operator-configured physical-input root. Requires rectified, co-registered RGB and optical-Z depth in metres. |
| Metric observation | Intrinsics, a right-handed rigid camera-to-site transform and spatially distributed floor controls must pass the empirical residual gate. Complete projected pixel support is required for a FREE cell. Unobserved, invalid or occluded support stays UNKNOWN. Elevated measured returns in the specified height band can mark OCCUPIED. |
| Neural advisory output | Pinned Depth Anything V2 Small ONNX executes on RGB alone. Model latency, runtime, graph and output SHA-256, quantiles and depth-order disagreement are recorded. No confidence output is available. Hosted API charges are zero for these local calls. Host compute cost was unmeasured. |
| Conservative fusion and timing | The first observation creates a scene-qualified world. Each accepted new observation advances the revision under the same declared static epoch. Contradictory support stays UNKNOWN. A different scene or time window requires a new run. |
| Resumable orchestration | The local agent journals the immutable job, offered captures, started calls, validated responses and decisions in SQLite. Reopening a run resumes incomplete calls and reuses committed results. A lock serializes writers. Repeated tool failures and unsupported repairs escalate. |
| Verification and approval | The agent invokes the existing discovery and CP-SAT repair tools, independently replays the exact candidate through `verify_schedule`, and checks operation coverage before emitting pending approval. There is no write-back to a construction scheduler. |

The decision-value tool accepts optional operator-provided views with an acquisition cost and a probability of returning usable evidence. An unsuccessful acquisition leaves the modeled loss unchanged. The geometric policy reuses line-of-sight calculations for each standpoint and prioritizes views that observe missing endpoint support. Offered standpoints still require operator review.

## Reproduce

Use a fresh output directory and the installation in the project README. The neural dependency is optional for core operation and required to reproduce the measured model run.

```sh
python -m pip install 'onnxruntime==1.32.0'
mkdir -p sprint-run/{inputs,motorcycle,playtable,evidence}
source_url=https://vision.middlebury.edu/stereo/data/scenes2014/zip
for scene in Motorcycle Playtable; do
  curl -fL "$source_url/$scene-perfect.zip" -o "sprint-run/inputs/$scene-perfect.zip"
done
revision=4472b7362082ad9968fee890ca0f1e5aca36b93d
curl -fL "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/$revision/onnx/model.onnx" \
  -o sprint-run/inputs/depth-anything-v2-small.onnx

for scene in Motorcycle Playtable; do
  lowercase=$(printf '%s' "$scene" | tr '[:upper:]' '[:lower:]')
  python -m benchmarks.grand_challenge.stereo "$scene" \
    "sprint-run/inputs/$scene-perfect.zip" "sprint-run/$lowercase"
done

checkpoint=sprint-run/inputs/depth-anything-v2-small.onnx
for view in 1 0; do
  python -m examples.physical_challenge --inputs sprint-run/motorcycle \
    --checkpoint "$checkpoint" --view "$view" \
    --database sprint-run/evidence/motorcycle.sqlite --trace sprint-run/evidence/motorcycle.json
done

python -m examples.physical_challenge --scene Playtable --view 0 --run-id physical-holdout \
  --inputs sprint-run/playtable --checkpoint "$checkpoint" \
  --database sprint-run/evidence/playtable.sqlite --trace sprint-run/evidence/playtable.json
python -m examples.physical_challenge --scene Playtable --view 1 --run-id physical-fixed --fixed \
  --inputs sprint-run/playtable --checkpoint "$checkpoint" \
  --database sprint-run/evidence/playtable-fixed.sqlite --trace sprint-run/evidence/playtable-fixed.json

python -m benchmarks.grand_challenge.verify sprint-run/evidence/motorcycle.json \
  sprint-run/evidence/playtable.json --output sprint-run/evidence/independent-verification.json
python -m benchmarks.grand_challenge.acquisition --output sprint-run/evidence/active.json
python -m benchmarks.grand_challenge.render sprint-run/evidence/motorcycle.json \
  sprint-run/motorcycle/Motorcycle-view-1.png --output sprint-run/evidence/demo.html

python -m benchmarks.preservebench30.run --output sprint-run/evidence/preservebench30
python -m benchmarks.scientific_verification.run --output sprint-run/evidence/heldout.json
python -m benchmarks.decision_intelligence.eval --output sprint-run/evidence/legacy-active
```

To reproduce the exact-query ranking comparison, install the README dependencies in an isolated checkout of `e637201e01b92412857de6d4ef418302f6378ba0`. Pass that environment's Python as `--base-python` to `python -m benchmarks.grand_challenge.rank_replay` with the physical trace as `--trace` and a JSON path as `--output`.

## Recorded results

| Evaluation | Result |
| --- | --- |
| Motorcycle physical replay | 13 successful MCP calls across two processes. Floor revision 2 supported an independently verified path with a 6.97 mm modeled clearance lower bound. |
| Playtable new scene | 6 successful MCP calls and a verified repair, with a 3.06 mm modeled clearance lower bound. Fixed-schedule ablation escalated as solver-infeasible. |
| Geometric view search | On the same Motorcycle request, median MCP call time dropped from 25.31 s to 4.05 s across three sequential calls per version. The new top view included missing endpoint support. Timings are descriptive for this Cloud run. |
| Availability-aware acquisition | 60/96 cases resolved and 15.18 mean total loss, compared with 37/96 and 17.69 when ranking with perfect capture assumed. The synthetic oracle applied the same capture outcomes to every policy. |
| Regression benchmarks | PreserveBench-30 retained 30/30 verdicts, 12/12 expected cut sets and 6/6 verified repairs. The six existing held-out synthetic fixtures retained 6/6 verdicts and 3/3 verified repairs. |

## Judge-facing limitations

- The site observations are public, people-free stereo images of static indoor scenes. The schedules and 22 mm scale payload are synthetic. The archives are new to this repository's evaluation. Playtable is a separate scene using the same method and thresholds. Its route uses a visible floor strip, so this is a new-scene case study rather than a blind collection or representative construction-site sample.
- The dataset supplies metric stereo calibration and structured-light disparity. Floor calibration uses selected visible floor points. The left check holds out image positions and shares the source disparity. The right check additionally uses the publisher's stereo registration and left-view positions. Neither check is an independent site survey. Archive replay timestamps express logical order.
- Relatively narrow clearances are estimates under a rigid planar holonomic model. The main clearance lower bound is about 7 mm and the largest observed floor-control residual is about 8.65 mm. Physical safety, 3D clearance, load, lifting, changing geometry during transport and camera access need separate engineering review.
- The 2-unit midpoint schedule remains physically unresolved by the static verifier. The 3-unit candidate is the minimum among the independently enumerated static-during-transport options. No global physical optimum is established.
- The active-perception comparison uses a synthetic one-view loss oracle with supplied reliability probabilities. It measures decision loss in that model. The physical demo shows actual archived-view ingestion. It does not measure field acquisition success or calibrate a viewpoint probability.
- FastMCP was exercised locally over stdio. Amber runtime connectivity, authenticated remote deployment, live camera capture and field installation were outside the reported execution. PRESERVE routes the proposed change to a pending human decision.

[Middlebury stereo sources and calibration](https://vision.middlebury.edu/stereo/data/scenes2014/) · [Pinned ONNX export](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d) · [Depth Anything V2 model](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)
