# Sprint 2G evidence-gated perception

The production OpenCV backend now preserves material segmentation as a proposal in the diagnostic image and cell labels. Only a fully supported reviewed floor cell is emitted as FREE. The gate applies equally to automatically chosen seeds, manually chosen seeds, and seeds derived from depth review. An independently collected metric world can still enter the planner through its own provenance, as the scan benchmark does. The planner, verifier, and fusion reject legacy worlds or observations carrying pre-gate OpenCV provenance. Regenerate those maps from their original inputs. The canonical schemas, search, sweep, and schedule optimization algorithms are unchanged.

| Evidence | Canonical occupancy | Diagnostic or next action |
| --- | --- | --- |
| Material match or draft floor outline | UNKNOWN | Review floor or gather independent clearance evidence |
| Full cell coverage by reviewed visible floor | FREE | Supported under the calibrated planar model |
| Reviewed ground contact or measured obstacle footprint | OCCUPIED | Preserve supplied contact or footprint evidence |
| Inferred obstacle extent, occlusion, partial view, or conflicting support | UNKNOWN | Verify obstacle, acquire another view, or resolve the conflict |
| Missing or invalid metric calibration | No metric output | Obtain calibration evidence |

A capture review binds the named reviewer to the original image SHA-256. CLI evidence includes the SHA-256 of the config with the annotated polygons. The production observation ID incorporates the gate version. The review attestation records a human-assisted input rather than independently certifying the scene. Occlusion can be overcome by a separate compatible observation with decisive evidence. Conflicting occupied and free support stays unknown across fusion revisions.

The CLI writes `evidence-requests.json` with actions, subject and frame IDs, and metric bounds where available. Calibration requests have no metric bounds. Downstream code can consume `ObservationResult.evidence_requests` or call `preserve.active_perception.requests_for_world` for fused-world gaps. These are inputs for future viewpoint ranking.

## Review a capture

1. Use the [browser annotation tool](../../examples/perception/annotate.html) and the stored-pixel PNG produced with `python -m preserve.perception.cli IMAGE REFERENCE.png --prepare`.
2. Mark surveyed floor landmarks or supply a separate valid canonical calibration. Trace unobstructed visible floor only. A material seed proposes a region for inspection. Mark foreground occluders and any observed on-plane obstacle contact. For an observed footprint, trace only its verified on-plane corners. Do not extrapolate hidden edges. Inferred metric footprints stay UNKNOWN; measured `reviewed_footprints` use site metres.
3. Enter the reviewer ID and SHA-256 of the **original image passed to the backend**, then attest to the annotations and export the JSON. The prepared PNG is an alignment aid. Run `python -m preserve.perception.cli IMAGE CAPTURE.json NEW_OUTPUT`, optionally with `--calibration CALIBRATION.json`. Use a new output directory to distinguish review passes.
4. Inspect `floor-proposals.png`, `floor-mask.png` and the diagnostic cell labels. Supply the gate's canonical observation to fusion. Keep the proposals with the review evidence.

## Measured validation

The [Sprint 2E report](../evaluation/README.md) and its artifacts remain the historical baseline at `39c2eb2`. The new [structured results](results.json) keep TUM Floor as development and Room as retrospective. Additional validation uses five newly screened, people-free RGB/depth pairs from public TUM Freiburg 1 XYZ, a different recording with the same sensor family and similar indoor setting. Four XYZ images received visible-floor boundary review against RGB. The study uses a single Codex review pass and does not establish independent site generalization.

All measured tracks are **reference-calibrated**. The independent registered depth and pose stream provides the evaluation grid and the input floor homography, with the same limitations documented in Sprint 2E. The boundary polygons were traced from RGB previews. Holdout reference labels are loaded for scoring after the predictions. The hypothetical material-proposal column measures what would happen if the proposal label were accepted as free. No proposed geometry enters production occupancy. The unit of aggregation is a frame-cell. Repeated views may cover the same spatial cell.

| Recording and input | Frames | False-free proposals if accepted | Production false free | Production unknown | Occupied recall | Backend time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Floor, depth-informed seeds | 3 | 1 of 6 scored | 0, no FREE emitted | 100% | 0% | 0.30 s |
| Floor, RGB boundary review | 3 | — | 0 of 98 scored | 98.81% | 0% | 0.18 s |
| XYZ, fixed RGB seed | 5 | 21 of 22 scored | 0, no FREE emitted | 100% | 0% | 0.41 s |
| XYZ, RGB boundary review | 4 | — | 9 of 45 scored | 98.90% | 0% | 0.26 s |
| Room, fixed RGB seed (retrospective) | 7 | 35 of 35 scored | 0, no FREE emitted | 100% | 0% | 0.48 s |
| Room, depth-informed seeds (retrospective) | 3 | 2 of 59 scored | 0, no FREE emitted | 100% | 0% | 0.33 s |

The gate suppressed every material-derived free prediction. The XYZ review disagreements are retained in the report. A visible reviewed patch can overlap elevated returns in the reference projection; the study did not adjudicate every disagreement as a specific annotation or calibration error. The reviewed-floor output remains scoped to the supplied evidence. These real frames lacked reviewed obstacle outlines, so no occupied cells were recovered. Synthetic adversarial regressions exercise reviewed obstacles, conflict, occlusion, missing calibration and planner refusal of legacy visual occupancy. Unknown coverage and unlabeled denominators remain visible in the JSON. Timing reflects one CPU run and includes backend evidence-request generation. No uncertainty bound is inferred.

## Reproduce

Prepare the TUM Floor development and Room retrospective bundles per [Sprint 1E](../datasets/README.md). Acquire the fresh TUM XYZ archive using the pinned SHA-256. The archive was 448,204,271 bytes. The benchmark publishes the review metadata and aggregate results. Source RGB and depth files stay local. [TUM RGB-D attribution and terms](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)

```sh
python -m pip install -e '.[dev,cv,planning,optimization]' 'Pillow>=10,<14'
python -m benchmarks.evidence_gating.run \
  --archive assets/datasets/freiburg1_xyz.tgz --prepare-fresh assets/datasets/freiburg1_xyz-run
python -m benchmarks.evidence_gating.run \
  --development assets/datasets/freiburg1_floor-run \
  --fresh assets/datasets/freiburg1_xyz-run \
  --retrospective-room assets/datasets/freiburg1_room-run \
  --output /tmp/preserve-2g-results.json
PRESERVE_TUM_FLOOR_RUN=assets/datasets/freiburg1_floor-run python -m pytest
```
