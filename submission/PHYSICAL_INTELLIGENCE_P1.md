# P1 physical transport and acquisition evaluation

P1 adds an opt-in, independently verified transport profile to the verified P0 commit
`87cdf2ee737b594b1ea19e0b3b438ce7e833e47c`. The existing planar tools and contracts
remain available on the original MCP entry point.

## Transport model

The support survey binds whole-cell evidence to the exact world digest and the metric
site grid. A cell may contain an affine elevation patch with uniform vertical error and
grade uncertainty, a confirmed void, or missing support. Its independent overhead evidence
can assert a free vertical column or bound the height of an obstruction across the cell.
Each claim must carry a source digest. Camera-depth agreement, a floor-colored pixel, or
a flat projected floor mask supplies none of these bounds on its own.

The rated transport record binds the equipment ID, contact offsets, loaded upright envelope,
maximum surface grade, allowable upward and downward steps, maximum local support variation,
and overhead margin to a source digest. The verifier recomputes the continuous planar sweep
for the exact path. It then bounds translated and rotated footprint coverage over short
subsegments, compares adjacent elevation intervals along seams and checks headroom under
the same vertical datum. Whole-footprint coverage is deliberately conservative. Straight
segments also admit exact grid-crossing witnesses for a rated contact crossing a void,
excessive step or over-grade patch. An intermediate pose can witness inadequate rated
headroom. A positive verdict requires conservative bounds across the full trajectory.
A negative verdict applies to the submitted trajectory and the rated model. Ambiguity,
missing measurements, unsupported inputs and exhausted subdivisions produce UNRESOLVED.

The grade limit applies to terrain gradient magnitude in any direction. Support-span and
step limits encode the stated transport rating. The model does not solve suspension dynamics,
wheel load distribution, stability, lifting, rigging, floor strength, traction or transient
collisions caused by equipment pitch or roll. Validate the underlying whole-cell and rated
envelope assertions independently before using a result for field work.

The supplier's 80 mm housekeeping pad still has no independently justified transition rating
for the installed equipment and rig. The P1 interoperability check reruns the conditional
native trajectory through the physical verifier and preserves UNRESOLVED when these inputs
are missing. Neither an assumed 80 mm step capacity nor a catalogue rating for unrelated
equipment enters the check.

## Acquisition experiment

The five policies share identical menus, initial observations, acquisition costs and a
maximum of two additional observations. All use the same conservative planner at the
scheduled operation. Coverage counts the projected raster footprint, uncertainty reduction
weights currently UNKNOWN cells under the planar visibility model, and both decision-value
policies use the core counterfactual service. Decision-value ranking falls back to stable
camera ID ordering when the service returns no requests. The neural policy uses aligned
priors from observations already available or falls back to geometric decision value.
Candidate data is exposed to a policy only through its selected capture.

Each episode is evaluated separately against labels loaded after the prediction pass. Regret
is the loss gap to a hindsight oracle enumerating feasible capture sequences with the same
menu and budget. It can stop on resolution or abstain. The predeclared terminal losses are
12 for unresolved, 100 for false feasibility and 30 for false infeasibility, plus listed
capture cost. These are benchmark units. Times measure local orchestration, reading a replay
capture, planning and policy selection. They exclude the original camera acquisition and
upstream ONNX runtime. Seed 36071 controls the fixture generation, random policy and bootstrap.
Report Wilson intervals for marginal rates and within-suite paired percentile bootstrap
intervals for differences in resolution, correctness and regret.

The supplied analytic family has varied gate position, geometry, coverage and sensor failures.
Its independent reference is the authored corridor barrier or open route. The industrial
development track reuses calibrated P0 captures and genuine Depth Anything V2 Small CPU
advisories recorded in the P0 MCP trace. It is a single paired episode and is reported
separately. The analytic track exercises the no-neural-evidence fallback. Neither track
establishes field generalization or neural superiority.

An independent industrial handoff can use `--external SUITE_DIRECTORY`. Version 1 accepts
a strict `manifest.json` with a suite name and episodes. Each episode supplies a fusion
configuration, operation, schedule, initial observations, calibrated offers and optional
initial neural advisory. Initial and candidate files live at
`captures/<episode-id>/<capture-id>.json` and have SHA-256 digests in the public manifest.
The benchmark opens `labels.json` only after the complete policy pass and checks it against
the evaluator digest. To inspect the schema, call
`benchmarks.physical_intelligence.external.Manifest.model_json_schema()`. Keep the label file
and its preparation separate from policy development. No newer independent Antigravity
benchmark was located on the repository's industrial refs during this sprint.

## Amber and approval boundaries

The official competition brief says a specialist can run as an MCP server so Amber can
connect to it. The public resources do not supply a tenant endpoint, credentials, or a
deployment-specific authentication contract. This workspace has no authorized Amber identity.
The local suite verifies wire discovery and schemas, integrity digests, the exact transport
result and the pending human approval boundary. This is local FastMCP interoperability.
Live Amber origin would require an authenticated Amber-initiated call, service-side provenance
and an audit trace that distinguishes it from a generic MCP client.

[Official competition brief](https://kaya-ai-grand-challenge.devpost.com/) ·
[Official resources](https://kaya-ai-grand-challenge.devpost.com/resources)

## Reproduction

Run from the repository root with the README dependencies installed. Supply the P0 trace
and its adjacent native evaluation from the [P0 one-command replay](INDUSTRIAL_P0.md).

```sh
python -m preserve.transport.mcp
python -m benchmarks.physical_intelligence.protocol \
  --p0-trace "$p0/evidence/protocol.jsonl" --output interop.json
python -m benchmarks.physical_intelligence.acquisition \
  --p0-trace "$p0/evidence/protocol.jsonl" --seed 36071 --budget 2 --output acquisition.json
python -m benchmarks.preservebench30.run --output preservebench30
python -m benchmarks.scientific_verification.run --output independent-planning.json
python -m pytest -q
```

The P1 MCP module also exposes Streamable HTTP on loopback for deployment integration.
A live service needs the authorized workspace's identity and deployment configuration.
P1 never applies a candidate schedule.
