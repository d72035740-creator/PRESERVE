# Historical Blender release limitations (e637201)

[Current industrial integration and evidence](INDUSTRIAL.md). The results below retain their original scope.

- The six published 1280×720 RGB observations are Blender Cycles renders. The reference depth and semantic masks are ray-cast from parametric geometry with the same camera. Artistic detail and lighting in RGB can differ from the simplified reference geometry. Both observation tracks use synthetic calibration controls, and only the assisted track uses reference-derived occupancy annotations.
- The held-out and PreserveBench-30 inputs are synthetic. Their denominators are scenario counts, and their timings describe individual runs.
- The pinned TUM real-data evaluation found unavailable RGB-only calibration in 20/20 frames and fully UNKNOWN fused occupancy in all six assisted tracks. The Rohbau3D reference grid comes from one registered scanner view. Benchmark objects and schedules in the reference scans are synthetic.
- Planar holonomic SE(2) covers rigid floor translation and yaw. Overhead clearance, loading and lifting are outside scope. Geometry changes inside a transport interval can remain UNKNOWN.
- The decision-value priors and costs are illustrative. View visibility uses a planar model. `visibility_score` is a dimensionless geometric heuristic.
- The competition trace uses OpenCV CPU execution. GPU checkpoint inference, live Gemini, and actual Amber runtime connectivity were outside the execution that generated this release evidence.
- Local FastMCP stdio validates the MCP protocol. Human approval remains pending in the captured prospective repair.
- On the 36 disclosed `PreserveBench-Industrial v3` scenarios, strict conservative fusion (`0.0` dropout tolerance) with 3 sparse cameras leaves occluded/unobserved corridor cells `UNKNOWN`, yielding `88.9%` abstention, `0/12` blocking sets, and `0.0%` false-feasible rate (`6/36` oracle agreement). `counterfactual_value` did not outperform coverage baselines on the `6` calibrated P1 episodes (`0/6` vs `1/6`). `neural_decision_value` ran as a deterministic fallback (`initial_advisory=None`), and no live Amber workspace credentials were supplied.
- Industrial physical transport feasibility is **not** claimed; transport remains `UNRESOLVED` without a rated support survey and transport specification.
- The authenticated Streamable HTTP MCP deployment (`PRESERVE_MCP_TOKEN` + `ProposalReview` SQLite lock + local demonstration credentials) is a single-project prototype; multi-tenant isolation is not implemented.
