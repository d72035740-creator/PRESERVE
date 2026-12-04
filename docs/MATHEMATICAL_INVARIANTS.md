# Mathematical invariants

Let S be the current state, T(S,a) the result of applying activity a, and F(S) the required operations feasible under the declared spatial and motion model. Physical access debt is D(a,S) = F(S) ∖ F(T(S,a)). A verified baseline path and a certified obstruction after transformation support a confirmed loss. An unresolved verdict on either side leaves the loss unresolved.

## Spatial and motion claims

- World states distinguish FREE, OCCUPIED, and UNKNOWN. Explicit conservative and optimistic occupancy projections may bracket planning outcomes when valid for the model. A conservative verified sweep can establish feasibility under its assumptions. An obstruction claim needs a sound certificate, for example disconnection even in a sound permissive relaxation. Failure of a discrete planner is inconclusive.
- A feasible result requires independent swept-path verification, including endpoints, intermediate translation, and rotation of the equipment footprint. A finite set of collision-free sampled poses needs an additional conservative bound or proof over the full segments.
- Homography is defined on the calibrated plane. Image occlusion leaves uncertainty, and empirical calibration residuals do not establish guaranteed statistical bounds.
- Report unsupported overhead clearance, loading, and lifting. Planar reachability supports a scoped access decision.

## Collective dependencies

For fixed baseline, execution semantics, operation, and model, a blocking set is inclusion-minimal when the complete set is certified obstructing and each proper subset preserves verified feasibility. Checking only immediate subsets requires a monotonicity proof. Removals can break monotonicity, so Sprint 0 requires explicit witnesses for all proper subsets. The temporal implementation must tie each witness to the matching counterfactual replay and report the search scope.

If wall A and wall B together block delivery, and either individually preserves a route, the conflict excludes putting both walls before the delivery in the modeled context. A disjunction preserves either admissible ordering. Its exact compilation must respect modeled effect timing, duration, concurrent work, and valid mitigations. Avoid unconditional conflicts extrapolated from a single baseline when other activities can reopen access.

## Schedule repair

Verify precedence and availability, replay actual geometry changes independently, and recheck every required physical operation against its own world revision. A solver timeout can leave the result unresolved. A proven solver infeasibility applies only to the encoded model. Keep the candidate and its revalidation linked, and require human approval before external edits.

Benchmarks, evidence, and model confidence must come from reproducible observations or execution. Use general algorithms on unseen inputs and do not record, identify, or track real people.
