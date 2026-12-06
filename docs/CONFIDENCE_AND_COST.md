# Decision confidence and cost

The MCP decision responses and contextual report expose a numeric `confidence_score`
in [0, 1]. This is a conservative **uncalibrated binary certificate-completeness
indicator**, not a probability, neural confidence, empirical accuracy, or real-world
safety rating.

A reachability score of 1 requires a canonical verified path or obstruction
certificate. UNKNOWN scores 0. A complete access-debt search with no unresolved
cases scores 1 only for its bounded scope. A verified repair scores 1 for the
supplied model, not for global physical optimality. Independent verification
scores 1 if every required verdict is resolved, including certified obstructions.
Mitigation comparisons score 1 only when all tested variants carry verified repairs.
View recommendations and externally supplied artifact/explanation payloads score 0
because they are advisory or not independently re-executed. The contextual report
scores 1 only when its baseline and debt assessment are resolved and, if repair is
needed, the final independent candidate check succeeds with approval pending.
Otherwise it scores 0.

`confidence_calibrated` is false and `real_world_confidence` is null. The score
does not validate supplied measurements or remove uncertainty or human review;
`human_review_required` is always true. No external schedule is modified.

Local decision tools have no paid model API calls (`paid_api_cost_usd=0`).
Their measured runtime is `telemetry.elapsed_s`. Contextual reports measure
`elapsed_s`; if model calls occur, actual billed cost remains null unless measured
externally, and `estimated_api_cost_usd` is populated only if all call estimates
are available. Local hardware, electricity and hosting costs are unmeasured
(`local_compute_cost_usd=null`). Existing evidence artifacts describe the original
validated release; they are not relabeled as measurements of this patch.
