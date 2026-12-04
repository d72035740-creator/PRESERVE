# Implementation roadmap

Round 1 is due December 6, 2026 per the project brief. Prioritize one reproducible vertical slice for the collective-blocking scenario. Mark planned capabilities and benchmark gaps explicitly.

| Stage | Branch ownership | Acceptance criteria |
| --- | --- | --- |
| Sprint 0 | Shared foundations | CPU package installs, validated schemas round-trip, pinned module boundaries are documented, and pytest, Ruff, and mypy run locally and in configured CI. |
| Sprint 1 in parallel | Perception and world model | Calibrate a people-free smartphone capture using ArUco markers, map floor points to metres, preserve occlusion, and emit evidence and empirical error. Add transparent synthetic world fixtures. |
| Sprint 1 in parallel | Planning and verifier | Solve translation and rotation in an unseen corridor fixture. Reject a sweep with clear endpoints and an intermediate collision. Cover certified obstruction, search failure, and unknown-space behavior. |
| Sprint 1 in parallel | Temporal and blocking discovery | Test typed effects, event order, and an order-2 case with two independently viable routes. Use a typed injected assessor for module tests, then integrate the real planner. |
| Sprint 1 in parallel | Optimization and schedule verification | Encode precedence, availability, penalties, and a collective conflict in CP-SAT. Preserve both valid orderings and mitigation alternatives. Independently replay the candidate before reporting success. |
| Integration | MCP and evidence UI | Connect the four Amber tools, inspect raw image and metric map, animate the verified path, display evidence and uncertainty, and compare schedule alternatives. Keep schedule proposals subject to human approval. |
| Evaluation and submission | Benchmarks and demo | Build PreserveBench-30, publish computed results and runtime disclosure, and deliver a five-minute maximum demo plus 8–10 slides. |

After the basic integrated slice, extend higher-order discovery, active viewpoint ranking, optional AI extraction and explanation, and multi-view fusion. Use point planning, single-activity blocking, static checks, and unknown-as-free planning as explicit baselines. Add direct vision-language-model reasoning only with a configured API. Report accuracy, false-feasibility rate, cut-set recall, repair validity, runtime, and uncertainty resolution with reproducible scenario definitions. Separate synthetic and measured cases.
