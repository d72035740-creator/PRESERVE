# PRESERVE engineering instructions

## Mission

Build a reproducible Kaya AI Grand Challenge 2026 Track 02 submission that links site observations, physical access debt, and independently verified construction schedule repairs. Preserve uncertainty and evidence through every module. The Round 1 deadline in the project brief is December 6, 2026.

## Engineering standards

- Keep deployable Python code in `src/preserve`, tests in `tests`, and shared wire contracts in `src/preserve/schemas`.
- Use explicit SI units, typed APIs, strict validation at boundaries, and separately documented coordinate and time conventions.
- Keep the complete core CPU-capable on Python 3.11 and 3.12. GPU-dependent perception and hosted AI are optional. Avoid large model downloads and CUDA setup in foundation work.
- Give perception backends the same I/O contract. Keep an OpenCV baseline available. Keep LLMs out of geometric verification and solver decisions.
- Keep source observations, calibration, world revisions, assumptions, trajectory checks, and schedule replay traceable through structured references.
- Avoid recording, identifying, or tracking real people. Use synthetic data or suitable consented, people-free site observations.
- Report evidence, checks, latency, and cost from actual runs. Label synthetic examples and separate empirical error from certified bounds. Never fabricate verdicts, confidence, citations, benchmark numbers, or model telemetry.

## Mathematical invariants

1. A failed search is inconclusive. Distinguish exhaustion, timeout, discretization limits, missing evidence, unsupported geometry, and verified obstruction.
2. Only a separately verified swept trajectory supports feasibility. Check the full translation and rotation between poses, endpoints, and declared constraints.
3. Keep FREE, OCCUPIED, and UNKNOWN distinct. Label any explicit optimistic analysis and propagate its assumptions.
4. Apply a planar homography only to verified floor-plane points. Treat occlusion and unobserved regions explicitly.
5. Establish cut-set inclusion minimality under the stated scenario model. Retain alternative routes and mitigation options when compiling scheduling constraints.
6. Revalidate every repaired schedule independently. Report solver timeout separately from proven infeasibility of the encoded model.
7. Scope results to the model. Disclose unsupported overhead clearance, structural loading, and lifting. Do not claim comprehensive engineering safety from planar reasoning.
8. Support previously unseen inputs. Do not hardcode demonstration outcomes.

## Testing and branch ownership

- Run the README install, pytest, Ruff lint, Ruff format check, and mypy commands before handing off. Test invalid inputs, uncertain outcomes, and independent verification as well as successful cases.
- Give each workstream its own branch and own its module directory and tests. Use distinct test filenames per workstream.
- Coordinate before editing `src/preserve/schemas/`, `src/preserve/interfaces.py`, `pyproject.toml`, CI, or shared contract and architecture documents. Agree on backward compatibility and versioned migrations for wire changes. Merge tested interface changes before depending on them across branches.
- Keep benchmark inputs and scripts under `benchmarks/`, runnable examples under `examples/`, and suitable documented sample assets under `assets/`. Keep private captures, secrets, model weights, and generated runtime artifacts out of Git.

## Competition delivery

Deliver reproducible source and README, a functional Amber-callable MCP server, structured evidence-backed outputs, calibrated uncertainty and confidence reporting where supported, and a human escalation path. Require human approval before applying changes to external schedules. Disclose actual model, cost, and latency. Prepare a demonstration of at most five minutes and an 8–10-slide presentation.
