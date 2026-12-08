# PRESERVE architecture

A site capture and a baseline schedule enter separate ingestion paths. Calibrated floor observations become a versioned spatial world. Timeline replay transforms that world at an equipment operation's start. Motion planning assesses the operation and sends any candidate trajectory to an independent verifier. Access debt discovery compares counterfactual worlds to find collective blocking. Optimization consumes those conflicts, then an independent replay checks its candidate schedule. Evidence and uncertainty flow with the data at every boundary.

| Layer | Boundary | Planned method and acceptance |
| --- | --- | --- |
| Perception | `PerceptionBackend.observe` → `SpatialObservation` | OpenCV ArUco and distortion correction, calibrated floor-plane mapping, and explicit occlusion. Optional segmentation and depth backends implement the same protocol. Show empirical calibration error on held-out reference points. |
| World model | `ObservationFusion.fuse` → `SpatialWorldState` | Fuse occupancy and metric polygons with source references. Preserve conflict and unobserved regions as UNKNOWN where evidence cannot resolve occupancy. Provide explicitly labeled conservative and optimistic interpretations. |
| Planning | `MotionPlanner.assess`, `TrajectoryVerifier.verify` | Evaluate rectangular or polygonal footprints in SE(2) with Hybrid A* or a configuration-space search. Separately verify continuous motion by conservative swept bounds or analytic checks. Surface model limits and minimum clearance where measurable. |
| Temporal | `TemporalSimulator.before_operation` | Apply typed effects in an explicit event order and retain the resulting world revision. Detect invalid adds, removes, and simultaneous ambiguities. |
| Access debt | `BlockingSetDiscovery.discover` | Compare baseline and transformed operation feasibility. Enumerate order 1 and 2, then bounded higher orders. Retain unresolved cases and budget scope. |
| Optimization | `ScheduleOptimizer.repair`, `ScheduleVerifier.revalidate` | CP-SAT with precedences, availability, duration, makespan, and movement penalties. Add verified conflicts iteratively and revalidate the exact candidate independently. |
| Active perception | `ActivePerception.rank_views` | Rank accessible camera views expected to resolve decision-relevant UNKNOWN or occluded regions. Fuse newly captured views through the same observation path. |
| AI and telemetry | Structured schemas and `ToolTelemetry` | Extract candidate equipment and activity fields and cite source regions. Ground explanations in computed results. Record model ID, billed or measured usage, and latency when available. |
| MCP | 16 typed tool entry points (`python -m preserve.mcp`) | Project management (`create_project`, `get_artifact`), perception & world (`ingest_site_observation`, `reconstruct_neural_scene`, `inspect_world`), planning & debt (`check_equipment_reachability`, `simulate_future_schedule`, `discover_access_debt`, `explain_blocking_sets`), repair & verification (`repair_schedule`, `verify_schedule`, `compare_mitigations`), active perception (`rank_next_best_views`, `rank_counterfactual_views`), and contextual reporting (`evaluate_construction`, `generate_decision_report`). |
| Application | Contract consumers | Streamlit and Plotly for image and map inspection, trajectories, blocking graphs, before/after Gantt, mitigations, viewpoint guidance, and benchmark views. |
| Evaluation | PreserveBench-30 | Use synthetic scenarios and actual smartphone observations. Label ground truth and publish methods with computed metrics. |

## Integration

Place algorithms in their corresponding module. Shared implementations can import the canonical contracts, while protocol callers depend on structural interfaces. Compose concrete implementations at MCP, CLI, or application entry points once those exist. Pass the verifier into the planner and the schedule verifier into the optimizer at composition time. Have the verifier evaluate source geometry independently of the planner's collision decisions.

Treat `MotionQuery.model_id` as a versioned identity for the model and its policy. A planner must match endpoints to the requested operation. A replay adapter must ensure that required operations reference scheduled activities and that the result context matches the world revision at the operation. Contract validators check available references and consistency. Execution-time evidence and independent physical proof require real implementations.

The optimizer proposes repairs for review. An external schedule update requires explicit human approval. A repair may introduce declared mitigation activities and change start times while preserving existing activity definitions. Physical repairs that need other edits require a coordinated contract extension.

## Competition workflow

The six-scene CLI and Streamlit share the same capture, fusion, and reference engineering code. The protocol client uses a local FastMCP stdio subprocess. [Competition architecture](../submission/ARCHITECTURE.md).

```mermaid
flowchart LR
    OBS["Calibrated RGB-D + Floor Survey"] --> FUSE["ConservativeFusion (FREE / OCCUPIED / UNKNOWN)"]
    SCHED["Project Schedule + Equipment Spec"] --> SIM["TemporalSimulator"]
    FUSE --> SIM
    SIM --> PLAN["LatticeMotionPlanner + SweptMotionVerifier"]
    PLAN --> DEBT["BlockingSetDiscovery (Minimal Cut-Sets)"]
    PLAN --> NBV["CounterfactualDVNBV (Active Perception)"]
    DEBT --> OPT["CpSatScheduleOptimizer + ReplayScheduleVerifier"]
    OPT --> TRANS["verify_transport (Surface / Grade / Headroom)"]
    TRANS --> CERT["SealedCertificate (SHA-256) + Human Approval"]
    CERT --> UI["Command Center (ui/app.py) & Auth Streamable HTTP MCP"]
```
