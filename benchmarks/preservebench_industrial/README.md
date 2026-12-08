# PreserveBench-Industrial (v1)

An independent 5-environment, 30-scenario benchmark for observation-derived, decision-directed construction accessibility intelligence.

> **Scientific Protocol**: All scenario specifications, expected reference verdicts, schedules, and candidate camera offers were frozen in `configs/frozen_benchmark.json` and `configs/split_manifest.json` (`sha256: 45a17ddc258b...`) **prior** to operational evaluation. No held-out cameras, layouts, or thresholds were adjusted after observing PRESERVE's predictions.

## Environment Families & Dev / Held-Out Split

| Environment | Split | Dimensions (m) | Equipment | Key Hazard (`04_*`) |
|---|---|---|---|---|
| `substation` | `dev` | `20.0 × 14.0 × 5.0` | `sf6_gis_breaker_bay` (`2.2×1.1×2.1 m`) | Temporary cable-reel scaffolding |
| `hospital_mech` | `dev` | `22.0 × 14.0 × 3.8` | `modular_ahu_unit` (`2.0×1.0×2.15 m`) | Low chilled-water header (`z=2.00 m < 2.15 m`) |
| `data_centre` | `dev` | `24.0 × 16.0 × 4.4` | `ups_battery_cabinet` (`2.4×1.2×2.2 m`) | Unramped `0.25 m` raised-floor curb |
| `manufacturing_plant` | `held_out` | `26.0 × 16.0 × 5.5` | `cnc_machining_center` (`2.5×1.3×2.0 m`) | Low floor-bolted conveyor bed (`0.22 m`) |
| `multistorey_floor` | `held_out` | `20.0 × 15.0 × 3.6` | `curtainwall_ahu_skid` (`1.8×1.0×1.9 m`) | Ambiguous wet-concrete pour / shoring zone |

Each environment has 6 scenarios (`30` total: `18` dev, `12` held-out):
1. `01_feasible_baseline` — Clear baseline delivery route.
2. `02_collective_blocking` — Two walls that individually preserve a route but collectively block delivery.
3. `03_irreversible_sequencing` — Irreversible walls with `latest_finish_s` deadlines before delivery.
4. `04_<hazard>` — Environment-specific hazard (temporary obstruction, overhead clearance, raised curb, low obstacle, ambiguous support surface).
5. `05_partial_obs_resolvable` — Partial observability with 4 competing candidate viewpoints (`cand_useless_far`, `cand_geom_wide`, `cand_decision_opt`, `cand_high_cost_east`).
6. `06_unresolvable_sensing` — Unresolvable even after acquiring all offered candidate viewpoints.

## Observed Evaluation Results (Reference Locked)

Executed via `evaluate_benchmark.py` with `reference/` physically renamed away (`reference_locked_during_evaluation: true`):
- **Dev split (`18` scenarios)**: `9 / 18` verdict matches.
- **Held-out split (`12` scenarios)**: `7 / 12` verdict matches.
- **Acquisition policies (`10` active-perception scenarios)**:
  - `random`: `0 / 10` resolved, total cost `11.3`
  - `geometric_coverage`: `2 / 10` resolved, total cost `11.2`
  - `decision_value`: `2 / 10` resolved, total cost `10.6`
  - `neural_guided` (calibrated decision+cost fallback; ONNX weights absent in CPU-only env): `2 / 10` resolved, total cost `10.6`

### Honest Analysis of Incomplete / Unmatched Cases
- **`01_feasible_baseline` (`UNKNOWN / MISSING_EVIDENCE`)**: Under `observe_registered_depth`, realistic `2%–6%` missing-depth dropouts in `depth.npy` cause the conservative integral-image floor-support check (`~support`) to mark cells with even a single dropped depth pixel as `UNKNOWN`, preventing `FEASIBLE_UNDER_MODEL` certification without hole-filling or additional views.
- **`substation`, `hospital_mech`, `multistorey_floor` (`02`/`03` -> `UNKNOWN / VERIFICATION_FAILED`)**: Depth dropouts or endpoint blind spots at `start`/`goal` caused conservative endpoint collision checks to report `VERIFICATION_FAILED` rather than `VERIFIED_OBSTRUCTION`.
- **`data_centre` & `manufacturing_plant` (`02`, `03`, `04`)**: Cleanly certified `CERTIFIED_INFEASIBLE_UNDER_MODEL` (`VERIFIED_OBSTRUCTION`) on both dev and held-out splits.

## Reproduction

```sh
# 1. Freeze specs & split manifest
PYTHONPATH=. .venv/bin/python benchmarks/preservebench_industrial/freeze_benchmark.py

# 2. Render 30 scenarios (RGB + float32 depth.npy) & 5 architectural overviews
blender --background --python benchmarks/preservebench_industrial/render_benchmark.py

# 3. Run locked-reference operational & acquisition-policy evaluation
PYTHONPATH=. .venv/bin/python benchmarks/preservebench_industrial/evaluate_benchmark.py

# 4. Generate SHA-256 asset manifest
PYTHONPATH=. .venv/bin/python benchmarks/preservebench_industrial/manifest.py
```
