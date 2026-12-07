# PRESERVE — Industrial Digital Twin & Physical Intelligence Testbed

Photorealistic Blender 5.2 Cycles industrial construction testbed for **Kaya AI Grand Challenge 2026 — Track 02: Contextual Intelligence**.

> **Synthetic Demonstration Notice**: All scenes, camera observations, project records (`PO-4412`, `SUB-108`), and schedules in this directory are synthetic demonstration artifacts. They do not represent actual construction-site photographs, manufacturer specifications, or live Amber runtime telemetry.

## Directory Structure

- `blender/` — Editable `.blend` scene files generated procedurally via `bpy`.
- `configs/` — Integration contract (`integration_contract.json`) and scenario/camera specifications (`scenarios.json`).
- `scripts/` — Reproducible scene geometry, Blender generator, sensor exporter, PRESERVE validation, and presentation scripts.
- `observations/` — Perception-safe sensor observations (RGB PNG, calibrated camera intrinsics/extrinsics, metadata JSON, and explicitly labeled idealized depth).
- `reference/` — Isolated ground-truth reference geometry, semantic/instance masks, and full-scene occupancy (strictly separated from production perception).
- `project_context/` — Synthetic construction project fixture (`PO-4412`, `SUB-108`).
- `presentation/` — High-resolution judge-facing renders, cutaways, comparisons, and verified trajectory/cinematic animations.
- `validation/` — Machine-readable scientific validation reports executed against PRESERVE's real planning, perception, active-perception, and CP-SAT optimization engines.

## Scenarios (7 Primary States)

1. `scene_01_baseline` — Neither partition wall installed; both Corridor A and Corridor B open.
2. `scene_02_wall_a_only` — Wall A installed in Corridor A; Corridor B remains navigable.
3. `scene_03_wall_b_only` — Wall B installed in Corridor B; Corridor A remains navigable.
4. `scene_04_collective_blocking` — Both Wall A and Wall B installed; certified infeasible under SE(2) model.
5. `scene_05_occluded_observation` — Smartphone viewpoint from staging area sees Wall A while central core + material pallets occlude Wall B (`UNKNOWN`).
6. `scene_06_resolving_observation` — Second smartphone viewpoint in Corridor B resolves the occluded region, enabling evidence fusion and reassessment.
7. `scene_07_verified_schedule_repair` — CP-SAT repaired construction sequence preserving switchgear delivery, with independently verified swept-footprint trajectory.

## Reproducible Generation & Validation

```sh
# 1. Export scenario config & validate geometry against PRESERVE
PYTHONPATH=. .venv/bin/python industrial_testbed/scripts/scene_spec.py
PYTHONPATH=. .venv/bin/python industrial_testbed/scripts/validate_geometry_early.py

# 2. Render all 7 Blender 5.2 Cycles scenarios (RGB, 16-bit PNG & 32-bit EXR depth, semantic/instance masks, .blend)
blender --background --python industrial_testbed/scripts/build_blender_env.py -- --samples 40 --save-blend

# 3. Run full scientific validation (SHA-256, calibration, occlusion, fusion, DV-NBV, CP-SAT repair)
PYTHONPATH=. .venv/bin/python industrial_testbed/scripts/validate_testbed.py

# 4. Render high-res Hero (2560x1440) & Cutaway (1920x1080), then generate Assets B-G & manifest
blender --background --python industrial_testbed/scripts/render_hero_and_cutaway.py
PYTHONPATH=. .venv/bin/python industrial_testbed/scripts/generate_presentation.py
PYTHONPATH=. .venv/bin/python industrial_testbed/scripts/generate_manifest.py
```

> **Note on Large 32-bit EXR Depth Files**: The 8 lossless 16-bit PNG depth maps (`5000` units/m = 0.2 mm precision) are committed directly in Git, while the 15 MB per-view 32-bit float `depth.exr` files are ignored via `industrial_testbed/.gitignore` and regenerated identically by `build_blender_env.py`.

