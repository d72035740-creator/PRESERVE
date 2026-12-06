# PRESERVE Synthetic Construction Scenes

Compact 6-state synthetic construction-interior scenario family (`two_corridor_switchgear`) illustrating **collective blocking** and **occlusion-aware active perception** for PRESERVE.

## Scenario Family (`two_corridor_switchgear`)

All 6 states share the same unfinished concrete interior (`8.0 m x 6.0 m`, right-handed Z-up SI metre frame):
- **Floor slab**: `x in [0, 8]`, `y in [0, 6]`, top surface `z = 0.0`
- **Central divider**: `x in [3.0, 5.0]`, `y in [1.5, 4.5]`, `h = 2.8 m`, splitting the space into an **upper corridor** (`y in [4.5, 6.0]`) and a **lower corridor** (`y in [0.0, 1.5]`)
- **Equipment**: `switchgear_cabinet` (`0.8 m x 0.6 m x 1.8 m`) at `(1.0, 3.0)` targeting `delivery_target` at `(7.0, 3.0)`
- **Partition walls**: `wall_a` blocks the upper corridor; `wall_b` blocks the lower corridor

| State | Wall A | Wall B | Accessible | Uncertainty | Purpose |
| --- | --- | --- | --- | --- | --- |
| `baseline_accessible` | No | No | `true` | `resolved` | Both corridors clear |
| `wall_a_only` | Yes | No | `true` | `resolved` | Upper blocked; lower route open |
| `wall_b_only` | No | Yes | `true` | `resolved` | Lower blocked; upper route open |
| `wall_a_and_b_blocked` | Yes | Yes | `false` | `resolved` | Collective blocking cut-set `{wall_a, wall_b}` |
| `occluded_view_unknown` | Yes | Yes (occluded) | `null` (`UNKNOWN`) | `occluded_unknown` | Central divider occludes lower corridor from primary camera |
| `resolved_additional_view` | Yes | Yes (observed) | `false` | `resolved` | Secondary lower-corridor camera observes Wall B |

## Per-Scene Outputs

Each scene directory (`assets/synthetic_scenes/<state_id>/`) contains:
- `rgb.png` — `1280x720` photorealistic Blender Cycles RGB render (48 samples + OpenImageDenoise)
- `depth.png` — `1280x720` pixel-aligned 16-bit OpenCV metric Z-depth (`5000` units/m)
- `segmentation.png` — `1280x720` pixel-aligned single-channel semantic class ID mask
- `topdown.png` — `800x620` annotated top-down metric schematic with camera FOV & occlusion overlay
- `overview.png` — `1280x720` engineering overview camera render
- `smartphone_view.png` — `1280x720` human-height (`z = 1.65 m`) smartphone-perspective render
- `scene.blend` — reproducible Blender 5.2.3 scene file
- `manifest.json` — machine-readable manifest (camera intrinsics/extrinsics, pixel-to-floor homography, placed objects, obstacles, scene state, provenance, and artifact paths)

Root presentation assets under `assets/synthetic_scenes/`:
- `comparison_4panel.png` — 4-panel collective-blocking comparison (`baseline_accessible`, `wall_a_only`, `wall_b_only`, `wall_a_and_b_blocked`)
- `comparison_occlusion_2panel.png` — 2-panel occlusion vs. additional-view resolution (`occluded_view_unknown` vs. `resolved_additional_view`)
- `contact_sheet_6states.png` — 6-state contact sheet

## Reproducible Generation

```sh
# Auto-detect Blender if installed, otherwise use the deterministic Python 3D fallback:
python -m preserve.synthetic.generate --output assets/synthetic_scenes

# Force Blender headless rendering (when Blender is on PATH):
blender --background --python src/preserve/synthetic/blender_scene.py -- --output assets/synthetic_scenes

# Force pure-Python software 3D fallback:
python -m preserve.synthetic.generate --output assets/synthetic_scenes --backend software
```

## Loading & Inspecting Scenes

```sh
# List scenes and print summary table
python -m preserve.synthetic.loader --dir assets/synthetic_scenes

# Machine-readable JSON summary
python -m preserve.synthetic.loader --dir assets/synthetic_scenes --json
```

In Python:
```python
from pathlib import Path
from preserve.synthetic.loader import discover_scenes

for scene in discover_scenes(Path("assets/synthetic_scenes")):
    print(
        scene.manifest.scene_state.state_id, scene.rgb_path, scene.manifest.scene_state.accessible
    )
```
