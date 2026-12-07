# Original tabletop capture protocol

This kit is ready for the operator's photographs. The published switchgear replay uses archived
stereo data. The test below produces a separate physical recording.

## Print and survey

Print the A4 marker sheet at actual size, with scaling set to 100%. Check the 100 mm ruler
and measure the outside black square of every marker at 60 × 60 mm. Preserve at least 10 mm
of white margin on each side. Lay out a flat, matte 1,000 × 600 mm board. Use its near-left
corner as (0,0), +X to the right and +Y away from the operator. +Z points up.

| Marker | Lower-left black corner (X, Y) mm | Extent (X, Y) mm |
| --- | ---: | ---: |
| 11 | 40, 40 | 40–100, 40–100 |
| 12 | 900, 40 | 900–960, 40–100 |
| 13 | 40, 500 | 40–100, 500–560 |
| 14 | 900, 500 | 900–960, 500–560 |

Align the labelled edge with +Y. Place the markers flat and survey all four corners with a
steel rule or callipers. Replace the nominal corners in the JSON with the surveyed coordinates
if the layout differs. Mark three independent small floor dots at (200,100), (760,130) and
(780,470) mm and survey their coordinates. Record ruler resolution and repeated point readings.

## Geometry and planned states

- Use a rigid payload with a 120 × 85 mm planar footprint. Record actual length, width, height,
  corner rounding and mass if measured. The test requests a 15 mm horizontal margin around it.
- Put a 40 mm wide central divider at X = 480–520 mm and Y = 190–410 mm. The south and north
  equipment openings are each nominally 190 mm wide. Place start and goal at (170,300) and
  (830,300) mm with the long payload axis parallel to +X.
- The proposed south and north panels at X = 470–530 mm span Y = 0–190 and 410–600 mm
  respectively. In the acquisition scene only the central divider is installed. The modeled schedule
  applies the panels as two separate completion effects. For a physical reference, record the
  ground, each single-panel state and the combined state with a new scene ID for each change.
- Use a fixed matte occlusion screen outside the board between the south camera and the lower
  opening, around Y = −60 mm, X = 320–640 mm. Start with about 180 mm height. Maintain marker
  visibility and keep the screen fixed for both captures in the same session. Document any
  measured adjustments. The aim is to hide floor behind the divider in one shot while leaving
  it visible from another.
- Tape-measure each opening at its narrowest width including the divider's feet. Record physical
  contact footprints, panel thickness and any wire, gap or overhang. Keep the ground-truth
  measurements and panel-state photos aside until after the first acquisition decision.

## Capture

Take a horizontal photo from near (−300,−200,550) mm aiming at board center. Next move the
phone near (1,250,700,650) mm and aim toward the south opening. Enable grid lines if helpful,
keep the full board and at least three distributed markers visible, and avoid portrait mode,
digital zoom, heavy shadows, glare and motion blur. Keep camera settings constant and record
lens setting, native dimensions, capture times with timezone, viewpoints and any cropping.
Select a static people-free background and exclude people and reflections.

For each photo retain the original bytes. Record the pixels of the three independently surveyed dots
on the corresponding prepared image. Annotate only directly visible floor polygons. Outline the
fixed occluder and its shadowed region separately. A reviewed obstruction footprint must identify
verified contact with the tabletop. Attach the original image SHA-256 and reviewer ID to a reviewed
configuration. Keep raw inputs and the survey log local unless explicitly supplied for this task.

## Files and commands

- RGB track takes JPEG or PNG plus a `CaptureConfig` JSON. The `holdout` entries contain
  `{"pixel":[u,v],"floor_m":[x,y]}` with coordinates in metres. Add the three surveyed controls
  before fitting. Set the original capture time in each view's JSON. Use
  `assistance_mode="human-assisted"` for reviewed outlines. Populate the review digest using the
  original file SHA-256.
- Optional registered-depth track takes rectified JPEG/PNG and a same-size 2D float32 or float64
  NPY array of optical Z depth in metres. Invalid returns are zero or nonfinite. MCP
  `ingest_registered_depth` expects a `PhysicalInput` with relative paths, content hashes,
  intrinsics, a right-handed camera-to-board pose and independent floor controls. Relative neural
  depth cannot substitute for the measured NPY depth.
- Export board measurements as SI JSON with board size, marker corners, three holdout controls,
  opening widths, floor-contact footprints, and scene and capture IDs.

```sh
python -m examples.perception.tabletop_kit local-kit
python -m examples.perception.tabletop_kit local-kit/view-a --capture-time "$VIEW_A_TIMESTAMP"
python -m preserve.perception.cli view-a.jpg local-kit/view-a/annotation.png --prepare
sha256sum view-a.jpg
# Add measured floor controls, then run the automatic check or the reviewed geometry pass.
python -m preserve.perception.cli view-a.jpg local-kit/view-a/capture.json local-kit/view-a/output
```

Repeat for view B. The CLI exports `observation.json` and diagnostics. Bind the original image and
observation digests to camera records, and fuse views within their declared static epoch. Review
the calibration and visual outputs before comparing the proposed route with the reserved
physical measurements. The original images still need to be captured and supplied.
