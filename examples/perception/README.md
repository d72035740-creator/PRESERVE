# Metric perception and observation fusion

Python 3.11 or 3.12 with the CPU vision extra is sufficient. These commands run from the
repository root.

```sh
python -m pip install -e '.[dev,cv]'
python benchmarks/perception/synthetic.py /tmp/preserve-synthetic
python -m preserve.perception.cli /tmp/preserve-synthetic/synthetic-view-1.png \
  /tmp/preserve-synthetic/synthetic-view-1.json /tmp/preserve-photo-example
```

The benchmark generates labeled synthetic photos and complete example capture JSON. For a local
smartphone capture, replace the photo and all camera, frame, survey, and annotation values with
your own. Leave `synthetic` false or omit it. Keep captures and generated outputs outside Git.

## Collect a real validation set

1. Choose an unchanged, people-free area with a flat floor. Establish a fixed, right-handed
   site frame in metres with +z up. Record the origin and axes in a site sketch. Define a
   `grid` with that `frame_id`, lower-left `origin` (`x_m`, `y_m`), `resolution_m`, and
   positive `width_cells` and `height_cells`. Use the same frame and `floor_plane_id` across
   all views.
2. Distribute printed ArUco markers at floor level over the area of interest. Survey the
   **black-square corners** independently of the photos. Check the printed dimensions after
   printing. Specify `markers` with integer `marker_id` and `floor_corners_m` containing the
   detector's marker-local top-left, top-right, bottom-right, and bottom-left corners.
   Keep multiple markers visible and distributed. Use `fit` entries
   `{"pixel": [u, v], "floor_m": [x, y]}` for manual floor reference points. The fitter
   requires at least four distinct well-spread points. Use more than four for a meaningful
   in-fit consistency check. ArUco and manual matches may be combined without duplication.
3. Reserve independently measured points throughout the area and at its extremes. For every
   view, record visible witness points as `holdout` with the same shape as `fit`. Also record
   an independently taped span as `distances` entries with `first_pixel`, `second_pixel`, and
   `measured_m`. Keep the endpoints out of the fit. Document instrument, resolution, and
   repeat measurements. If a use case requires an empirical acceptance threshold, set
   `max_holdout_error_m` before capture. It applies to all supplied checks.
4. Capture overlapping photos from at least three positions and view angles, including pairs
   whose foreground objects hide different floor regions. Keep originals and record
   `captured_at` with its time-zone offset, lens, zoom, resolution and camera mode. Use the
   same lens settings used to derive the optional `intrinsics_matrix` and OpenCV
   `distortion` coefficients. Avoid ultrawide, digital zoom, panorama, or post-capture
   rotation, crop, and rescaling without independently calibrated parameters for those pixels.
   Without intrinsics, geometry depends on distortion being small enough for the application.
5. Survey one or more true obstacle footprints and visible floor contacts separately. Record
   which test points are hidden in each view and whether they become visible in another.
   Review segmentation on shadows, varied materials, raised surfaces and overhangs. Compare
   false-free and false-occupied cells, UNKNOWN area and conflicts per view and after fusion.
   Keep source images, survey records, configs, and diagnostics together for review.

The CLI uses the stored pixel array and ignores EXIF orientation. To prepare matching pixel
coordinates for manual correspondence or annotation, export a PNG and open it in
[the offline annotation tool](annotate.html).

```sh
python -m preserve.perception.cli --prepare capture.jpg /tmp/annotation-reference.png
python -m preserve.perception.cli capture.jpg capture.json /tmp/preserve-capture
```

Supply `floor_seeds` on confirmed floor material to start OpenCV segmentation. In the offline
tool, trace `floor_polygons` for reviewed visible floor where segmentation is unreliable.
Annotate only visible, on-plane contacts as `contact_segments`. Trace opaque foreground
silhouettes with `occluder_polygons` to retain a specific reason for unknown space. The tool
emits JSON fields for the capture config. To run a reviewed manual-only pass, omit
`floor_seeds` and supply visible-floor polygons. Avoid including openings inside an
occluder polygon. Split a floor annotation into multiple polygons to avoid holes or
foreground surfaces.

## Evidence and geometry

- Calibration uses normalized DLT, with numerical conditioning and reprojection rejection.
  Reprojection error is reported in undistorted pixels. Independent point and distance errors
  are in metres. The canonical uncertainty field carries the maximum tested point error, or
  the maximum tested distance error when point checks are absent. An in-fit residual alone
  does not populate that field. No statistical, certified spatial, or planner clearance
  bound is established.
- Automatic coverage uses connected OpenCV Lab segmentation seeded from visible floor. The
  area gates and erosion reject some ambiguous results. This depends on floor material being
  visually separable from elevated surfaces. Similar colors, shadows and reflective floors
  can require manual review. Only coverage contours and explicitly confirmed ground-contact
  lines are emitted as floor-plane boundaries. The mask of an elevated silhouette only
  contributes visibility evidence. A candidate footprint supplied in site metres is tagged
  as inferred in diagnostics and remains UNKNOWN in the observation.
- A projected cell needs valid image coverage and its entire pixel bounding rectangle inside
  one accepted floor mask to be labeled FREE. The rectangle over-approximates the projective
  quadrilateral, leaving some valid floor UNKNOWN at edges. Confirmed contact intersections
  give OCCUPIED cells. The camera projection checks the calibrated side of the floor horizon.
  A region whose floor rays fall entirely inside a traced opaque foreground silhouette stays
  UNKNOWN with reason `occluded`. Partial coverage, uncertainty, and out-of-view cells have
  separate reasons. Neither rays nor the diagnostic rectified image establish free space by
  themselves. The display rectifies elevated image content too, which may visibly warp.
- Diagnostic JSON contains per-cell provenance, coverage counts, calibration measurements and
  metric boundary coordinates. Diagnostic PNGs contain floor and occluder masks, the stored
  annotation reference, rectified imagery and colored occupancy. Images show +y up for metric
  displays. Canonical grid rows advance in +y. Unknown-region IDs encode
  `reason:row:start_col:stop_col` with an exclusive stop.

## Integration

`OpenCVBackend(config, config_source).observe(image_source, calibration=None)` implements
`PerceptionBackend` and returns a canonical `SpatialObservation`. Use `analyze` for the
measurement and pixel sidecars. Sources are local files. Supplying external canonical
calibration requires matching frame, plane, intrinsics metadata, and
`external_reference_pixel` on the correct side of the horizon in undistorted pixels. Keep
that calibration tied to the same camera pose and stored image orientation.

`ConservativeFusion(FusionConfig(...)).fuse(observations, prior=None)` implements
`ObservationFusion` and emits a canonical `SpatialWorldState`. A caller can also fuse
serialized CLI observations.

```python
from pathlib import Path

from preserve.schemas import SpatialObservation
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec

paths = sorted(Path("/tmp/preserve-synthetic").glob("synthetic-view-*/observation.json"))
observations = tuple(SpatialObservation.model_validate_json(path.read_bytes()) for path in paths)
first = observations[0]
assert first.floor_occupancy is not None and first.calibration is not None
fusion = ConservativeFusion(
    FusionConfig(
        world_id="synthetic-world",
        floor_plane_id=first.calibration.floor_plane_id,
        grid=GridSpec.from_grid(first.floor_occupancy),
    )
)
revision_1 = fusion.fuse(observations[:1])
revision_2 = fusion.fuse(observations[1:], prior=revision_1)
```

Fusion aligns already calibrated coordinates in one site frame and plane. Each view must
cover a whole target cell with free source cells to contribute free evidence. An occupied
overlap contributes occupied evidence. Partial free areas are deliberately excluded, even
when subcell coverage from multiple views could in principle be combined. Opposing votes
make a cell UNKNOWN, including conflicts introduced by different resolution or footprint
rasterization. A conflict persists in later revisions and can be investigated by replaying
the original observations. Unknown area may increase if new evidence contradicts prior views.

Keep a single writer per world, retain the ordered revision history and persist complete
observation JSON alongside it. A replay of a previously ingested identical observation is a
no-op. `fuse_detailed` exposes exact cell source IDs when replaying original observations
together. Incremental runs identify old support as inherited from the prior revision.
Fusion assumes a static scene and accurate externally established frame alignment. A new scene
or corrected source should be assessed using a new lineage or replay with adjudicated inputs.
Contact cells are occupancy evidence. They do not provide complete, stable obstacle polygons
for schedule-driven identity and removal. Planar results do not cover overhead clearance,
structural loading or lifting.
