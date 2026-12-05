# Sprint 1A synthetic benchmark

Run `python benchmarks/perception/synthetic.py /tmp/preserve-synthetic` with `.[cv]`. The
script renders three deterministic 960 × 720 images of a 6 × 4 m floor, four actual ArUco
targets and a 0.95 m tall opaque box. It uses three camera poses, two nonzero sets of lens
distortion coefficients and a 0.10 m output grid. The detector supplies the 16 fit corners
per image. Five exact rendered witness pixels and a separate metric distance per view
exercise independent validation. The benchmark derives opaque masks and contact
annotations from known scene geometry to evaluate the assisted path and uses seeded floor
segmentation. No smartphone captures were used.

Measured on the Cloud CPU with Python 3.12.14, OpenCV 4.14.0 and NumPy 2.5.5.

| Synthetic view | Fit RMSE (px) | Maximum witness point error (mm) | Witness distance error (mm) | Elevated point error if projected onto floor (m) | Occluded cells | Unknown area (m²) | CLI processing and diagnostic writes (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.956 | 7.32 | 5.03 | 1.814 | 334 | 7.90 | 178 |
| 2 | 0.536 | 4.28 | 5.00 | 2.109 | 316 | 7.66 | 143 |
| 3 | 0.605 | 6.98 | 9.50 | 1.210 | 246 | 6.68 | 135 |

All three views had zero FREE cells overlapping the true box and zero FREE cells whose
center-to-camera ray hit the box before the floor. Fusion produced **3.98 m² UNKNOWN**, a
**40.4% reduction** from the best individual view, with zero contradictory cells in this static
scene. A separate automated test injects an opposing FREE and OCCUPIED observation and
verifies that the conflict persists as UNKNOWN across serialized revisions.

The renderer supplies sharp target images, exact witness pixels, camera intrinsics and
ground-truth-derived annotations. Accuracy and coverage here are empirical results for
these inputs. They provide no verified uncertainty bound. The processing time includes
image loading, fitting, segmentation, labeling, rectification and writing diagnostics. It
excludes rendering and fusion and varies by machine.

## Sprint 1A.1 resolution and assistance benchmark

```sh
python -m pip install -e '.[dev,cv]'
python benchmarks/perception/resolution.py /tmp/preserve-resolutions --repeats 3
```

The benchmark uses the three synthetic views above, with 60,000 cells at 2 cm, 9,600 at
5 cm, and 2,400 at 10 cm. All modes use detected ArUco corners from a supplied metric
layout. Held-out references are used for diagnostics and do not influence fitting or floor
segmentation.

- **Automatic** uses auto-selected floor seeds around recognized markers. It receives
  no supplied floor mask, contact boundary, occluder outline, or floor seed.
- **Human-assisted path** receives [manual image-space traces](image_traces.json) drawn
  by the coding assistant from the rendered images without using renderer masks or contact
  projections. This measures processing with independently traced inputs. Annotation labor
  and human-user accuracy were not measured.
- **Ground-truth-assisted** uses renderer-provided floor seeds, contact coordinates, and
  opaque silhouettes. Its measurements apply to this assisted geometry pipeline.

Each timing and peak RSS is the median of three fresh CPU workers on Linux with Python
3.12.14, OpenCV 4.14.0 and NumPy 2.5.5. OpenCV uses one thread. Perception time covers
three photo loads, calibrations, segmentations, full-cell rasterizations and PNG/JSON
diagnostic writes. Fusion time covers the same three views and the world JSON write.
Peak worker RSS uses Linux `VmHWM` after those stages, including Python, imported
libraries and retained diagnostics. Rendering and ground-truth scoring fall outside the
measured stages.

A false-free footprint cell has positive-area intersection with the surveyed synthetic
box footprint. A false-free shadow cell has positive-area intersection with the box's
analytic occlusion shadow for its own camera. The scorer discards overlaps below
(10^{-12}) m² for numeric roundoff. A fused free cell may legitimately lie within
one camera's shadow if observed by another camera, so the fused false-free count checks
the physical footprint. Contact error is the maximum distance from a published OCCUPIED
cell center to its view's true visible contact. Automatic mode emits no occupied
contacts, so its contact-error entry is unavailable.

| Assistance | Grid (cm) | Perception (s) | Fusion (s) | Peak RSS (MiB) | Max contact error (mm) | False-free per view summed, footprint / shadow | Fused false-free footprint | Fused unknown (m²) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| automatic | 2 | 2.696 | 0.291 | 135.6 | — | 0 / 0 | 0 | 2.128 |
| automatic | 5 | 1.291 | 0.042 | 117.2 | — | 0 / 0 | 0 | 2.760 |
| automatic | 10 | 1.069 | 0.012 | 114.6 | — | 0 / 0 | 0 | 4.360 |
| human-assisted | 2 | 3.575 | 0.311 | 131.1 | 20.0 | 0 / 0 | 0 | 2.570 |
| human-assisted | 5 | 0.742 | 0.043 | 111.9 | 35.4 | 0 / 0 | 0 | 3.233 |
| human-assisted | 10 | 0.322 | 0.012 | 110.0 | 0.0 | 0 / 0 | 0 | 3.720 |
| ground-truth-assisted | 2 | 3.908 | 0.304 | 136.1 | 0.0 | 0 / 0 | 0 | 2.056 |
| ground-truth-assisted | 5 | 0.922 | 0.043 | 119.0 | 35.4 | 0 / 0 | 0 | 2.490 |
| ground-truth-assisted | 10 | 0.518 | 0.012 | 116.2 | 0.0 | 0 / 0 | 0 | 3.980 |

Geometric discretization was also measured using true geometry as input before calibration
or annotation errors. The radius from a cell center to its farthest corner was 14.14,
35.36 and 70.71 mm at 2, 5 and 10 cm. The measured maximum center-to-contact errors on
this aligned box were 0, 35.36 and 0 mm. Positive-area footprint rasterization added
0.0384, 0 and 0.2000 m² respectively. The true edges cross cell centers at 2 and 10 cm,
and align with cell boundaries at 5 cm. For footprint area, that boundary alignment
eliminates excess positive-area coverage. For contact lines, a touching cell can still
be conservatively occupied. Both measured errors depend on the placement of the grid.

### Appearance stress case

A separate 5 cm automatic run recolored the opaque box to match the floor. Each view
marked all 360 footprint-overlapping cells free, and fusion retained all 360 as free.
The three views had 4,432 false-free shadow cells in total. A consistent appearance mistake
can agree across views and therefore produces no fusion conflict. This case limits the
automatic model's use for planning without review. These results use synthetic images
and establish no real-world accuracy or verified uncertainty bound.
