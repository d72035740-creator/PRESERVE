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
