# PreserveBench-30 Evaluation Summary

- **Scenarios evaluated**: 30
- **Total wall-clock runtime**: 28.71 s (CPU)
- **Python / Platform**: 3.12.14 / Linux-6.18.64-x86_64-with-glibc2.41

## Method Comparison

| Method | Scenarios | Verdict Accuracy | False-Feasibility Rate | Cut-Set Recall | Repair Validity | Mean Latency | Median Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `production` | 30 | 100.0% | 0.0% | 100.0% | 100.0% | 107.7 ms | 1.1 ms |
| `point_proxy` | 30 | 83.3% | 40.0% | — | — | 14.8 ms | 2.2 ms |
| `unknown_as_free` | 30 | 80.0% | 20.0% | — | — | 43.5 ms | 0.9 ms |
| `no_rotation` | 30 | 83.3% | 0.0% | — | — | 17.9 ms | 1.0 ms |
| `single_activity_blocking` | 12 | — | — | 16.7% | — | 705.6 ms | 664.3 ms |
| `scheduling_only` | 6 | — | 100.0% | — | 0.0% | 1.8 ms | 1.6 ms |

## Scope & Honest Disclosures

- All 30 scenarios are synthetic planar SE(2) construction layouts with SI meter/second conventions.
- Overhead clearance, structural loading, and crane lifting dynamics are outside the planar model scope.
- Timings reflect single-threaded CPU execution (`num_search_workers=1`, planning cache disabled).
