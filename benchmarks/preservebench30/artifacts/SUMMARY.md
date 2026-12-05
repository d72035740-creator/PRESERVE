# PreserveBench-30 Evaluation Summary

- **Scenarios evaluated**: 30
- **Total wall-clock runtime**: 17.34 s (CPU)
- **Python / Platform**: 3.12.16 / Linux-7.1.5+kali-amd64-x86_64-with-glibc2.43

## Method Comparison

| Method | Scenarios | Verdict Accuracy | False-Feasibility Rate | Cut-Set Recall | Repair Validity | Mean Latency | Median Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `production` | 30 | 96.7% | 0.0% | 100.0% | 100.0% | 65.4 ms | 0.7 ms |
| `point_proxy` | 30 | 83.3% | 40.0% | — | — | 7.6 ms | 1.6 ms |
| `unknown_as_free` | 30 | 76.7% | 20.0% | — | — | 25.5 ms | 0.5 ms |
| `no_rotation` | 30 | 80.0% | 0.0% | — | — | 12.3 ms | 0.5 ms |
| `single_activity_blocking` | 12 | — | — | 16.7% | — | 445.1 ms | 405.0 ms |
| `scheduling_only` | 6 | — | 100.0% | — | 0.0% | 1.0 ms | 0.9 ms |

## Scope & Honest Disclosures

- All 30 scenarios are synthetic planar SE(2) construction layouts with SI meter/second conventions.
- Overhead clearance, structural loading, and crane lifting dynamics are outside the planar model scope.
- Timings reflect single-threaded CPU execution (`num_search_workers=1`, planning cache disabled).
