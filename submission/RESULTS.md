# Integration results

| Evaluation | Final integration result |
| --- | --- |
| PreserveBench-30 | 30/30 verdict agreement, 12/12 expected blocking sets, 6/6 verified repairs, 0/30 false-feasibility events |
| Six held-out scenarios | 6/6 verdicts, 3/3 independently enumerated repair objectives, 3/3 expected blocking sets |
| Six rendered scenes | RGB with synthetic calibration abstained in 6/6. Reviewed evidence changed from UNKNOWN on the occluded view to certified obstruction after fusion of the second view. |
| Reference signature | Both walls blocked access; the repair retained delivery time and moved Wall B 15 s. The independent clearance lower bound was 37.5 mm. |
| Local FastMCP | 16 tool schemas and 11 successful protocol calls. Independent verification passed and the retrieved report retained pending approval. |

See the [evidence manifest](EVIDENCE_MANIFEST.json) and the [prior real-data audit](../benchmarks/scientific_verification/REPORT.md).

## Validation

The editable environment passed 216 tests with one opt-in TUM test skipped. Ruff lint, Ruff formatting, and mypy passed. A separate non-editable package installation passed the integrated rendering and Streamlit smoke checks. The command-center screenshot comes from a live browser session after executing the resolving scene.
