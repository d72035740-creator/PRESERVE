# Architecture

1. The manifest identifies a camera and rendered inputs. OpenCV fits planar calibration using synthetic visible-floor correspondences. The reference Z-depth distinguishes top-of-slab pixels from slab faces that share the floor semantic ID.
2. The RGB track supplies calibration and RGB. The assisted track adds only visible-floor annotations and synthetic reviews of visible obstacle geometry. Conservative fusion preserves occlusion and binds the two resolving views to one static scene.
3. The lattice planner returns a continuously verified path, a sufficient obstruction certificate, or UNKNOWN. A separate reference track evaluates the manifest geometry and the temporal wall-installation schedule.
4. Blocking-set discovery replays subsets. OR-Tools CP-SAT proposes a repair. Independent schedule replay and continuous swept verification evaluate the exact candidate.
5. Streamlit and local FastMCP surface evidence, telemetry, and pending human approval. The reference repair is advisory.

See [repository architecture](../docs/ARCHITECTURE.md).
