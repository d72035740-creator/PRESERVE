# PRESERVE

Predictive Reachability Engine for Spatial Execution, Risk and Verified Environments

**Don't build yourself into a dead end.**

PRESERVE connects site observations with construction schedules to identify when activities collectively eliminate physical access and to propose schedule repairs that can be independently revalidated. It targets Kaya AI Grand Challenge 2026, Track 02 — Contextual Intelligence.

Sprint 0 provides the installable Python package, validated wire schemas, typed integration points, tests, and CI. Perception, motion planning, timeline replay, optimization, the Amber MCP server, the UI, and PreserveBench-30 are future deliverables.

## Development

Use Python 3.11 or 3.12.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m mypy
```

The core uses Pydantic and Shapely and runs on CPU. Install only the optional extras your module needs. The `cv`, `planning`, `optimization`, `ai`, `mcp`, `ui`, and `gpu` extras keep future implementation dependencies out of the default install.

- [Architecture and integration](docs/ARCHITECTURE.md)
- [Data contracts and units](docs/DATA_CONTRACTS.md)
- [Mathematical invariants](docs/MATHEMATICAL_INVARIANTS.md)
- [Roadmap and acceptance criteria](docs/ROADMAP.md)
- [Engineering and branch conventions](AGENTS.md)

## Contextual construction intelligence

Run the switchgear demonstration or connect the read-only engineering MCP tool.
[Contextual service setup and input contracts](src/preserve/ai/README.md)
