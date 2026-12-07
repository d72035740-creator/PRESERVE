# Reproduce the historical six-scene release

[Current industrial integration and evidence](INDUSTRIAL.md). The results below retain their original scope.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev,cv,planning,optimization,ai,mcp,ui]'
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m examples.competition_demo --output /tmp/preserve-competition.json
python -m examples.competition_mcp --output /tmp/preserve-competition-mcp.json
python -m examples.signature_demo
python -m benchmarks.preservebench30.run --output /tmp/preserve-final-bench
python -m benchmarks.scientific_verification.run --output /tmp/preserve-final-heldout.json
python -m benchmarks.decision_intelligence.eval --output /tmp/preserve-final-active
streamlit run ui/app.py
```

For the non-editable path, install `'.[dev,cv,planning,optimization,ai,mcp,ui]'` in a separate environment and run the commands from the checkout. The checkout supplies the examples, application entry point, and original 1280×720 Blender scene bundle. The commands above consume the checked-in images directly. Use `PRESERVE_SYNTHETIC_SCENES` in Streamlit or `--assets` on the demo CLI to select a compatible six-scene renderer bundle. The [scene asset contract](../assets/synthetic_scenes/README.md) specifies image and calibration conventions.
