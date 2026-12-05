# PRESERVE signature demonstration

Install the CPU dependencies and run the production computational slice.

```sh
python -m pip install -e '.[dev,cv,planning,optimization]'
python -m pytest
python -m examples.signature_demo --output /tmp/preserve-signature.json
```

The report includes two synthetic floor observations, the fused world, baseline and
scheduled reachability, the obstruction certificate, three proper-subset witnesses,
the repaired schedule and its independent swept-motion verification. The supplied
analytic correspondences and floor polygons make this a **synthetic,
ground-truth-assisted** example. The central divider is a supplied synthetic as-built
polygon. The output's sibling `preserve-signature.captures` directory contains the
two generated images referenced by the evidence.

In the example, the equipment can use either route around the divider. Each wall
closes a different route. The baseline is feasible and the two walls together
create a certified crosscut. The demo fixes delivery and Wall A's start times and
uses a capacity-one work zone across the wall activities and delivery. Permanent wall
additions and the shared work zone make the blocking interval rule valid for this
fixture. CP-SAT defers Wall B and the independent verifier replays and verifies the
exact candidate. Schedule proposals require human approval.

The dataset checkout is independent of this computational demonstration. The
example uses no external capture, network service or GPU.
