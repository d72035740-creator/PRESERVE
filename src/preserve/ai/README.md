# Contextual construction intelligence

Install the service with `python -m pip install -e '.[planning,optimization,mcp,dev]'`
and run from the repository root.

```sh
python -m examples.contextual_switchgear --trace-dir /tmp/preserve-traces
python -m examples.contextual_switchgear --missing-evidence --trace-dir /tmp/preserve-traces
python -m preserve.ai --schemas
python -m preserve.ai request.json --trace-dir /tmp/preserve-traces
python -m preserve.ai.mcp
```

The MCP server uses stdio and exposes the read-only `evaluate_construction`
tool. Pass the request envelope as `request_json`. The result is the same typed
engineering decision report as the CLI JSON. Each completed, stopped, or handled
failed run writes an atomic per-run JSON report under the trace directory. Keep
that directory private because reports carry goal text, input data, and selected
source quotes. Set `PRESERVE_TRACE_DIR` for MCP.

## Inputs and evidence

The request has a natural-language `goal` and optional `attachments`. Each
attachment has an `EvidenceReference`, a media type, and a string `data`. JSON
attachments contain a partial canonical job with fields `world`, `schedule`,
`operations`, `mitigations`, `settings`, and `observations`. CSV uses a
`field,json` header and one canonical JSON value per field. Different sources may
supply different fields. Conflicting fields or mismatched digests require
correction. Each confirmed field and its descendants inherit provenance from the
attachment hash and field locator. Calibrated observations also carry individual
image references.

Supply measured equipment footprint and height, poses in the site metric frame,
and timing constraints in seconds from project origin. Cost, resource, dependency
and timing constraints that govern optimization belong in the confirmed schedule
and settings. Review the interpretation of the natural-language request before
approval. The deterministic path evaluates the operations explicitly supplied
in the attachments. With only the goal, it requests the missing job records.

The optional model extracts quoted text proposals from the goal, TXT, and
Markdown, and visual hypotheses from base64 JPEG or PNG. Review proposals and
supply accepted evidence as a canonical attachment. This step prevents a
document or provider response from setting solver constraints, supplying
measurements, choosing tools, or approving a schedule. The vision adapter is
for people-free construction-site photographs. It does not provide person
identification or tracking. An application can inject a `Geo3D` adapter and
production `ObservationFusion` into `ContextualService`. An adapter must
return a canonical observation matching the supplied image reference.
No Geo3D endpoint is assumed.

## Provider configuration

Set `PRESERVE_MODEL_URL` to a full compatible chat-completions URL and
`PRESERVE_MODEL` to the model ID. Set `PRESERVE_MODEL_KEY` in the environment
if the provider requires authentication. Enable multimodal requests with
`PRESERVE_VISION=1`. The server must support JSON object responses and the
OpenAI-style image payload for vision. For local inference, point to an
already-running loopback OpenAI-compatible server with suitable weights, for
example `http://127.0.0.1:11434/v1/chat/completions`. Configuring a provider
sends the goal and eligible attachment contents to that provider. Canonical
JSON and CSV are parsed locally.

The report records the returned model identifier, revision fingerprint when
present, token usage when present, round-trip latency, and structured-output
errors. Configure `PRESERVE_INPUT_USD_PER_MILLION` and
`PRESERVE_OUTPUT_USD_PER_MILLION` for estimated charges. Omitted usage or prices
produce an unknown cost. Credential-free runs use the deterministic path
without recording model inference.

## Decision scope

The service invokes production replay, motion planning, swept-motion
verification, minimal cut-set discovery and CP-SAT repair. The workflow
has an overall deadline, a bounded number of model calls with one attempt
per source, bounded candidate discovery, and bounded optimization iterations.
Cancellation is cooperative between tool calls and planner invocations.
A proposal becomes eligible for human approval after independent replay verifies
every required operation. There is no schedule write tool.

In the synthetic switchgear example, the attached survey supplies the geometry.
The schedule and settings supply the costs, a shared work-zone resource,
and a confirmed early delivery window from 0 to 5 seconds for the repair.
Both partitions close the two available paths in the baseline. Each wall alone
leaves a verified route. In the lowest-cost repair under the stated assumptions,
delivery uses the early window and both partition installations start after
delivery. The planar model leaves overhead clearance, lifting and structural
loading unresolved.
