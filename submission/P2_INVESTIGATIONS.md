# Evidence-bound investigations

Run the local operator profile with `python -m preserve.investigations.mcp --database PATH`.
It mounts the existing transport and planning tools and adds revision intake, snapshot inspection,
investigation execution, and freshness checks. Keep the database in an operator-controlled
directory. This stdio profile delegates access control to the process owner.

Each operational revision hashes its logical identity, action, superseded revision, evidence payload,
effective interval, and server-assigned recording time. Transaction order advances monotonically
under SQLite's write lock. The server clock is a local trust boundary. Older development databases
retain their original table and require a separate audited import before their rows can enter the
operational workflow.

A replacement introduces a state at a new effective start. A correction retains the current
revision's effective start. A retraction records a tombstone from its own effective start.
Intervals are half-open. Expiration leaves the logical observation absent and never restores an
older state automatically. A late record with an earlier effective start cannot eclipse a
newer effective state. Concurrent writers must supply the current revision digest.

Snapshots bind valid time, knowledge cutoff, and their selected revision envelopes. Investigations
store the exact snapshot, project context, fused world, scheduled worlds, and the existing sealed
decision certificate. A freshness check compares effective revision dependencies and the project
context hash. Corrections never modify previously persisted investigations. Integrity checks detect
mismatched stored hashes and interior sequence gaps. Database administrators remain trusted.
Externally anchored authentication and detection of truncation at the end of the log remain open.

The replay of the P0 synthetic survey produced a pending-approval certificate. Retracting a
selected view made the stored decision stale and left its historical record readable. The
investigation certificate preserves the prior distinction between a planar repair and a physical
transport verification. This profile provides no schedule write or approval action.

## Reproduce the stored investigation

Run against the existing P0 protocol trace using a fresh database.

```sh
python -m benchmarks.p2.replay "$p0/evidence/protocol.jsonl" investigation.json \
  --database investigation.sqlite
PRESERVE_INVESTIGATION_DB="$PWD/investigation.sqlite" \
  PYTHONPATH=. streamlit run ui/app.py
```

Open **Evidence investigations** and enter the investigation digest from the JSON output.
The replay deliberately retracts one view after generating the certificate, so the initial
investigation appears with a historical status. The timeline applies recorded schedule
effects at completion. Occupancy and the verified path are planar overlays. Paths appear
at the proposed dispatch time for the repaired schedule. The question tool reads a bounded
set of certificate fields and returns their paths. Calendar and unsupported questions
require structured input or additional tools.
