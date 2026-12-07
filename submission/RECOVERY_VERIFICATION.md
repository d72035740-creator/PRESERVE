# Recovery verification

The physical replay can resume after a client process is killed between receipt of a verified
candidate and publication of its checkpoint. PRESERVE journals started calls separately from
validated responses. The agent only issues its pending-approval decision after independently
verifying the candidate for the declared world, schedule and operation scope.

The benchmark launches separate clients against FastMCP stdio subprocesses. The
first client consumes the first Motorcycle archive view and requests evidence. The second
supplies the resolving view, validates the protocol response to candidate verification and kills
itself with SIGKILL before the agent can commit that response. The third process resumes the
same journal and retries the candidate verification with the exact recorded arguments. A fourth
client resubmits the second capture and receives the same terminal decision from the journal.

## Reproduce

Prepare the Motorcycle inputs and pinned ONNX checkpoint using the [physical sprint walkthrough](PHYSICAL_SPRINT.md),
then run the experiment with a fresh output directory.

```sh
python -m benchmarks.grand_challenge.crash_recovery \
  --inputs sprint-run/motorcycle \
  --checkpoint sprint-run/inputs/depth-anything-v2-small.onnx \
  --output sprint-run/crash-recovery
```

The benchmark checks that the interrupted journal has a started candidate verification without a
committed response or pending-approval decision. It also checks that resume issues exactly one
MCP call, that its arguments match the interrupted call and that duplicate resubmission leaves
the journal unchanged. The output includes the initial and
resumed protocol traces, the interrupted journal snapshot and the measured process exit codes.

The measured Motorcycle run exited with code −9 at the interruption. The restarted
client issued one verification call and reached pending approval. Duplicate capture
submission preserved the complete journal and returned the same decision.

The fault targets the local client process at a deterministic checkpoint boundary. Disk failure,
machine power loss, and exactly-once execution of tools with external write effects are outside
this experiment. The tools exercised here are read-only.

## Opt-in TUM evidence regression

The opt-in test uses the publisher's checksum-pinned TUM Freiburg1 Floor archive and the
repository's existing people-free review. The test checks that material-based proposals remain
advisory when supporting evidence is unavailable. See the [dataset protocol](../benchmarks/datasets/README.md).

```sh
scene=freiburg1_floor
python -m scripts.data.preservebench acquire "$scene" "sprint-run/inputs/$scene.tgz"
python -m scripts.data.preservebench build "$scene" "sprint-run/inputs/$scene.tgz" \
  --review "benchmarks/datasets/reviews/$scene.json" --output "sprint-run/$scene-run"
PRESERVE_TUM_FLOOR_RUN="$PWD/sprint-run/$scene-run" python -m pytest -q
```
