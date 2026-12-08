"""Replay a recorded proposal through operational history and check invalidation."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from preserve.investigations.history import EvidenceHistory
from preserve.investigations.workflow import Investigations
from preserve.project.context import ProjectContext, canonical_sha
from preserve.schemas import SpatialObservation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--database", type=Path, help="Persist the replay for inspection.")
    args = parser.parse_args()
    with args.trace.open() as source:
        for line in source:
            item = json.loads(line)
            if (
                item["tool"] == "certify_project_decision"
                and item["response"]["certificate"]["approval"] == "pending"
            ):
                break
        else:
            raise ValueError("trace contains no pending proposal")
    inputs = item["arguments"]
    context = ProjectContext.model_validate_json(inputs["context_json"])
    captures = sorted(
        (
            SpatialObservation.model_validate_json(json.dumps(row))
            for row in json.loads(inputs["observations_json"])
        ),
        key=lambda row: row.captured_at,
    )
    with TemporaryDirectory() as directory:
        history = EvidenceHistory(args.database or Path(directory) / "project.sqlite")
        revisions = [
            history.append(
                capture.observation_id,
                action="replace",
                valid_from=capture.captured_at,
                observation=capture,
            )
            for capture in captures
        ]
        last = revisions[-1]
        valid = captures[-1].captured_at
        known = datetime.fromisoformat(last.recorded_at)
        runs = Investigations(history)
        digest, run = runs.run(context, valid_at=valid, known_at=known, timeout_s=90)
        if run.certificate.certificate.approval != "pending":
            raise RuntimeError("replayed proposal is missing pending approval")
        if runs.stale(digest, known_at=known, context=context):
            raise RuntimeError("original investigation unexpectedly stale")
        retraction = history.append(
            last.logical_id,
            action="retract",
            valid_from=valid,
            supersedes=canonical_sha(last),
        )
        stale = runs.stale(
            digest, known_at=datetime.fromisoformat(retraction.recorded_at), context=context
        )
        preserved = runs.read(digest) == run
        if not stale or not preserved:
            raise RuntimeError("invalidation did not preserve the historical investigation")
    args.output.write_text(
        json.dumps(
            {
                "investigation_sha256": digest,
                "snapshot_sha256": run.snapshot.digest,
                "revision_dependencies": run.snapshot.dependencies,
                "stale_after_retraction": stale,
                "historical_record_preserved": preserved,
                "investigation": run.model_dump(mode="json"),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
