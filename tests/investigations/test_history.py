import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest

from preserve.investigations.history import EvidenceHistory
from preserve.project.context import canonical_sha
from preserve.schemas import EvidenceReference, SpatialObservation, UncertaintyReport


def test_operational_revisions_and_corruption(tmp_path):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    day = timedelta(days=1)
    path = tmp_path / "history.sqlite"
    history = EvidenceHistory(path)
    capture = SpatialObservation(
        observation_id="capture",
        frame_id="site",
        captured_at=start,
        image=EvidenceReference(evidence_id="img", source_uri="urn:img", description="Fixture"),
        uncertainty=UncertaintyReport(),
    )
    first = history.append("zone", action="replace", valid_from=start + day, observation=capture)
    late = history.append(
        "zone",
        action="replace",
        valid_from=start,
        observation=capture,
        supersedes=canonical_sha(first),
    )
    known = datetime.fromisoformat(late.recorded_at)
    assert history.snapshot(valid_at=start, known_at=known).revisions == (late,)
    snapshot = history.snapshot(valid_at=start + day, known_at=known)
    assert snapshot.revisions == (first,)
    assert snapshot.digest == history.snapshot(valid_at=start + day, known_at=known).digest

    def retract():
        try:
            return history.append(
                "zone", action="retract", valid_from=start + day, supersedes=canonical_sha(late)
            )
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        (winner,) = [item for item in pool.map(lambda _: retract(), range(2)) if item is not None]
    assert history.snapshot(valid_at=start + day, known_at=known) == snapshot
    current = history.snapshot(
        valid_at=start + day, known_at=datetime.fromisoformat(winner.recorded_at)
    )
    assert current.revisions == (winner,)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE physical_revisions SET digest='invalid' WHERE position=1")
    with pytest.raises(ValueError, match="integrity"):
        history.snapshot(valid_at=start + day, known_at=known)


def test_future_validity_correction_and_expiration(tmp_path):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    day = timedelta(days=1)
    history = EvidenceHistory(tmp_path / "future.sqlite")
    capture = SpatialObservation(
        observation_id="capture",
        frame_id="site",
        captured_at=start,
        image=EvidenceReference(evidence_id="img", source_uri="urn:img", description="Fixture"),
        uncertainty=UncertaintyReport(),
    )
    initial = history.append("zone", action="replace", valid_from=start, observation=capture)
    future = history.append(
        "zone",
        action="replace",
        valid_from=start + day,
        observation=capture,
        valid_until=start + 2 * day,
        supersedes=canonical_sha(initial),
    )
    old_cutoff = datetime.fromisoformat(future.recorded_at)
    correction = history.append(
        "zone",
        action="correct",
        valid_from=start + day,
        observation=capture.model_copy(update={"observation_id": "corrected"}),
        valid_until=start + 2 * day,
        supersedes=canonical_sha(future),
    )
    cutoff = datetime.fromisoformat(correction.recorded_at)
    assert history.snapshot(valid_at=start, known_at=cutoff).revisions == (initial,)
    assert history.snapshot(valid_at=start + day, known_at=old_cutoff).revisions == (future,)
    assert history.snapshot(valid_at=start + day, known_at=cutoff).revisions == (correction,)
    assert not history.snapshot(valid_at=start + 2 * day, known_at=cutoff).revisions
