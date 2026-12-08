from datetime import UTC, datetime, timedelta

import pytest

from preserve.investigations.memory import PhysicalMemory
from preserve.schemas import EvidenceReference, SpatialObservation, UncertaintyReport


def test_late_revision_and_expiration(tmp_path):
    start = datetime(2026, 1, 1, tzinfo=UTC)
    day = timedelta(days=1)
    original = SpatialObservation(
        observation_id="original",
        captured_at=start,
        frame_id="site",
        image=EvidenceReference(
            evidence_id="capture", source_uri="urn:fixture", description="Fixture"
        ),
        uncertainty=UncertaintyReport(),
    )
    correction = original.model_copy(update={"observation_id": "correction"})
    memory = PhysicalMemory(tmp_path / "project.sqlite")
    memory.record("capture", original, recorded_at=start)
    memory.record("capture", correction, recorded_at=start + 2 * day, valid_until=start + day)
    assert memory.observations(valid_at=start, known_at=start + day) == (original,)
    assert memory.observations(valid_at=start, known_at=start + 2 * day) == (correction,)
    assert memory.observations(valid_at=start + day, known_at=start + 2 * day) == ()
    with pytest.raises(ValueError, match="conflicting revision"):
        memory.record("capture", original, recorded_at=start + 2 * day)
