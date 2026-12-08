"""Bitemporal, append-only evidence storage for a single project database."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from preserve.project.context import canonical_sha
from preserve.schemas import SpatialObservation

_SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    logical_id TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    valid_until TEXT,
    digest TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY(logical_id, recorded_at)
)
"""


def _time(value: datetime) -> str:
    if value.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


class PhysicalMemory:
    """Select the latest known revision before applying its validity interval."""

    def __init__(self, database: Path) -> None:
        self.database = database
        with closing(self._connect()) as db, db:
            db.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database, timeout=10)

    def record(
        self,
        logical_id: str,
        observation: SpatialObservation,
        *,
        recorded_at: datetime,
        valid_until: datetime | None = None,
    ) -> str:
        start = _time(observation.captured_at)
        transaction = _time(recorded_at)
        end = _time(valid_until) if valid_until is not None else None
        if not logical_id.strip() or transaction < start or (end is not None and end <= start):
            raise ValueError("invalid evidence identity or temporal bounds")
        digest = canonical_sha(observation)
        row = (logical_id, transaction, start, end, digest, observation.model_dump_json())
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute(
                "SELECT valid_from, valid_until, digest FROM observations "
                "WHERE logical_id=? AND recorded_at=?",
                (logical_id, transaction),
            ).fetchone()
            if current is not None and current != (start, end, digest):
                raise ValueError("conflicting revision at the same recording time")
            if current is None:
                db.execute("INSERT INTO observations VALUES (?,?,?,?,?,?)", row)
        return digest

    def observations(
        self, *, valid_at: datetime, known_at: datetime
    ) -> tuple[SpatialObservation, ...]:
        instant = _time(valid_at)
        with closing(self._connect()) as db, db:
            rows = db.execute(
                """
                WITH known AS (
                    SELECT *, ROW_NUMBER() OVER (
                        PARTITION BY logical_id ORDER BY recorded_at DESC
                    ) AS revision
                    FROM observations WHERE recorded_at <= ? AND valid_from <= ?
                )
                SELECT digest, payload FROM known
                WHERE revision = 1 AND (valid_until IS NULL OR ? < valid_until)
                ORDER BY valid_from, logical_id
                """,
                (_time(known_at), instant, instant),
            ).fetchall()
        result = []
        for digest, payload in rows:
            observation = SpatialObservation.model_validate_json(payload)
            if canonical_sha(observation) != digest:
                raise ValueError("stored observation digest mismatch")
            result.append(observation)
        return tuple(result)
