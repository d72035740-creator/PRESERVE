"""Operational evidence revisions, immutable snapshots and historical fusion."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from preserve.project.context import canonical_sha
from preserve.schemas import SpatialObservation, SpatialWorldState
from preserve.schemas.base import Contract, Identifier
from preserve.world_model.fusion import ConservativeFusion, FusionConfig

from .memory import _time

Action = Literal["replace", "correct", "retract"]


class Revision(Contract):
    logical_id: Identifier
    recorded_at: str
    valid_from: str
    valid_until: str | None
    action: Action
    supersedes: str | None
    observation: SpatialObservation | None


class Snapshot(Contract):
    valid_at: str
    known_at: str
    revisions: tuple[Revision, ...]

    @property
    def digest(self) -> str:
        return canonical_sha(self)

    @property
    def dependencies(self) -> tuple[str, ...]:
        return tuple(canonical_sha(revision) for revision in self.revisions)

    def fuse(self, config: FusionConfig) -> SpatialWorldState:
        fusion = ConservativeFusion(config)
        world = None
        for revision in self.revisions:
            if revision.observation is not None:
                world = fusion.fuse((revision.observation,), prior=world)
        return world if world is not None else fusion.fuse(())


class EvidenceHistory:
    """Append-only operational history. Legacy imported records are a separate track."""

    def __init__(self, path: Path) -> None:
        self.path = path
        with closing(self._connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS physical_revisions "
                "(position INTEGER PRIMARY KEY, digest TEXT NOT NULL UNIQUE, body TEXT NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    @staticmethod
    def _read(db: sqlite3.Connection) -> list[tuple[str, Revision]]:
        entries: list[tuple[str, Revision]] = []
        for expected, (position, digest, body) in enumerate(
            db.execute("SELECT position,digest,body FROM physical_revisions ORDER BY position"), 1
        ):
            revision = Revision.model_validate_json(body)
            if position != expected or canonical_sha(revision) != digest:
                raise ValueError("physical history integrity check failed")
            if entries and entries[-1][1].recorded_at >= revision.recorded_at:
                raise ValueError("physical history recording order is corrupt")
            entries.append((digest, revision))
        return entries

    def append(
        self,
        logical_id: str,
        *,
        action: Action,
        valid_from: datetime,
        observation: SpatialObservation | None = None,
        valid_until: datetime | None = None,
        supersedes: str | None = None,
    ) -> Revision:
        start = _time(valid_from)
        end = _time(valid_until) if valid_until is not None else None
        if (end is not None and end <= start) or ((action == "retract") != (observation is None)):
            raise ValueError("invalid validity interval or revision payload")
        if observation is not None and _time(observation.captured_at) > start:
            raise ValueError("capture occurs after validity starts")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            history = self._read(db)
            latest = next(
                (row for row in reversed(history) if row[1].logical_id == logical_id), None
            )
            if supersedes != (latest[0] if latest else None):
                raise ValueError("revision conflict: expected current revision digest")
            if action != "replace" and latest is None:
                raise ValueError("correction or retraction needs an existing revision")
            if action == "correct" and latest is not None and start != latest[1].valid_from:
                raise ValueError("correction must retain the validity start")
            now = datetime.now(UTC)
            if history:
                now = max(
                    now,
                    datetime.fromisoformat(history[-1][1].recorded_at) + timedelta(microseconds=1),
                )
            revision = Revision(
                logical_id=logical_id,
                recorded_at=_time(now),
                valid_from=start,
                valid_until=end,
                action=action,
                supersedes=supersedes,
                observation=observation,
            )
            db.execute(
                "INSERT INTO physical_revisions VALUES (?,?,?)",
                (len(history) + 1, canonical_sha(revision), revision.model_dump_json()),
            )
            return revision

    def snapshot(self, *, valid_at: datetime, known_at: datetime) -> Snapshot:
        with closing(self._connect()) as db, db:
            return self.snapshot_in_transaction(db, valid_at=valid_at, known_at=known_at)

    def snapshot_in_transaction(
        self, db: sqlite3.Connection, *, valid_at: datetime, known_at: datetime | None = None
    ) -> Snapshot:
        valid = _time(valid_at)
        entries = self._read(db)
        known = _time(known_at or datetime.now(UTC))
        if known_at is None and entries:
            known = max(known, entries[-1][1].recorded_at)
        selected: dict[str, Revision] = {}
        for _, revision in entries:
            if revision.recorded_at <= known and revision.valid_from <= valid:
                incumbent = selected.get(revision.logical_id)
                # A delayed older observation cannot replace a newer effective state.
                if incumbent is None or incumbent.valid_from <= revision.valid_from:
                    selected[revision.logical_id] = revision
        return Snapshot(
            valid_at=valid,
            known_at=known,
            revisions=tuple(
                r
                for _, r in sorted(selected.items())
                if r.valid_until is None or valid < r.valid_until
            ),
        )
