"""Persist evidence-bound investigations without rewriting historical decisions."""

from contextlib import closing
from datetime import datetime

from preserve.mcp.server import certify_project_decision
from preserve.project.certificate import SealedCertificate
from preserve.project.context import ProjectContext, canonical_sha, resolve_context
from preserve.schemas import SpatialWorldState
from preserve.schemas.base import Contract
from preserve.temporal import TemporalSimulator

from .history import EvidenceHistory, Snapshot


class Investigation(Contract):
    snapshot: Snapshot
    context: ProjectContext
    world: SpatialWorldState
    scheduled_worlds: tuple[SpatialWorldState, ...]
    certificate: SealedCertificate


class Investigations:
    def __init__(self, history: EvidenceHistory) -> None:
        self.history = history
        with closing(history._connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS investigations "
                "(digest TEXT PRIMARY KEY, body TEXT NOT NULL)"
            )

    def run(
        self,
        context: ProjectContext,
        *,
        valid_at: datetime,
        known_at: datetime,
        timeout_s: float = 30,
    ) -> tuple[str, Investigation]:
        snapshot = self.history.snapshot(valid_at=valid_at, known_at=known_at)
        world = snapshot.fuse(context.fusion)
        resolved = resolve_context(context)
        simulator = TemporalSimulator()
        scheduled = tuple(
            simulator.before_operation(world, context.schedule, op) for op in resolved.operations
        )
        payloads = [
            r.observation.model_dump_json() for r in snapshot.revisions if r.observation is not None
        ]
        certificate = certify_project_decision(
            context.model_dump_json(), "[" + ",".join(payloads) + "]", timeout_s
        )
        run = Investigation(
            snapshot=snapshot,
            context=context,
            world=world,
            scheduled_worlds=scheduled,
            certificate=certificate,
        )
        digest = canonical_sha(run)
        with closing(self.history._connect()) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO investigations VALUES (?,?)", (digest, run.model_dump_json())
            )
        return digest, run

    def read(self, digest: str) -> Investigation:
        with closing(self.history._connect()) as db:
            row = db.execute("SELECT body FROM investigations WHERE digest=?", (digest,)).fetchone()
        if row is None:
            raise KeyError(digest)
        run = Investigation.model_validate_json(row[0])
        if canonical_sha(run) != digest:
            raise ValueError("investigation integrity check failed")
        return run

    def stale(self, digest: str, *, known_at: datetime, context: ProjectContext) -> bool:
        run = self.read(digest)
        if canonical_sha(run.context) != canonical_sha(context):
            return True
        current = self.history.snapshot(
            valid_at=datetime.fromisoformat(run.snapshot.valid_at), known_at=known_at
        )
        return current.dependencies != run.snapshot.dependencies
