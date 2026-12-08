"""Persist evidence-bound investigations without rewriting historical decisions."""

import sqlite3
from contextlib import closing
from datetime import datetime
from typing import Any

from pydantic import SerializerFunctionWrapHandler, model_serializer

from preserve.mcp.server import certify_project_decision
from preserve.project.certificate import SealedCertificate
from preserve.project.context import ProjectContext, canonical_sha, resolve_context
from preserve.schemas import EvidenceReference, SpatialWorldState
from preserve.schemas.base import Contract
from preserve.temporal import TemporalSimulator

from .audit import audit_numbers
from .history import EvidenceHistory, Snapshot
from .proof import InvestigationInputs, InvestigationProof, build_proof


class Investigation(Contract):
    snapshot: Snapshot
    context: ProjectContext
    world: SpatialWorldState
    scheduled_worlds: tuple[SpatialWorldState, ...]
    certificate: SealedCertificate
    proof: InvestigationProof | None = None

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Preserve hashes of previously stored investigations.
        data: dict[str, Any] = handler(self)
        if self.proof is None:
            data.pop("proof", None)
        return data


def audit_investigation(run: Investigation) -> tuple[str, ...]:
    """Check certificate identity, world linkage and declared source references."""
    envelope = run.certificate
    certificate = envelope.certificate
    issues = []
    if canonical_sha(certificate) != envelope.certificate_sha256:
        issues.append("Certificate digest mismatch.")
    if canonical_sha(run.context) != certificate.context_sha256:
        issues.append("Certificate project context mismatch.")
    if certificate.world_id is not None and (
        certificate.world_id != run.world.world_id or certificate.world_version != run.world.version
    ):
        issues.append("Certificate fused world mismatch.")
    source_by_id: dict[str, EvidenceReference] = {}
    for source in (*resolve_context(run.context).citations, *run.world.evidence):
        if source_by_id.setdefault(source.evidence_id, source) != source:
            issues.append(f"Conflicting project or world evidence: {source.evidence_id}")
    for citation in certificate.citations:
        if citation.sha256 is None or source_by_id.get(citation.evidence_id) != citation:
            issues.append(f"Unsupported or unhashed certificate citation: {citation.evidence_id}")
    if run.proof is not None:
        receipt = certificate.independent_verification
        schedule = receipt.schedule if receipt else run.context.schedule
        if (
            run.proof.world_sha256 != canonical_sha(run.world)
            or run.proof.snapshot_sha256 != run.snapshot.digest
            or run.proof.certificate_sha256 != envelope.certificate_sha256
            or run.proof.schedule_sha256 != canonical_sha(schedule)
        ):
            issues.append("Proof envelope does not bind the stored investigation inputs.")
    return (*issues, *audit_numbers(run.context, certificate))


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
        inputs: InvestigationInputs | None = None,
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
        run = run.model_copy(update={"proof": build_proof(run, inputs or InvestigationInputs())})
        issues = audit_investigation(run)
        if issues:
            raise ValueError(" ".join(issues))
        digest = canonical_sha(run)
        with closing(self.history._connect()) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO investigations VALUES (?,?)", (digest, run.model_dump_json())
            )
        return digest, run

    def read(self, digest: str) -> Investigation:
        with closing(self.history._connect()) as db:
            return self.read_in_transaction(db, digest)

    @staticmethod
    def read_in_transaction(db: sqlite3.Connection, digest: str) -> Investigation:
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
