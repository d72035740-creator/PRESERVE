"""Project-scoped proposal review. No external schedule writes."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from hmac import compare_digest
from typing import Literal

from pydantic import AwareDatetime

from preserve.project.context import Digest, ProjectContext, canonical_sha
from preserve.schemas.base import Contract, Identifier

from .audit import replay_paths
from .evidence import EvidenceBytes
from .proof import InvestigationInputs, build_proof
from .workflow import Investigation, Investigations, audit_investigation

Role = Literal["administrator", "author", "reviewer"]
State = Literal["draft", "pending_review", "approved", "rejected", "revision_requested", "stale"]
Transition = Literal["pending_review", "approved", "rejected", "revision_requested"]
_ALLOWED = {
    "draft": {"pending_review"},
    "pending_review": {"approved", "rejected", "revision_requested"},
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS authoritative_project (
    slot INTEGER PRIMARY KEY CHECK(slot=1), digest TEXT NOT NULL, body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS review_proposals (
    proposal_id TEXT PRIMARY KEY, investigation TEXT NOT NULL, project_digest TEXT NOT NULL,
    author TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS review_events (
    proposal_id TEXT NOT NULL, sequence INTEGER NOT NULL, actor TEXT NOT NULL,
    recorded_at TEXT NOT NULL, state TEXT NOT NULL, PRIMARY KEY (proposal_id, sequence)
);
"""


class Credential(Contract):
    actor: Identifier
    role: Role
    token_sha256: Digest


class ProjectAuthority(Contract):
    context: ProjectContext
    effective_at: AwareDatetime
    inputs: InvestigationInputs


class Proposal(Contract):
    proposal_id: Digest
    investigation_sha256: Digest
    project_sha256: Digest
    author: Identifier
    created_at: AwareDatetime


class ReviewEvent(Contract):
    proposal_id: Digest
    sequence: int
    actor: Identifier
    recorded_at: AwareDatetime
    state: State


class ProposalReview:
    def __init__(self, investigations: Investigations, credentials: tuple[Credential, ...]) -> None:
        if len({c.token_sha256 for c in credentials}) != len(credentials):
            raise ValueError("review credentials must have unique token hashes")
        self.investigations, self.credentials = investigations, credentials
        self.evidence = EvidenceBytes(investigations.history)
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return self.investigations.history._connect()

    def _authenticate(self, token: str, role: Role) -> str:
        if not 32 <= len(token) <= 256:
            raise PermissionError("invalid review credential or role")
        digest = sha256(token.encode()).hexdigest()
        for credential in self.credentials:
            if compare_digest(digest, credential.token_sha256) and credential.role == role:
                return credential.actor
        raise PermissionError("invalid review credential or role")

    @staticmethod
    def _authority(db: sqlite3.Connection) -> tuple[str, ProjectAuthority]:
        row = db.execute("SELECT digest, body FROM authoritative_project WHERE slot=1").fetchone()
        if row is None:
            raise ValueError("authoritative project is not configured")
        authority = ProjectAuthority.model_validate_json(row[1])
        if canonical_sha(authority) != row[0]:
            raise ValueError("authoritative project digest mismatch")
        return row[0], authority

    def configure(self, token: str, authority: ProjectAuthority) -> str:
        self._authenticate(token, "administrator")
        digest = canonical_sha(authority)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM authoritative_project WHERE slot=1").fetchone():
                _, original = self._authority(db)
                if original.context.project_id != authority.context.project_id:
                    raise ValueError("database already belongs to another project")
            db.execute(
                "INSERT INTO authoritative_project VALUES (1,?,?) "
                "ON CONFLICT(slot) DO UPDATE SET digest=excluded.digest, body=excluded.body",
                (digest, authority.model_dump_json()),
            )
        return digest

    @staticmethod
    def _proposal(db: sqlite3.Connection, proposal_id: str) -> Proposal:
        row = db.execute(
            "SELECT * FROM review_proposals WHERE proposal_id=?", (proposal_id,)
        ).fetchone()
        if row is None:
            raise KeyError(proposal_id)
        return Proposal(
            proposal_id=row[0],
            investigation_sha256=row[1],
            project_sha256=row[2],
            author=row[3],
            created_at=datetime.fromisoformat(row[4]),
        )

    def _fresh(
        self, db: sqlite3.Connection, run: Investigation, authority: ProjectAuthority
    ) -> bool:
        snapshot = self.investigations.history.snapshot_in_transaction(
            db, valid_at=authority.effective_at
        )
        return (
            snapshot.valid_at == run.snapshot.valid_at
            and snapshot.dependencies == run.snapshot.dependencies
            and canonical_sha(run.context) == canonical_sha(authority.context)
            and run.proof is not None
            and canonical_sha(run.proof.inputs) == canonical_sha(authority.inputs)
        )

    def create(self, token: str, investigation_sha256: str) -> Proposal:
        actor = self._authenticate(token, "author")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            project_sha, authority = self._authority(db)
            run = self.investigations.read_in_transaction(db, investigation_sha256)
            if not self._fresh(db, run, authority) or audit_investigation(run):
                raise ValueError("investigation is stale or invalid")
            if run.certificate.certificate.approval != "pending":
                raise ValueError("investigation contains no schedule repair proposal")
            # Stable per evidence/project pair. Duplicate drafts cannot bypass terminal review.
            proposal_id = sha256(f"{project_sha}:{investigation_sha256}".encode()).hexdigest()
            now = datetime.now(UTC)
            db.execute(
                "INSERT INTO review_proposals VALUES (?,?,?,?,?)",
                (proposal_id, investigation_sha256, project_sha, actor, now.isoformat()),
            )
            self._record(db, proposal_id, 1, actor, "draft")
            return self._proposal(db, proposal_id)

    @staticmethod
    def _record(
        db: sqlite3.Connection, proposal_id: str, seq: int, actor: str, state: State
    ) -> ReviewEvent:
        event = ReviewEvent(
            proposal_id=proposal_id,
            sequence=seq,
            actor=actor,
            state=state,
            recorded_at=datetime.now(UTC),
        )
        db.execute(
            "INSERT INTO review_events VALUES (?,?,?,?,?)",
            (proposal_id, seq, actor, event.recorded_at.isoformat(), state),
        )
        return event

    def transition(self, token: str, proposal_id: str, target: Transition) -> ReviewEvent:
        actor = self._authenticate(token, "author" if target == "pending_review" else "reviewer")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            proposal = self._proposal(db, proposal_id)
            seq, state = db.execute(
                "SELECT sequence, state FROM review_events WHERE proposal_id=? "
                "ORDER BY sequence DESC LIMIT 1",
                (proposal_id,),
            ).fetchone()
            if (target == "pending_review") != (actor == proposal.author):
                raise PermissionError("submission belongs to the author; review is independent")
            if target not in _ALLOWED.get(state, set()):
                raise ValueError("invalid or duplicate review transition")
            project_sha, authority = self._authority(db)
            run = self.investigations.read_in_transaction(db, proposal.investigation_sha256)
            if proposal.project_sha256 != project_sha or not self._fresh(db, run, authority):
                return self._record(db, proposal_id, seq + 1, actor, "stale")
            if audit_investigation(run):
                raise ValueError("investigation integrity audit failed")
            if target == "approved" and (
                run.proof is None
                or not run.proof.operations
                or any(
                    row.physical is None
                    or row.physical.verdict != "FEASIBLE_UNDER_MODEL"
                    or row.unresolved_obligations
                    for row in run.proof.operations
                )
            ):
                raise ValueError("transport must be independently verified before approval")
            if target == "approved" and run.proof is not None:
                certificate = run.certificate.certificate
                if any(
                    r.status == "digest_mismatch"
                    for r in self.evidence.check(db, certificate.citations)
                ):
                    raise ValueError("stored evidence bytes failed verification")
                if replay_paths(run.context, run.world, certificate):
                    raise ValueError("independent swept-path verification failed on replay")
                # Recompute transport without running acquisition ranking inside the write lock.
                replayed = build_proof(run, run.proof.inputs.model_copy(update={"offers": ()}))
                if replayed.operations != run.proof.operations:
                    raise ValueError("independent physical verification differs on replay")
            return self._record(db, proposal_id, seq + 1, actor, target)
