"""Opt-in local MCP server for evidence-bound project investigations."""

import argparse
from contextlib import closing
from datetime import datetime
from pathlib import Path

from fastmcp import FastMCP

from preserve.project.context import ProjectContext
from preserve.schemas import SpatialObservation
from preserve.schemas.base import Contract
from preserve.transport.mcp import build_server as build_transport_server

from .history import Action, EvidenceHistory, Revision, Snapshot
from .proof import InvestigationInputs
from .questions import Answer, answer
from .review import (
    Credential,
    ProjectAuthority,
    Proposal,
    ProposalReview,
    ReviewEvent,
    Transition,
)
from .workflow import Investigation, Investigations


class InvestigationReceipt(Contract):
    digest: str
    investigation: Investigation


def build_server(database: Path, credentials: tuple[Credential, ...] = ()) -> FastMCP:
    history = EvidenceHistory(database)
    investigations = Investigations(history)
    review = ProposalReview(investigations, credentials) if credentials else None
    server = build_transport_server()

    @server.tool
    def record_physical_revision(
        logical_id: str,
        action: Action,
        valid_from: datetime,
        observation_json: str | None = None,
        valid_until: datetime | None = None,
        supersedes: str | None = None,
    ) -> Revision:
        """Record site evidence using the server's transaction clock."""
        observation = (
            SpatialObservation.model_validate_json(observation_json)
            if observation_json is not None
            else None
        )
        return history.append(
            logical_id,
            action=action,
            valid_from=valid_from,
            observation=observation,
            valid_until=valid_until,
            supersedes=supersedes,
        )

    @server.tool
    def inspect_evidence_snapshot(valid_at: datetime, known_at: datetime) -> Snapshot:
        """Retrieve evidence at a valid time and an independent knowledge cutoff."""
        return history.snapshot(valid_at=valid_at, known_at=known_at)

    @server.tool
    def run_evidence_investigation(
        context_json: str, valid_at: datetime, known_at: datetime
    ) -> InvestigationReceipt:
        """Run conservative fusion and the existing advisory decision pipeline."""
        digest, investigation = investigations.run(
            ProjectContext.model_validate_json(context_json), valid_at=valid_at, known_at=known_at
        )
        return InvestigationReceipt(digest=digest, investigation=investigation)

    @server.tool
    def check_investigation_staleness(digest: str, context_json: str, known_at: datetime) -> bool:
        """Check whether the evidence or project records have changed."""
        return investigations.stale(
            digest, context=ProjectContext.model_validate_json(context_json), known_at=known_at
        )

    @server.tool
    def ask_evidence_investigation(digest: str, question: str) -> Answer:
        """Read a supported engineering answer from an immutable investigation."""
        if not 0 < len(question) <= 1000:
            raise ValueError("question length must be between 1 and 1000 characters")
        return answer(investigations.read(digest), question)

    @server.tool
    def configure_project_authority(
        admin_token: str,
        context_json: str,
        effective_at: datetime,
        inputs_json: str = "{}",
    ) -> str:
        """Configure the single-project authority (administrator role required)."""
        if review is None:
            raise PermissionError("proposal review credentials are not configured")
        authority = ProjectAuthority(
            context=ProjectContext.model_validate_json(context_json),
            effective_at=effective_at,
            inputs=InvestigationInputs.model_validate_json(inputs_json),
        )
        return review.configure(admin_token, authority)

    @server.tool
    def create_review_proposal(author_token: str, investigation_sha256: str) -> Proposal:
        """Create a draft proposal bound to a fresh investigation (author role required)."""
        if review is None:
            raise PermissionError("proposal review credentials are not configured")
        return review.create(author_token, investigation_sha256)

    @server.tool
    def transition_review_proposal(
        actor_token: str, proposal_id: str, target: Transition
    ) -> ReviewEvent:
        """Execute an authorized proposal review transition in SQLite."""
        if review is None:
            raise PermissionError("proposal review credentials are not configured")
        return review.transition(actor_token, proposal_id, target)

    @server.tool
    def get_review_history(proposal_id: str) -> list[ReviewEvent]:
        """Read recorded SQLite review events for a proposal."""
        with closing(history._connect()) as db:
            rows = db.execute(
                "SELECT proposal_id, sequence, actor, recorded_at, state "
                "FROM review_events WHERE proposal_id=? ORDER BY sequence ASC",
                (proposal_id,),
            ).fetchall()
        return [
            ReviewEvent(
                proposal_id=r[0],
                sequence=r[1],
                actor=r[2],
                recorded_at=datetime.fromisoformat(r[3]),
                state=r[4],
            )
            for r in rows
        ]

    return server


def main() -> None:
    import json
    import os
    from typing import Literal

    import uvicorn

    from preserve.mcp.http_auth import build_http_app

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--credentials-json", type=Path, default=None)
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--require-auth", action="store_true")
    args = parser.parse_args()

    creds: tuple[Credential, ...] = ()
    if args.credentials_json is not None:
        raw = json.loads(args.credentials_json.read_text(encoding="utf-8"))
        creds = tuple(Credential.model_validate(item) for item in raw)

    server = build_server(args.database, credentials=creds)
    transport: Literal["stdio", "streamable-http", "sse"] = args.transport
    if transport == "stdio":
        server.run(transport="stdio")
    else:
        token = os.getenv("PRESERVE_MCP_TOKEN")
        if args.require_auth and not token:
            raise SystemExit("PRESERVE_MCP_TOKEN is required when --require-auth is set")
        uvicorn.run(
            build_http_app(server, transport=transport, token=token), host=args.host, port=args.port
        )


if __name__ == "__main__":
    main()
