"""Opt-in local MCP server for evidence-bound project investigations."""

import argparse
from datetime import datetime
from pathlib import Path

from fastmcp import FastMCP

from preserve.project.context import ProjectContext
from preserve.schemas import SpatialObservation
from preserve.schemas.base import Contract
from preserve.transport.mcp import build_server as build_transport_server

from .history import Action, EvidenceHistory, Revision, Snapshot
from .questions import Answer, answer
from .workflow import Investigation, Investigations


class InvestigationReceipt(Contract):
    digest: str
    investigation: Investigation


def build_server(database: Path) -> FastMCP:
    history = EvidenceHistory(database)
    investigations = Investigations(history)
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

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    args = parser.parse_args()
    build_server(args.database).run(transport="stdio")


if __name__ == "__main__":
    main()
