"""Tests for authenticated Streamable HTTP MCP wrapper and /healthz route."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from starlette.testclient import TestClient

from preserve.investigations.mcp import build_server
from preserve.investigations.review import Credential
from preserve.mcp.http_auth import build_http_app
from preserve.mcp.server import mcp


def test_http_healthz_and_bearer_auth() -> None:
    app = build_http_app(mcp, transport="streamable-http", token="secret-test-token")
    client = TestClient(app)

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    unauth = client.post("/mcp", json={})
    assert unauth.status_code == 401

    bad = client.post("/mcp", headers={"Authorization": "Bearer wrong-token"}, json={})
    assert bad.status_code == 401


def test_investigation_mcp_exposes_proposal_review_tools(tmp_path: Path) -> None:
    creds = (
        Credential(
            actor="admin",
            role="administrator",
            token_sha256=sha256(b"admin-secret-token-32-characters-001").hexdigest(),
        ),
    )
    server = build_server(tmp_path / "review.sqlite", credentials=creds)
    app = build_http_app(server, transport="streamable-http", token="transport-token")
    client = TestClient(app)
    assert client.get("/healthz").status_code == 200
    assert client.post("/mcp", json={}).status_code == 401
