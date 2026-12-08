"""Tests for authenticated Streamable HTTP MCP wrapper and /healthz route."""

from __future__ import annotations

from starlette.testclient import TestClient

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
