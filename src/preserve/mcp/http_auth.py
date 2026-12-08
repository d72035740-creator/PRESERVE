"""Authenticated Streamable HTTP / SSE wrapper and /healthz route for PRESERVE MCP."""

from __future__ import annotations

import hmac
import os
from typing import Any, Literal

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send


def register_health_route(mcp_server: Any) -> None:
    """Register `/healthz` on the FastMCP server if not already registered."""

    async def healthz(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "preserve-mcp"})

    mcp_server.custom_route("/healthz", methods=["GET"])(healthz)


class BearerAuthMiddleware:
    """Pure-ASGI Bearer token middleware for Streamable HTTP MCP endpoints."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self._token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") == "/healthz":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        auth = headers.get(b"authorization", b"").decode("latin-1")
        prefix = "Bearer "
        if not auth.startswith(prefix) or not hmac.compare_digest(auth[len(prefix) :], self._token):
            resp = JSONResponse({"error": "unauthorized"}, status_code=401)
            await resp(scope, receive, send)
            return

        await self.app(scope, receive, send)


def build_http_app(
    mcp_server: Any,
    *,
    transport: Literal["streamable-http", "sse"] = "streamable-http",
    token: str | None = None,
) -> ASGIApp:
    """Build the FastMCP ASGI app with `/healthz` and optional Bearer auth."""
    register_health_route(mcp_server)
    app: ASGIApp = mcp_server.http_app(transport=transport)
    resolved_token = token if token is not None else os.getenv("PRESERVE_MCP_TOKEN")
    if resolved_token:
        app = BearerAuthMiddleware(app, resolved_token)
    return app
