"""Entry point for running the unified PRESERVE MCP server (`python -m preserve.mcp`)."""

import argparse
import os
from typing import Literal

import uvicorn

from .http_auth import build_http_app
from .server import mcp


def main() -> None:
    """Run the unified PRESERVE FastMCP server over stdio or authenticated HTTP/SSE."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP transport profile (default: stdio).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for HTTP/SSE transports.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port for HTTP/SSE transports.")
    parser.add_argument(
        "--require-auth",
        action="store_true",
        help="Fail fast if PRESERVE_MCP_TOKEN is unset for HTTP/SSE transports.",
    )
    args = parser.parse_args()
    transport: Literal["stdio", "streamable-http", "sse"] = args.transport
    if transport == "stdio":
        mcp.run(transport="stdio")
    else:
        token = os.getenv("PRESERVE_MCP_TOKEN")
        if args.require_auth and not token:
            raise SystemExit("PRESERVE_MCP_TOKEN is required when --require-auth is set")
        app = build_http_app(mcp, transport=transport, token=token)
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
