"""Entry point for running the unified PRESERVE MCP server (`python -m preserve.mcp`)."""

import argparse
from typing import Literal

from .server import mcp


def main() -> None:
    """Run the unified PRESERVE FastMCP server over stdio or HTTP/SSE transport."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP transport profile (default: stdio).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for HTTP/SSE transports.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port for HTTP/SSE transports.")
    args = parser.parse_args()
    transport: Literal["stdio", "streamable-http", "sse"] = args.transport
    if transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
