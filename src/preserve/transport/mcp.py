"""Opt-in MCP profile exposing the existing tools plus physical transport verification."""

import argparse

from fastmcp import FastMCP

from preserve.interfaces import MotionQuery
from preserve.mcp.server import mcp as planar_server
from preserve.schemas import Trajectory

from .support import SupportSurvey, TransportSpec
from .verify import TransportReport, verify_transport


def verify_physical_transport(
    query_json: str,
    trajectory_json: str,
    support_json: str | None = None,
    transport_spec_json: str | None = None,
) -> TransportReport:
    """Verify an exact trajectory against bounded surface, step, grade and headroom evidence."""
    arguments = [query_json, trajectory_json, support_json or "", transport_spec_json or ""]
    if sum(map(len, arguments)) > 8_000_000:
        raise ValueError("physical verification input exceeds the 8 MB limit")
    return verify_transport(
        MotionQuery.model_validate_json(query_json),
        Trajectory.model_validate_json(trajectory_json),
        SupportSurvey.model_validate_json(support_json) if support_json else None,
        TransportSpec.model_validate_json(transport_spec_json) if transport_spec_json else None,
    )


def build_server() -> FastMCP:
    server = FastMCP("PRESERVE physical intelligence")
    server.mount(planar_server)
    server.tool(verify_physical_transport)
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()
    if args.transport == "stdio":
        build_server().run(transport="stdio")
    else:
        build_server().run(transport="streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
