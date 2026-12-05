"""Entry point for running the unified PRESERVE MCP server (`python -m preserve.mcp`)."""

from .server import mcp


def main() -> None:
    """Run the unified PRESERVE FastMCP server."""
    mcp.run()


if __name__ == "__main__":
    main()
