"""Read-only contextual intelligence MCP server. Run python -m preserve.ai.mcp."""

import asyncio
import os
from pathlib import Path
from threading import Event

from fastmcp import FastMCP

from .contracts import Report, Request
from .providers import CompatibleProvider
from .service import ContextualService

mcp = FastMCP("PRESERVE contextual intelligence")


@mcp.tool
async def evaluate_construction(request_json: str, timeout_s: float = 60.0) -> Report:
    """Evaluate supplied construction evidence and return a decision report for human review."""
    if len(request_json) > 50_000_000:
        raise ValueError("request exceeds 50 MB")
    request = Request.model_validate_json(request_json)
    service = ContextualService(
        Path(os.getenv("PRESERVE_TRACE_DIR", "contextual-traces")),
        provider=CompatibleProvider.from_env(),
    )
    cancelled = Event()
    try:
        return await asyncio.to_thread(
            service.evaluate,
            request,
            timeout_s=timeout_s,
            cancelled=cancelled.is_set,
        )
    except asyncio.CancelledError:
        cancelled.set()
        raise


if __name__ == "__main__":
    mcp.run()
