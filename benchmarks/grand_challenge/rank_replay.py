"""Compare viewpoint ranking on the exact same protocol request."""

import argparse
import asyncio
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter

from fastmcp import Client
from fastmcp.client.transports import StdioTransport


async def run(executable: Path, arguments: dict, repeats: int) -> dict:
    timing, outputs = [], []
    async with Client(
        StdioTransport(str(executable), ["-m", "preserve.mcp"], keep_alive=False), timeout=45
    ) as client:
        for _ in range(repeats):
            start = perf_counter()
            response = await client.call_tool("rank_next_best_views", arguments)
            timing.append(perf_counter() - start)
            assert not response.is_error and response.structured_content is not None
            candidates = response.structured_content["candidates"]
            outputs.append(candidates[0] if candidates else None)
    return {"wall_s": timing, "median_s": statistics.median(timing), "top_ranked": outputs}


async def compare(args: argparse.Namespace) -> dict:
    trace = json.loads(args.trace.read_bytes())
    event = next(
        event
        for event in trace["trace"]
        if event.get("tool") == "rank_next_best_views" and event["event"] == "completed"
    )
    return {
        "repeats": args.repeats,
        "protocol": "FastMCP stdio, sequential calls on the same physical-route request",
        "before": await run(args.base_python, event["arguments"], args.repeats),
        "after": await run(Path(sys.executable), event["arguments"], args.repeats),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--base-python", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", default=3, type=int)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    result = asyncio.run(compare(args))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
