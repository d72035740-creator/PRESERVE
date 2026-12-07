"""Exercise the P1 MCP profile and pending approval boundary with synthetic P0 evidence."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from jsonschema import Draft202012Validator

from preserve.project.certificate import SealedCertificate
from preserve.project.context import canonical_sha


def requests(trace: Path):
    """Extract a calibrated native trajectory and a separate sealed advisory request."""
    world = None
    native = None
    advisory = None
    with trace.open() as source:
        for line in source:
            entry = json.loads(line)
            args = entry["arguments"]
            if entry["tool"] == "ingest_site_observation":
                world = entry["response"]["world"]
            if native is None and entry["tool"] == "check_equipment_reachability":
                result = entry["response"]["result"]
                if (
                    world
                    and world["world_id"].startswith("native-scene_07")
                    and result["verdict"] == "FEASIBLE_UNDER_MODEL"
                ):
                    native = {
                        "query_json": args["query_json"],
                        "trajectory_json": json.dumps(result["trajectory"]),
                    }
            if (
                entry["tool"] == "certify_project_decision"
                and entry["response"]["certificate"]["approval"] == "pending"
            ):
                advisory = args
            if native and advisory:
                return native, advisory
    raise ValueError("P0 trace must contain the conditional repair path and pending certificate")


async def check(trace: Path, output: Path) -> None:
    native, advisory = requests(trace)
    transport = StdioTransport(
        sys.executable, ["-m", "preserve.transport.mcp"], log_file=output.with_suffix(".log")
    )
    async with Client(transport, timeout=120, init_timeout=20) as client:
        tools = {tool.name: tool.model_dump(mode="json") for tool in await client.list_tools()}

        async def call(name, args):
            Draft202012Validator(tools[name]["inputSchema"]).validate(args)
            result = await client.call_tool(name, args)
            response = result.structured_content
            Draft202012Validator(tools[name]["outputSchema"]).validate(response)
            if result.is_error:
                raise RuntimeError(f"MCP request failed: {name}")
            return response

        physical = await call("verify_physical_transport", native)
        sealed = await call("certify_project_decision", advisory)
    certificate = SealedCertificate.model_validate_json(json.dumps(sealed))
    if certificate.certificate_sha256 != canonical_sha(certificate.certificate):
        raise RuntimeError("decision certificate integrity failed")
    if physical["verdict"] != "UNRESOLVED" or physical["planar_clearance_m"] is None:
        raise RuntimeError("native pad path must retain its separate unresolved vertical status")
    if not any(e["sha256"] for e in physical["evidence"]):
        raise RuntimeError("missing physical evidence provenance")
    if certificate.certificate.approval != "pending":
        raise RuntimeError("advisory replay crossed the human approval boundary")
    if "apply_schedule" in tools or "approve_schedule" in tools:
        raise RuntimeError("unexpected schedule mutation exposed")
    output.write_text(
        json.dumps(
            {
                "transport": "local FastMCP stdio",
                "live_amber": "No authorized Amber workspace or credentials supplied.",
                "tools": tools,
                "physical_pad_recheck": physical,
                "survey_schedule_certificate": sealed,
                "approval_boundary": "Pending human approval. No schedule write requested.",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p0-trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(check(args.p0_trace, args.output))


if __name__ == "__main__":
    main()
