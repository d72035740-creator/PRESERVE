"""Replay the exact certified candidate on both corrected baseline sensor projections."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from preserve.industrial.observations import sha
from preserve.project.certificate import SealedCertificate
from preserve.project.context import canonical_sha


async def verify(report: Path, trace: Path, output: Path) -> None:
    evidence = json.loads(report.read_bytes())
    episode = next(e for e in evidence["episodes"] if e["separate_protocol_verification"])
    sealed = SealedCertificate.model_validate_json(json.dumps(episode["after"]))
    cert = sealed.certificate
    if canonical_sha(cert) != sealed.certificate_sha256 or cert.independent_verification is None:
        raise ValueError("exact candidate certificate is unavailable")
    plan = cert.independent_verification.schedule
    worlds = []
    ops = None
    for line in trace.read_text().splitlines():
        event = json.loads(line)
        if event["tool"] == "ingest_project_context":
            ops = event["response"]["operations"]
        if event["tool"] == "ingest_site_observation":
            config_arg = event["arguments"].get("fusion_config_json")
            if config_arg and json.loads(config_arg)["world_id"] == "native-scene_01_baseline":
                worlds.append(event["response"]["world"])
    if len(worlds) != 2 or ops is None:
        raise ValueError("expected both independently fused native baseline worlds")
    results = {}
    transport = StdioTransport(
        sys.executable,
        ["-m", "preserve.mcp"],
        cwd=str(output.parent),
        log_file=output.parent / "native-candidate-mcp.log",
    )
    async with Client(transport, timeout=60, init_timeout=20) as client:
        for mode, world in zip(("strict_slab", "conditional_flat_projection"), worlds, strict=True):
            arguments = {
                "initial_world_json": json.dumps(world),
                "candidate_schedule_json": plan.model_dump_json(),
                "operations_json": json.dumps(ops),
            }
            response = await client.call_tool("verify_schedule", arguments)
            if response.is_error:
                raise RuntimeError(f"native candidate protocol error: {response.content}")
            results[mode] = {
                "tool": "verify_schedule",
                "arguments": arguments,
                "response": response.structured_content,
            }
    output.write_text(
        json.dumps(
            {
                "source_protocol_sha256": sha(trace.read_bytes()),
                "certificate_sha256": sealed.certificate_sha256,
                "results": results,
                "scope": "Conditional flat projection leaves the pad transition unverified.",
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    asyncio.run(verify(args.report, args.trace, args.output))


if __name__ == "__main__":
    main()
