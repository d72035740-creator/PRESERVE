"""Record a real FastMCP CLI subprocess session and its structured tool exchanges."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from jsonschema import Draft202012Validator

from examples.competition_demo import ASSETS, EPOCH, capture
from examples.two_corridor_integration import MODEL_ID, fixture
from preserve.interfaces import MotionQuery
from preserve.synthetic.loader import load_scene
from preserve.world_model.fusion import FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene


async def run(output: Path) -> None:
    initial, schedule, operation = fixture()
    observations_scene = load_scene(ASSETS / "baseline_accessible")
    fusion = FusionConfig(
        world_id="protocol-observation",
        floor_plane_id="rendered-floor",
        grid=GridSpec.from_grid(initial.occupancy),
        scene=StaticScene(
            scene_version="protocol-scene",
            valid_from=EPOCH,
            valid_until=EPOCH.replace(minute=1),
        ),
    )
    observation = capture(observations_scene, fusion, assisted=True, sequence=0)
    trace = []
    operations = json.dumps([operation.model_dump(mode="json")])
    world_json = initial.model_dump_json()
    schedule_json = schedule.model_dump_json()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        transport = StdioTransport(
            command=sys.executable,
            args=["-m", "preserve.mcp"],
            env={"PRESERVE_TRACE_DIR": directory},
            log_file=output.with_suffix(".server.log"),
        )
        async with Client(transport, timeout=90) as client:
            tools = await client.list_tools()
            schemas = {tool.name: tool.model_dump(mode="json") for tool in tools}

            async def call(tool_name: str, **arguments: str | int) -> dict:
                schema = schemas[tool_name]
                Draft202012Validator(schema["inputSchema"]).validate(arguments)
                started = perf_counter()
                result = await client.call_tool(tool_name, arguments)
                response = result.structured_content
                if result.is_error or not isinstance(response, dict):
                    raise RuntimeError(f"tool {tool_name} did not provide structured success")
                if schema.get("outputSchema") is not None:
                    Draft202012Validator(schema["outputSchema"]).validate(response)
                if "confidence_score" in response:
                    assert 0.0 <= response["confidence_score"] <= 1.0
                    assert response["confidence_calibrated"] is False
                    assert response["real_world_confidence"] is None
                    assert response["human_review_required"] is True
                trace.append(
                    {
                        "tool": tool_name,
                        "arguments": arguments,
                        "response": response,
                        "client_wall_s": perf_counter() - started,
                    }
                )
                return response

            pid = "competition-demo"
            await call("create_project", project_id=pid, name="Competition demo")
            ingested = await call(
                "ingest_site_observation",
                observation_json=observation.model_dump_json(),
                fusion_config_json=fusion.model_dump_json(),
            )
            observed_query = MotionQuery.model_validate_json(
                json.dumps(
                    {
                        "world": ingested["world"],
                        "operation": operation.model_dump(mode="json"),
                        "model_id": MODEL_ID,
                    }
                )
            )
            await call("check_equipment_reachability", query_json=observed_query.model_dump_json())
            reference_query = MotionQuery(world=initial, operation=operation, model_id=MODEL_ID)
            await call("check_equipment_reachability", query_json=reference_query.model_dump_json())
            await call(
                "simulate_future_schedule",
                initial_world_json=world_json,
                schedule_json=schedule_json,
                operations_json=operations,
            )
            debt = await call(
                "discover_access_debt",
                initial_world_json=world_json,
                schedule_json=schedule_json,
                operations_json=operations,
                max_order=2,
            )
            debt_json = json.dumps(debt["assessment"])
            await call("explain_blocking_sets", access_debt_json=debt_json)
            repair = await call(
                "repair_schedule",
                initial_world_json=world_json,
                baseline_schedule_json=schedule_json,
                operations_json=operations,
                access_debt_json=debt_json,
            )
            candidate = json.dumps(repair["outcome"]["plan"]["candidate"])
            verified = await call(
                "verify_schedule",
                initial_world_json=world_json,
                candidate_schedule_json=candidate,
                operations_json=operations,
            )
            if not verified["all_feasible"] or repair["approval"] != "pending":
                raise RuntimeError("expected an independently verified advisory repair")
            await call(
                "generate_decision_report",
                project_id=pid,
                artifact_id="engineering-report",
                repair_outcome_json=json.dumps(repair["outcome"]),
                access_debt_json=debt_json,
            )
            retrieved = await call("get_artifact", project_id=pid, artifact_id="engineering-report")
            if json.loads(retrieved["content_json"])["approval"] != "pending":
                raise RuntimeError("artifact must preserve the pending approval gate")
    output.write_text(
        json.dumps(
            {
                "transport": "FastMCP stdio subprocess",
                "scope": "Local stdio validation with separate reference geometry for repair.",
                "schemas": schemas,
                "calls": trace,
                "client_wall_s_total": sum(call["client_wall_s"] for call in trace),
                "paid_api_cost_usd": 0.0,
                "local_compute_cost_usd": None,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Recorded {len(schemas)} tool schemas and {len(trace)} successful calls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(run(parser.parse_args().output))
