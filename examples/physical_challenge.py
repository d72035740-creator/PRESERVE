"""Run the physical replay agent and persist its actual FastMCP stdio exchanges."""

import argparse
import asyncio
import json
import sys
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from jsonschema import Draft202012Validator

from benchmarks.grand_challenge.stereo import EPOCH
from examples.two_corridor_integration import rectangle
from preserve.ai.checkpoint_agent import AgentDecision, AgentJob, AgentJournal, ContextualAgent
from preserve.mcp.physical import PhysicalInput
from preserve.optimization import Settings
from preserve.schemas import (
    ConstructionActivity,
    EquipmentOperation,
    EquipmentSpec,
    GeometryEffect,
    GeometryTransformation,
    MetricPoint,
    PoseSE2,
    Schedule,
    ScheduledActivity,
)
from preserve.world_model.fusion import FusionConfig
from preserve.world_model.scene import StaticScene


def job_for_capture(capture: PhysicalInput, run_id: str, *, fixed: bool = False) -> AgentJob:
    cfg = capture.config
    grid = cfg.grid
    is_table = grid.frame_id.startswith("Playtable")
    y = grid.origin.y_m + 0.5 * grid.resolution_m
    start = -0.625 if is_table else -0.575
    goal = -0.275 if is_table else -0.125
    midpoint = (start + goal) / 2
    wall = ConstructionActivity(
        activity_id="barrier",
        name="Install proposed temporary barrier",
        duration_s=2,
        latest_finish_s=10,
        reschedule_penalty_per_s=1,
        completion_effects=(
            GeometryTransformation(
                effect=GeometryEffect.ADD,
                frame_id=grid.frame_id,
                obstacle_id="future-barrier",
                footprint=rectangle(
                    midpoint - 0.02,
                    grid.origin.y_m - 0.01,
                    midpoint + 0.02,
                    grid.origin.y_m + grid.height_cells * grid.resolution_m + 0.01,
                ),
            ),
        ),
    )
    delivery = ConstructionActivity(
        activity_id="delivery",
        name="Move a scale test payload",
        duration_s=2,
        earliest_start_s=3,
        latest_finish_s=5,
    )
    operation = EquipmentOperation(
        operation_id="scale-payload-move",
        activity_id="delivery",
        equipment=EquipmentSpec(
            equipment_id="scale-test-payload",
            footprint=rectangle(-0.011, -0.011, 0.011, 0.011),
            height_m=0.06,
        ),
        frame_id=grid.frame_id,
        start=PoseSE2(position=MetricPoint(x_m=start, y_m=y), yaw_rad=0),
        goal=PoseSE2(position=MetricPoint(x_m=goal, y_m=y), yaw_rad=0),
    )
    return AgentJob(
        run_id=run_id,
        fusion=FusionConfig(
            world_id=f"{run_id}-observed",
            floor_plane_id=cfg.floor_plane_id,
            grid=grid,
            scene=StaticScene(
                scene_version=cfg.scene_version,
                valid_from=EPOCH,
                valid_until=EPOCH + timedelta(seconds=5),
            ),
        ),
        schedule=Schedule(
            schedule_id="synthetic-barrier-and-delivery",
            activities=(
                ScheduledActivity(activity=wall, start_s=0),
                ScheduledActivity(activity=delivery, start_s=3),
            ),
        ),
        operations=(operation,),
        settings=Settings(
            horizon_s=10, fixed_activity_ids=("barrier", "delivery") if fixed else ("delivery",)
        ),
        max_observations=2,
    )


async def run(
    job: AgentJob,
    capture: PhysicalInput | None,
    root: Path,
    checkpoint: Path,
    database: Path,
    trace: Path,
    *,
    on_response: Callable[[str, dict[str, Any]], None] | None = None,
) -> AgentDecision:
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "preserve.mcp"],
        env={
            "PRESERVE_PHYSICAL_INPUT_ROOT": str(root.resolve()),
            "PRESERVE_DEPTH_ONNX": str(checkpoint.resolve()),
        },
        keep_alive=False,
        log_file=trace.with_suffix(".server.log"),
    )
    journal = AgentJournal(database)
    async with Client(transport, timeout=90) as client:
        schemas = {tool.name: tool.model_dump(mode="json") for tool in await client.list_tools()}

        async def call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            schema = schemas[name]
            Draft202012Validator(schema["inputSchema"]).validate(arguments)
            result = await client.call_tool(name, arguments)
            response = result.structured_content
            if result.is_error or not isinstance(response, dict):
                raise RuntimeError(f"{name} did not return structured success")
            if schema.get("outputSchema") is not None:
                Draft202012Validator(schema["outputSchema"]).validate(response)
            if on_response is not None:
                on_response(name, response)
            return response

        decision = await ContextualAgent(journal, call).advance(job, capture=capture)
    snapshot = journal.snapshot(job.run_id)
    used = {event["tool"] for event in snapshot["trace"] if "tool" in event}
    trace.write_text(
        json.dumps(
            {
                "transport": "FastMCP stdio subprocess",
                "schemas": {name: schemas[name] for name in sorted(used)},
                "discovered_tool_count": len(schemas),
                "schedule_provenance": "Synthetic scale test over physical archived floor data.",
                "decision": decision.model_dump(mode="json"),
                **snapshot,
            },
            allow_nan=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return decision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--scene", default="Motorcycle", choices=("Motorcycle", "Playtable"))
    parser.add_argument("--view", choices=("0", "1"))
    parser.add_argument("--run-id", default="physical-challenge")
    parser.add_argument(
        "--fixed", action="store_true", help="Freeze both activities for an ablation."
    )
    args = parser.parse_args()
    job_capture = PhysicalInput.model_validate_json(
        (args.inputs / f"{args.scene}-view-0.json").read_bytes()
    )
    job = job_for_capture(job_capture, args.run_id, fixed=args.fixed)
    capture = (
        PhysicalInput.model_validate_json(
            (args.inputs / f"{args.scene}-view-{args.view}.json").read_bytes()
        )
        if args.view is not None
        else None
    )
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    decision = asyncio.run(
        run(job, capture, args.inputs, args.checkpoint, args.database, args.trace)
    )
    print(decision.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
