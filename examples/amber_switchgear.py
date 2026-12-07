"""Exercise the local Amber-compatible record-to-certificate workflow over MCP stdio."""

import argparse
import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from jsonschema import Draft202012Validator

from benchmarks.grand_challenge.stereo import EPOCH
from examples.two_corridor_integration import rectangle
from preserve.mcp.physical import PhysicalInput, PhysicalObservationResult
from preserve.optimization import Resource, Settings
from preserve.project.certificate import SealedCertificate
from preserve.project.context import (
    CameraRecord,
    DeliveryMilestone,
    EquipmentSubmittal,
    ProjectContext,
    PurchaseLine,
    PurchaseOrder,
    SitePlan,
    canonical_sha,
)
from preserve.schemas import (
    ConstructionActivity,
    EvidenceReference,
    GeometryEffect,
    GeometryTransformation,
    MetricPoint,
    PoseSE2,
    Schedule,
    ScheduledActivity,
    SpatialObservation,
)
from preserve.world_model.fusion import FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene

FRAME = "dc17-commissioning-plan"
SCALE = 40.0
RAW_GRID = GridSpec(
    frame_id="Motorcycle-metric-floor",
    origin=MetricPoint(x_m=-0.65, y_m=2.15),
    resolution_m=0.05,
    width_cells=14,
    height_cells=2,
)
PLAN_GRID = RAW_GRID.model_copy(
    update={
        "frame_id": FRAME,
        "origin": MetricPoint(x_m=0, y_m=0),
        "resolution_m": SCALE * RAW_GRID.resolution_m,
    }
)
SCHEDULE_EPOCH = datetime(2026, 12, 14, 8, tzinfo=timezone(timedelta(hours=5, minutes=30)))


def _record(record: str, payload: dict[str, Any]) -> EvidenceReference:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return EvidenceReference(
        evidence_id=record,
        source_uri=f"urn:preserve:synthetic-dc17:{record}",
        sha256=sha256(encoded).hexdigest(),
        description=f"Synthetic data-center project record {record}.",
    )


def project() -> ProjectContext:
    design = {
        "plan": "GA-A210",
        "revision": "C03",
        "scale_to_analogue": SCALE,
        "width_m": 28,
        "depth_m": 4,
        "crosscut_x_m": [11.2, 12.8],
        "passage_y_m": [0, 2, 4],
    }
    line = PurchaseLine(
        line_id="010",
        equipment_tag="SWGR-LVA-01",
        manufacturer_model="LV-3200-SECTION",
        quantity=1,
    )
    body = {
        "length_m": 1.25,
        "width_m": 0.8,
        "height_m": 2.2,
        "minimum_side_clearance_m": 0.18,
    }
    submittal = EquipmentSubmittal(
        submittal_id="SUB-E-109-R2",
        equipment_tag=line.equipment_tag,
        manufacturer_model=line.manufacturer_model,
        approval="approved",
        source=_record("SUB-E-109-R2", {"tag": line.equipment_tag, "dimensions": body}),
        **body,
    )
    barriers = tuple(
        ScheduledActivity(
            activity=ConstructionActivity(
                activity_id=f"partition-{name}",
                name=f"Close {name} temporary partition",
                duration_s=7200,
                latest_finish_s=36000,
                reschedule_penalty_per_s=penalty,
                completion_effects=(
                    GeometryTransformation(
                        effect=GeometryEffect.ADD,
                        frame_id=FRAME,
                        obstacle_id=f"divider-{name}",
                        footprint=rectangle(11.2, lo, 12.8, hi),
                    ),
                ),
            ),
            start_s=start,
        )
        for name, lo, hi, penalty, start in (
            ("south", -0.01, 2.0, 2, 0),
            ("north", 2.0, 4.01, 1, 7200),
        )
    )
    delivery = ScheduledActivity(
        activity=ConstructionActivity(
            activity_id="receive-switchgear",
            name="Receive and skate low voltage switchgear",
            duration_s=3600,
            earliest_start_s=14400,
            latest_finish_s=18000,
        ),
        start_s=14400,
    )
    schedule = Schedule(schedule_id="DC17-LV-week50", activities=(*barriers, delivery))
    milestone = DeliveryMilestone(
        milestone_id="M-E-530",
        order_id="PO-DC17-4481",
        line_id=line.line_id,
        submittal_id=submittal.submittal_id,
        operation_id="move-lva-section",
        activity_id=delivery.activity.activity_id,
        arrival=SCHEDULE_EPOCH + timedelta(seconds=delivery.start_s),
        start=PoseSE2(position=MetricPoint(x_m=3, y_m=1), yaw_rad=0),
        goal=PoseSE2(position=MetricPoint(x_m=21, y_m=1), yaw_rad=0),
        source=_record("M-E-530", {"day": "2026-12-14", "local_window": "12:00–13:00 IST"}),
    )
    return ProjectContext(
        project_id="DC17-SYNTHETIC",
        title="DC17 data-center switchgear delivery rehearsal",
        scenario_kind="synthetic_project",
        schedule_epoch=SCHEDULE_EPOCH,
        purchase_orders=(
            PurchaseOrder(
                order_id=milestone.order_id,
                lines=(line,),
                source=_record("PO-DC17-4481", line.model_dump(mode="json")),
            ),
        ),
        submittals=(submittal,),
        deliveries=(milestone,),
        site_plans=(
            SitePlan(
                plan_id="GA-A210",
                revision="C03",
                frame_id=FRAME,
                source=_record("GA-A210-C03", design),
            ),
        ),
        plan_id="GA-A210",
        schedule=schedule,
        schedule_source=_record("DC17-LV-week50", schedule.model_dump(mode="json")),
        fusion=FusionConfig(
            world_id="dc17-analogue",
            floor_plane_id="scaled-analogue-floor",
            grid=PLAN_GRID,
            scene=StaticScene(
                scene_version="middlebury-Motorcycle",
                valid_from=EPOCH,
                valid_until=EPOCH + timedelta(seconds=5),
            ),
        ),
        settings=Settings(
            horizon_s=36000,
            fixed_activity_ids=("receive-switchgear",),
            resources=(
                Resource(
                    capacity=1,
                    demands={
                        "partition-south": 1,
                        "partition-north": 1,
                        "receive-switchgear": 1,
                    },
                ),
            ),
        ),
    )


def map_analogue(observation: SpatialObservation) -> SpatialObservation:
    """Transfer a declared crop to synthetic project coordinates for a scaled rehearsal."""
    assert observation.calibration is not None and observation.floor_occupancy is not None
    raster = observation.floor_occupancy
    if GridSpec.from_grid(raster) != RAW_GRID:
        raise ValueError("capture grid must match the declared cropped analogue")
    transform = np.array(
        [
            [SCALE, 0, -SCALE * RAW_GRID.origin.x_m],
            [0, SCALE, -SCALE * RAW_GRID.origin.y_m],
            [0, 0, 1],
        ]
    )
    homography = transform @ np.array(observation.calibration.pixel_to_floor_homography)
    calibration = observation.calibration.model_dump(mode="json")
    calibration.update(
        {
            "frame_id": FRAME,
            "floor_plane_id": "scaled-analogue-floor",
            "pixel_to_floor_homography": homography.tolist(),
        }
    )
    uncertainty = observation.uncertainty.model_dump(mode="json")
    uncertainty["assumptions"].append(
        "Archive optical depth is physical. This crop is mapped 1:40 into synthetic DC17."
    )
    # The archive's control residual measures the physical capture and remains in its source record.
    for report in (uncertainty, calibration["uncertainty"]):
        report["empirical_error_m"] = None
        report["sample_count"] = None
    return SpatialObservation.model_validate_json(
        json.dumps(
            {
                **observation.model_dump(mode="json"),
                "frame_id": FRAME,
                "calibration": calibration,
                "uncertainty": uncertainty,
                "floor_occupancy": PLAN_GRID.grid(raster.cells).model_dump(mode="json"),
            }
        )
    )


async def run(inputs: Path, checkpoint: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    transport = StdioTransport(
        command=sys.executable,
        args=["-m", "preserve.mcp"],
        env={
            "PRESERVE_PHYSICAL_INPUT_ROOT": str(inputs.resolve()),
            "PRESERVE_DEPTH_ONNX": str(checkpoint.resolve()),
        },
        keep_alive=False,
        log_file=output.with_suffix(".server.log"),
    )
    trace = []
    async with Client(transport, timeout=100) as client:
        tools = {t.name: t.model_dump(mode="json") for t in await client.list_tools()}

        async def call(name: str, **args: Any) -> dict[str, Any]:
            Draft202012Validator(tools[name]["inputSchema"]).validate(args)
            started = perf_counter()
            response = await client.call_tool(name, args)
            value = response.structured_content
            if response.is_error or not isinstance(value, dict):
                raise RuntimeError(f"{name}: {response.content}")
            Draft202012Validator(tools[name]["outputSchema"]).validate(value)
            trace.append(
                {
                    "tool": name,
                    "arguments": args,
                    "response": value,
                    "wall_s": perf_counter() - started,
                }
            )
            return value

        ctx = project()
        resolved = await call("ingest_project_context", context_json=ctx.model_dump_json())
        if resolved["status"] != "ready":
            raise RuntimeError(resolved)
        observations = []
        records = []
        states = []
        for view in (1, 0):
            original = PhysicalInput.model_validate_json(
                (inputs / f"Motorcycle-view-{view}.json").read_bytes()
            )
            physical = original.model_copy(
                update={
                    "config": original.config.model_copy(
                        update={"grid": RAW_GRID},
                    )
                }
            )
            captured = await call("ingest_registered_depth", input_json=physical.model_dump_json())
            measured = PhysicalObservationResult.model_validate_json(json.dumps(captured))
            observation = map_analogue(measured.observation)
            observations.append(observation.model_dump(mode="json"))
            records.append(
                CameraRecord(
                    observation_id=observation.observation_id,
                    observed_at=observation.captured_at,
                    rgb_sha256=str(observation.image.sha256),
                    observation_sha256=canonical_sha(observation),
                    source=observation.image,
                )
            )
            ctx = ctx.model_copy(update={"camera_records": tuple(records)})
            result = await call(
                "certify_project_decision",
                context_json=ctx.model_dump_json(),
                observations_json=json.dumps(observations),
            )
            states.append(result)
            if view == 1:
                world = await call(
                    "ingest_site_observation",
                    observation_json=json.dumps(observations),
                    fusion_config_json=ctx.fusion.model_dump_json(),
                )
                # The evidence request concerns the open repair route, before scheduled closures.
                planning_only = ctx.schedule.model_copy(
                    update={
                        "activities": tuple(
                            x for x in ctx.schedule.activities if not x.activity.completion_effects
                        )
                    }
                )
                advisory_args = {}
                if measured.neural_advisory is not None:
                    mapped_advisory = measured.neural_advisory.model_copy(
                        update={"grid": PLAN_GRID}
                    )
                    advisory_args["neural_advisory_json"] = mapped_advisory.model_dump_json()
                await call(
                    "rank_counterfactual_views",
                    initial_world_json=json.dumps(world["world"]),
                    schedule_json=planning_only.model_dump_json(),
                    operations_json=json.dumps(resolved["operations"]),
                    **advisory_args,
                )

    output.write_text(
        json.dumps(
            {
                "transport": "FastMCP stdio",
                "scope": "local Amber-compatible typed tool orchestration",
                "scenario": "Synthetic data-center, archived depth analogue at 1:40 scale.",
                "certificates": states,
                "trace": trace,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    first, final = (SealedCertificate.model_validate_json(json.dumps(x)) for x in states)
    if first.certificate.status != "awaiting_evidence":
        raise RuntimeError(f"expected evidence request, found {first.certificate.status}")
    debt = final.certificate.access_debt
    if (
        final.certificate.status != "pending_approval"
        or not debt
        or not any(len(cut.activity_ids) == 2 for cut in debt.cut_sets)
    ):
        raise RuntimeError("expected collective blockage and an independently verified repair")
    for signed in (first, final):
        if signed.certificate_sha256 != canonical_sha(signed.certificate):
            raise RuntimeError("certificate digest mismatch")
    print(final.certificate.status, final.certificate_sha256)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    asyncio.run(run(args.inputs, args.checkpoint, args.output))


if __name__ == "__main__":
    main()
