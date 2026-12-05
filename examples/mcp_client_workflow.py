"""Runnable 10-step FastMCP client workflow producing an actual protocol transcript."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from fastmcp import Client

from examples.contextual_switchgear import make_request
from examples.two_corridor_integration import FRAME, WALLS, fixture, rectangle
from preserve.interfaces import MotionQuery
from preserve.mcp import mcp
from preserve.schemas import (
    CalibrationEvidence,
    EvidenceReference,
    MetricGrid,
    MetricPoint,
    OccupancyState,
    SpatialObservation,
    UncertaintyReport,
    WorldObstacle,
)
from preserve.world_model.evidence import GATE_ASSUMPTION
from preserve.world_model.scene import scene_assumption


def _sample_observation() -> SpatialObservation:
    ref = EvidenceReference(
        evidence_id="cam-north-01",
        source_uri="urn:preserve:synthetic:cam-north-01",
        description="Synthetic overhead floor capture",
    )
    cells = tuple(tuple(OccupancyState.FREE for _ in range(16)) for _ in range(12))
    return SpatialObservation(
        observation_id="obs-01",
        captured_at=datetime(2026, 12, 6, 8, 0, tzinfo=UTC),
        frame_id=FRAME,
        image=ref,
        calibration=CalibrationEvidence(
            calibration_id="cal-01",
            frame_id=FRAME,
            floor_plane_id="floor-z0",
            pixel_to_floor_homography=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            evidence=(ref,),
            uncertainty=UncertaintyReport(
                assumptions=("Synthetic calibration.",),
                empirical_error_m=0.01,
                sample_count=4,
                evidence=(ref,),
            ),
        ),
        floor_occupancy=MetricGrid(
            frame_id=FRAME,
            origin=MetricPoint(x_m=0.0, y_m=0.0),
            resolution_m=0.5,
            width_cells=16,
            height_cells=12,
            cells=cells,
        ),
        uncertainty=UncertaintyReport(
            assumptions=("Synthetic floor occupancy.", GATE_ASSUMPTION, scene_assumption("v1")),
            evidence=(ref,),
        ),
    )


async def run_workflow() -> str:
    lines: list[str] = ["# PRESERVE Unified MCP Protocol Transcript", ""]
    async with Client(mcp) as client:
        tools = await client.list_tools()
        names = sorted(t.name for t in tools)
        lines.append(f"## 1. Tool Discovery ({len(names)} tools)")
        lines.append(", ".join(f"`{n}`" for n in names))

        proj = await client.call_tool(
            "create_project", {"project_id": "demo_switchgear", "name": "Switchgear Demo"}
        )
        pid = proj.structured_content["project"]["project_id"]
        lines.append(f"\n## 2. Create Project\n- `project_id`: `{pid}`")

        obs = _sample_observation()
        ing = await client.call_tool(
            "ingest_site_observation", {"observation_json": obs.model_dump_json()}
        )
        world_dict = ing.structured_content["world"]
        world_dict["obstacles"] = [
            WorldObstacle(obstacle_id="divider", footprint=rectangle(3, 1.5, 5, 4.5)).model_dump(
                mode="json"
            )
        ]
        world_json = json.dumps(world_dict)
        insp = await client.call_tool("inspect_world", {"world_json": world_json})
        lines.append(
            "\n## 3. Ingest & Inspect World\n"
            f"- `world_id`: `{insp.structured_content['world_id']}`, "
            f"`free_cells`: {insp.structured_content['free_cells']}, "
            f"`occupied_cells`: {insp.structured_content['occupied_cells']}"
        )

        ev = await client.call_tool(
            "evaluate_construction",
            {"request_json": make_request(missing_evidence=False).model_dump_json()},
        )
        lines.append(
            "\n## 4. Evaluate Construction (NL + Structured)\n"
            f"- `status`: `{ev.structured_content['status']}`, "
            f"`approval`: `{ev.structured_content['approval']}`"
        )

        _, baseline, op = fixture()
        q = MotionQuery.model_validate_json(
            json.dumps(
                {
                    "world": world_dict,
                    "operation": op.model_dump(mode="json"),
                    "model_id": "holonomic-se2-v1",
                }
            )
        )
        reach = await client.call_tool(
            "check_equipment_reachability", {"query_json": q.model_dump_json()}
        )
        lines.append(
            "\n## 5. Baseline Reachability\n"
            f"- `verdict`: `{reach.structured_content['result']['verdict']}`"
        )

        debt = await client.call_tool(
            "discover_access_debt",
            {
                "initial_world_json": world_json,
                "schedule_json": baseline.model_dump_json(),
                "operations_json": json.dumps([op.model_dump(mode="json")]),
                "max_order": 2,
            },
        )
        debt_json = json.dumps(debt.structured_content["assessment"])
        exp = await client.call_tool("explain_blocking_sets", {"access_debt_json": debt_json})
        lines.append(
            f"\n## 6. Access Debt & Blocking Explanation\n"
            f"- `cut_sets`: {exp.structured_content['cut_set_count']}, "
            f"`summary`: {exp.structured_content['explanations'][0]['summary']}"
        )

        rep = await client.call_tool(
            "repair_schedule",
            {
                "initial_world_json": world_json,
                "baseline_schedule_json": baseline.model_dump_json(),
                "operations_json": json.dumps([op.model_dump(mode="json")]),
                "access_debt_json": debt_json,
            },
        )
        cand_json = json.dumps(rep.structured_content["outcome"]["plan"]["candidate"])
        ver = await client.call_tool(
            "verify_schedule",
            {
                "initial_world_json": world_json,
                "candidate_schedule_json": cand_json,
                "operations_json": json.dumps([op.model_dump(mode="json")]),
            },
        )
        lines.append(
            f"\n## 7-8. Repair & Independent Verification\n"
            f"- `repair_status`: `{rep.structured_content['outcome']['status']}`, "
            f"`approval`: `{rep.structured_content['approval']}`, "
            f"`all_feasible`: `{ver.structured_content['all_feasible']}`"
        )

        saved = await client.call_tool(
            "generate_decision_report",
            {
                "project_id": pid,
                "artifact_id": "transcript-report",
                "repair_outcome_json": json.dumps(rep.structured_content["outcome"]),
                "access_debt_json": debt_json,
            },
        )
        fetched = await client.call_tool(
            "get_artifact", {"project_id": pid, "artifact_id": "transcript-report"}
        )
        lines.append(
            f"\n## 9. Decision Report Artifact\n"
            f"- `artifact_id`: `{saved.structured_content['artifact_id']}`, "
            f"`bytes`: {len(fetched.structured_content['content_json'])}"
        )
        lines.append(f"\n## 10. Walls Tracked\n- `{list(WALLS)}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    transcript = asyncio.run(run_workflow())
    Path("docs/MCP_PROTOCOL_TRANSCRIPT.md").write_text(transcript, encoding="utf-8")
    print(transcript)


if __name__ == "__main__":
    main()
