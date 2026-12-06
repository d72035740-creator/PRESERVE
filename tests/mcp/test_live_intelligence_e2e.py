"""End-to-end multimodal ContextualService + Geo3D + Fusion + MCP integration tests."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import UTC, datetime

import cv2  # type: ignore[import-not-found, unused-ignore]
import numpy as np
from fastmcp import Client

from examples.two_corridor_integration import FRAME, fixture
from preserve.ai.contracts import Attachment, Job, Request
from preserve.mcp import mcp
from preserve.optimization import Settings
from preserve.perception import Geo3DPerceptionConfig
from preserve.perception.backend import CaptureReview, ReferencePoint
from preserve.schemas import EvidenceReference
from preserve.world_model.grid import GridSpec


def test_mcp_evaluate_construction_end_to_end_with_site_photo() -> None:
    """Verify MCP evaluate_construction executes Geo3D -> Fusion -> Repair -> Revalidation."""
    world, baseline, operation = fixture()
    # Create a valid synthetic PNG site capture matching the fixture frame.
    img = np.full((100, 120, 3), 160, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    png_bytes = buf.tobytes()
    png_b64 = base64.b64encode(png_bytes).decode("ascii")

    # Reviewed floor polygon covering the full 8x6m site so fusion yields a navigable world.
    from hashlib import sha256

    digest = sha256(png_bytes).hexdigest()
    cfg = Geo3DPerceptionConfig(
        grid=GridSpec.from_grid(world.occupancy),
        floor_plane_id="floor-z0",
        captured_at=datetime(2026, 12, 6, 8, 0, tzinfo=UTC),
        scene_version="sprint3-e2e-v1",
        fit=tuple(
            ReferencePoint(pixel=(10 * x + 10, 10 * y + 10), floor_m=(x, y))
            for x, y in ((0, 0), (8, 0), (8, 6), (0, 6))
        ),
        floor_polygons=(((10.0, 10.0), (90.0, 10.0), (90.0, 70.0), (10.0, 70.0)),),
        review=CaptureReview(reviewer_id="site-reviewer", image_sha256=digest),
        synthetic=True,
    )

    # Supply schedule, operations (with measured height), and settings (world fused from photo).
    op_with_height = operation.model_copy(
        update={"equipment": operation.equipment.model_copy(update={"height_m": 1.6})}
    )
    job = Job(
        schedule=baseline,
        operations=(op_with_height,),
        settings=Settings(horizon_s=40, fixed_activity_ids=("wall-A",)),
    )
    req = Request(
        goal="Deliver switchgear safely around partition walls.",
        attachments=(
            Attachment(
                source=EvidenceReference(
                    evidence_id="site-photo-1",
                    source_uri="urn:preserve:site:photo-1",
                    description="Site floor photograph",
                ),
                media_type="image/png",
                data=png_b64,
            ),
            Attachment(
                source=EvidenceReference(
                    evidence_id="sched-json-1",
                    source_uri="urn:preserve:site:sched-1",
                    description="Baseline schedule and operation",
                ),
                media_type="application/json",
                data=job.model_dump_json(exclude_defaults=True),
            ),
        ),
    )

    async def _run() -> None:
        async with Client(mcp) as client:
            # 1) Missing calibration / capture config must ask for clarification.
            missing_res = await client.call_tool(
                "evaluate_construction", {"request_json": req.model_dump_json()}
            )
            assert missing_res.structured_content["status"] == "clarification"
            assert missing_res.structured_content["confidence_score"] == 0.0
            assert missing_res.structured_content["human_review_required"] is True
            assert len(missing_res.structured_content["clarifications"]) >= 1

            # 2) With calibrated capture config, Geo3D + Fusion + Planner + Repair runs end-to-end.
            full_res = await client.call_tool(
                "evaluate_construction",
                {
                    "request_json": req.model_dump_json(),
                    "capture_config_json": cfg.model_dump_json(),
                },
            )
            sc = full_res.structured_content
            assert sc["inputs"]["job"]["observations"]
            steps = [ev["step"] for ev in sc["trace"]]
            assert "Geo3D observation" in steps
            assert "spatial fusion" in steps
            assert sc["status"] == "evaluated"
            assert sc["inputs"]["job"]["world"] is None  # World came from fused photo!
            assert json.loads(json.dumps(sc["baseline"])) is not None
            assert sc["baseline"]["schedule"]["schedule_id"] == baseline.schedule_id
            assert sc["baseline"]["results"][0]["verdict"] == "FEASIBLE_UNDER_MODEL"
            assert FRAME == "site"

    asyncio.run(_run())
