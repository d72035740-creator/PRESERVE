"""A successful MCP response survives abrupt cancellation before the next step."""

import asyncio
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastmcp import Client

from benchmarks.grand_challenge.stereo import EPOCH
from examples.physical_challenge import job_for_capture
from preserve.ai.checkpoint_agent import AgentJournal, ContextualAgent
from preserve.mcp.physical import PhysicalInput
from preserve.mcp.server import mcp
from preserve.schemas import MetricPoint
from tests.perception.test_registered_depth import REF, config


def test_cancel_resume_skips_completed_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rgb = tmp_path / "rgb.png"
    depth = tmp_path / "depth.npy"
    cv2.imwrite(str(rgb), np.zeros((100, 100, 3), dtype=np.uint8))
    np.save(depth, np.ones((100, 100), dtype=np.float32))
    cfg = config()
    cfg = cfg.model_copy(
        update={
            "grid": cfg.grid.model_copy(
                update={
                    "origin": MetricPoint(x_m=-0.65, y_m=-0.15),
                    "width_cells": 14,
                }
            ),
            "captured_at": EPOCH,
        }
    )
    capture = PhysicalInput(
        rgb_path=rgb.name,
        rgb=REF.model_copy(
            update={
                "evidence_id": "fixture-rgb",
                "sha256": sha256(rgb.read_bytes()).hexdigest(),
            }
        ),
        depth_path=depth.name,
        depth=REF.model_copy(
            update={
                "evidence_id": "fixture-depth",
                "sha256": sha256(depth.read_bytes()).hexdigest(),
            }
        ),
        config=cfg,
    )
    job = job_for_capture(capture, "restarted").model_copy(update={"max_observations": 1})
    path = tmp_path / "agent.sqlite"
    monkeypatch.setenv("PRESERVE_PHYSICAL_INPUT_ROOT", str(tmp_path))
    monkeypatch.delenv("PRESERVE_DEPTH_ONNX", raising=False)

    async def scenario() -> None:
        async with Client(mcp) as client:

            async def interrupt(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
                if name == "ingest_site_observation":
                    raise asyncio.CancelledError
                response = await client.call_tool(name, arguments)
                assert not response.is_error
                return response.structured_content

            agent = ContextualAgent(AgentJournal(path), interrupt)
            stale = capture.model_copy(
                update={
                    "config": cfg.model_copy(update={"captured_at": EPOCH - timedelta(seconds=1)})
                }
            )
            with pytest.raises(ValueError, match="scene window"):
                await agent.advance(job, capture=stale)
            with pytest.raises(asyncio.CancelledError):
                await agent.advance(job, capture=capture)
            next_capture = capture.model_copy(
                update={"config": cfg.model_copy(update={"observation_id": "next-capture"})}
            )
            with pytest.raises(ValueError, match="resume the unfinished capture"):
                await agent.advance(job, capture=next_capture)

        async with Client(mcp) as client:
            inject_summary_fault = True

            async def resume(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
                nonlocal inject_summary_fault
                assert name != "ingest_registered_depth"
                response = await client.call_tool(name, arguments)
                assert not response.is_error
                payload = response.structured_content
                if name == "verify_schedule" and inject_summary_fault:
                    inject_summary_fault = False
                    return {**payload, "all_feasible": not payload["all_feasible"]}
                return payload

            agent = ContextualAgent(AgentJournal(path), resume)
            retry = await agent.advance(job)
            assert retry.status == "retry"
            decision = await agent.advance(job)
            before_duplicate = AgentJournal(path).snapshot(job.run_id)
            assert await agent.advance(job, capture=capture) == decision
            assert AgentJournal(path).snapshot(job.run_id) == before_duplicate

        trace = AgentJournal(path).snapshot(job.run_id)["trace"]
        assert decision.status == "escalated"
        assert decision.observations == 1
        assert [event["event"] for event in trace if event["step"] == "view-1:baseline"] == [
            "started",
            "started",
            "completed",
        ]
        assert (
            sum(event["step"] == "view-1:fusion" and event["event"] == "started" for event in trace)
            == 2
        )
        assert (
            sum(event["step"] == "capture-1" and event["event"] == "completed" for event in trace)
            == 1
        )

    asyncio.run(scenario())
