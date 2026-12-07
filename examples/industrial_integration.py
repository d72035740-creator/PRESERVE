"""Run an observation-only industrial project over real FastMCP stdio."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from jsonschema import Draft202012Validator

from preserve.active_perception.acquisition import net_acquisition_value
from preserve.industrial.observations import (
    GRID,
    SURVEY,
    SensorMetadata,
    read_metadata,
    stage_capture,
)
from preserve.industrial.project import project
from preserve.mcp.physical import PhysicalObservationResult
from preserve.project.certificate import SealedCertificate
from preserve.project.context import CameraRecord, canonical_sha
from preserve.schemas import OccupancyState, SpatialWorldState

EPISODES = (
    ("survey-west", ("survey-east", "survey-west-local")),
    ("survey-east", ("survey-west", "survey-east-local")),
)
BUDGET = 1


def _projection(
    metadata: SensorMetadata,
    cells: list[tuple[int, int]],
) -> set[tuple[int, int]]:
    """Project UNKNOWN ground cells from camera matrices only, without opening candidate images."""
    camera = np.asarray(metadata.intrinsics_matrix_K) @ np.asarray(metadata.world_to_camera)[:3]
    visible = set()
    for row, col in cells:
        x0, y0, x1, y1 = GRID.bounds(row, col)
        q = camera @ np.array([[x0, y0, 0, 1], [x0, y1, 0, 1], [x1, y0, 0, 1], [x1, y1, 0, 1]]).T
        if np.any(q[2] <= 0):
            continue
        u, v = q[:2] / q[2]
        if (
            u.min() >= 0
            and u.max() < metadata.resolution_px.width - 1
            and v.min() >= 0
            and v.max() < metadata.resolution_px.height - 1
        ):
            visible.add((row, col))
    return visible


def rank_view(
    world: SpatialWorldState,
    report: dict[str, Any],
    cameras: dict[str, SensorMetadata],
) -> list[dict[str, Any]]:
    unknown = [
        (r, c)
        for r, row in enumerate(world.occupancy.cells)
        for c, v in enumerate(row)
        if v is OccupancyState.UNKNOWN
    ]
    consequences = {c["cluster_id"]: c for c in report["consequences"]}
    ranked = []
    for camera, metadata in cameras.items():
        support = _projection(metadata, unknown)
        contributions = []
        for cluster in report["clusters"]:
            consequence = consequences[cluster["cluster_id"]]
            cells = {tuple(cell) for cell in cluster["cells"]}
            gain = consequence["prior_decision_risk"] - consequence["posterior_decision_risk"]
            overlap = len(cells & support)
            contributions.append(
                {
                    "cluster": cluster["cluster_id"],
                    "projected_cells": overlap,
                    "cluster_cells": len(cells),
                    "unweighted_value": gain,
                }
            )
        # All candidates are available simulated observations with equal acquisition cost.
        # Partial FOV exposure ranks views conservatively for guidance only.
        value = sum(
            x["unweighted_value"] * x["projected_cells"] / x["cluster_cells"] for x in contributions
        )
        ranked.append(
            {
                "camera": camera,
                "expected_value": net_acquisition_value(value, 1, 1),
                "acquisition_cost": 1,
                "projected_unknown_cells": len(support),
                "bottlenecks": contributions,
            }
        )
    return sorted(
        ranked, key=lambda v: (-v["expected_value"], -v["projected_unknown_cells"], v["camera"])
    )


async def run(native: Path, survey: Path, records: Path, weights: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    transcript = output / "protocol.jsonl"
    with transcript.open("x", encoding="utf-8"):
        pass
    trace: list[dict[str, Any]] = []
    native_rows = []
    episodes: list[dict[str, Any]] = []
    metadata, _ = read_metadata(survey, SURVEY, EPISODES[0][0])
    context = project(records, metadata.captured_at_utc)
    with TemporaryDirectory(prefix="preserve-industrial-sensors-") as directory:
        staging = Path(directory)
        transport = StdioTransport(
            command=sys.executable,
            args=["-m", "preserve.mcp"],
            env={
                "PRESERVE_PHYSICAL_INPUT_ROOT": str(staging.resolve()),
                "PRESERVE_DEPTH_ONNX": str(weights.resolve()),
            },
            keep_alive=False,
            log_file=output / "mcp-server.log",
        )
        async with Client(transport, timeout=180) as client:
            schemas = {
                tool.name: tool.model_dump(mode="json") for tool in await client.list_tools()
            }

            async def call(name: str, **kwargs: Any) -> dict[str, Any]:
                schema = schemas[name]
                Draft202012Validator(schema["inputSchema"]).validate(kwargs)
                started = perf_counter()
                result = await client.call_tool(name, kwargs)
                response = result.structured_content
                if result.is_error or not isinstance(response, dict):
                    raise RuntimeError(f"{name} failed: {result.content}")
                Draft202012Validator(schema["outputSchema"]).validate(response)
                trace.append(
                    {
                        "tool": name,
                        "arguments": kwargs,
                        "response": response,
                        "wall_s": perf_counter() - started,
                    }
                )
                with transcript.open("a", encoding="utf-8") as journal:
                    journal.write(json.dumps(trace[-1], allow_nan=False) + "\n")
                print(f"{name} completed in {trace[-1]['wall_s']:.2f} s", flush=True)
                return response

            resolved = await call("ingest_project_context", context_json=context.model_dump_json())
            if resolved["status"] != "ready":
                raise ValueError(f"industrial project intake failed: {resolved['issues']}")
            operations = json.dumps(resolved["operations"])
            cache: dict[str, PhysicalObservationResult] = {}

            async def capture(
                root: Path, scene: str, name: str
            ) -> tuple[PhysicalObservationResult, int]:
                staged = stage_capture(root, scene, name, staging)
                key = staged.request.config.observation_id
                if key not in cache:
                    response = await call(
                        "ingest_registered_depth", input_json=staged.request.model_dump_json()
                    )
                    result = PhysicalObservationResult.model_validate_json(json.dumps(response))
                    if result.model is None:
                        raise RuntimeError(f"actual ONNX inference required for {key}")
                    cache[key] = result
                return cache[key], staged.saturated_pixels

            # Native scenes are kept in independent epochs; this inventory never feeds repair.
            for entry in sorted(native.glob("*/*/observation_metadata.json")):
                scene, name = entry.parent.parent.name, entry.parent.name
                result, saturated = await capture(native, scene, name)
                native_rows.append(
                    {
                        "scene": scene,
                        "camera": name,
                        "saturated_pixels_excluded": saturated,
                        "calibration": result.diagnostics.model_dump(mode="json"),
                        "model": result.model.model_dump(mode="json") if result.model else None,
                    }
                )

            decisions: dict[tuple[str, ...], SealedCertificate] = {}

            async def certify(items: list[PhysicalObservationResult]) -> SealedCertificate:
                images = [x.observation for x in items]
                key = tuple(image.observation_id for image in images)
                if key in decisions:
                    return decisions[key]
                records_now = tuple(
                    CameraRecord(
                        observation_id=obs.observation_id,
                        observed_at=obs.captured_at,
                        rgb_sha256=obs.image.sha256,
                        observation_sha256=canonical_sha(obs),
                        source=obs.image,
                    )
                    for obs in images
                    if obs.image.sha256 is not None
                )
                if len(records_now) != len(images):
                    raise RuntimeError("unhashed observation")
                bound = context.model_copy(update={"camera_records": records_now})
                final = await call(
                    "certify_project_decision",
                    context_json=bound.model_dump_json(),
                    observations_json=json.dumps([x.model_dump(mode="json") for x in images]),
                    timeout_s=90,
                )
                signed = SealedCertificate.model_validate_json(json.dumps(final))
                if signed.certificate_sha256 != canonical_sha(signed.certificate):
                    raise RuntimeError("certificate integrity failure")
                decisions[key] = signed
                return signed

            prospective_delivery = context.schedule.model_copy(
                update={
                    "activities": tuple(
                        a for a in context.schedule.activities if not a.activity.completion_effects
                    )
                }
            )
            for start, menu in EPISODES:
                first, _ = await capture(survey, SURVEY, start)
                before = await certify([first])
                fused = await call(
                    "ingest_site_observation",
                    observation_json=first.observation.model_dump_json(),
                    fusion_config_json=context.fusion.model_dump_json(),
                )
                world = SpatialWorldState.model_validate_json(json.dumps(fused["world"]))
                camera_menu = {name: read_metadata(survey, SURVEY, name)[0] for name in menu}
                # Freeze both policies' rankings before either obtains an additional view.
                rankings = {}
                for policy in ("geometric", "neural"):
                    advisory_args = {}
                    if policy == "neural" and first.neural_advisory is not None:
                        advisory_args["neural_advisory_json"] = (
                            first.neural_advisory.model_dump_json()
                        )
                    reply = await call(
                        "rank_counterfactual_views",
                        initial_world_json=world.model_dump_json(),
                        schedule_json=prospective_delivery.model_dump_json(),
                        operations_json=operations,
                        available_views_json="[]",
                        planning_timeout_s=8.0,
                        **advisory_args,
                    )
                    rankings[policy] = (
                        rank_view(world, reply["report"], camera_menu),
                        reply["report"]["decision_model_assumptions"],
                    )
                for policy, (ranking, assumptions) in rankings.items():
                    selected = ranking[0]["camera"]
                    obtained, _ = await capture(survey, SURVEY, selected)
                    after = await certify([first, obtained])
                    exact_replay = None
                    if after.certificate.approval == "pending":
                        verification = after.certificate.independent_verification
                        if verification is None:
                            raise RuntimeError("pending decision lacks an independent witness")
                        updated = await call(
                            "ingest_site_observation",
                            observation_json=obtained.observation.model_dump_json(),
                            prior_world_json=world.model_dump_json(),
                            fusion_config_json=context.fusion.model_dump_json(),
                        )
                        exact_replay = await call(
                            "verify_schedule",
                            initial_world_json=json.dumps(updated["world"]),
                            candidate_schedule_json=verification.schedule.model_dump_json(),
                            operations_json=operations,
                        )
                        if not exact_replay["all_feasible"]:
                            raise RuntimeError(
                                "independent protocol replay disagrees with certificate"
                            )
                    print(f"{start} {policy}: {selected}, {after.certificate.status}", flush=True)
                    episodes.append(
                        {
                            "policy": policy,
                            "initial": start,
                            "selected": selected,
                            "offered": menu,
                            "budget": BUDGET,
                            "observations_acquired": 1,
                            "initial_sensor": first.diagnostics.model_dump(mode="json"),
                            "additional_sensor": obtained.diagnostics.model_dump(mode="json"),
                            "rankings": ranking,
                            "model_assumptions": assumptions,
                            "before": before.model_dump(mode="json"),
                            "after": after.model_dump(mode="json"),
                            "separate_protocol_verification": exact_replay,
                        }
                    )
    summary = {
        policy: {
            "resolved": sum(
                e["after"]["certificate"]["status"] == "pending_approval"
                for e in episodes
                if e["policy"] == policy
            ),
            "episodes": len(EPISODES),
            "additional_view_budget_per_episode": BUDGET,
        }
        for policy in ("geometric", "neural")
    }
    data = {
        "transport": "FastMCP stdio",
        "source_scope": "Blender RGB and ideal optical Z. Native views audited separately.",
        "site_variant": "Pre-roof and pre-services. Cargo absent. Partitions prospective.",
        "design": "Two paired starting views in one synthetic site. Equal one-view budgets.",
        "project": context.model_dump(mode="json"),
        "native_observations": native_rows,
        "episodes": episodes,
        "summary": summary,
        "trace": trace,
    }
    (output / "industrial-report.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=Path("industrial_testbed/observations"))
    parser.add_argument("--records", type=Path, default=Path("industrial_testbed/project_context"))
    parser.add_argument("--survey", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.native, args.survey, args.records, args.checkpoint, args.output))


if __name__ == "__main__":
    main()
