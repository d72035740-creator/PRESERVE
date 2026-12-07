"""Run an observation-only industrial project over real FastMCP stdio."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from jsonschema import Draft202012Validator

from examples.industrial_native import replay_sensor_plan
from preserve.industrial.observations import (
    SURVEY,
    read_metadata,
    stage_capture,
)
from preserve.industrial.offers import offer
from preserve.industrial.project import project
from preserve.mcp.physical import PhysicalObservationResult
from preserve.project.certificate import SealedCertificate
from preserve.project.context import CameraRecord, canonical_sha
from preserve.schemas import SpatialWorldState

EPISODES = (
    ("survey-west", ("survey-east", "survey-west-local")),
    ("survey-east", ("survey-west", "survey-east-local")),
)
BUDGET = 1


async def run(
    native: Path,
    survey: Path,
    records: Path,
    weights: Path,
    output: Path,
    *,
    blocked: tuple[Path, ...] = (),
) -> None:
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
            args=(
                [
                    "-c",
                    "from preserve.industrial.boundary import guard_source_tree; "
                    "import sys; from pathlib import Path; guard_source_tree("
                    "'industrial scientific boundary', tuple(map(Path, sys.argv[1:]))); "
                    "del sys.argv[1:]; from preserve.mcp.__main__ import main; main()",
                    *map(str, (*blocked, native, survey, records)),
                ]
                if blocked
                else ["-m", "preserve.mcp"]
            ),
            cwd=staging,
            env={
                "PRESERVE_PHYSICAL_INPUT_ROOT": str(staging.resolve()),
                "PRESERVE_DEPTH_ONNX": str(weights.resolve()),
            },
            keep_alive=False,
            log_file=output / "mcp-server.log",
        )
        async with Client(transport, timeout=180, init_timeout=20) as client:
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
                root: Path, scene: str, name: str, **kwargs: Any
            ) -> tuple[PhysicalObservationResult, int]:
                staged = stage_capture(root, scene, name, staging, **kwargs)
                key = staged.request.config.model_dump_json()
                if key not in cache:
                    response = await call(
                        "ingest_registered_depth", input_json=staged.request.model_dump_json()
                    )
                    result = PhysicalObservationResult.model_validate_json(json.dumps(response))
                    if result.model is None:
                        raise RuntimeError(f"actual ONNX inference required for {key}")
                    cache[key] = result
                (staging / staged.request.rgb_path).unlink()
                (staging / staged.request.depth_path).unlink()
                return cache[key], staged.saturated_pixels

            native_replay = (
                await replay_sensor_plan(records, native, context, resolved, call, capture, output)
                if blocked
                else None
            )
            if native_replay is not None:
                native_rows = native_replay["inferences"]
            else:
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
                        available_views_json=json.dumps(
                            [offer(data).model_dump(mode="json") for data in camera_menu.values()]
                        ),
                        planning_timeout_s=8.0,
                        **advisory_args,
                    )
                    rankings[policy] = (
                        [
                            {
                                **req,
                                "camera": req["candidate"]["candidate_id"],
                                "expected_value": req["net_decision_value"],
                            }
                            for req in reply["report"]["ranked_requests"]
                        ],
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
        "corrected_sensor_replay": native_replay,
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
