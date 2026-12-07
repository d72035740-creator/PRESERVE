"""Predict outcomes for corrected native scenes without access to expected verdicts."""

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

from preserve.industrial.observations import FLOOR, read_metadata
from preserve.industrial.offers import offer
from preserve.interfaces import MotionQuery
from preserve.planning import SweptMotionVerifier
from preserve.project.context import ProjectContext
from preserve.schemas import EquipmentOperation, ReachabilityResult, SpatialWorldState
from preserve.world_model.fusion import FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene


async def replay_sensor_plan(
    records: Path,
    native: Path,
    context: ProjectContext,
    resolved: dict[str, Any],
    call: Any,
    capture: Any,
    output: Path,
) -> dict[str, Any]:
    plan = json.loads((records / "sensor_plan.json").read_bytes())
    if (plan["record_type"], plan["frame_id"]) != ("synthetic_sensor_acquisition_plan", "site"):
        raise ValueError("invalid acquisition plan")
    grid = GridSpec(frame_id="site", origin=context.fusion.grid.origin, **plan["grid"])
    (op,) = tuple(
        EquipmentOperation.model_validate_json(json.dumps(item)) for item in resolved["operations"]
    )
    solo = context.schedule.model_copy(
        update={
            "activities": tuple(
                e for e in context.schedule.activities if e.activity.activity_id == op.activity_id
            )
        }
    )
    active = plan["active_pair"]
    frames = {}
    predictions: dict[str, Any] = {}
    inferences = []

    def cfg(scene: str) -> FusionConfig:
        return FusionConfig(
            world_id=f"native-{scene}",
            floor_plane_id=FLOOR,
            grid=grid,
            scene=StaticScene(
                scene_version=scene,
                valid_from=context.schedule_epoch,
                valid_until=context.schedule_epoch + timedelta(days=7),
            ),
        )

    async def take(scene: str, name: str, epoch: str, conditional: bool) -> Any:
        capture_result, saturated = await capture(
            native,
            scene,
            name,
            grid=grid,
            scene_version=epoch,
            conditional_planar_support=conditional,
        )
        inferences.append(
            {
                "scene": scene,
                "camera": name,
                "conditional_support": conditional,
                "saturated_pixels_excluded": saturated,
                "calibration": capture_result.diagnostics.model_dump(mode="json"),
                "model": capture_result.model.model_dump(mode="json"),
            }
        )
        return capture_result

    async def fuse(items: list[Any], epoch: str) -> SpatialWorldState:
        result = await call(
            "ingest_site_observation",
            observation_json=json.dumps([i.observation.model_dump(mode="json") for i in items]),
            fusion_config_json=cfg(epoch).model_dump_json(),
        )
        return SpatialWorldState.model_validate_json(json.dumps(result["world"]))

    async def assess(world: SpatialWorldState) -> dict[str, Any]:
        query = MotionQuery(world=world, operation=op, model_id="holonomic-se2-v1")
        reply = await call(
            "check_equipment_reachability", query_json=query.model_dump_json(), timeout_s=10.0
        )
        result = ReachabilityResult.model_validate_json(json.dumps(reply["result"]))
        checked = None
        if result.trajectory is not None:
            checked = SweptMotionVerifier().verify(query, result.trajectory)
        return {
            "result": result.model_dump(mode="json"),
            "independent_exact_trajectory": checked.model_dump(mode="json") if checked else None,
        }

    # The resolving capture stays unopened until both policies have ranked the offer list.
    for mode, conditional in (("strict_slab", False), ("conditional_flat_projection", True)):
        predictions[mode] = {}
        for scene, cameras in plan["captures"].items():
            if scene == active["additional"]:
                continue
            epoch = active["scene_version"] if scene == active["initial"] else scene
            items = [await take(scene, cam, epoch, conditional) for cam in cameras]
            world = await fuse(items, epoch)
            predictions[mode][scene] = await assess(world)
            if scene == active["initial"]:
                frames[mode] = (world, items)

    before, initial = frames["conditional_flat_projection"]
    capture_scene = active["additional"]
    names = [active["decision_camera"], *active["controls"]]
    offers = json.dumps(
        [
            offer(read_metadata(native, capture_scene, name)[0]).model_dump(mode="json")
            for name in names
        ]
    )
    advisory = [item.neural_advisory for item in initial if item.neural_advisory is not None]
    best_advisory = max(advisory, key=lambda item: len(item.cells)) if advisory else None
    rankings = {}
    for policy in ("geometric", "neural"):
        kwargs = (
            {"neural_advisory_json": best_advisory.model_dump_json()}
            if policy == "neural" and best_advisory is not None
            else {}
        )
        ranked = await call(
            "rank_counterfactual_views",
            initial_world_json=before.model_dump_json(),
            schedule_json=solo.model_dump_json(),
            operations_json=json.dumps(resolved["operations"]),
            available_views_json=offers,
            planning_timeout_s=8.0,
            **kwargs,
        )
        rankings[policy] = ranked["report"]

    comparison = {}
    epoch = active["scene_version"]
    for policy, ranked in rankings.items():
        requests = ranked["ranked_requests"]
        if not requests:
            comparison[policy] = {"ranked": ranked, "actual_acquisitions": 0}
            continue
        selected = requests[0]["candidate"]["candidate_id"]
        new = await take(capture_scene, selected, epoch, True)
        after = await fuse([*initial, new], epoch)
        result = await assess(after)
        target = {tuple(cell) for cluster in ranked["clusters"] for cell in cluster["cells"]}
        transitions = {
            state: sum(after.occupancy.cells[r][c].value == state for r, c in target)
            for state in ("FREE", "OCCUPIED", "UNKNOWN")
        }
        comparison[policy] = {
            "ranked": ranked,
            "selected": selected,
            "actual_acquisitions": 1,
            "post_acquisition": result,
            "bottleneck_cells_after": transitions,
        }

    # Development scenario replay is separate from the budgeted outcome above.
    for mode, conditional in (("strict_slab", False), ("conditional_flat_projection", True)):
        items = [
            await take(capture_scene, cam, epoch, conditional)
            for cam in plan["captures"][capture_scene]
        ]
        predictions[mode][capture_scene] = await assess(await fuse(items, epoch))
    report = {
        "predictions": predictions,
        "paired_acquisitions": comparison,
        "inferences": inferences,
        "paired_budget": 1,
        "paired_menu": names,
        "support_scope": plan["support_scope"],
    }
    (output / "native-predictions.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
