"""Run the production computational stack on a declared synthetic site."""

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from examples.two_corridor_integration import MODEL_ID, WALLS, fixture
from preserve.optimization import (
    Blocker,
    BlockingRule,
    CpSatScheduleOptimizer,
    ReplayScheduleVerifier,
    Resource,
    Settings,
)
from preserve.perception.backend import CaptureConfig, OpenCVBackend, ReferencePoint
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import EvidenceReference, SpatialWorldState
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene


def observe_site(initial: SpatialWorldState, captures: Path) -> SpatialWorldState:
    """Project synthetic floor annotations, then fuse two independently fitted views."""
    captured = datetime(2026, 12, 5, tzinfo=UTC)
    scene = StaticScene(
        scene_version="signature-synthetic",
        valid_from=captured,
        valid_until=captured + timedelta(minutes=5),
    )
    grid = GridSpec.from_grid(initial.occupancy)
    source = EvidenceReference(
        evidence_id="signature-capture-parameters",
        source_uri="urn:preserve:signature:synthetic-floor",
        description="Analytic synthetic floor correspondences and visible floor annotation.",
    )
    observations = []
    captures.mkdir(parents=True, exist_ok=True)
    for index, (margin, scale) in enumerate(((24, 32), (40, 28))):

        def point(x: float, y: float, margin: int = margin, scale: int = scale) -> ReferencePoint:
            return ReferencePoint(
                pixel=(margin + x * scale, margin + (6 - y) * scale), floor_m=(x, y)
            )

        image = np.full((2 * margin + 6 * scale, 2 * margin + 8 * scale, 3), 38, np.uint8)
        # Provide a visible margin beyond the evaluated grid to preserve conservative edge cells.
        top = margin - scale // 2
        image[top:-top, top:-top] = (170, 190, 205)
        path = captures.resolve() / f"view-{index}.png"
        if not cv2.imwrite(str(path), image):
            raise OSError(f"could not save synthetic view {index}")
        config = CaptureConfig(
            grid=grid,
            floor_plane_id="signature-floor",
            captured_at=captured + timedelta(seconds=index),
            scene_version=scene.scene_version,
            fit=tuple(point(x, y) for x, y in ((0, 0), (8, 0), (8, 6), (0, 6))),
            holdout=(point(2, 2), point(6, 4)),
            floor_polygons=(
                tuple(
                    point(x, y).pixel
                    for x, y in ((-0.4, -0.4), (8.4, -0.4), (8.4, 6.4), (-0.4, 6.4))
                ),
            ),
            synthetic=True,
            assistance_mode="ground-truth-assisted",
        )
        image_ref = EvidenceReference(
            evidence_id=f"signature-view-{index}",
            source_uri=path.as_uri(),
            description="Rendered synthetic planar floor.",
        )
        observations.append(OpenCVBackend(config, source).observe(image_ref))
    fused = ConservativeFusion(
        FusionConfig(
            world_id=initial.world_id, floor_plane_id="signature-floor", grid=grid, scene=scene
        )
    ).fuse(tuple(observations))
    # The divider is supplied as an explicit synthetic as-built polygon.
    return SpatialWorldState(
        **{
            **dict(fused),
            "obstacles": initial.obstacles,
            "evidence": (*fused.evidence, *initial.evidence),
        }
    )


def run(captures: Path) -> dict:
    initial, schedule, operation = fixture()
    started = perf_counter()
    world = observe_site(initial, captures)
    observed = perf_counter()
    world = SpatialWorldState.model_validate_json(world.model_dump_json())
    planner = LatticeMotionPlanner()
    discovery = BlockingSetDiscovery(planner, model_id=MODEL_ID).analyze(
        world,
        schedule,
        (operation,),
        max_order=2,
        timeout_s=30,
    )
    discovered = perf_counter()
    if not discovery.assessment.completed or discovery.assessment.unresolved_cases:
        raise RuntimeError(f"signature discovery unresolved: {discovery.assessment}")
    if [cut.activity_ids for cut in discovery.assessment.cut_sets] != [WALLS]:
        raise RuntimeError("expected both walls to be a minimal blocking set")
    debt = discovery.operations[0]
    if debt.status != "confirmed" or debt.baseline.result is None or debt.scheduled.result is None:
        raise RuntimeError(f"signature access debt was not confirmed: {debt.status}")
    verifier = ReplayScheduleVerifier(
        TemporalSimulator(), LatticeMotionPlanner(), SweptMotionVerifier(), model_id=MODEL_ID
    )
    # A shared work zone prevents either wall from completing during transport.
    # With only permanent additions, concurrent presence then blocks the entire move.
    work_zone = Resource(capacity=1, demands={key: 1 for key in (*WALLS, "delivery")})
    rule = BlockingRule(
        initial_world_version=world.version,
        cut=discovery.assessment.cut_sets[0],
        blockers=tuple(Blocker(activity_id=wall) for wall in WALLS),
    )
    optimizer = CpSatScheduleOptimizer(
        verifier,
        Settings(horizon_s=40, fixed_activity_ids=("wall-A", "delivery"), resources=(work_zone,)),
        (rule,),
    )
    repair = optimizer.repair_with_trace(
        world,
        schedule,
        (operation,),
        discovery.assessment,
        (),
        timeout_s=30,
    )
    plan = repair.outcome.plan
    if plan is None:
        raise RuntimeError(f"signature schedule repair failed: {repair.outcome.detail}")
    baseline_starts = {entry.activity.activity_id: entry.start_s for entry in schedule.activities}
    repair_starts = {
        entry.activity.activity_id: entry.start_s for entry in plan.candidate.activities
    }
    objective = repair.iterations[-1].objective
    verified = plan.revalidation.results[0].verification
    finished = perf_counter()
    return {
        "input": "synthetic ground-truth-assisted floor images and synthetic as-built divider",
        "observation_count": len(world.observation_ids),
        "initial_world": world.model_dump(mode="json"),
        "baseline": debt.baseline.result.model_dump(mode="json"),
        "scheduled": debt.scheduled.result.model_dump(mode="json"),
        "debt": debt.status,
        "blocking_sets": [cut.model_dump(mode="json") for cut in discovery.assessment.cut_sets],
        "discovery_planner_calls": discovery.planner_calls,
        "repair": plan.model_dump(mode="json"),
        "benefits": {
            "delivery_shift_s": repair_starts["delivery"] - baseline_starts["delivery"],
            "wall_shifts_s": {wall: repair_starts[wall] - baseline_starts[wall] for wall in WALLS},
            "independent_minimum_clearance_m": verified.minimum_clearance_m if verified else None,
            "weighted_repair_objective": objective.weighted_total if objective else None,
            "physical_optimality": repair.physical_optimality.value,
        },
        "repair_iterations": len(repair.iterations),
        "requires_human_approval": repair.requires_human_approval,
        "runtime_s": {
            "capture_and_fusion": observed - started,
            "discovery": discovered - observed,
            "repair_and_revalidation": finished - discovered,
            "solver": repair.solver_elapsed_s,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="write complete structured evidence to this file"
    )
    args = parser.parse_args()
    if args.output is None:
        with TemporaryDirectory() as directory:
            report = run(Path(directory))
    else:
        captures = args.output.with_suffix(".captures")
        report = run(captures)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Baseline", report["baseline"]["verdict"])
    print("Scheduled", report["scheduled"]["verdict"])
    print("Minimal blocking set", report["blocking_sets"][0]["activity_ids"])
    print("Revalidated", report["repair"]["revalidation"]["results"][0]["verdict"])
    print("Repair benefits", json.dumps(report["benefits"]))
    print("Runtime seconds", json.dumps(report["runtime_s"]))


if __name__ == "__main__":
    main()
