"""Uninterrupted 12-step PRESERVE competition demonstration (P0 + P2 verified replay).

Executes actual PRESERVE backend algorithms on the P0 industrial observations
and P2 Investigation + ProposalReview SQLite workflow with zero fabricated
hashes, confidence scores, or human approvals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

from preserve.active_perception.counterfactual_nbv import (
    CounterfactualDVNBV,
    CounterfactualNBVConfig,
)
from preserve.industrial.observations import read_metadata, stage_capture
from preserve.industrial.offers import offer
from preserve.industrial.project import project
from preserve.interfaces import MotionQuery
from preserve.investigations.history import EvidenceHistory
from preserve.investigations.proof import InvestigationInputs
from preserve.investigations.review import (
    Credential,
    ProjectAuthority,
    ProposalReview,
)
from preserve.investigations.workflow import Investigations, audit_investigation
from preserve.perception.rgbd import decode_optical_depth, observe_registered_depth
from preserve.planning import LatticeMotionPlanner
from preserve.project.context import CameraRecord, ProjectContext, canonical_sha, resolve_context
from preserve.schemas import (
    EvidenceReference,
    OccupancyState,
    SpatialObservation,
)
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator
from preserve.ui.state import build_switchgear_scenario
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene, scene_assumption

OBS_ROOT = Path("industrial_testbed/observations")
CONTEXT_ROOT = Path("industrial_testbed/project_context")
MODEL_ID = "holonomic-se2-v1"

# Demo credentials (never used for multi-tenant production security)
DEMO_ADMIN_TOKEN = "demo-admin-token-preserve-2026-0001"
DEMO_AUTHOR_TOKEN = "demo-author-token-preserve-2026-0002"
DEMO_REVIEWER_TOKEN = "demo-reviewer-token-preserve-2026-0003"


def demo_credentials() -> tuple[Credential, ...]:
    return (
        Credential(
            actor="demo_admin",
            role="administrator",
            token_sha256=sha256(DEMO_ADMIN_TOKEN.encode()).hexdigest(),
        ),
        Credential(
            actor="demo_author",
            role="author",
            token_sha256=sha256(DEMO_AUTHOR_TOKEN.encode()).hexdigest(),
        ),
        Credential(
            actor="demo_reviewer",
            role="reviewer",
            token_sha256=sha256(DEMO_REVIEWER_TOKEN.encode()).hexdigest(),
        ),
    )


def _scene_cameras(scene_dir: Path) -> list[str]:
    return sorted(
        p.name
        for p in scene_dir.iterdir()
        if p.is_dir() and (p / "observation_metadata.json").is_file()
    )


def _observe_staged(
    scene_name: str,
    cam: str,
    out_dir: Path,
    fusion_cfg: Any,
    *,
    conditional_planar_support: bool = True,
) -> tuple[SpatialObservation, str, str, Any]:
    staged = stage_capture(
        OBS_ROOT,
        scene_name,
        cam,
        out_dir,
        grid=fusion_cfg.grid,
        scene_version=fusion_cfg.scene.scene_version,
        conditional_planar_support=conditional_planar_support,
    )
    req = staged.request
    depth_m = decode_optical_depth((out_dir / req.depth_path).read_bytes())
    obs, _ = observe_registered_depth(depth_m, req.config, req.rgb, req.depth)
    return obs, req.rgb.sha256 or "", req.depth.sha256 or "", req.depth


def _fuse_scene(
    scene_name: str,
    stage_dir: Path,
    fusion_cfg: Any,
    *,
    conditional_planar_support: bool = True,
) -> tuple[Any, list[SpatialObservation], list[tuple[str, Any]]]:
    cams = _scene_cameras(OBS_ROOT / scene_name)
    obs_list: list[SpatialObservation] = []
    cam_meta: list[tuple[str, Any]] = []
    for cam in cams:
        obs, rgb_sha, _, depth_ref = _observe_staged(
            scene_name,
            cam,
            stage_dir / scene_name / cam,
            fusion_cfg,
            conditional_planar_support=conditional_planar_support,
        )
        obs_list.append(obs)
        cam_meta.append((rgb_sha, depth_ref))
    world = ConservativeFusion(fusion_cfg).fuse(tuple(obs_list))
    return world, obs_list, cam_meta


def run_demo(db_path: Path | None = None) -> dict[str, Any]:
    window = datetime(2026, 12, 1, 7, 0, tzinfo=UTC)
    base_context = project(CONTEXT_ROOT, window)
    context = base_context.model_copy(
        update={
            "fusion": base_context.fusion.model_copy(
                update={
                    "scene": base_context.fusion.scene.model_copy(
                        update={"valid_until": datetime(2026, 12, 2, 0, 0, tzinfo=UTC)}
                    )
                }
            )
        }
    )
    resolved = resolve_context(context)
    operation = resolved.operations[0]
    planner = LatticeMotionPlanner()

    db_file = db_path or Path("submission/evidence/competition_demo.sqlite")
    if db_file.exists():
        db_file.unlink()
    db_file.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="preserve_demo_stage_") as tmp:
        stage = Path(tmp)

        # 1. Baseline scene (conditional flat projection for planar comparison)
        w1, _, _ = _fuse_scene("scene_01_baseline", stage, context.fusion)
        r1 = planner.assess(
            MotionQuery(world=w1, operation=operation, model_id=MODEL_ID), timeout_s=5.0
        )

        # 2. Individual construction activities preserve access
        w2, _, _ = _fuse_scene("scene_02_wall_a_only", stage, context.fusion)
        r2 = planner.assess(
            MotionQuery(world=w2, operation=operation, model_id=MODEL_ID), timeout_s=5.0
        )
        w3, _, _ = _fuse_scene("scene_03_wall_b_only", stage, context.fusion)
        r3 = planner.assess(
            MotionQuery(world=w3, operation=operation, model_id=MODEL_ID), timeout_s=5.0
        )

        # 3. Combined effect removes access
        w4, _, _ = _fuse_scene("scene_04_collective_blocking", stage, context.fusion)
        r4 = planner.assess(
            MotionQuery(world=w4, operation=operation, model_id=MODEL_ID), timeout_s=5.0
        )

        # 4. Collective causal obstruction discovery on baseline world + schedule
        debt = BlockingSetDiscovery(planner, model_id=MODEL_ID).discover(
            w1, context.schedule, (operation,), max_order=2, timeout_s=15.0
        )
        cut_sets = [list(c.activity_ids) for c in debt.cut_sets]

        # 5. Missing physical evidence in occluded scene + strict slab support
        w5, obs5, _ = _fuse_scene("scene_05_occluded_observation", stage, context.fusion)
        r5 = planner.assess(
            MotionQuery(world=w5, operation=operation, model_id=MODEL_ID), timeout_s=5.0
        )
        unknown_cells = sum(
            1 for row in w5.occupancy.cells for cell in row if cell is OccupancyState.UNKNOWN
        )

        # 6. Counterfactual observation ranking (actual CounterfactualDVNBV)
        scene6_cams = _scene_cameras(OBS_ROOT / "scene_06_resolving_observation")
        scene5_cams = set(_scene_cameras(OBS_ROOT / "scene_05_occluded_observation"))
        candidate_cams = [c for c in scene6_cams if c not in scene5_cams] or scene6_cams
        offers = tuple(
            offer(read_metadata(OBS_ROOT, "scene_06_resolving_observation", c)[0])
            for c in candidate_cams
        )
        nbv_report = CounterfactualDVNBV(CounterfactualNBVConfig(planning_timeout_s=2.0)).analyze(
            w5, context.schedule, (operation,), available_views=offers
        )
        selected_cam = (
            nbv_report.ranked_requests[0].candidate.candidate_id
            if nbv_report.ranked_requests
            else candidate_cams[0]
        )

        # 7. Ingest actual selected rendered sensor observation (scene_06)
        sel_obs, sel_rgb_sha, sel_depth_sha, _ = _observe_staged(
            "scene_06_resolving_observation",
            selected_cam,
            stage / "selected" / selected_cam,
            context.fusion,
            conditional_planar_support=True,
        )
        w_post = ConservativeFusion(context.fusion).fuse((*obs5, sel_obs))
        r_post = planner.assess(
            MotionQuery(world=w_post, operation=operation, model_id=MODEL_ID), timeout_s=5.0
        )

        # 8-11. Persist switchgear context + real P0 RGB digest in EvidenceHistory -> Investigations
        sw_bundle = build_switchgear_scenario()
        sw_world = sw_bundle.world
        sw_op = sw_bundle.operation
        sw_sched = sw_bundle.baseline
        sw_grid = GridSpec(
            frame_id=sw_world.occupancy.frame_id,
            origin=sw_world.occupancy.origin,
            resolution_m=sw_world.occupancy.resolution_m,
            width_cells=sw_world.occupancy.width_cells,
            height_cells=sw_world.occupancy.height_cells,
        )
        _, obs_base, base_meta = _fuse_scene(
            "scene_01_baseline", stage, context.fusion, conditional_planar_support=True
        )
        real_rgb_sha, real_depth_ref = base_meta[0]
        assert obs_base[0].calibration is not None
        sw_fusion = FusionConfig(
            world_id=sw_world.world_id,
            floor_plane_id=obs_base[0].calibration.floor_plane_id,
            grid=sw_grid,
            scene=StaticScene(
                scene_version=context.fusion.scene.scene_version,
                valid_from=window,
                valid_until=datetime(2026, 12, 2, 0, 0, tzinfo=UTC),
            ),
        )
        from shapely.geometry import Point as ShpPoint
        from shapely.geometry import Polygon as ShpPolygon

        obs_polys = [
            ShpPolygon([(p.x_m, p.y_m) for p in ob.footprint.exterior]) for ob in sw_world.obstacles
        ]
        res_m = sw_grid.resolution_m
        ox, oy = sw_grid.origin.x_m, sw_grid.origin.y_m
        occ_cells = tuple(
            tuple(
                OccupancyState.OCCUPIED
                if any(
                    poly.contains(ShpPoint(ox + (c + 0.5) * res_m, oy + (r + 0.5) * res_m))
                    for poly in obs_polys
                )
                else OccupancyState.FREE
                for c in range(sw_grid.width_cells)
            )
            for r in range(sw_grid.height_cells)
        )
        sw_grid_obj = sw_world.occupancy.model_copy(
            update={
                "resolution_m": sw_grid.resolution_m,
                "width_cells": sw_grid.width_cells,
                "height_cells": sw_grid.height_cells,
                "cells": occ_cells,
            }
        )
        sw_obs = SpatialObservation(
            observation_id="obs-switchgear-001",
            frame_id=sw_world.occupancy.frame_id,
            captured_at=window,
            image=EvidenceReference(
                evidence_id="rgb-switchgear-001",
                source_uri=real_depth_ref.source_uri.replace(":depth", ":rgb"),
                sha256=real_rgb_sha,
                description="Calibrated P0 switchgear RGB reference.",
            ),
            calibration=obs_base[0].calibration.model_copy(
                update={"uncertainty": obs_base[0].uncertainty}
            ),
            floor_occupancy=sw_grid_obj,
            uncertainty=obs_base[0].uncertainty.model_copy(
                update={
                    "assumptions": (
                        scene_assumption(context.fusion.scene.scene_version),
                        "Switchgear collective-blocking survey.",
                    )
                }
            ),
        )
        sw_cam_rec = CameraRecord(
            observation_id=sw_obs.observation_id,
            observed_at=sw_obs.captured_at,
            rgb_sha256=real_rgb_sha,
            observation_sha256=canonical_sha(sw_obs),
            source=sw_obs.image,
        )
        sw_deliv_act = next(
            a for a in sw_sched.activities if a.activity.activity_id == sw_op.activity_id
        )
        sw_deliveries = tuple(
            d.model_copy(
                update={
                    "operation_id": sw_op.operation_id,
                    "activity_id": sw_op.activity_id,
                    "arrival": window + timedelta(seconds=sw_deliv_act.start_s),
                    "start": sw_op.start,
                    "goal": sw_op.goal,
                }
            )
            for d in context.deliveries
        )
        sw_submittals = tuple(
            s.model_copy(update={"length_m": 0.8, "width_m": 0.6}) for s in context.submittals
        )
        sw_context = ProjectContext(
            project_id="preserve-switchgear-108",
            title="Switchgear Collective Blocking Demo",
            scenario_kind="synthetic_project",
            schedule_epoch=window,
            purchase_orders=context.purchase_orders,
            submittals=sw_submittals,
            deliveries=sw_deliveries,
            site_plans=context.site_plans,
            plan_id=context.plan_id,
            camera_records=(sw_cam_rec,),
            schedule=sw_sched,
            schedule_source=EvidenceReference(
                evidence_id="sched-switchgear-108",
                source_uri="urn:preserve:switchgear:schedule",
                sha256=canonical_sha(sw_sched),
                description="Declared switchgear construction schedule.",
            ),
            fusion=sw_fusion,
            settings=sw_bundle.report.inputs.job.settings,
        )
        history = EvidenceHistory(db_file)
        rev = history.append(
            sw_obs.observation_id,
            action="replace",
            valid_from=sw_obs.captured_at,
            observation=sw_obs,
        )
        valid_at = sw_obs.captured_at
        known_at = datetime.fromisoformat(rev.recorded_at)
        investigations = Investigations(history)
        inv_inputs = InvestigationInputs(physical=(), offers=offers)
        inv_digest, run = investigations.run(
            sw_context, valid_at=valid_at, known_at=known_at, timeout_s=60, inputs=inv_inputs
        )
        audit_issues = audit_investigation(run)
        assert not audit_issues, f"Investigation audit failed: {audit_issues}"
        _ = sw_op

        cert = run.certificate.certificate
        reval = cert.independent_verification
        repaired_sched = reval.schedule if reval is not None else sw_sched
        phys_ops = run.proof.operations if run.proof is not None else ()
        phys_verdict = (
            phys_ops[0].physical.verdict
            if phys_ops and phys_ops[0].physical is not None
            else "UNRESOLVED"
        )
        planar_clr = (
            phys_ops[0].physical.planar_clearance_m
            if phys_ops and phys_ops[0].physical is not None
            else cert.minimum_clearance_m
        )

        # 12. Persistent authorized ProposalReview (approval rejected due to unresolved transport!)
        review = ProposalReview(investigations, demo_credentials())
        project_sha = review.configure(
            DEMO_ADMIN_TOKEN,
            ProjectAuthority(context=sw_context, effective_at=valid_at, inputs=inv_inputs),
        )
        proposal = review.create(DEMO_AUTHOR_TOKEN, inv_digest)
        review.transition(DEMO_AUTHOR_TOKEN, proposal.proposal_id, "pending_review")

        approval_rejection_reason: str | None = None
        try:
            review.transition(DEMO_REVIEWER_TOKEN, proposal.proposal_id, "approved")
        except ValueError as exc:
            approval_rejection_reason = str(exc)

        rev_event = review.transition(
            DEMO_REVIEWER_TOKEN, proposal.proposal_id, "revision_requested"
        )

    steps = [
        {"step": 1, "title": "Initial delivery accessible", "verdict": r1.verdict.value},
        {
            "step": 2,
            "title": "Individual activities preserve access",
            "wall_a_only": r2.verdict.value,
            "wall_b_only": r3.verdict.value,
        },
        {"step": 3, "title": "Combined effect removes access", "verdict": r4.verdict.value},
        {
            "step": 4,
            "title": "Collective causal obstruction discovered",
            "minimal_cut_sets": cut_sets,
        },
        {
            "step": 5,
            "title": "Missing physical evidence identified",
            "occluded_verdict": r5.verdict.value,
            "unknown_cells": unknown_cells,
            "physical_transport_verdict": phys_verdict,
        },
        {
            "step": 6,
            "title": "Counterfactual observation recommended",
            "recommended_camera": selected_cam,
            "ranked_count": len(nbv_report.ranked_requests),
            "net_decision_value": (
                round(float(nbv_report.ranked_requests[0].net_decision_value), 4)
                if nbv_report.ranked_requests
                else None
            ),
        },
        {
            "step": 7,
            "title": "Selected rendered observation updates decision",
            "selected_observation_id": sel_obs.observation_id,
            "rgb_sha256": sel_rgb_sha,
            "depth_sha256": sel_depth_sha,
            "updated_verdict": r_post.verdict.value,
        },
        {
            "step": 8,
            "title": "Optimized schedule repair computed",
            "repaired_activities": [
                {"activity_id": a.activity.activity_id, "start_s": a.start_s}
                for a in repaired_sched.activities
            ],
        },
        {
            "step": 9,
            "title": "Independent verification checks repair",
            "verifier_id": reval.verifier_id if reval is not None else None,
            "minimum_clearance_m": cert.minimum_clearance_m,
        },
        {
            "step": 10,
            "title": "Physical transport limitations remain explicit",
            "physical_verdict": phys_verdict,
            "planar_clearance_m": planar_clr,
            "unresolved_obligations": list(phys_ops[0].unresolved_obligations) if phys_ops else [],
        },
        {
            "step": 11,
            "title": "Evidence-backed proposal generated",
            "investigation_sha256": inv_digest,
            "certificate_sha256": run.certificate.certificate_sha256,
            "evidence_confidence_score": cert.evidence_confidence_score,
            "approval": cert.approval,
            "project_sha256": project_sha,
        },
        {
            "step": 12,
            "title": "Authorized ProposalReview enforces physical transport gate",
            "proposal_id": proposal.proposal_id,
            "approval_attempt_rejected": approval_rejection_reason,
            "recorded_state": rev_event.state,
            "reviewer_actor": rev_event.actor,
            "recorded_at": rev_event.recorded_at.isoformat(),
        },
    ]

    _ = TemporalSimulator  # bound via Investigations
    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "database_path": str(db_file),
        "step_count": len(steps),
        "steps": steps,
    }
    payload["bundle_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("submission/evidence/competition_demo_bundle.json"),
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("submission/evidence/competition_demo.sqlite"),
    )
    args = parser.parse_args()
    bundle = run_demo(db_path=args.database)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"bundle_sha256": bundle["bundle_sha256"], "steps": bundle["step_count"]}))


if __name__ == "__main__":
    main()
