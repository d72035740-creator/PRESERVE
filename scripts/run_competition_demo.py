"""Separated P0 Industrial and P2 Synthetic Switchgear demonstrations.

Produces two strictly separated, provenance-consistent demonstrations:
  1. `industrial_p0_demo`: Actual P0 Blender industrial observations from
     `industrial_testbed/observations/`, reporting exact backend verdicts without
     attaching synthetic occupancy.
  2. `synthetic_p2_demo`: P2 synthetic 2-corridor switchgear investigation and
     persistent `ProposalReview` SQLite workflow with its own synthetic project
     identity, evidence references, and a live `pending_review` proposal.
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

from shapely.geometry import Point as ShpPoint
from shapely.geometry import Polygon as ShpPolygon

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
from preserve.investigations.review import Credential, ProjectAuthority, ProposalReview
from preserve.investigations.workflow import Investigations, audit_investigation
from preserve.perception.rgbd import decode_optical_depth, observe_registered_depth
from preserve.planning import LatticeMotionPlanner
from preserve.project.context import CameraRecord, ProjectContext, canonical_sha, resolve_context
from preserve.schemas import (
    CalibrationEvidence,
    EvidenceReference,
    OccupancyState,
    SpatialObservation,
    UncertaintyReport,
)
from preserve.transport.verify import verify_transport
from preserve.ui.state import build_switchgear_scenario
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene, scene_assumption

OBS_ROOT = Path("industrial_testbed/observations")
CONTEXT_ROOT = Path("industrial_testbed/project_context")
MODEL_ID = "holonomic-se2-v1"

# Local demonstration credentials only — never used for multi-tenant production security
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
    fusion_cfg: FusionConfig,
    *,
    conditional_planar_support: bool = True,
) -> tuple[SpatialObservation, str, str]:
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
    return obs, req.rgb.sha256 or "", req.depth.sha256 or ""


def _fuse_scene(
    scene_name: str,
    stage_dir: Path,
    fusion_cfg: FusionConfig,
    *,
    conditional_planar_support: bool = True,
) -> tuple[Any, list[SpatialObservation]]:
    cams = _scene_cameras(OBS_ROOT / scene_name)
    obs_list = [
        _observe_staged(
            scene_name,
            cam,
            stage_dir / scene_name / cam,
            fusion_cfg,
            conditional_planar_support=conditional_planar_support,
        )[0]
        for cam in cams
    ]
    return ConservativeFusion(fusion_cfg).fuse(tuple(obs_list)), obs_list


def _run_industrial_p0_demo() -> dict[str, Any]:
    """Run actual P0 industrial observations with zero synthetic occupancy mixing."""
    window = datetime(2026, 12, 1, 7, 0, tzinfo=UTC)
    base_ctx = project(CONTEXT_ROOT, window)
    ctx = base_ctx.model_copy(
        update={
            "project_id": "preserve-industrial-p0",
            "fusion": base_ctx.fusion.model_copy(
                update={
                    "scene": base_ctx.fusion.scene.model_copy(
                        update={"valid_until": datetime(2026, 12, 2, 0, 0, tzinfo=UTC)}
                    )
                }
            ),
        }
    )
    op = resolve_context(ctx).operations[0]
    planner = LatticeMotionPlanner()

    with tempfile.TemporaryDirectory(prefix="preserve_p0_demo_") as tmp:
        stage = Path(tmp)
        w1, _ = _fuse_scene("scene_01_baseline", stage, ctx.fusion)
        r1 = planner.assess(MotionQuery(world=w1, operation=op, model_id=MODEL_ID), timeout_s=5.0)
        w2, _ = _fuse_scene("scene_02_wall_a_only", stage, ctx.fusion)
        r2 = planner.assess(MotionQuery(world=w2, operation=op, model_id=MODEL_ID), timeout_s=5.0)
        w3, _ = _fuse_scene("scene_03_wall_b_only", stage, ctx.fusion)
        r3 = planner.assess(MotionQuery(world=w3, operation=op, model_id=MODEL_ID), timeout_s=5.0)
        w4, _ = _fuse_scene("scene_04_collective_blocking", stage, ctx.fusion)
        r4 = planner.assess(MotionQuery(world=w4, operation=op, model_id=MODEL_ID), timeout_s=5.0)
        w5, obs5 = _fuse_scene("scene_05_occluded_observation", stage, ctx.fusion)
        r5 = planner.assess(MotionQuery(world=w5, operation=op, model_id=MODEL_ID), timeout_s=5.0)
        unknown_cells = sum(
            1 for row in w5.occupancy.cells for cell in row if cell is OccupancyState.UNKNOWN
        )

        scene6_cams = _scene_cameras(OBS_ROOT / "scene_06_resolving_observation")
        scene5_cams = set(_scene_cameras(OBS_ROOT / "scene_05_occluded_observation"))
        candidate_cams = [c for c in scene6_cams if c not in scene5_cams] or scene6_cams
        offers = tuple(
            offer(read_metadata(OBS_ROOT, "scene_06_resolving_observation", c)[0])
            for c in candidate_cams
        )
        nbv_report = CounterfactualDVNBV(CounterfactualNBVConfig(planning_timeout_s=2.0)).analyze(
            w5, ctx.schedule, (op,), available_views=offers
        )
        selected_cam = (
            nbv_report.ranked_requests[0].candidate.candidate_id
            if nbv_report.ranked_requests
            else candidate_cams[0]
        )
        sel_obs, sel_rgb_sha, sel_depth_sha = _observe_staged(
            "scene_06_resolving_observation",
            selected_cam,
            stage / "selected" / selected_cam,
            ctx.fusion,
            conditional_planar_support=True,
        )
        w_post = ConservativeFusion(ctx.fusion).fuse((*obs5, sel_obs))
        r_post = planner.assess(
            MotionQuery(world=w_post, operation=op, model_id=MODEL_ID), timeout_s=5.0
        )
        transport_r1 = (
            verify_transport(
                MotionQuery(world=w1, operation=op, model_id=MODEL_ID),
                r1.trajectory,
            )
            if r1.trajectory is not None
            else None
        )

    return {
        "project_id": ctx.project_id,
        "evidence_origin": "industrial_testbed/observations (P0 Blender Cycles renders)",
        "planar_mode": "conditional_planar_support (100mm floor band, excluding 80mm pad)",
        "baseline_verdict": r1.verdict.value,
        "wall_a_only_verdict": r2.verdict.value,
        "wall_b_only_verdict": r3.verdict.value,
        "collective_blocking_verdict": r4.verdict.value,
        "occluded_verdict": r5.verdict.value,
        "occluded_unknown_cells": unknown_cells,
        "recommended_camera": selected_cam,
        "net_decision_value": (
            round(float(nbv_report.ranked_requests[0].net_decision_value), 4)
            if nbv_report.ranked_requests
            else None
        ),
        "selected_observation_id": sel_obs.observation_id,
        "selected_rgb_sha256": sel_rgb_sha,
        "selected_depth_sha256": sel_depth_sha,
        "post_acquisition_verdict": r_post.verdict.value,
        "physical_transport_verdict": (
            transport_r1.verdict if transport_r1 is not None else "UNRESOLVED"
        ),
    }


def _run_synthetic_p2_demo(db_file: Path) -> dict[str, Any]:
    """Run P2 synthetic switchgear investigation & persistent ProposalReview workflow."""
    if db_file.exists():
        db_file.unlink()
    db_file.parent.mkdir(parents=True, exist_ok=True)

    window = datetime(2026, 12, 1, 7, 0, tzinfo=UTC)
    base_ctx = project(CONTEXT_ROOT, window)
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
    sw_fusion = FusionConfig(
        world_id="two-corridor-synthetic",
        floor_plane_id="synthetic-floor-z0",
        grid=sw_grid,
        scene=StaticScene(
            scene_version="synthetic-switchgear-v1",
            valid_from=window,
            valid_until=window + timedelta(hours=2),
        ),
    )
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

    syn_img_ref = EvidenceReference(
        evidence_id="syn-switchgear-cam-01",
        source_uri="urn:preserve:synthetic:two-corridor:cam-01",
        sha256=canonical_sha(sw_world.occupancy),
        description="Synthetic 2-corridor switchgear floor capture (no industrial sensor reuse).",
    )
    syn_cal_ref = EvidenceReference(
        evidence_id="syn-switchgear-cal-01",
        source_uri="urn:preserve:synthetic:two-corridor:cal-01",
        sha256=canonical_sha(sw_grid),
        description="Synthetic floor homography calibration.",
    )
    syn_cal = CalibrationEvidence(
        calibration_id="cal-syn-01",
        frame_id=sw_grid.frame_id,
        floor_plane_id=sw_fusion.floor_plane_id,
        pixel_to_floor_homography=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        evidence=(syn_cal_ref,),
        uncertainty=UncertaintyReport(
            assumptions=("Synthetic floor calibration.",),
            empirical_error_m=0.02,
            sample_count=4,
            evidence=(syn_cal_ref,),
        ),
    )
    sw_obs = SpatialObservation(
        observation_id="obs-syn-switchgear-001",
        frame_id=sw_grid.frame_id,
        captured_at=window,
        image=syn_img_ref,
        calibration=syn_cal,
        floor_occupancy=sw_world.occupancy.model_copy(update={"cells": occ_cells}),
        uncertainty=UncertaintyReport(
            assumptions=(
                scene_assumption(sw_fusion.scene.scene_version),
                "Synthetic 2-corridor switchgear geometry.",
            ),
            empirical_error_m=0.02,
            sample_count=4,
            evidence=(syn_cal_ref,),
        ),
    )
    sw_cam_rec = CameraRecord(
        observation_id=sw_obs.observation_id,
        observed_at=sw_obs.captured_at,
        rgb_sha256=syn_img_ref.sha256,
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
        for d in base_ctx.deliveries
    )
    sw_submittals = tuple(
        s.model_copy(update={"length_m": 0.8, "width_m": 0.6}) for s in base_ctx.submittals
    )
    assert sw_bundle.report is not None
    sw_context = ProjectContext(
        project_id="preserve-switchgear-p2-synthetic",
        title="P2 Synthetic Switchgear Investigation",
        scenario_kind="synthetic_project",
        schedule_epoch=window,
        purchase_orders=base_ctx.purchase_orders,
        submittals=sw_submittals,
        deliveries=sw_deliveries,
        site_plans=base_ctx.site_plans,
        plan_id=base_ctx.plan_id,
        camera_records=(sw_cam_rec,),
        schedule=sw_sched,
        schedule_source=EvidenceReference(
            evidence_id="sched-syn-switchgear",
            source_uri="urn:preserve:synthetic:two-corridor:schedule",
            sha256=canonical_sha(sw_sched),
            description="Synthetic switchgear baseline schedule.",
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
    investigations = Investigations(history)
    inv_inputs = InvestigationInputs(physical=(), offers=())
    inv_digest, run = investigations.run(
        sw_context,
        valid_at=sw_obs.captured_at,
        known_at=datetime.fromisoformat(rev.recorded_at),
        timeout_s=60,
        inputs=inv_inputs,
    )
    audit_issues = audit_investigation(run)
    assert not audit_issues, f"Investigation audit failed: {audit_issues}"

    cert = run.certificate.certificate
    reval = cert.independent_verification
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

    review = ProposalReview(investigations, demo_credentials())
    project_sha = review.configure(
        DEMO_ADMIN_TOKEN,
        ProjectAuthority(context=sw_context, effective_at=sw_obs.captured_at, inputs=inv_inputs),
    )
    proposal = review.create(DEMO_AUTHOR_TOKEN, inv_digest)
    pending_ev = review.transition(DEMO_AUTHOR_TOKEN, proposal.proposal_id, "pending_review")

    approval_rejection: str | None = None
    try:
        review.transition(DEMO_REVIEWER_TOKEN, proposal.proposal_id, "approved")
    except ValueError as exc:
        approval_rejection = str(exc)

    return {
        "project_id": sw_context.project_id,
        "evidence_origin": "Synthetic 2-corridor switchgear fixture (self-contained, no P0 mixing)",
        "database_path": str(db_file),
        "investigation_sha256": inv_digest,
        "certificate_sha256": run.certificate.certificate_sha256,
        "certificate_status": cert.status,
        "evidence_confidence_score": cert.evidence_confidence_score,
        "approval": cert.approval,
        "project_sha256": project_sha,
        "minimal_cut_sets": (
            [list(c.activity_ids) for c in cert.access_debt.cut_sets]
            if cert.access_debt is not None
            else []
        ),
        "repaired_schedule": [
            {"activity_id": a.activity.activity_id, "start_s": a.start_s}
            for a in (reval.schedule.activities if reval is not None else sw_sched.activities)
        ],
        "verifier_id": reval.verifier_id if reval is not None else None,
        "minimum_clearance_m": cert.minimum_clearance_m,
        "physical_transport_verdict": phys_verdict,
        "planar_clearance_m": planar_clr,
        "unresolved_obligations": list(phys_ops[0].unresolved_obligations) if phys_ops else [],
        "proposal_id": proposal.proposal_id,
        "proposal_state": pending_ev.state,
        "approval_attempt_rejected": approval_rejection,
        "credentials_notice": "Local demonstration credentials only (non-production).",
    }


def validate_demo_bundle(bundle: dict[str, Any]) -> tuple[bool, str]:
    """Verify bundle_sha256 and confirm the referenced investigation exists in SQLite."""
    expected_sha = bundle.get("bundle_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return False, "Missing or malformed bundle_sha256."
    payload = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
    actual_sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if actual_sha != expected_sha:
        return False, "Bundle SHA-256 integrity check failed."
    p2 = bundle.get("synthetic_p2_demo")
    if not isinstance(p2, dict):
        return False, "Missing synthetic_p2_demo section."
    db_path = Path(str(p2.get("database_path", "")))
    inv_sha = str(p2.get("investigation_sha256", ""))
    if not db_path.is_file() or len(inv_sha) != 64:
        return False, f"Missing investigation database ({db_path}) or digest."
    try:
        Investigations(EvidenceHistory(db_path)).read(inv_sha)
    except (KeyError, ValueError, OSError) as exc:
        return False, f"Investigation {inv_sha[:12]} unavailable in {db_path}: {exc}"
    return True, "ok"


def run_demo(db_path: Path | None = None, *, output_dir: Path | None = None) -> dict[str, Any]:
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        db_file = output_dir / "competition_demo.sqlite"
    else:
        db_file = db_path or Path("submission/evidence/competition_demo.sqlite")
    p0_demo = _run_industrial_p0_demo()
    p2_demo = _run_synthetic_p2_demo(db_file)
    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "industrial_p0_demo": p0_demo,
        "synthetic_p2_demo": p2_demo,
    }
    payload["bundle_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if output_dir is not None:
        (output_dir / "competition_demo_bundle.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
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
    print(json.dumps({"bundle_sha256": bundle["bundle_sha256"]}))


if __name__ == "__main__":
    main()
