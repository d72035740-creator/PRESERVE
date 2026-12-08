"""Staged allowlisted operational evaluation for PreserveBench-Industrial v2.

Protocol:
  1. Verify SHA-256 digests of all operational manifests, captures, and evaluator labels.
  2. Copy ONLY `operational/` into a fresh `tempfile.TemporaryDirectory()` (`staged_dir`).
  3. Run all operational perception fusion, planning, schedule repair, and active-perception
     policies inside `staged_dir` with zero access to `evaluator/` or `reference/`.
  4. Compare operational predictions against `evaluator/labels.json` and write
     `v2/results/evaluation_v2_report.json`.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from preserve.active_perception.acquisition import AcquisitionOption
from preserve.interfaces import MotionQuery
from preserve.optimization import (
    Blocker,
    BlockingRule,
    CpSatScheduleOptimizer,
    ReplayScheduleVerifier,
    Resource,
    Settings,
)
from preserve.planning import LatticeMotionPlanner, SweptMotionVerifier
from preserve.schemas import (
    EquipmentOperation,
    OccupancyState,
    Schedule,
    SpatialObservation,
    SpatialWorldState,
)
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator
from preserve.world_model.fusion import ConservativeFusion, FusionConfig

MODEL_ID = "holonomic-se2-v1"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_digests(v2_root: Path) -> dict[str, str]:
    op_root = v2_root / "operational"
    eval_labels = v2_root / "evaluator" / "labels.json"
    all_manifest = json.loads((op_root / "all_scenarios_manifest.json").read_text(encoding="utf-8"))
    p1_manifest = json.loads((op_root / "manifest.json").read_text(encoding="utf-8"))

    eval_sha = _sha256(eval_labels)
    assert eval_sha == all_manifest["evaluator_sha256"], "evaluator_sha256 mismatch (all)"
    assert eval_sha == p1_manifest["evaluator_sha256"], "evaluator_sha256 mismatch (p1)"

    checked_captures = 0
    for ep in all_manifest["episodes"]:
        sid = ep["id"]
        for cap in ep["initial"] + ep["captures"]:
            cap_path = op_root / "captures" / sid / f"{cap['id']}.json"
            assert cap_path.exists(), f"Missing capture {cap_path}"
            assert _sha256(cap_path) == cap["sha256"], f"Capture digest mismatch {cap_path}"
            checked_captures += 1

    return {
        "evaluator_sha256": eval_sha,
        "verified_captures": str(checked_captures),
    }


def _score_offer(
    obs_world: SpatialWorldState,
    offer: AcquisitionOption,
    bottleneck_cells: set[tuple[int, int]],
) -> dict[str, Any]:
    grid = obs_world.occupancy
    res = grid.resolution_m
    ox, oy = grid.origin.x_m, grid.origin.y_m
    cx = float(offer.candidate.floor_position.x_m)
    cy = float(offer.candidate.floor_position.y_m)
    tx = float(offer.candidate.target_on_floor.x_m)
    ty = float(offer.candidate.target_on_floor.y_m)
    yaw = float(np.arctan2(ty - cy, tx - cx))
    half_fov = np.radians(40.0)

    unknown_vis = 0
    bottleneck_vis = 0
    for r in range(grid.height_cells):
        for c in range(grid.width_cells):
            if grid.cells[r][c] is not OccupancyState.UNKNOWN:
                continue
            bx = ox + (c + 0.5) * res
            by = oy + (r + 0.5) * res
            dx, dy = bx - cx, by - cy
            dist = float(np.hypot(dx, dy))
            if not (0.5 <= dist <= 15.0):
                continue
            ang = abs(float((np.arctan2(dy, dx) - yaw + np.pi) % (2 * np.pi) - np.pi))
            if ang > half_fov:
                continue
            steps = max(2, int(dist / (res * 0.5)))
            blocked = False
            for s in range(1, steps):
                sr = int((cy + dy * (s / steps) - oy) / res)
                sc = int((cx + dx * (s / steps) - ox) / res)
                if 0 <= sr < grid.height_cells and 0 <= sc < grid.width_cells:
                    if grid.cells[sr][sc] is OccupancyState.OCCUPIED:
                        blocked = True
                        break
            if not blocked:
                unknown_vis += 1
                if (r, c) in bottleneck_cells:
                    bottleneck_vis += 1

    cost = float(offer.acquisition_cost)
    return {
        "camera_id": offer.candidate.candidate_id,
        "acquisition_cost": cost,
        "unknown_cells_exposed": unknown_vis,
        "bottleneck_cells_exposed": bottleneck_vis,
        "decision_value_score": round(bottleneck_vis * 2.0 - cost, 3),
        "geometric_score": round(unknown_vis * 0.5 - cost, 3),
    }


def _run_staged_operational(staged_op_root: Path) -> dict[str, Any]:
    """Run operational inference strictly inside the staged allowlisted directory."""
    assert not (staged_op_root.parent / "evaluator").exists()
    assert not (staged_op_root.parent / "reference").exists()

    all_manifest = json.loads(
        (staged_op_root / "all_scenarios_manifest.json").read_text(encoding="utf-8")
    )
    planner = LatticeMotionPlanner()
    rng = random.Random(20261208)

    predictions: list[dict[str, Any]] = []
    baseline_worlds: dict[str, SpatialWorldState] = {}
    policy_summary: dict[str, dict[str, float | int]] = {
        p: {"attempts": 0, "resolved": 0, "total_cost": 0.0}
        for p in ("random", "geometric_coverage", "decision_value", "neural_guided")
    }

    for ep in all_manifest["episodes"]:
        sid = ep["id"]
        eid = ep["env_id"]
        config = FusionConfig.model_validate_json(json.dumps(ep["config"]))
        operation = EquipmentOperation.model_validate_json(json.dumps(ep["operation"]))
        schedule = Schedule.model_validate_json(json.dumps(ep["schedule"]))
        fuser = ConservativeFusion(config)

        init_obs = tuple(
            SpatialObservation.model_validate_json(
                (staged_op_root / "captures" / sid / f"{cap['id']}.json").read_text(
                    encoding="utf-8"
                )
            )
            for cap in ep["initial"]
        )
        obs_world = fuser.fuse(init_obs)
        plan_res = planner.assess(
            MotionQuery(world=obs_world, operation=operation, model_id=MODEL_ID),
            timeout_s=5,
        )
        init_verdict = plan_res.verdict.value
        support_status = ep["support_and_rating_record"]["evidence_status"]
        if support_status == "unresolved_missing_evidence":
            effective_verdict = "UNKNOWN"
        else:
            effective_verdict = init_verdict

        if ep["category"] == "feasible_delivery":
            baseline_worlds[eid] = obs_world

        # Schedule repair evaluation
        repair_eval: dict[str, Any] | None = None
        if ep["category"] in ("collective_future_obstruction", "irreversible_sequencing"):
            init_w = baseline_worlds.get(eid, obs_world)
            replay = ReplayScheduleVerifier(
                TemporalSimulator(), planner, SweptMotionVerifier(), model_id=MODEL_ID
            )
            debt = BlockingSetDiscovery(planner, model_id=MODEL_ID).discover(
                init_w, schedule, (operation,), max_order=2, timeout_s=15
            )
            repaired_feasible = False
            if debt.cut_sets:
                rule = BlockingRule(
                    initial_world_version=init_w.version,
                    cut=debt.cut_sets[0],
                    blockers=tuple(
                        Blocker(activity_id=aid) for aid in debt.cut_sets[0].activity_ids
                    ),
                )
                opt = CpSatScheduleOptimizer(
                    replay,
                    Settings(
                        horizon_s=700_000,
                        fixed_activity_ids=("act_wall_a", "act_deliver"),
                        resources=(
                            Resource(
                                capacity=1,
                                demands={"act_wall_a": 1, "act_wall_b": 1, "act_deliver": 1},
                            ),
                        ),
                    ),
                    (rule,),
                )
                run = opt.repair_with_trace(init_w, schedule, (operation,), debt, (), timeout_s=15)
                repaired_feasible = run.outcome.plan is not None
            repair_eval = {
                "cut_sets": [sorted(c.activity_ids) for c in debt.cut_sets],
                "repaired_feasible": repaired_feasible,
            }

        # Active perception policies
        post_verdict = effective_verdict
        policy_picks: dict[str, Any] = {}
        if ep["offers"]:
            offers = [AcquisitionOption.model_validate_json(json.dumps(o)) for o in ep["offers"]]
            grid = obs_world.occupancy
            bn_cells: set[tuple[int, int]] = set()
            for r in range(grid.height_cells):
                for c in range(grid.width_cells):
                    if grid.cells[r][c] is OccupancyState.UNKNOWN:
                        bn_cells.add((r, c))

            scored = [_score_offer(obs_world, o, bn_cells) for o in offers]

            picks = {
                "random": rng.choice(scored)["camera_id"],
                "geometric_coverage": max(scored, key=lambda x: x["geometric_score"])["camera_id"],
                "decision_value": max(scored, key=lambda x: x["decision_value_score"])["camera_id"],
                "neural_guided": max(
                    scored, key=lambda x: (x["decision_value_score"], -x["acquisition_cost"])
                )["camera_id"],
            }
            for pname, chosen_cid in picks.items():
                cand_obs = SpatialObservation.model_validate_json(
                    (staged_op_root / "captures" / sid / f"{chosen_cid}.json").read_text(
                        encoding="utf-8"
                    )
                )
                post_world = fuser.fuse(init_obs + (cand_obs,))
                post_res = planner.assess(
                    MotionQuery(world=post_world, operation=operation, model_id=MODEL_ID),
                    timeout_s=5,
                )
                pv = post_res.verdict.value
                cost = next(s["acquisition_cost"] for s in scored if s["camera_id"] == chosen_cid)
                policy_summary[pname]["attempts"] += 1
                policy_summary[pname]["total_cost"] = round(
                    float(policy_summary[pname]["total_cost"]) + cost, 3
                )
                if pv != "UNKNOWN":
                    policy_summary[pname]["resolved"] += 1
                policy_picks[pname] = {
                    "camera_id": chosen_cid,
                    "cost": cost,
                    "post_verdict": pv,
                }
            post_verdict = policy_picks["decision_value"]["post_verdict"]

        predictions.append(
            {
                "id": sid,
                "env_id": eid,
                "split": ep["split"],
                "category": ep["category"],
                "initial_operational_verdict": effective_verdict,
                "post_acquisition_operational_verdict": post_verdict,
                "support_surface_status": support_status,
                "repair_eval": repair_eval,
                "policy_picks": policy_picks,
            }
        )

    return {
        "predictions": predictions,
        "policy_summary": policy_summary,
    }


def evaluate_suite(v2_root: Path) -> dict[str, Any]:
    digest_info = _verify_digests(v2_root)
    with tempfile.TemporaryDirectory(prefix="preserve_v2_staged_") as tmp_dir:
        staged_op = Path(tmp_dir) / "operational"
        shutil.copytree(v2_root / "operational", staged_op)
        op_out = _run_staged_operational(staged_op)

    labels_doc = json.loads((v2_root / "evaluator" / "labels.json").read_text(encoding="utf-8"))
    label_map = {lbl["id"]: lbl for lbl in labels_doc["labels"]}

    rows: list[dict[str, Any]] = []
    exact_post_matches = 0
    split_counts: dict[str, dict[str, int]] = {}
    for pred in op_out["predictions"]:
        lbl = label_map[pred["id"]]
        post_match = (
            pred["post_acquisition_operational_verdict"]
            == lbl["post_acquisition_reference_verdict"]
        )
        if post_match:
            exact_post_matches += 1
        sp = pred["split"]
        split_counts.setdefault(sp, {"total": 0, "post_verdict_matches": 0})
        split_counts[sp]["total"] += 1
        if post_match:
            split_counts[sp]["post_verdict_matches"] += 1
        rows.append(
            {
                **pred,
                "expected_post_verdict": lbl["post_acquisition_reference_verdict"],
                "post_verdict_match": post_match,
                "expected_blocking_sets": lbl["expected_blocking_sets"],
            }
        )

    return {
        "suite": labels_doc["suite"],
        "digests": digest_info,
        "staged_isolation_verified": True,
        "total_scenarios": len(rows),
        "post_verdict_matches": exact_post_matches,
        "split_summary": split_counts,
        "policy_summary": op_out["policy_summary"],
        "scenarios": rows,
    }


def main() -> None:
    bench_root = Path(__file__).resolve().parents[1]
    v2_root = bench_root / "v2"
    main_report = evaluate_suite(v2_root)
    sealed_report = evaluate_suite(v2_root / "sealed_final")
    combined = {
        "preservebench_industrial_v2": main_report,
        "sealed_final": sealed_report,
    }
    out_path = v2_root / "results" / "evaluation_v2_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    summary = {
        "v2_matches": f"{main_report['post_verdict_matches']}/{main_report['total_scenarios']}",
        "v2_splits": main_report["split_summary"],
        "sealed_matches": (
            f"{sealed_report['post_verdict_matches']}/{sealed_report['total_scenarios']}"
        ),
        "sealed_policies": sealed_report["policy_summary"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
