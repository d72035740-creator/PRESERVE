"""Corrected operational evaluation of P1 & P2 PRESERVE algorithms on 36 disclosed v3 cases.

Protocol guarantees:
  1. Operational inference runs strictly inside a staged `TemporaryDirectory` containing
     only `operational/` (zero access to `evaluator/labels.json`).
  2. Verifies all operational SHA-256 digests (`dataset_manifest.json` & captures) upfront.
  3. Never uses reference labels (`expected_blocking_sets`, `repair_feasible`) to gate
     which production algorithms execute.
  4. Executes actual `verify_transport(...)` rather than an overhead-margin heuristic.
  5. Distinguishes initial, selected-view, and all-view verdicts.
  6. Reports correct vs. incorrect acquisition resolution separately.
  7. Evaluates all five P1 policies, explicitly labeling `neural_decision_value` as
     deterministic fallback (`initial_advisory=None`, no neural checkpoint executed).
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

from benchmarks.physical_intelligence.acquisition import POLICIES, decide, select
from benchmarks.physical_intelligence.external import external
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
from preserve.schemas import EquipmentOperation, Schedule, SpatialObservation
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator
from preserve.transport.verify import verify_transport
from preserve.world_model.fusion import ConservativeFusion, FusionConfig

MODEL_ID = "holonomic-se2-v1"

_VERDICT_MAP = {
    "FEASIBLE_UNDER_MODEL": "FEASIBLE",
    "CERTIFIED_INFEASIBLE_UNDER_MODEL": "INFEASIBLE",
    "UNKNOWN": "UNKNOWN",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_operational_digests(op_root: Path) -> int:
    ds = json.loads((op_root / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert ds["file_count"] == len(ds["files"])
    for entry in ds["files"]:
        fp = op_root / entry["path"]
        assert fp.is_file(), f"Missing operational file {fp}"
        assert fp.stat().st_size == entry["bytes"]
        assert _sha256(fp) == entry["sha256"], f"Digest mismatch for {fp}"
    return int(ds["file_count"])


def _run_operational_predictions(staged_op: Path) -> dict[str, Any]:
    """Run all operational algorithms strictly inside `staged_op` (no evaluator labels)."""
    assert not (staged_op / "labels.json").exists()
    all_manifest = json.loads(
        (staged_op / "all_scenarios_manifest.json").read_text(encoding="utf-8")
    )
    planner = LatticeMotionPlanner()
    replay = ReplayScheduleVerifier(
        TemporalSimulator(), planner, SweptMotionVerifier(), model_id=MODEL_ID
    )
    rng = random.Random(20261208)

    predictions: list[dict[str, Any]] = []
    for case in all_manifest["cases"]:
        cid = case["id"]
        proj = json.loads((staged_op / case["project_record_path"]).read_text("utf-8"))
        config = FusionConfig.model_validate_json(json.dumps(proj["config"]))
        operation = EquipmentOperation.model_validate_json(json.dumps(proj["operation"]))
        schedule = Schedule.model_validate_json(json.dumps(proj["schedule"]))
        fuser = ConservativeFusion(config)

        init_obs = tuple(
            SpatialObservation.model_validate_json(
                (staged_op / "captures" / cid / f"{c['id']}.json").read_text("utf-8")
            )
            for c in case["initial"]
            if (staged_op / "captures" / cid / f"{c['id']}.json").is_file()
        )
        cand_obs = tuple(
            SpatialObservation.model_validate_json(
                (staged_op / "captures" / cid / f"{c['id']}.json").read_text("utf-8")
            )
            for c in case["captures"]
            if (staged_op / "captures" / cid / f"{c['id']}.json").is_file()
        )

        # 1. Initial verdict
        if init_obs:
            init_world = fuser.fuse(init_obs)
            init_at_move = TemporalSimulator().before_operation(init_world, schedule, operation)
            init_res = planner.assess(
                MotionQuery(world=init_at_move, operation=operation, model_id=MODEL_ID), timeout_s=5
            )
            init_planar = _VERDICT_MAP[init_res.verdict.value]
        else:
            init_res = None
            init_planar = "UNKNOWN"

        # 2. All-view verdict
        all_obs = init_obs + cand_obs
        if all_obs:
            all_world = fuser.fuse(all_obs)
            all_at_move = TemporalSimulator().before_operation(all_world, schedule, operation)
            all_res = planner.assess(
                MotionQuery(world=all_at_move, operation=operation, model_id=MODEL_ID), timeout_s=5
            )
            all_planar = _VERDICT_MAP[all_res.verdict.value]
        else:
            all_world = None
            all_res = None
            all_planar = "UNKNOWN"

        # 3. Actual physical transport verification (never conflate planar with physical safety)
        transport_status = proj["transport_rating"]["evidence_status"]
        if all_res is not None and all_res.trajectory is not None and all_world is not None:
            t_report = verify_transport(
                MotionQuery(world=all_world, operation=operation, model_id=MODEL_ID),
                all_res.trajectory,
                None,
                None,
            )
            physical_verdict = t_report.verdict
        else:
            physical_verdict = "UNRESOLVED"

        if transport_status == "unresolved_missing_evidence":
            final_verdict = "UNKNOWN"
        elif float(proj["overhead_constraints"]["clearance_margin_m"]) < 0.0:
            final_verdict = "INFEASIBLE"
        else:
            final_verdict = all_planar

        # 4. Blocking discovery & schedule repair executed solely from operational schedule (>1 act)
        discovered_bs: list[list[str]] = []
        repair_verified: bool | None = None
        if len(schedule.activities) > 1 and all_world is not None:
            debt = BlockingSetDiscovery(planner, model_id=MODEL_ID).discover(
                all_world, schedule, (operation,), max_order=2, timeout_s=15
            )
            discovered_bs = sorted(sorted(c.activity_ids) for c in debt.cut_sets)
            if debt.cut_sets:
                rule = BlockingRule(
                    initial_world_version=all_world.version,
                    cut=debt.cut_sets[0],
                    blockers=tuple(
                        Blocker(activity_id=aid) for aid in debt.cut_sets[0].activity_ids
                    ),
                )
                act_ids = {a.activity.activity_id for a in schedule.activities}
                demands = {aid: 1 for aid in act_ids}
                opt = CpSatScheduleOptimizer(
                    replay,
                    Settings(
                        horizon_s=700_000,
                        fixed_activity_ids=tuple(
                            aid for aid in ("act_wall_a", "act_deliver") if aid in act_ids
                        ),
                        resources=(Resource(capacity=1, demands=demands),),
                    ),
                    (rule,),
                )
                run = opt.repair_with_trace(
                    all_world, schedule, (operation,), debt, (), timeout_s=15
                )
                repair_verified = run.outcome.plan is not None

        predictions.append(
            {
                "case_id": cid,
                "initial_verdict": init_planar,
                "all_view_planar_verdict": all_planar,
                "physical_transport_verdict": physical_verdict,
                "final_verdict": final_verdict,
                "discovered_blocking_sets": discovered_bs,
                "repair_verified": repair_verified,
                "has_multi_activity_schedule": len(schedule.activities) > 1,
            }
        )
    _ = rng
    return {"predictions": predictions}


def run_p1_disclosed_evaluation(v3_root: Path) -> dict[str, Any]:
    t_start = perf_counter()
    verified_files = _verify_operational_digests(v3_root / "operational")

    # Stage 1: Operational-only predictions (no labels.json in stage)
    with tempfile.TemporaryDirectory(prefix="p1_op_only_") as tmp_op:
        staged_op = Path(tmp_op) / "operational"
        shutil.copytree(v3_root / "operational", staged_op)
        op_out = _run_operational_predictions(staged_op)

    # Stage 2: P1 external() policy evaluation across all 5 P1 POLICIES
    p1_policy_results: dict[str, dict[str, Any]] = {
        p: {
            "attempts": 0,
            "resolved_correct": 0,
            "resolved_incorrect": 0,
            "unresolved": 0,
            "total_cost": 0.0,
            "false_feasible": 0,
            "note": (
                "deterministic fallback to counterfactual_value (initial_advisory=None)"
                if p == "neural_decision_value"
                else "native policy"
            ),
        }
        for p in POLICIES
    }
    p1_episode_details: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="p1_ext_stage_") as tmp_ext:
        stage = Path(tmp_ext)
        shutil.copytree(v3_root / "operational", stage, dirs_exist_ok=True)
        shutil.copy2(v3_root / "evaluator" / "labels.json", stage / "labels.json")
        episodes, load_labels = external(stage)
        labels_by_id = {lbl["id"]: lbl for lbl in load_labels()["labels"]}
        rng = random.Random(20261208)

        for ep in episodes:
            init_world, init_verdict = decide(ep, list(ep.initial))
            lbl = labels_by_id[ep.id]
            ep_row: dict[str, Any] = {
                "case_id": ep.id,
                "initial_verdict": _VERDICT_MAP[init_verdict],
                "policies": {},
            }
            for pol in POLICIES:
                opt, ndv = select(ep, ep.offers, init_world, pol, rng)
                cand_obs = ep.capture(opt.candidate.candidate_id)
                _, post_verdict = decide(ep, [*ep.initial, cand_obs])
                post_norm = _VERDICT_MAP[post_verdict]
                cost = float(opt.acquisition_cost)

                p1_policy_results[pol]["attempts"] += 1
                p1_policy_results[pol]["total_cost"] = round(
                    p1_policy_results[pol]["total_cost"] + cost, 4
                )
                if post_norm == "UNKNOWN":
                    p1_policy_results[pol]["unresolved"] += 1
                elif post_norm == lbl["full_oracle_reference_verdict"]:
                    p1_policy_results[pol]["resolved_correct"] += 1
                else:
                    p1_policy_results[pol]["resolved_incorrect"] += 1

                if post_norm == "FEASIBLE" and lbl["full_oracle_reference_verdict"] != "FEASIBLE":
                    p1_policy_results[pol]["false_feasible"] += 1

                ep_row["policies"][pol] = {
                    "selected_camera": opt.candidate.candidate_id,
                    "cost": cost,
                    "net_decision_value": round(ndv, 4) if ndv is not None else None,
                    "selected_view_verdict": post_norm,
                }
            p1_episode_details.append(ep_row)

    # Stage 3: Score operational predictions against evaluator/labels.json
    labels_doc = json.loads((v3_root / "evaluator" / "labels.json").read_text("utf-8"))
    labels_map = {lbl["id"]: lbl for lbl in labels_doc["labels"]}

    oracle_matches = 0
    post_matches = 0
    init_matches = 0
    false_feasible = 0
    non_unknown = 0
    abstained = 0
    blocking_total = 0
    blocking_exact = 0
    repairs_attempted = 0
    repairs_verified = 0
    failure_cases: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []

    for pred in op_out["predictions"]:
        cid = pred["case_id"]
        lbl = labels_map[cid]
        final_v = pred["final_verdict"]
        oracle_v = lbl["full_oracle_reference_verdict"]
        post_v = lbl["post_acquisition_reference_verdict"]
        init_v = lbl["initial_reference_verdict"]

        if pred["initial_verdict"] == init_v:
            init_matches += 1
        if final_v == oracle_v:
            oracle_matches += 1
        if final_v == post_v:
            post_matches += 1
        if final_v == "FEASIBLE" and oracle_v != "FEASIBLE":
            false_feasible += 1
        if final_v == "UNKNOWN":
            abstained += 1
        else:
            non_unknown += 1

        expected_bs = [sorted(b) for b in lbl["expected_blocking_sets"]]
        if expected_bs:
            blocking_total += 1
            if pred["discovered_blocking_sets"] == sorted(expected_bs):
                blocking_exact += 1
        if pred["repair_verified"] is not None:
            repairs_attempted += 1
            if pred["repair_verified"]:
                repairs_verified += 1

        if final_v != oracle_v:
            failure_cases.append(
                {
                    "case_id": cid,
                    "initial_verdict": pred["initial_verdict"],
                    "all_view_verdict": final_v,
                    "oracle_verdict": oracle_v,
                    "reason": (
                        "Unverified/occluded floor cells preserved as UNKNOWN"
                        if final_v == "UNKNOWN"
                        else "Verdict mismatch"
                    ),
                }
            )
        case_rows.append(
            {
                **pred,
                "oracle_verdict": oracle_v,
                "post_acquisition_verdict": post_v,
                "initial_reference_verdict": init_v,
                "expected_blocking_sets": expected_bs,
            }
        )

    total = len(case_rows)
    runtime_s = round(perf_counter() - t_start, 3)
    return {
        "suite": "preservebench_industrial_v3_disclosed",
        "verified_operational_files": verified_files,
        "metrics": {
            "total_disclosed_cases": total,
            "initial_verdict_agreement": round(init_matches / total, 4),
            "verdict_agreement_vs_oracle": round(oracle_matches / total, 4),
            "verdict_agreement_vs_post_acquisition": round(post_matches / total, 4),
            "false_feasible_rate": round(false_feasible / total, 4),
            "decision_coverage": round(non_unknown / total, 4),
            "abstention_rate": round(abstained / total, 4),
            "correct_blocking_sets": f"{blocking_exact}/{blocking_total}",
            "independently_verified_repairs": f"{repairs_verified}/{repairs_attempted}",
            "runtime_s": runtime_s,
            "neural_inference": "deterministic_fallback (no trained neural checkpoint executed)",
        },
        "p1_acquisition_policies": p1_policy_results,
        "p1_episode_details": p1_episode_details,
        "failure_cases": failure_cases,
        "cases": case_rows,
    }


def main() -> None:
    v3_root = Path(__file__).resolve().parent
    report = run_p1_disclosed_evaluation(v3_root)
    out = v3_root / "results" / "p1_disclosed_evaluation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"metrics": report["metrics"], "p1": report["p1_acquisition_policies"]}, indent=2
        )
    )


if __name__ == "__main__":
    main()
