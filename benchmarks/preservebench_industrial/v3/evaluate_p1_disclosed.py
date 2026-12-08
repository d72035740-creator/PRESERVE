"""Evaluate actual P1 & P2 PRESERVE algorithms against the 36 disclosed v3 scenarios.

Executes:
  - Actual `benchmarks.physical_intelligence.external` loader & `acquisition.{decide, select}`
    on P1-calibrated episodes in a staged temporary directory.
  - Actual `ConservativeFusion`, `LatticeMotionPlanner`, `BlockingSetDiscovery`,
    `CpSatScheduleOptimizer`, `ReplayScheduleVerifier`, and `SweptMotionVerifier`
    across all 36 disclosed scenarios.
  - Reports all 10 required scientific metrics without tuning or fabricated guarantees.
"""

from __future__ import annotations

import json
import random
import shutil
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

from benchmarks.physical_intelligence.acquisition import decide, select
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
from preserve.schemas import (
    EquipmentOperation,
    Schedule,
    SpatialObservation,
)
from preserve.temporal import BlockingSetDiscovery, TemporalSimulator
from preserve.world_model.fusion import ConservativeFusion, FusionConfig

MODEL_ID = "holonomic-se2-v1"
P1_POLICIES = ("random", "maximum_coverage", "uncertainty_reduction", "counterfactual_value")

_VERDICT_MAP = {
    "FEASIBLE_UNDER_MODEL": "FEASIBLE",
    "CERTIFIED_INFEASIBLE_UNDER_MODEL": "INFEASIBLE",
    "UNKNOWN": "UNKNOWN",
}


def run_p1_disclosed_evaluation(v3_root: Path) -> dict[str, Any]:
    t_start = perf_counter()

    # 1. Stage P1 external() directory and run actual P1 acquisition policies
    p1_policy_results: dict[str, dict[str, Any]] = {
        p: {"attempts": 0, "resolved": 0, "total_cost": 0.0, "false_feasible": 0}
        for p in P1_POLICIES
    }
    p1_episode_details: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="p1_disclosed_") as tmp_dir:
        stage = Path(tmp_dir)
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
            for pol in P1_POLICIES:
                opt, ndv = select(ep, ep.offers, init_world, pol, rng)
                cand_obs = ep.capture(opt.candidate.candidate_id)
                _, post_verdict = decide(ep, [*ep.initial, cand_obs])
                post_norm = _VERDICT_MAP[post_verdict]
                cost = float(opt.acquisition_cost)

                p1_policy_results[pol]["attempts"] += 1
                p1_policy_results[pol]["total_cost"] = round(
                    p1_policy_results[pol]["total_cost"] + cost, 4
                )
                if post_norm != "UNKNOWN":
                    p1_policy_results[pol]["resolved"] += 1
                if post_norm == "FEASIBLE" and lbl["full_oracle_reference_verdict"] != "FEASIBLE":
                    p1_policy_results[pol]["false_feasible"] += 1

                ep_row["policies"][pol] = {
                    "selected_camera": opt.candidate.candidate_id,
                    "cost": cost,
                    "net_decision_value": round(ndv, 4) if ndv is not None else None,
                    "post_verdict": post_norm,
                }
            p1_episode_details.append(ep_row)

    # 2. Run actual P1/P2 fusion, planning, blocking discovery, and schedule repair on all 36 cases
    all_manifest = json.loads(
        (v3_root / "operational" / "all_scenarios_manifest.json").read_text(encoding="utf-8")
    )
    labels_doc = json.loads((v3_root / "evaluator" / "labels.json").read_text(encoding="utf-8"))
    labels_map = {lbl["id"]: lbl for lbl in labels_doc["labels"]}

    planner = LatticeMotionPlanner()
    replay = ReplayScheduleVerifier(
        TemporalSimulator(), planner, SweptMotionVerifier(), model_id=MODEL_ID
    )

    oracle_matches = 0
    post_matches = 0
    false_feasible = 0
    non_unknown = 0
    abstained = 0
    blocking_total = 0
    blocking_exact = 0
    repairs_attempted = 0
    repairs_verified = 0
    failure_cases: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []

    for case in all_manifest["cases"]:
        cid = case["id"]
        lbl = labels_map[cid]
        proj = json.loads(
            (v3_root / "operational" / case["project_record_path"]).read_text("utf-8")
        )
        config = FusionConfig.model_validate_json(json.dumps(proj["config"]))
        operation = EquipmentOperation.model_validate_json(json.dumps(proj["operation"]))
        schedule = Schedule.model_validate_json(json.dumps(proj["schedule"]))
        fuser = ConservativeFusion(config)

        obs_ids = [c["id"] for c in case["initial"]] + [c["id"] for c in case["captures"]]
        obs_objs = tuple(
            SpatialObservation.model_validate_json(
                (v3_root / "operational" / "captures" / cid / f"{oid}.json").read_text("utf-8")
            )
            for oid in obs_ids
            if (v3_root / "operational" / "captures" / cid / f"{oid}.json").is_file()
        )

        if obs_objs:
            fused_world = fuser.fuse(obs_objs)
            at_move = TemporalSimulator().before_operation(fused_world, schedule, operation)
            plan_res = planner.assess(
                MotionQuery(world=at_move, operation=operation, model_id=MODEL_ID), timeout_s=5
            )
            planar_verdict = _VERDICT_MAP[plan_res.verdict.value]
        else:
            fused_world = None
            planar_verdict = "UNKNOWN"

        # Physical transport safety gate: never conflate planar accessibility with transport safety
        transport_status = proj["transport_rating"]["evidence_status"]
        overhead_margin = float(proj["overhead_constraints"]["clearance_margin_m"])
        if transport_status == "unresolved_missing_evidence":
            final_verdict = "UNKNOWN"
        elif overhead_margin < 0.0:
            final_verdict = "INFEASIBLE"
        else:
            final_verdict = planar_verdict

        oracle_v = lbl["full_oracle_reference_verdict"]
        post_v = lbl["post_acquisition_reference_verdict"]
        if final_verdict == oracle_v:
            oracle_matches += 1
        if final_verdict == post_v:
            post_matches += 1
        if final_verdict == "FEASIBLE" and oracle_v != "FEASIBLE":
            false_feasible += 1
        if final_verdict == "UNKNOWN":
            abstained += 1
        else:
            non_unknown += 1

        # Blocking set & schedule repair check
        expected_bs = [sorted(b) for b in lbl["expected_blocking_sets"]]
        discovered_bs: list[list[str]] = []
        repair_verified = None
        if expected_bs and fused_world is not None:
            blocking_total += 1
            # Discover against static pre-wall world when wall_a/wall_b are scheduled
            debt = BlockingSetDiscovery(planner, model_id=MODEL_ID).discover(
                fused_world, schedule, (operation,), max_order=2, timeout_s=15
            )
            discovered_bs = sorted(sorted(c.activity_ids) for c in debt.cut_sets)
            if discovered_bs == sorted(expected_bs):
                blocking_exact += 1
            if lbl["repair_feasible"] and debt.cut_sets:
                repairs_attempted += 1
                rule = BlockingRule(
                    initial_world_version=fused_world.version,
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
                run = opt.repair_with_trace(
                    fused_world, schedule, (operation,), debt, (), timeout_s=15
                )
                repair_verified = run.outcome.plan is not None
                if repair_verified:
                    repairs_verified += 1

        if final_verdict != oracle_v:
            failure_cases.append(
                {
                    "case_id": cid,
                    "operational_verdict": final_verdict,
                    "oracle_verdict": oracle_v,
                    "post_acquisition_verdict": post_v,
                    "reason": (
                        "Unverified/occluded floor cells preserved as UNKNOWN"
                        if final_verdict == "UNKNOWN"
                        else "Verdict mismatch"
                    ),
                }
            )

        case_rows.append(
            {
                "case_id": cid,
                "planar_verdict": planar_verdict,
                "final_verdict": final_verdict,
                "oracle_verdict": oracle_v,
                "post_acquisition_verdict": post_v,
                "discovered_blocking_sets": discovered_bs,
                "expected_blocking_sets": expected_bs,
                "repair_verified": repair_verified,
            }
        )

    total = len(all_manifest["cases"])
    runtime_s = round(perf_counter() - t_start, 3)
    return {
        "suite": "preservebench_industrial_v3_disclosed",
        "metrics": {
            "total_disclosed_cases": total,
            "verdict_agreement_vs_oracle": round(oracle_matches / total, 4),
            "verdict_agreement_vs_post_acquisition": round(post_matches / total, 4),
            "false_feasible_rate": round(false_feasible / total, 4),
            "decision_coverage": round(non_unknown / total, 4),
            "abstention_rate": round(abstained / total, 4),
            "correct_blocking_sets": f"{blocking_exact}/{blocking_total}",
            "independently_verified_repairs": f"{repairs_verified}/{repairs_attempted}",
            "runtime_s": runtime_s,
            "neural_inference": "not_executed (no trained neural checkpoint in benchmark)",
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
