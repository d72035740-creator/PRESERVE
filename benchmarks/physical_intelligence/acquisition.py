"""Paired acquisition experiment. Scoring labels are accessed after all policy runs."""

import argparse
import itertools
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from preserve.active_perception.acquisition import AcquisitionOption
from preserve.active_perception.counterfactual_nbv import (
    CounterfactualDVNBV,
    CounterfactualNBVConfig,
)
from preserve.active_perception.visibility import FloorVisibility
from preserve.interfaces import MotionQuery
from preserve.perception.depth_advisory import DepthAdvisory
from preserve.planning import LatticeMotionPlanner
from preserve.schemas import EquipmentOperation, OccupancyState, Schedule, SpatialObservation
from preserve.temporal import TemporalSimulator
from preserve.world_model.fusion import ConservativeFusion, FusionConfig

POLICIES = (
    "random",
    "maximum_coverage",
    "uncertainty_reduction",
    "counterfactual_value",
    "neural_decision_value",
)
FREE = "FEASIBLE_UNDER_MODEL"
BLOCKED = "CERTIFIED_INFEASIBLE_UNDER_MODEL"
UNKNOWN = "UNKNOWN"
LOSS = {"unresolved": 12, "false_feasible": 100, "false_infeasible": 30}


@dataclass(frozen=True)
class Episode:
    id: str
    suite: str
    config: FusionConfig
    initial: tuple[SpatialObservation, ...]
    operation: EquipmentOperation
    schedule: Schedule
    offers: tuple[AcquisitionOption, ...]
    capture: Callable[[str], SpatialObservation]
    initial_advisory: DepthAdvisory | None = None
    planning_timeout: float = 2.0


def decide(case: Episode, observations: list[SpatialObservation]):
    world = ConservativeFusion(case.config).fuse(tuple(observations))
    at_move = TemporalSimulator().before_operation(world, case.schedule, case.operation)
    query = MotionQuery(world=at_move, operation=case.operation, model_id="holonomic-se2-v1")
    result = LatticeMotionPlanner().assess(query, timeout_s=5)
    return world, result.verdict.value


def select(case, menu, world, policy, rng):
    if policy == "random":
        return rng.choice(menu), None
    if policy in POLICIES[-2:]:
        report = CounterfactualDVNBV(
            CounterfactualNBVConfig(planning_timeout_s=case.planning_timeout)
        ).analyze(
            world,
            case.schedule,
            (case.operation,),
            available_views=tuple(menu),
            neural_advisory=case.initial_advisory if policy == "neural_decision_value" else None,
        )
        if report.ranked_requests:
            top = report.ranked_requests[0]
            return next(x for x in menu if x.candidate == top.candidate), top.net_decision_value
        return min(menu, key=lambda x: x.candidate.candidate_id), None
    visibility = FloorVisibility.from_world(world)
    all_cells = tuple(
        (r, c)
        for r, row in enumerate(world.occupancy.cells)
        for c, state in enumerate(row)
        if policy == "maximum_coverage" or state is OccupancyState.UNKNOWN
    )
    scores = {}
    for option in menu:
        camera = option.candidate.floor_position
        if option.calibration is None:
            raise ValueError("coverage baselines require calibrated offers")
        coverage = visibility.classify((camera.x_m, camera.y_m), option.calibration, all_cells)
        score = (
            len(all_cells) - len(coverage.outside_frame)
            if policy == "maximum_coverage"
            else len(coverage.confirmed) + 0.5 * len(coverage.through_unknown)
        )
        scores[option.candidate.candidate_id] = score
    winner = min(menu, key=lambda x: (-scores[x.candidate.candidate_id], x.candidate.candidate_id))
    return winner, scores[winner.candidate.candidate_id]


def replay(case: Episode, policy: str, budget: int, seed: int) -> dict[str, Any]:
    started = perf_counter()
    rng = random.Random(f"{seed}:{case.id}")
    obs = list(case.initial)
    world, verdict = decide(case, obs)
    selection = []
    cost = 0.0
    menu = list(case.offers)
    while verdict == UNKNOWN and menu and len(selection) < budget:
        option, score = select(case, menu, world, policy, rng)
        menu.remove(option)
        name = option.candidate.candidate_id
        obs.append(case.capture(name))
        cost += option.acquisition_cost
        world, verdict = decide(case, obs)
        selection.append(
            {"id": name, "score": score, "verdict": verdict, "cost": option.acquisition_cost}
        )
    return {
        "verdict": verdict,
        "selection": selection,
        "observations": len(selection),
        "acquisition_cost": cost,
        "runtime_s": perf_counter() - started,
    }


def decision_loss(verdict: str, label: str) -> int:
    if verdict == label:
        return 0
    if verdict == UNKNOWN:
        return LOSS["unresolved"]
    return LOSS["false_feasible"] if verdict == FREE else LOSS["false_infeasible"]


def oracle_loss(case: Episode, label: str, budget: int) -> float:
    """Retrospective per-case minimum under an identical acquisition budget and stopping rule."""
    _, initial = decide(case, list(case.initial))
    best = decision_loss(initial, label)
    observations = {}
    trials = {(): initial}
    costs = {option.candidate.candidate_id: option.acquisition_cost for option in case.offers}
    for n in range(1, min(budget, len(costs)) + 1):
        for prefix in itertools.permutations(costs, n):
            if trials.get(prefix[:-1]) != UNKNOWN:
                continue
            for key in prefix:
                if key not in observations:
                    observations[key] = case.capture(key)
            _, verdict = decide(case, [*case.initial, *(observations[key] for key in prefix)])
            trials[prefix] = verdict
            best = min(best, sum(costs[key] for key in prefix) + decision_loss(verdict, label))
    return best


def interval(values, draws, rng):
    if len(values) < 2:
        return None
    values = tuple(values)
    sample = sorted(mean(rng.choices(values, k=len(values))) for _ in range(draws))
    return [sample[int(draws * 0.025)], sample[min(draws - 1, int(draws * 0.975))]]


def wilson(values: list[int]) -> list[float] | None:
    if not values:
        return None
    n, p, z = len(values), mean(values), 1.959963984540054
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def evaluate(cases, load_labels, *, seed: int, budget: int, draws: int) -> dict[str, Any]:
    if len({case.id for case in cases}) != len(cases) or not 1 <= budget <= 2 or draws < 100:
        raise ValueError("unique episodes, budget 1–2 and at least 100 bootstrap draws required")
    predictions = {case.id: {p: replay(case, p, budget, seed) for p in POLICIES} for case in cases}
    labels = load_labels()
    if set(labels) != set(predictions) or not set(labels.values()) <= {FREE, BLOCKED}:
        raise ValueError(
            "evaluator requires an independent feasible or infeasible label per episode"
        )
    by_suite = {}
    for case in cases:
        label = labels[case.id]
        oracle = oracle_loss(case, label, budget)
        entry = {
            "id": case.id,
            "reference": label,
            "oracle_loss": oracle,
            "policies": predictions[case.id],
            "neural_available": bool(case.initial_advisory and case.initial_advisory.usable),
            "offers": [option.model_dump(mode="json") for option in case.offers],
            "initial_hashes": [x.image.sha256 for x in case.initial],
        }
        for row in entry["policies"].values():
            verdict = row["verdict"]
            row.update(
                resolved=int(verdict != UNKNOWN),
                unresolved=int(verdict == UNKNOWN),
                correct=int(verdict == label),
                false_feasible=int(label == BLOCKED and verdict == FREE),
                regret=row["acquisition_cost"] + decision_loss(verdict, label) - oracle,
            )
        by_suite.setdefault(case.suite, []).append(entry)
    for suite, rows in by_suite.items():
        rng = random.Random(f"{seed}:{suite}:bootstrap")
        summary = {}
        for policy in POLICIES:
            scores = [row["policies"][policy] for row in rows]
            reported = {
                key: mean(s[key] for s in scores)
                for key in (
                    "resolved",
                    "correct",
                    "unresolved",
                    "observations",
                    "acquisition_cost",
                    "regret",
                    "runtime_s",
                )
            }
            blocked = [
                row["policies"][policy]["false_feasible"]
                for row in rows
                if row["reference"] == BLOCKED
            ]
            reported["false_feasible_rate_given_blocked"] = mean(blocked) if blocked else None
            reported["false_feasible_denominator"] = len(blocked)
            reported["resolved_interval_95"] = wilson([s["resolved"] for s in scores])
            reported["false_feasible_interval_95"] = wilson(blocked)
            reported["regret_interval_95"] = interval([s["regret"] for s in scores], draws, rng)
            successful = [s["observations"] for s in scores if s["resolved"]]
            reported["observations_per_resolved"] = mean(successful) if successful else None
            summary[policy] = reported
        paired = {}
        for left, right in itertools.combinations(POLICIES, 2):
            contrasts = {}
            for key in ("resolved", "correct", "regret"):
                differences = [
                    row["policies"][left][key] - row["policies"][right][key] for row in rows
                ]
                contrasts[key] = {
                    "mean": mean(differences),
                    "interval_95": interval(differences, draws, rng),
                }
            paired[f"{left} minus {right}"] = contrasts
        by_suite[suite] = {"episodes": rows, "summary": summary, "paired": paired}
    return {
        "seed": seed,
        "budget": budget,
        "bootstrap_draws": draws,
        "loss": LOSS,
        "suites": by_suite,
        "interval_scope": "Wilson for rates; episode bootstrap for paired differences and regret.",
    }


def main() -> None:
    from .external import external
    from .fixtures import analytic, from_industrial_trace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--p0-trace", type=Path)
    parser.add_argument("--external", type=Path)
    parser.add_argument("--seed", default=36071, type=int)
    parser.add_argument("--budget", default=2, type=int, choices=(1, 2))
    parser.add_argument("--draws", default=4000, type=int)
    args = parser.parse_args()
    cases, labels = analytic(args.seed)
    if args.p0_trace:
        industrial, holdout = from_industrial_trace(args.p0_trace)
        cases.extend(industrial)
        labels.append(holdout)
    if args.external:
        new_cases, held_out = external(args.external)
        cases.extend(new_cases)
        labels.append(held_out)
    result = evaluate(
        cases,
        lambda: {key: val for read in labels for key, val in read().items()},
        seed=args.seed,
        budget=args.budget,
        draws=args.draws,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
