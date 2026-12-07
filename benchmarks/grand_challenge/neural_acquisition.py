"""Evaluate acquisition policies on masked, real stereo range data with actual ONNX predictions."""

import argparse
import itertools
import json
import os
import platform
import random
import resource
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from preserve.active_perception.acquisition import net_acquisition_value
from preserve.mcp.physical import PhysicalInput
from preserve.perception.depth_advisory import (
    MAX_RELATIVE_RMSE,
    clear_advisory_score,
    fit_inverse_depth,
)
from preserve.perception.depth_onnx import (
    infer_relative_depth,
    load_depth_session,
    predict_relative_depth,
)

POLICIES = ("coverage", "nearest", "geometric", "availability", "neural", "naive_neural")


@dataclass(frozen=True)
class Tile:
    reference: str
    neural_clear: float
    naive_gap: float | None
    relevance: float
    area: int
    distance: float
    availability: float
    acquired: bool
    cost: float


def _metric(samples: list[float]) -> dict:
    p25, p50, p75, p95 = map(float, np.quantile(samples, [0.25, 0.5, 0.75, 0.95]))
    return {"n": len(samples), "median_s": p50, "iqr_s": p75 - p25, "p95_s": p95}


def _reference(measured: np.ndarray, plane_z: float) -> str:
    valid = measured[np.isfinite(measured) & (measured > 0)]
    if len(valid) < 21:
        return "unknown"
    relative = np.median(valid) / plane_z - 1
    if abs(relative) <= 0.04:
        return "clear"
    if relative < -0.08:
        return "blocked"
    return "unknown"


def _cases(
    path: Path,
    prediction: np.ndarray,
    rng: random.Random,
) -> tuple[list[dict], dict]:
    request = PhysicalInput.model_validate_json(path.read_bytes())
    depth = np.asarray(np.load(path.parent / request.depth_path, allow_pickle=False), np.float64)
    height, width = depth.shape
    prediction = cv2.resize(prediction, (width, height), interpolation=cv2.INTER_LINEAR)
    # All evaluation centers live in the reserved lower scan band.
    anchors = depth.copy()
    anchors[int(height * 0.71) :] = 0
    fit = fit_inverse_depth(prediction, anchors)
    quality = 0.0 if fit is None else max(0.0, 1 - fit[-1] / MAX_RELATIVE_RMSE)
    pose = np.asarray(request.config.camera_to_site)
    k_inverse = np.linalg.inv(np.asarray(request.config.intrinsics))
    tiles = []
    for row, col in itertools.product(
        (0.75, 0.82, 0.89, 0.95), (0.13, 0.25, 0.40, 0.53, 0.69, 0.85)
    ):
        u, v = round(width * col), round(height * row)
        ray = pose[:3, :3] @ k_inverse @ [u, v, 1]
        if ray[2] >= 0:
            continue
        plane_z = -pose[2, 3] / ray[2]
        ref = _reference(depth[v - 3 : v + 4, u - 3 : u + 4], plane_z)
        inverse = 0.0 if fit is None else fit[0] * float(prediction[v, u]) + fit[1]
        gap = abs(1 / (inverse * plane_z) - 1) if inverse > 0 else None
        prior = clear_advisory_score(gap, quality) if gap is not None else 0.5
        availability = rng.uniform(0.25, 0.98)
        tiles.append(
            Tile(
                ref,
                prior,
                gap,
                rng.uniform(0.4, 2.5),
                rng.randint(2, 24),
                rng.uniform(0.5, 6),
                availability,
                rng.random() < availability,
                rng.uniform(0.1, 0.45),
            )
        )
    rng.shuffle(tiles)
    results = []
    for index in range(0, len(tiles) - 2, 3):
        menu = tiles[index : index + 3]
        loss = {method: _choose(method, menu) for method in POLICIES}
        results.append(
            {
                "source": path.stem,
                "scene": path.stem.split("-view")[0],
                "menu": [asdict(x) for x in menu],
                "outcomes": loss,
            }
        )
    return results, {
        "source": path.stem,
        "anchor_relative_rmse": fit[-1] if fit else None,
        "fit_samples": fit[2] if fit else 0,
        "anchor_holdout_samples": fit[3] if fit else 0,
        "reliability": quality,
    }


def _choose(method: str, menu: list[Tile]) -> dict:
    start = perf_counter()
    if method == "coverage":
        chosen = max(menu, key=lambda t: t.area)
    elif method == "nearest":
        chosen = min(menu, key=lambda t: t.distance)
    elif method == "geometric":
        chosen = max(menu, key=lambda t: net_acquisition_value(t.relevance * 0.5, 1, t.cost))
    else:
        chosen = max(
            menu,
            key=lambda t: net_acquisition_value(
                t.relevance * (t.neural_clear if method in {"neural", "naive_neural"} else 0.5),
                t.availability,
                t.cost,
            ),
        )
    latency = perf_counter() - start
    if method == "naive_neural":
        verdict = (
            "unknown"
            if chosen.naive_gap is None
            else ("clear" if chosen.naive_gap <= 0.12 else "blocked")
        )
        spent = coverage = 0
    else:
        verdict = chosen.reference if chosen.acquired else "unknown"
        spent = chosen.cost
        coverage = chosen.area if chosen.acquired else 0
    return {
        "selected": menu.index(chosen),
        "verdict": verdict,
        "reference": chosen.reference,
        "correct_resolution": verdict != "unknown" and verdict == chosen.reference,
        "false_feasibility": verdict == "clear" and chosen.reference == "blocked",
        "false_infeasibility": verdict == "blocked" and chosen.reference == "clear",
        "unsupported_claim": verdict != "unknown" and chosen.reference == "unknown",
        "acquisition_cost": spent,
        "covered_tiles_units": coverage,
        "accepted_observations": int(verdict != "unknown" and method != "naive_neural"),
        "ranking_s": latency,
    }


def _paired(cases: list[dict], left: str, right: str) -> dict:
    scenes = sorted({case["scene"] for case in cases})
    differences = [
        sum(
            int(case["outcomes"][left]["correct_resolution"])
            - int(case["outcomes"][right]["correct_resolution"])
            for case in cases
            if case["scene"] == scene
        )
        for scene in scenes
    ]
    observed = abs(sum(differences))
    permutations = [
        abs(sum(x * s for x, s in zip(differences, signs, strict=True)))
        for signs in itertools.product((-1, 1), repeat=len(scenes))
    ]
    return {
        "both_resolved": sum(
            case["outcomes"][left]["correct_resolution"]
            and case["outcomes"][right]["correct_resolution"]
            for case in cases
        ),
        "left_only": sum(
            case["outcomes"][left]["correct_resolution"]
            and not case["outcomes"][right]["correct_resolution"]
            for case in cases
        ),
        "right_only": sum(
            case["outcomes"][right]["correct_resolution"]
            and not case["outcomes"][left]["correct_resolution"]
            for case in cases
        ),
        "neither": sum(
            not case["outcomes"][left]["correct_resolution"]
            and not case["outcomes"][right]["correct_resolution"]
            for case in cases
        ),
        "per_scene_differences": dict(zip(scenes, differences, strict=True)),
        "exact_two_sided_scene_sign_flip_p": sum(x >= observed for x in permutations)
        / len(permutations),
    }


def _aggregate(cases: list[dict], method: str) -> dict:
    rows = [case["outcomes"][method] for case in cases]
    counts = sum(row["correct_resolution"] for row in rows)
    scenes = sorted({case["scene"] for case in cases})
    # Exact cluster bootstrap distribution for this small, explicitly exploratory archive study.
    groups = [
        [case["outcomes"][method] for case in cases if case["scene"] == scene] for scene in scenes
    ]
    boot = []
    for draw in itertools.product(range(len(groups)), repeat=len(groups)):
        included = [row for index in draw for row in groups[index]]
        boot.append(sum(row["correct_resolution"] for row in included) / len(included))
    return {
        "resolution_rate": counts / len(rows),
        "cluster_bootstrap_95_interval": list(map(float, np.quantile(boot, [0.025, 0.975]))),
        "false_feasibility": sum(x["false_feasibility"] for x in rows),
        "false_infeasibility": sum(x["false_infeasibility"] for x in rows),
        "unsupported_claims": sum(x["unsupported_claim"] for x in rows),
        "abstention_rate": sum(x["verdict"] == "unknown" for x in rows) / len(rows),
        "useful_coverage_units": sum(
            x["covered_tiles_units"] for x in rows if x["reference"] != "unknown"
        ),
        "acquisition_cost": sum(x["acquisition_cost"] for x in rows),
        "observations_per_resolution": sum(x["accepted_observations"] for x in rows) / counts
        if counts
        else None,
        "ranking_latency": _metric([x["ranking_s"] for x in rows]),
    }


def evaluate(paths: list[Path], checkpoint: Path, repetitions: int) -> dict:
    rng = random.Random(661731)
    samples = []
    cases = []
    cold = []
    model_runs = []
    for path in paths:
        request = PhysicalInput.model_validate_json(path.read_bytes())
        bgr = cv2.imread(str(path.parent / request.rgb_path))
        samples.append(bgr)
        started = perf_counter()
        raw, report = infer_relative_depth(bgr, checkpoint)
        cold.append(perf_counter() - started)
        view_cases, alignment = _cases(path, raw, rng)
        model_runs.append({**alignment, **report.model_dump(mode="json")})
        cases.extend(view_cases)
    session, runtime, _ = load_depth_session(checkpoint)
    warm = []
    for index in range(repetitions):
        start = perf_counter()
        predict_relative_depth(samples[index % len(samples)], session, runtime)
        warm.append(perf_counter() - start)
    if not cases:
        raise ValueError("no held-out probe tiles available")
    return {
        "design": (
            "Real stereo pixel tiles withheld from alignment. One simulated acquisition per "
            "paired decision task. Availability, burden and relevance are frozen synthetic "
            "conditions. This measures archive replay, not field viewpoint selection."
        ),
        "hardware": {
            "os": platform.platform(),
            "machine": platform.machine(),
            "available_logical_cpus": len(os.sched_getaffinity(0)),
            "onnx_intraop": 2,
            "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        },
        "model_runs": model_runs,
        "cold": _metric(cold),
        "warm": _metric(warm),
        "n": len(cases),
        "independent_scene_count": len({case["scene"] for case in cases}),
        "interval_scope": "Two archive scenes provide exploratory, weakly identified intervals.",
        "summary": {method: _aggregate(cases, method) for method in POLICIES},
        "paired_neural_vs": {
            method: _paired(cases, "neural", method) for method in POLICIES if method != "neural"
        },
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repetitions", default=30, type=int)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    result = evaluate(sorted(args.input), args.checkpoint, args.repetitions)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
