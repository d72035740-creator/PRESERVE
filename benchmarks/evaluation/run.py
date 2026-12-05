"""Reproduce the independent Sprint 2E CPU benchmark."""

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from math import sqrt
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from .motion import evaluate_reference, synthetic
from .perception import TRACKS, assisted, image_source, observations, run_rgb

CATALOG = Path(__file__).with_name("manifest.json")


def ratio(n, d):
    return n / d if d else None


def metrics(rows):
    stats = {
        key: sum(row[key] for row in rows)
        for key in (
            "common_cells",
            "reference_known",
            "reference_occupied",
            "predicted_free",
            "predicted_free_scored",
            "false_free",
            "predicted_occupied_scored",
            "true_occupied",
            "unknown",
            "unknown_reference_known",
            "floor_distance_n",
            "floor_squared_distance_m2",
        )
    }
    errors = [error for row in rows for error in row.get("calibration_errors_m", [])]
    return {
        **stats,
        "occupancy_precision": ratio(stats["true_occupied"], stats["predicted_occupied_scored"]),
        "occupancy_recall": ratio(stats["true_occupied"], stats["reference_occupied"]),
        "false_free_rate": ratio(stats["false_free"], stats["predicted_free_scored"]),
        "unknown_coverage": ratio(stats["unknown"], stats["common_cells"]),
        "unknown_on_labeled": ratio(stats["unknown_reference_known"], stats["reference_known"]),
        "occupied_false_free_rate": ratio(stats["false_free"], stats["reference_occupied"]),
        "floor_contact_nn_rmse_m": (
            sqrt(stats["floor_squared_distance_m2"] / stats["floor_distance_n"])
            if stats["floor_distance_n"]
            else None
        ),
        "calibration_holdout_count": len(errors),
        "calibration_xy_rmse_m": sqrt(sum(error**2 for error in errors) / len(errors))
        if errors
        else None,
    }


def summaries(records):
    rows = []
    for track in TRACKS:
        singles = [row for row in records if row["track"] == track and row["frame"] != "fused"]
        fused = next(row for row in records if row["track"] == track and row["frame"] == "fused")
        for mode, cohort in (
            ("pooled-views", singles),
            ("first-view", singles[:1]),
            ("fused", [fused]),
        ):
            rows.append(
                {
                    "track": track,
                    "mode": mode,
                    "view_count": len(singles) if mode != "first-view" else 1,
                    "sum_runtime_s": sum(row["runtime_s"] for row in cohort),
                    **metrics(cohort),
                }
            )
    return rows


def write_report(output, payload):
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    rows = []
    for dataset, scene in payload["rgb"].items():
        rows.append(
            {
                "dataset": dataset,
                "track": "rgb-only",
                "mode": "pooled-views",
                "view_count": len(scene["rgb_only"]),
                "status": "calibration_unavailable",
                "sum_runtime_s": sum(row["runtime_s"] for row in scene["rgb_only"]),
            }
        )
        rows.extend({"dataset": dataset, **row} for row in scene["summary"])
    for dataset, scene in payload["reference"].items():
        rows.extend(
            {
                "dataset": dataset,
                **{
                    key: value
                    for key, value in row.items()
                    if key not in {"poses", "start", "goal", "equipment_exterior_m"}
                },
            }
            for row in scene["planning"]
        )
    for dataset, scene in payload["reference"].items():
        candidate = scene["schedule"]
        variants = [(dataset, candidate)]
        if "adverse_pallet_at_goal" in candidate:
            variants.append((dataset + "-adverse", candidate["adverse_pallet_at_goal"]))
        for name, result in variants:
            if "repair" in result:
                rows.append(
                    {
                        "dataset": name,
                        "track": "schedule-repair",
                        **{
                            key: value for key, value in result["repair"].items() if key != "starts"
                        },
                    }
                )
    rows.append(
        {
            "dataset": "synthetic-control",
            "track": "schedule-repair",
            **{
                key: value
                for key, value in payload["synthetic"]["repair"].items()
                if key != "starts"
            },
        }
    )
    cases = {"synthetic-control": payload["synthetic"]}
    for dataset, scene in payload["reference"].items():
        cases[dataset] = scene["schedule"]
        if "adverse_pallet_at_goal" in scene["schedule"]:
            cases[dataset + "-adverse"] = scene["schedule"]["adverse_pallet_at_goal"]
    for dataset, result in cases.items():
        if "debt" not in result:
            continue
        for order, record in result["debt"].items():
            rows.append(
                {
                    "dataset": dataset,
                    "track": "blocking-discovery",
                    "mode": "order-" + order,
                    "status": record["status"],
                    "runtime_s": record["runtime_s"],
                    "cut_count": len(record["cuts"]),
                    "unresolved_count": len(record["unresolved"]),
                    "verdict": record["scheduled"],
                    "reason": record["scheduled_reason"],
                }
            )
        baseline = result["no_reachability_constraints"]
        rows.append(
            {
                "dataset": dataset,
                "track": "scheduling-only",
                "status": baseline["solver_status"],
                "runtime_s": baseline["runtime_s"],
                "verdict": baseline.get("audit"),
                "reason": baseline.get("audit_reason"),
            }
        )
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def isolated_rgb_worker(root):
    with TemporaryDirectory(prefix="preserve-rgb-only-") as directory:
        staging = Path(directory)
        (staging / "rgb").mkdir()
        shutil.copyfile(root / "observations.json", staging / "observations.json")
        for observation in observations(staging):
            image_source(root, observation)  # Validate the member and resolve confinement.
            member = observation.image.source_uri
            shutil.copyfile(root / member, staging / member)
        env = os.environ.copy()
        env.pop("PRESERVE_DATA_ROOT", None)
        env["PYTHONPATH"] = str(CATALOG.parents[2])
        return subprocess.run(
            [sys.executable, "-m", "benchmarks.evaluation.run", "--rgb-only", str(staging)],
            cwd=staging,
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )


def run(root, output):
    started = perf_counter()
    manifest = json.loads(CATALOG.read_text())
    payload = {
        "manifest": manifest,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                package: version(package)
                for package in ("numpy", "scipy", "opencv-contrib-python-headless", "ortools")
            },
        },
        "rgb": {},
        "reference": {},
        "synthetic": synthetic(),
        "vlm": {
            "status": "not_run",
            "reason": "No configured vision-language API in benchmark run.",
        },
    }
    if root is not None:
        from .visualize import motion_figure

        for scene in manifest["rgb_scenes"]:
            run_root = root / f"{scene}-run"
            rgb = isolated_rgb_worker(run_root / "rgb_input")
            measurements = assisted(run_root)
            payload["rgb"][scene] = {
                "rgb_only": json.loads(rgb.stdout),
                "measurements": measurements,
                "summary": summaries(measurements),
            }
        for scene in manifest["reference_scenes"]:
            world, planning, schedule = evaluate_reference(root / f"{scene}-run")
            payload["reference"][scene] = {"planning": planning, "schedule": schedule}
            if planning and scene.startswith("rohbau"):
                output.mkdir(parents=True, exist_ok=True)
                motion_figure(world.occupancy, planning, output / "rohbau3d-planning.png")
    payload["runtime_s"] = perf_counter() - started
    for scene in payload["rgb"].values():
        failures = scene["rgb_only"]
        scene["rgb_only_runtime_median_s"] = median(row["runtime_s"] for row in failures)
    write_report(output, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="directory containing the Sprint 1E run bundles")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rgb-only", type=Path, help="worker mode, accepts only an RGB bundle")
    args = parser.parse_args()
    if args.rgb_only is not None:
        if args.runs is not None or args.output is not None:
            parser.error("RGB worker accepts only one RGB input directory")
        print(json.dumps(run_rgb(args.rgb_only)))
    else:
        if args.output is None:
            parser.error("--output is required")
        run(args.runs, args.output)


if __name__ == "__main__":
    main()
