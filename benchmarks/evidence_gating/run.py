"""Evaluate the production occupancy gate against separate reference grids."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from benchmarks.evaluation.perception import (
    backend,
    camera_config,
    counts,
    image_source,
    observations,
    read_json,
)
from benchmarks.evaluation.run import metrics
from preserve.perception.backend import CaptureReview
from preserve.perception.floor import CellEvidence
from preserve.schemas import CalibrationEvidence, OccupancyState, SpatialWorldState
from scripts.data.acquire import acquire
from scripts.data.build import build

CONFIG = Path(__file__).resolve().parent


def prepare_fresh(archive, output):
    scene = read_json(CONFIG / "fresh_source.json")
    checksum = scene["archive_sha256"]
    acquire(scene["source_url"], checksum, scene["max_bytes"], archive)
    build(scene, archive, CONFIG / "fresh_review.json", checksum, output)


def evaluate(root, *, partition):
    rgb = root / "rgb_input"
    evaluators = root / "evaluator"
    manifest = read_json(root / "manifest.json")
    capture_reviews = read_json(evaluators / "review.json")
    original_review = {row["timestamp"]: row for row in capture_reviews["frames"]}
    traces = read_json(CONFIG / "floor_reviews.json").get(manifest["scene_id"], {})
    if traces.keys() - {frame["rgb_timestamp"] for frame in manifest["frames"]}:
        raise ValueError("floor review references a frame absent from the evaluated bundle")
    external = [
        CalibrationEvidence.model_validate_json(json.dumps(row))
        for row in read_json(evaluators / "calibrations.json")
    ]
    camera = manifest["camera"]
    fx, fy, cx, cy = camera["intrinsics"]
    camera_matrix = ((fx, 0.0, cx), (0.0, fy, cy), (0.0, 0.0, 1.0))
    predictions = []
    for observation, calibration, frame in zip(
        observations(rgb), external, manifest["frames"], strict=True
    ):
        timestamp = frame["rgb_timestamp"]
        reviewed_seeds = tuple(
            tuple(map(float, p)) for p in original_review[timestamp]["floor_pixels"]
        )
        variants = {"fixed-seed-proposal": ((320.0, 420.0),)}
        if reviewed_seeds:
            variants["depth-informed-seed-proposal"] = reviewed_seeds
        if timestamp in traces:
            variants["rgb-boundary-review"] = ()
        for track, seeds in variants.items():
            review = None
            polygons = ()
            if track == "rgb-boundary-review":
                review = CaptureReview(
                    reviewer_id="codex-rgb-boundary-review",
                    image_sha256=observation.image.sha256,
                )
                polygons = tuple(
                    tuple(tuple(map(float, p)) for p in polygon) for polygon in traces[timestamp]
                )
            config = camera_config(
                observation,
                intrinsics_matrix=camera_matrix,
                distortion=tuple(camera["distortion"]),
                external_reference_pixel=(320.0, 420.0),
                floor_seeds=seeds,
                floor_polygons=polygons,
                review=review,
            )
            started = perf_counter()
            prediction = backend(config).analyze(image_source(rgb, observation), calibration)
            elapsed = perf_counter() - started
            proposal_grid = config.grid.grid(
                tuple(
                    tuple(
                        OccupancyState.FREE
                        if label is CellEvidence.FLOOR_AUTOMATED
                        else OccupancyState.UNKNOWN
                        for label in row
                    )
                    for row in prediction.floor.labels
                )
            )
            predictions.append((track, timestamp, elapsed, prediction, proposal_grid))
    # Load evaluation labels only after all predictions have been computed.
    reference = SpatialWorldState.model_validate_json((evaluators / "world.json").read_bytes())
    tree = cKDTree(np.load(evaluators / "floor_contacts_xy_m.npy", allow_pickle=False))
    frames = []
    for track, timestamp, elapsed, prediction, proposals in predictions:
        accepted = prediction.observation.floor_occupancy
        frames.append(
            {
                "track": track,
                "timestamp": timestamp,
                "runtime_s": elapsed,
                "structured_requests": len(prediction.evidence_requests),
                "material_proposals_counterfactual": counts(proposals, reference.occupancy, tree),
                "production_occupancy": counts(accepted, reference.occupancy, tree),
            }
        )
    summary = {}
    for track in dict.fromkeys(row["track"] for row in frames):
        selected = [row for row in frames if row["track"] == track]
        summary[track] = {
            "frames": len(selected),
            "runtime_s": sum(row["runtime_s"] for row in selected),
            **{
                key: metrics([row[key] for row in selected])
                for key in ("material_proposals_counterfactual", "production_occupancy")
            },
        }
    return {
        "scene_id": manifest["scene_id"],
        "partition": partition,
        "archive_sha256": manifest["archive_sha256"],
        "frames": frames,
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--prepare-fresh", type=Path)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--fresh", type=Path)
    parser.add_argument("--retrospective-room", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare_fresh:
        if not args.archive:
            parser.error("--prepare-fresh requires --archive")
        prepare_fresh(args.archive, args.prepare_fresh)
        return
    if not args.output:
        parser.error("--output is required to score")
    started = perf_counter()
    sources = (
        ("development", args.development),
        ("fresh-recording", args.fresh),
        ("retrospective", args.retrospective_room),
    )
    report = {
        "protocol": "reference-calibrated occupancy gate, pixel review kept apart from labels",
        "historical_baseline": "39c2eb2",
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "opencv-contrib-python-headless")},
        "scenes": [evaluate(root, partition=partition) for partition, root in sources if root],
        "runtime_s": perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
