"""Run RGB-only attempts and separately labeled calibrated perception tracks."""

import json
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from preserve.perception.backend import CaptureConfig, OpenCVBackend
from preserve.schemas import (
    CalibrationEvidence,
    EvidenceReference,
    MetricPoint,
    SpatialObservation,
    SpatialWorldState,
)
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene

TRACKS = ("reference-calibrated", "reference-calibrated-rgb-prior", "reference-calibrated-human")


def read_json(path):
    return json.loads(path.read_text())


def observations(root):
    return [
        SpatialObservation.model_validate_json(json.dumps(item))
        for item in read_json(root / "observations.json")
    ]


def image_source(root, observation):
    relative = Path(observation.image.source_uri)
    if relative.parts != ("rgb", relative.name) or relative.suffix != ".png":
        raise ValueError("expected an RGB bundle member")
    source = (root / relative).resolve()
    if source.parent != (root.resolve() / "rgb"):
        raise ValueError("RGB image escaped its bundle")
    return observation.image.model_copy(update={"source_uri": source.as_uri()})


def camera_config(observation, **options):
    grid = GridSpec(
        frame_id=observation.frame_id,
        origin=MetricPoint(x_m=-5.0, y_m=-5.0),
        resolution_m=0.1,
        width_cells=100,
        height_cells=100,
    )
    return CaptureConfig(
        grid=grid,
        floor_plane_id=f"{observation.frame_id}-floor",
        captured_at=observation.captured_at,
        scene_version=observation.frame_id,
        **options,
    )


def backend(config):
    source = EvidenceReference(
        evidence_id="sprint-2e-protocol",
        source_uri="urn:preserve:sprint-2e:perception",
        description="Fixed TUM benchmark protocol, see benchmark manifest.",
    )
    return OpenCVBackend(config, source)


def run_rgb(root):
    """This entry point receives only the RGB input directory."""
    records = []
    for observation in observations(root):
        if observation.calibration is not None or observation.floor_occupancy is not None:
            raise ValueError("RGB-only input must exclude calibration and occupancy")
        config = camera_config(observation)
        source = image_source(root, observation)
        started = perf_counter()
        try:
            backend(config).observe(source)
        except ValueError as error:
            if "four or more correspondences" not in str(error):
                raise
            records.append(
                {
                    "track": "rgb-only",
                    "frame": observation.observation_id,
                    "status": "calibration_unavailable",
                    "reason": str(error),
                    "runtime_s": perf_counter() - started,
                }
            )
        else:
            raise RuntimeError("uncalibrated backend unexpectedly produced a metric observation")
    return records


def counts(predicted, reference, floor_tree):
    """Compare common site-grid cells. Keep unlabeled and abstained cells explicit."""
    resolution = predicted.resolution_m
    if resolution != reference.resolution_m:
        raise ValueError("evaluation grids must share resolution")
    dx = (reference.origin.x_m - predicted.origin.x_m) / resolution
    dy = (reference.origin.y_m - predicted.origin.y_m) / resolution
    ox, oy = round(dx), round(dy)
    if abs(dx - ox) > 1e-6 or abs(dy - oy) > 1e-6:
        raise ValueError("evaluation grids are not aligned")
    pred, ref = np.asarray(predicted.cells), np.asarray(reference.cells)
    left, top = max(0, -ox), max(0, -oy)
    right = min(reference.width_cells, predicted.width_cells - ox)
    bottom = min(reference.height_cells, predicted.height_cells - oy)
    if right <= left or bottom <= top:
        raise ValueError("no common evaluation cells")
    truth = ref[top:bottom, left:right]
    values = pred[oy + top : oy + bottom, ox + left : ox + right]
    free = values == "FREE"
    occupied = values == "OCCUPIED"
    unknown = values == "UNKNOWN"
    known = truth != "UNKNOWN"
    rr, cc = np.where(free)
    xy = np.column_stack(
        (
            reference.origin.x_m + (cc + left + 0.5) * resolution,
            reference.origin.y_m + (rr + top + 0.5) * resolution,
        )
    )
    distances, _ = floor_tree.query(xy)
    return {
        "common_cells": int(values.size),
        "reference_known": int(known.sum()),
        "reference_occupied": int((truth == "OCCUPIED").sum()),
        "predicted_free": int(free.sum()),
        "predicted_free_scored": int((free & known).sum()),
        "false_free": int((free & (truth == "OCCUPIED")).sum()),
        "predicted_occupied_scored": int((occupied & known).sum()),
        "true_occupied": int((occupied & (truth == "OCCUPIED")).sum()),
        "unknown": int(unknown.sum()),
        "unknown_reference_known": int((unknown & known).sum()),
        "floor_distance_n": len(distances),
        "floor_squared_distance_m2": float(np.sum(distances**2)),
    }


def assisted(run):
    from PIL import Image

    from scripts.data.tum import unproject

    root = run / "rgb_input"
    manifest = read_json(run / "manifest.json")
    evaluator = run / "evaluator"
    references = [
        CalibrationEvidence.model_validate_json(json.dumps(item))
        for item in read_json(evaluator / "calibrations.json")
    ]
    review = {item["timestamp"]: item for item in read_json(evaluator / "review.json")["frames"]}
    reference = SpatialWorldState.model_validate_json((evaluator / "world.json").read_text())
    tree = cKDTree(np.load(evaluator / "floor_contacts_xy_m.npy", allow_pickle=False))
    obs = observations(root)
    scene = StaticScene(
        scene_version=obs[0].frame_id,
        valid_from=obs[0].captured_at,
        valid_until=obs[-1].captured_at + timedelta(seconds=1),
    )
    camera = manifest["camera"]
    fx, fy, cx, cy = camera["intrinsics"]
    k = ((fx, 0.0, cx), (0.0, fy, cy), (0.0, 0.0, 1.0))
    records = []
    for track in TRACKS:
        predictions = []
        for observation, calibration, frame in zip(
            obs, references, manifest["frames"], strict=True
        ):
            row = review[frame["rgb_timestamp"]]
            if track == TRACKS[2] and not row["floor_pixels"]:
                continue
            # Fixed raw RGB pixel prior, independent of depth or the held-out split.
            seeds = ((320.0, 420.0),) if track == TRACKS[1] else ()
            if track == TRACKS[2]:
                seeds = tuple(tuple(map(float, point)) for point in row["floor_pixels"])
            config = camera_config(
                observation,
                intrinsics_matrix=k,
                distortion=tuple(camera["distortion"]),
                external_reference_pixel=(320.0, 420.0),
                floor_seeds=seeds,
            )
            started = perf_counter()
            prediction = backend(config).analyze(image_source(root, observation), calibration)
            elapsed = perf_counter() - started
            grid = prediction.observation.floor_occupancy
            predictions.append(prediction.observation)
            errors = []
            # Holdout depth is opened only after the prediction, for scoring only.
            if row["holdout_floor_pixels"]:
                pixels = np.asarray(row["holdout_floor_pixels"], dtype=int)
                with Image.open(evaluator / frame["depth_member"]) as image:
                    depth = np.asarray(image)
                points = unproject(depth, pixels, camera)
                transform = np.asarray(frame["registered_depth_camera_to_site"])
                truth = (points @ transform[:3, :3].T + transform[:3, 3])[:, :2]
                estimated = prediction.calibration.floor_points(tuple(map(tuple, pixels)))
                errors = np.linalg.norm(estimated - truth, axis=1).tolist()
            records.append(
                {
                    "track": track,
                    "frame": observation.observation_id,
                    "status": "scored",
                    "runtime_s": elapsed,
                    "calibration_errors_m": errors,
                    **counts(grid, reference.occupancy, tree),
                }
            )
        fusion = ConservativeFusion(
            FusionConfig(
                world_id=f"evaluation-{track}",
                floor_plane_id=config.floor_plane_id,
                grid=config.grid,
                scene=scene,
            )
        )
        started = perf_counter()
        fused = fusion.fuse(tuple(predictions))
        records.append(
            {
                "track": track,
                "frame": "fused",
                "status": "scored",
                "views": len(predictions),
                "runtime_s": perf_counter() - started,
                **counts(fused.occupancy, reference.occupancy, tree),
            }
        )
    return records
