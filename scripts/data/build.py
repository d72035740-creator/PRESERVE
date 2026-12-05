"""Construct isolated PreserveBench inputs, reference targets and project scenarios."""

import hashlib
import json
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preserve.schemas import (
    CalibrationEvidence,
    EvidenceReference,
    SpatialObservation,
    SpatialWorldState,
    UncertaintyReport,
)

from . import geometry, scenario, tum
from .acquire import sha256


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def evidence(key: str, uri: str, description: str, digest: str) -> EvidenceReference:
    return EvidenceReference(
        evidence_id=key, source_uri=uri, description=description, sha256=digest
    )


def verified_archive(scene: dict, archive: Path, expected: str) -> str:
    if archive.stat().st_size > scene["max_bytes"] or sha256(archive) != expected:
        raise ValueError("archive size or SHA-256 mismatch")
    return expected


def build(scene: dict, archive: Path, review_path: Path, expected: str, output: Path) -> None:
    digest = verified_archive(scene, archive, expected)
    review_bytes = review_path.read_bytes()
    review = json.loads(review_bytes)
    if (
        review["scene_id"] != scene["scene_id"]
        or review["archive_sha256"] != digest
        or not review["reviewer"].strip()
    ):
        raise ValueError("review must identify reviewer, scene and verified archive")
    approved = {
        row["timestamp"]: row for row in review["frames"] if row["decision"] == "people_free"
    }
    if (
        not 2 <= len(approved) <= 60
        or len({float(t) for t in approved}) != len(approved)
        or len({row["timestamp"] for row in review["frames"]}) != len(review["frames"])
    ):
        raise ValueError("select 2 to 60 distinct, reviewed people-free viewpoints")
    frames, images = tum.select(archive, scene["archive_root"], timestamps=list(approved))
    camera = scene.get("camera", tum.FR1_CAMERA)
    transforms, clouds, marked, held_out, frame_info = [], [], [], [], []
    for timestamp, rgb, depth_time, depth, pose_time, pose in frames:
        row = approved[timestamp]
        if any(
            hashlib.sha256(images[path]).hexdigest() != row[key]
            for path, key in [(rgb, "rgb_sha256"), (depth, "depth_sha256")]
        ):
            raise ValueError(f"review image SHA-256 mismatch at {timestamp}")
        raster = tum.read_images(BytesIO(images[rgb]), BytesIO(images[depth]))
        forward = tum.camera_to_world(pose)
        transforms.append(forward)
        v, u = np.nonzero(raster[::2, ::2])
        pixels = np.column_stack([u * 2, v * 2])
        cloud = tum.unproject(raster, pixels, camera)
        clouds.append(geometry.transform(cloud[cloud[:, 2] <= 8], forward))
        for key, target in [("floor_pixels", marked), ("holdout_floor_pixels", held_out)]:
            selections = row.get(key, [])
            if not selections:
                continue
            uv = np.asarray(selections)
            if (
                uv.ndim != 2
                or uv.shape[1] != 2
                or not np.issubdtype(uv.dtype, np.integer)
                or np.any(uv < 0)
                or np.any(uv >= raster.shape[::-1])
                or np.any(raster[uv[:, 1], uv[:, 0]] == 0)
                or len(set(map(tuple, uv))) != len(uv)
            ):
                raise ValueError("invalid floor pixel annotations")
            target.append(geometry.transform(tum.unproject(raster, uv, camera), forward))
        if {tuple(p) for p in row.get("floor_pixels", [])} & {
            tuple(p) for p in row.get("holdout_floor_pixels", [])
        }:
            raise ValueError("floor fit and holdout pixels overlap")
        frame_info.append((timestamp, rgb, depth_time, depth, pose_time))
    if len(marked) < 2 or not held_out:
        raise ValueError("floor fit requires two reviewed views and held-out floor pixels")
    world_to_site = geometry.fit_floor(
        np.concatenate(marked), np.array([matrix[:3, 3] for matrix in transforms])
    )
    holdout_site = geometry.transform(np.concatenate(held_out), world_to_site)
    residual = float(np.sqrt(np.mean(holdout_site[:, 2] ** 2)))
    if residual > geometry.FLOOR_TOLERANCE_M:
        raise ValueError(f"held-out floor residual {residual:.4f} m exceeds tolerance")
    points = geometry.transform(np.concatenate(clouds), world_to_site)
    scene_id = scene["scene_id"]
    grid = geometry.occupancy(points, scene_id)
    source = evidence(f"{scene_id}-archive", scene["source_url"], "Verified source archive", digest)
    review_ref = evidence(
        f"{scene_id}-review",
        "review.json",
        "People-free image review and marked floor correspondences",
        hashlib.sha256(review_bytes).hexdigest(),
    )
    is_synthetic = scene["split"] == "fixture"
    assumptions = (
        "Synthetic fixture evidence." if is_synthetic else "Independent RGB-D reference evidence.",
        "Observed floor returns support FREE at grid resolution. Hidden regions are UNKNOWN.",
        "Elevated depth returns project to occupied floor cells within the configured height band.",
    )
    uncertainty = UncertaintyReport(
        assumptions=assumptions,
        unknown_region_ids=(f"{scene_id}-unsupported-cells",),
        evidence=(source, review_ref),
    )
    world_payload = SpatialWorldState(
        world_id=f"{scene_id}-reference-{review_ref.sha256[:12]}",
        version=1,
        occupancy=grid,
        observation_ids=tuple(f"{scene_id}-{f[0]}" for f in frame_info),
        evidence=(source, review_ref),
        uncertainty=uncertainty,
        assumptions=assumptions,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "run"
        rgb_root = stage / "rgb_input"
        reference = stage / "evaluator"
        (rgb_root / "rgb").mkdir(parents=True)
        (reference / "depth").mkdir(parents=True)
        (stage / "project").mkdir()
        observations, calibrated, calibration_frames = [], [], []
        for info, matrix in zip(frame_info, transforms, strict=True):
            timestamp, rgb, depth_time, depth, pose_time = info
            (rgb_root / rgb).write_bytes(images[rgb])
            (reference / depth).write_bytes(images[depth])
            observation = SpatialObservation(
                observation_id=f"{scene_id}-{timestamp}",
                captured_at=datetime.fromtimestamp(float(timestamp), tz=UTC),
                frame_id=scene_id,
                image=evidence(
                    f"rgb-{timestamp}",
                    rgb,
                    "Synthetic RGB" if is_synthetic else "TUM RGB",
                    approved[timestamp]["rgb_sha256"],
                ),
                uncertainty=UncertaintyReport(),
            )
            observations.append(observation.model_dump(mode="json", exclude_none=True))
            camera_to_site = world_to_site @ matrix
            # The registered depth pose defines the homography. Only expose it as
            # reference metadata, with both timestamps and their alignment method.
            cal = CalibrationEvidence(
                calibration_id=f"{scene_id}-{timestamp}-depth",
                frame_id=scene_id,
                floor_plane_id=f"{scene_id}-floor",
                pixel_to_floor_homography=geometry.homography(camera_to_site, camera["intrinsics"]),
                evidence=(source, review_ref),
                uncertainty=uncertainty,
            )
            calibrated.append(cal.model_dump(mode="json"))
            calibration_frames.append(
                {
                    "rgb_timestamp": timestamp,
                    "depth_timestamp": depth_time,
                    "pose_timestamp": pose_time,
                    "camera_to_source_world": matrix.tolist(),
                    "registered_depth_camera_to_site": camera_to_site.tolist(),
                    "rgb_sha256": approved[timestamp]["rgb_sha256"],
                    "depth_sha256": approved[timestamp]["depth_sha256"],
                    "rgb_member": rgb,
                    "depth_member": depth,
                }
            )
        dump(rgb_root / "observations.json", observations)
        dump(reference / "calibrations.json", calibrated)
        dump(reference / "world.json", world_payload.model_dump(mode="json"))
        dump(reference / "review.json", review)
        np.save(reference / "surface_points_m.npy", points, allow_pickle=False)
        np.save(
            reference / "floor_contacts_xy_m.npy",
            points[abs(points[:, 2]) <= geometry.FLOOR_TOLERANCE_M, :2],
            allow_pickle=False,
        )
        dump(stage / "project" / "scenario.json", scenario.generate(grid))
        dump(
            stage / "manifest.json",
            {
                **scene,
                "archive_sha256": digest,
                "archive_bytes": archive.stat().st_size,
                "review_sha256": review_ref.sha256,
                "provenance": {
                    "rgb_input": "synthetic_fixture" if is_synthetic else "source_observations",
                    "evaluator": "depth_derived_reference",
                    "project": "synthetic_project_scenario",
                },
                "camera": camera,
                "source_world_to_site": world_to_site.tolist(),
                "pose_association": (
                    "nearest depth within 20 ms, nearest mocap within 25 ms of depth"
                ),
                "calibration_method": "SVD fit to reviewed registered depth floor pixels",
                "floor_holdout_vertical_rmse_m": residual,
                "floor_holdout_samples": len(holdout_site),
                "frames": calibration_frames,
            },
        )
        stage.rename(output)
