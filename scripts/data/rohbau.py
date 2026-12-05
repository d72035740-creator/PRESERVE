"""Rohbau3D single-scan evaluator reference adapter."""

import json
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preserve.schemas import SpatialWorldState, UncertaintyReport

from . import geometry, scenario
from .build import dump, evidence, verified_archive

SAMPLE_STRIDE = 16
MEMBER_LIMIT = 160_000_000


def read_member(archive: Path, requested: str) -> bytes:
    """Decode an exact regular archive member using the system zstd CLI."""
    data = None
    with subprocess.Popen(["zstd", "-dc", "--", str(archive)], stdout=subprocess.PIPE) as decoder:
        assert decoder.stdout is not None
        with tarfile.open(fileobj=decoder.stdout, mode="r|") as stream:
            for member in stream:
                if member.name != requested:
                    continue
                if data is not None or not member.isfile() or member.size > MEMBER_LIMIT:
                    raise ValueError(f"invalid scan archive member {requested}")
                reader = stream.extractfile(member)
                if reader is None:
                    raise ValueError(f"unreadable scan archive member {requested}")
                with reader:
                    data = reader.read()
        # Let the decoder validate the end of the compressed stream.
        while decoder.stdout.read(1024 * 1024):
            pass
        if decoder.wait() != 0 or data is None:
            raise ValueError(f"incomplete scan archive or missing member {requested}")
    return data


def scan_geometry(coords: np.ndarray, classes: np.ndarray, floor_class: int):
    if (
        coords.ndim != 2
        or coords.shape[1] != 3
        or not np.issubdtype(coords.dtype, np.floating)
        or classes.shape != (len(coords),)
        or not np.issubdtype(classes.dtype, np.integer)
    ):
        raise ValueError("Rohbau3D coordinates and semantic labels must be point-aligned")
    points = coords[::SAMPLE_STRIDE]
    labels = classes[::SAMPLE_STRIDE]
    check = coords[1::SAMPLE_STRIDE][classes[1::SAMPLE_STRIDE] == floor_class]
    if not len(check):
        raise ValueError("no held-out semantic floor samples")
    if not np.isfinite(points).all() or not np.isfinite(check).all():
        raise ValueError("non-finite Rohbau3D points")
    transform = geometry.fit_floor(points[labels == floor_class], np.zeros((1, 3)))
    if transform[2, 2] < 0.95:
        raise ValueError("floor plane inconsistent with published +z-up scan axes")
    residual = float(np.sqrt(np.mean(geometry.transform(check, transform)[:, 2] ** 2)))
    if residual > geometry.FLOOR_TOLERANCE_M:
        raise ValueError(f"held-out scan floor residual {residual:.4f} m exceeds tolerance")
    # Limit output to a square around the scanner, including doorway edges.
    local = np.max(np.abs(points[:, :2]), axis=1) <= 5.0
    return (
        geometry.transform(points[local], transform),
        labels[local],
        transform,
        residual,
        len(check),
    )


def build_scan(scene: dict, cache: Path, output: Path) -> None:
    sources = scene["files"]
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    references = {}
    for key, source in sources.items():
        digest = verified_archive(source, cache / source["filename"], source["archive_sha256"])
        references[key] = evidence(
            f"rohbau3d-{key}", source["source_url"], source["filename"], digest
        )
    registry = json.loads((cache / sources["registry"]["filename"]).read_bytes())
    floor_classes = [item["number"] for item in registry["classes"] if item["name"] == "Floor"]
    if len(floor_classes) != 1:
        raise ValueError("Rohbau3D registry must define a unique Floor class")
    floor_class = floor_classes[0]
    prefix = scene["scene_member_prefix"]
    metadata = json.loads(
        read_member(cache / sources["metadata"]["filename"], f"{prefix}/metadata.json")
    )
    if metadata["sceneId"] != scene["source_scene_uuid"]:
        raise ValueError("wrong Rohbau3D scene metadata")
    coords = np.load(
        BytesIO(read_member(cache / sources["coords"]["filename"], f"{prefix}/coord.npy")),
        allow_pickle=False,
    )
    classes = np.load(
        BytesIO(read_member(cache / sources["classes"]["filename"], f"{prefix}/class.npy")),
        allow_pickle=False,
    )
    if not set(np.unique(classes)) <= {item["number"] for item in registry["classes"]}:
        raise ValueError("class array contains values absent from the publisher registry")
    points, labels, transform, residual, sample_count = scan_geometry(coords, classes, floor_class)
    scene_id = scene["scene_id"]
    floor = labels == floor_class
    unlabeled = labels == 0
    grid = geometry.occupancy(points, scene_id, floor_mask=floor, unlabeled_mask=unlabeled)
    assumptions = (
        "Single scanner-local Rohbau3D position with no cross-scan registration.",
        "Publisher Floor class supports observed free cells near the fitted plane.",
        "Elevated unclassified returns and occlusion leave UNKNOWN without labeled occupancy.",
    )
    world = SpatialWorldState(
        world_id=f"{scene_id}-reference",
        version=1,
        occupancy=grid,
        evidence=tuple(references.values()),
        uncertainty=UncertaintyReport(
            assumptions=assumptions,
            evidence=tuple(references.values()),
            unknown_region_ids=(f"{scene_id}-unsupported-cells",),
        ),
        assumptions=assumptions,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "run"
        evaluator = stage / "evaluator"
        evaluator.mkdir(parents=True)
        (stage / "project").mkdir()
        dump(evaluator / "world.json", world.model_dump(mode="json"))
        np.save(evaluator / "surface_points_m.npy", points[~unlabeled], allow_pickle=False)
        np.save(evaluator / "surface_class_ids.npy", labels[~unlabeled], allow_pickle=False)
        contact = floor & (abs(points[:, 2]) <= geometry.FLOOR_TOLERANCE_M)
        np.save(evaluator / "floor_contacts_xy_m.npy", points[contact, :2], allow_pickle=False)
        dump(stage / "project" / "scenario.json", scenario.generate(grid))
        dump(
            stage / "manifest.json",
            {
                **scene,
                "provenance": {
                    "evaluator": "terrestrial_laser_scan_derived_reference",
                    "project": "synthetic_project_scenario",
                },
                "calibration_method": "SVD fit to publisher Floor class, scanner-local +z up",
                "floor_holdout_vertical_rmse_m": residual,
                "floor_holdout_samples": sample_count,
                "source_scan_points": len(coords),
                "exported_labeled_points": int(np.count_nonzero(~unlabeled)),
                "room_crop": "scanner-local +/-5 m in x and y",
                "sample_stride": SAMPLE_STRIDE,
                "scan_to_site": transform.tolist(),
                "semantic_classes": {item["number"]: item["name"] for item in registry["classes"]},
            },
        )
        stage.rename(output)
