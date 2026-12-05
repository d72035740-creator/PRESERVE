"""Process a local smartphone photo using measured site references."""

import argparse
import json
from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Any

import cv2  # type: ignore[import-not-found, unused-ignore]
import numpy as np  # type: ignore[import-not-found, unused-ignore]
from numpy.typing import NDArray  # type: ignore[import-not-found, unused-ignore]

from preserve.active_perception import EvidenceRequest
from preserve.schemas import CalibrationEvidence, EvidenceReference

from .backend import (
    CalibrationRequired,
    CaptureConfig,
    ObservationResult,
    OpenCVBackend,
    read_local_image,
)
from .floor import CellEvidence, rectify

COLORS = {
    CellEvidence.FLOOR_AUTOMATED: (64, 159, 54),
    CellEvidence.FLOOR_UNREVIEWED: (103, 179, 232),
    CellEvidence.FOOTPRINT_REVIEWED: (20, 25, 175),
    CellEvidence.CONFLICT: (164, 49, 206),
    CellEvidence.FLOOR_MANUAL: (173, 168, 21),
    CellEvidence.OBSTACLE_CONTACT: (47, 54, 224),
    CellEvidence.FOOTPRINT_INFERRED: (26, 146, 239),
    CellEvidence.OCCLUDED: (144, 56, 100),
    CellEvidence.PARTIAL_COVERAGE: (125, 125, 125),
    CellEvidence.OUT_OF_VIEW: (40, 40, 40),
    CellEvidence.FLOOR_UNCONFIRMED: (80, 80, 80),
}


def _write_image(path: Path, image: NDArray[np.integer[Any] | np.floating[Any]]) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"OpenCV could not write {path}")


def _write_requests(directory: Path, requests: tuple[EvidenceRequest, ...]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "evidence-requests.json").write_text(
        json.dumps([request.model_dump(mode="json") for request in requests], indent=2) + "\n"
    )


def site_diagnostics(result: ObservationResult, config: CaptureConfig, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    floor, calibration = result.floor, result.calibration
    grid = config.grid
    colors = np.asarray([[COLORS[label] for label in row] for row in floor.labels], dtype=np.uint8)[
        ::-1
    ]
    rectified = rectify(result.image, calibration, grid)
    scale = max(1, min(16, 900 // max(grid.width_cells, grid.height_cells)))
    size = (grid.width_cells * scale, grid.height_cells * scale)
    _write_image(
        output / "occupancy.png", cv2.resize(colors, size, interpolation=cv2.INTER_NEAREST)
    )
    _write_image(
        output / "rectified.png", cv2.resize(rectified, size, interpolation=cv2.INTER_NEAREST)
    )
    _write_image(output / "floor-mask.png", floor.reviewed_floor_mask)
    _write_image(output / "floor-proposals.png", floor.proposal_mask)
    _write_requests(output, result.evidence_requests)
    _write_image(output / "occluder-mask.png", floor.occluder_mask)
    # Copy the exact stored pixel orientation so annotation coordinates are reproducible.
    _write_image(output / "annotation-reference.png", result.image)
    diagnostics = {
        "synthetic": config.synthetic,
        "assistance_mode": config.assistance_mode,
        "scene_version": config.scene_version,
        "fit_errors_px": calibration.fit_errors_px,
        "fit_errors_m": calibration.fit_errors_m,
        "holdout_errors_m": calibration.holdout_errors_m,
        "distance_errors_m": calibration.distance_errors_m,
        "camera_floor_m": calibration.camera_floor_m,
        "verified_uncertainty_bound_m": None,
        "observed_cells": floor.observed_cells,
        "automatic_floor_fraction": floor.automated_fraction,
        "automatic_floor_proposal_generated": floor.automated_accepted,
        "cell_counts": Counter(label.value for row in floor.labels for label in row),
        "occupancy_legend_bgr": COLORS,
        "cell_evidence_rows_y_up": floor.labels,
        "floor_coverage_boundaries_m": floor.floor_boundaries_m,
        "observed_contact_boundaries_m": floor.contact_boundaries_m,
    }
    (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    (output / "observation.json").write_text(result.observation.model_dump_json(indent=2) + "\n")


def process_photo(
    image: Path, config_path: Path, output: Path, external: CalibrationEvidence | None = None
) -> ObservationResult:
    config_bytes = config_path.read_bytes()
    config = CaptureConfig.model_validate_json(config_bytes)
    digest = sha256(config_bytes).hexdigest()
    config_source = EvidenceReference(
        evidence_id=f"capture-config:{digest}",
        source_uri=config_path.resolve().as_uri(),
        description="Capture metadata, surveyed references and user-supplied annotations.",
        sha256=digest,
    )
    try:
        result = OpenCVBackend(config, config_source).analyze(_image_reference(image), external)
    except CalibrationRequired as error:
        _write_requests(output, (error.request,))
        raise
    site_diagnostics(result, config, output)
    return result


def _image_reference(path: Path) -> EvidenceReference:
    image_uri = path.resolve().as_uri()
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return EvidenceReference(
        evidence_id=f"image:{sha256((image_uri + digest).encode()).hexdigest()}",
        source_uri=image_uri,
        description="Local site image.",
        sha256=digest,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "capture_config", type=Path, help="Capture JSON, or PNG target with --prepare"
    )
    parser.add_argument("output_directory", type=Path, nargs="?")
    parser.add_argument(
        "--prepare", action="store_true", help="Export stored pixels for annotation"
    )
    parser.add_argument(
        "--calibration", type=Path, help="Optional canonical CalibrationEvidence JSON"
    )
    args = parser.parse_args()
    try:
        if args.prepare:
            if args.calibration or args.output_directory or args.capture_config.suffix != ".png":
                parser.error("--prepare requires only an input image and output PNG")
            image, _ = read_local_image(_image_reference(args.image))
            _write_image(args.capture_config, image)
            return
        if args.output_directory is None:
            parser.error("photo processing requires an output directory")
        external = (
            CalibrationEvidence.model_validate_json(args.calibration.read_bytes())
            if args.calibration
            else None
        )
        result = process_photo(args.image, args.capture_config, args.output_directory, external)
    except (ValueError, OSError, cv2.error) as error:
        parser.error(str(error))
    print(f"{result.observation.observation_id}: {args.output_directory}")
    if not result.floor.reviewed_floor_mask.any():
        print("No visible floor coverage. Review the diagnostics and add verified floor polygons.")


if __name__ == "__main__":
    main()
