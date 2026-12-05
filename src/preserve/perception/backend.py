"""Local CPU backend implementing the canonical perception protocol."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Annotated
from urllib.parse import unquote, urlsplit

import cv2  # type: ignore[import-not-found, unused-ignore]
import numpy as np  # type: ignore[import-not-found, unused-ignore]
from pydantic import AwareDatetime, Field, FiniteFloat

from preserve.schemas import (
    CalibrationEvidence,
    EvidenceReference,
    OccupancyState,
    Polygon2D,
    SpatialObservation,
    UncertaintyReport,
)
from preserve.schemas.base import Contract, Identifier, Positive, Text
from preserve.schemas.spatial import Matrix3
from preserve.world_model.grid import GridSpec, runs

from .calibration import (
    XY,
    CalibrationResult,
    CameraIntrinsics,
    Correspondence,
    DistanceCheck,
    Image,
    calibrate,
    detect_markers,
    marker_correspondences,
)
from .floor import FloorAnnotations, FloorResult, SegmentationConfig, floor_evidence, occupancy

Pixel = tuple[FiniteFloat, FiniteFloat]
Quad = tuple[Pixel, Pixel, Pixel, Pixel]


class ReferencePoint(Contract):
    pixel: Pixel
    floor_m: Pixel


class ReferenceDistance(Contract):
    first_pixel: Pixel
    second_pixel: Pixel
    measured_m: Positive


class MarkerLocation(Contract):
    marker_id: Annotated[int, Field(ge=0)]
    floor_corners_m: Quad


class CaptureConfig(Contract):
    grid: GridSpec
    floor_plane_id: Identifier
    captured_at: AwareDatetime
    intrinsics_matrix: Matrix3 | None = None
    distortion: tuple[FiniteFloat, ...] = ()
    fit: tuple[ReferencePoint, ...] = ()
    holdout: tuple[ReferencePoint, ...] = ()
    distances: tuple[ReferenceDistance, ...] = ()
    markers: tuple[MarkerLocation, ...] = ()
    dictionary: Text = "DICT_4X4_50"
    max_fit_error_px: Positive = 3.0
    max_holdout_error_m: Positive | None = None
    external_reference_pixel: Pixel | None = None
    floor_seeds: tuple[Pixel, ...] = ()
    lab_threshold: Positive = 18.0
    min_floor_fraction: Positive = 0.02
    max_floor_fraction: Positive = 0.85
    floor_polygons: tuple[tuple[Pixel, ...], ...] = ()
    contact_segments: tuple[tuple[Pixel, ...], ...] = ()
    occluder_polygons: tuple[tuple[Pixel, ...], ...] = ()
    inferred_footprints: tuple[Polygon2D, ...] = ()
    synthetic: bool = False


@dataclass(frozen=True)
class ObservationResult:
    observation: SpatialObservation
    calibration: CalibrationResult
    floor: FloorResult
    image: Image


def read_local_image(source: EvidenceReference) -> tuple[Image, str]:
    parts = urlsplit(source.source_uri)
    if parts.scheme not in ("", "file") or parts.netloc not in ("", "localhost"):
        raise ValueError("OpenCVBackend requires a local image path or file URI")
    path = Path(unquote(parts.path) if parts.scheme else source.source_uri)
    content = path.read_bytes()
    digest = sha256(content).hexdigest()
    if source.sha256 is not None and digest != source.sha256:
        raise ValueError("capture does not match its evidence SHA-256")
    # Ignore EXIF orientation so intrinsics and annotations use the stored pixel array.
    image = cv2.imdecode(
        np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if image is None:
        raise ValueError(f"OpenCV could not decode {path}")
    return np.asarray(image, dtype=np.uint8), digest


def _intrinsics(config: CaptureConfig) -> CameraIntrinsics | None:
    if config.intrinsics_matrix is None:
        if config.distortion:
            raise ValueError("distortion requires an intrinsics matrix")
        return None
    return CameraIntrinsics(config.intrinsics_matrix, config.distortion or (0.0,) * 5)


def _validate_capture_points(image: Image, points: tuple[XY, ...]) -> None:
    if any(not (0 <= u < image.shape[1] and 0 <= v < image.shape[0]) for u, v in points):
        raise ValueError("calibration pixels must be inside the original stored image")


class OpenCVBackend:
    """Configure one capture, then use observe or access sidecars through analyze."""

    def __init__(self, config: CaptureConfig, config_source: EvidenceReference) -> None:
        self.config = config
        self.config_source = config_source

    def observe(
        self, source: EvidenceReference, calibration: CalibrationEvidence | None = None
    ) -> SpatialObservation:
        return self.analyze(source, calibration).observation

    def _calibration(
        self, image: Image, source: EvidenceReference, external: CalibrationEvidence | None
    ) -> CalibrationResult:
        config = self.config
        intrinsics = _intrinsics(config)
        if external is not None:
            if (
                external.frame_id != config.grid.frame_id
                or external.floor_plane_id != config.floor_plane_id
                or config.external_reference_pixel is None
                or config.fit
                or config.markers
                or config.holdout
                or config.distances
            ):
                raise ValueError(
                    "external calibration requires a matching frame and floor plane, an "
                    "undistorted floor reference pixel, and no local fit or holdout inputs"
                )
            _validate_capture_points(image, (config.external_reference_pixel,))
            matrix = np.asarray(external.pixel_to_floor_homography)
            if abs(float(matrix[2] @ (*config.external_reference_pixel, 1))) <= (
                1e-12 * np.linalg.norm(matrix[2])
            ):
                raise ValueError("external floor reference pixel lies on the homography horizon")
            if config.max_holdout_error_m is not None:
                raise ValueError("holdout threshold requires local independent checks")
            return CalibrationResult(
                external, (), (), (), (), None, intrinsics, config.external_reference_pixel
            )
        if config.external_reference_pixel is not None:
            raise ValueError("external_reference_pixel requires external calibration evidence")
        manual = tuple(Correspondence(point.pixel, point.floor_m) for point in config.fit)
        layout = {marker.marker_id: marker.floor_corners_m for marker in config.markers}
        if len(layout) != len(config.markers):
            raise ValueError("marker layout IDs must be unique")
        automatic = (
            marker_correspondences(detect_markers(image, config.dictionary), layout)
            if (layout)
            else ()
        )
        holdout = tuple(Correspondence(point.pixel, point.floor_m) for point in config.holdout)
        distances = tuple(
            DistanceCheck(item.first_pixel, item.second_pixel, item.measured_m)
            for item in config.distances
        )
        _validate_capture_points(
            image,
            tuple(p.pixel for p in manual + holdout)
            + tuple(pixel for item in distances for pixel in (item.first_pixel, item.second_pixel)),
        )
        provenance = EvidenceReference(
            evidence_id=f"fit:{sha256(repr((source, self.config_source)).encode()).hexdigest()}",
            source_uri=self.config_source.source_uri,
            sha256=self.config_source.sha256,
            description=(
                f"Calibration inputs: {len(manual)} manual and {len(automatic)} ArUco fit corners, "
                f"{len(holdout)} independent point checks and {len(distances)} distance checks."
            ),
        )
        return calibrate(
            manual + automatic,
            frame_id=config.grid.frame_id,
            floor_plane_id=config.floor_plane_id,
            evidence=(source, self.config_source, provenance),
            intrinsics=intrinsics,
            holdout=holdout,
            distances=distances,
            max_fit_error_px=config.max_fit_error_px,
            max_holdout_error_m=config.max_holdout_error_m,
        )

    def analyze(
        self, source: EvidenceReference, calibration: CalibrationEvidence | None = None
    ) -> ObservationResult:
        image, digest = read_local_image(source)
        source = EvidenceReference(
            evidence_id=source.evidence_id,
            source_uri=source.source_uri,
            sha256=digest,
            description=f"Synthetic capture: {source.description}"
            if self.config.synthetic
            else source.description,
        )
        calibrated = self._calibration(image, source, calibration)
        config = self.config
        floor = floor_evidence(
            image,
            calibrated,
            config.grid,
            FloorAnnotations(
                config.floor_polygons,
                config.contact_segments,
                config.occluder_polygons,
                config.inferred_footprints,
            ),
            SegmentationConfig(
                config.floor_seeds,
                config.lab_threshold,
                config.min_floor_fraction,
                config.max_floor_fraction,
            ),
        )
        cells = tuple(tuple(occupancy(label) for label in row) for row in floor.labels)
        reasons = tuple(
            tuple(
                label.value if state is OccupancyState.UNKNOWN else ""
                for label, state in zip(row, cell_row, strict=True)
            )
            for row, cell_row in zip(floor.labels, cells, strict=True)
        )
        identity = sha256(
            (
                digest
                + config.model_dump_json()
                + self.config_source.model_dump_json()
                + calibrated.calibration.model_dump_json()
            ).encode()
        ).hexdigest()
        evidence = tuple(
            dict.fromkeys((source, self.config_source, *calibrated.calibration.evidence))
        )
        report = calibrated.calibration.uncertainty
        observation = SpatialObservation(
            observation_id=f"obs:{identity}",
            captured_at=config.captured_at,
            frame_id=config.grid.frame_id,
            image=source,
            calibration=calibrated.calibration,
            floor_occupancy=config.grid.grid(cells),
            uncertainty=UncertaintyReport(
                empirical_error_m=report.empirical_error_m,
                sample_count=report.sample_count,
                evidence=evidence,
                unknown_region_ids=tuple(run.region_id for run in runs(reasons)),
                assumptions=(
                    *report.assumptions,
                    "Free cells require full projected pixel coverage under the floor model.",
                    "Seeded material is assumed to identify visible floor.",
                    "Manual contacts lie on the floor plane. Inferred footprints remain unknown.",
                    "Opaque foreground annotations explain occlusion under the pinhole model.",
                    f"Automatic segmentation accepted: {floor.automated_accepted}.",
                ),
            ),
        )
        return ObservationResult(observation, calibrated, floor, image)
