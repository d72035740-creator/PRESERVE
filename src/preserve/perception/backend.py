"""Local CPU backend implementing the canonical perception protocol."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import unquote, urlsplit

import cv2  # type: ignore[import-not-found, unused-ignore]
import numpy as np  # type: ignore[import-not-found, unused-ignore]
from pydantic import AwareDatetime, Field, FiniteFloat, StringConstraints, model_validator

from preserve.active_perception.requests import EvidenceRequest, region_requests
from preserve.schemas import (
    CalibrationEvidence,
    EvidenceReference,
    MetricPoint,
    OccupancyState,
    Polygon2D,
    SpatialObservation,
    UncertaintyReport,
)
from preserve.schemas.base import Contract, Identifier, Positive, Text
from preserve.schemas.spatial import Matrix3
from preserve.world_model.evidence import GATE_ASSUMPTION
from preserve.world_model.grid import GridSpec, runs
from preserve.world_model.scene import scene_assumption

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


class CaptureReview(Contract):
    reviewer_id: Identifier
    image_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class CalibrationRequired(ValueError):
    def __init__(self, message: str, request: EvidenceRequest) -> None:
        super().__init__(message)
        self.request = request


class CaptureConfig(Contract):
    grid: GridSpec
    floor_plane_id: Identifier
    captured_at: AwareDatetime
    scene_version: Identifier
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
    reviewed_footprint_pixels: tuple[tuple[Pixel, ...], ...] = ()
    reviewed_footprints: tuple[Polygon2D, ...] = ()
    review: CaptureReview | None = None
    synthetic: bool = False

    assistance_mode: Literal["automatic", "human-assisted", "ground-truth-assisted"] = (
        "human-assisted"
    )

    @model_validator(mode="after")
    def validate_assistance(self) -> Self:
        if self.assistance_mode == "automatic" and (
            not self.markers
            or self.fit
            or self.external_reference_pixel is not None
            or self.floor_seeds
            or self.floor_polygons
            or self.contact_segments
            or self.occluder_polygons
            or self.inferred_footprints
            or self.reviewed_footprint_pixels
            or self.reviewed_footprints
            or self.review is not None
        ):
            raise ValueError("automatic mode requires a marker plan and no manual geometry")
        if self.assistance_mode == "ground-truth-assisted" and not self.synthetic:
            raise ValueError("ground-truth-assisted configuration requires synthetic inputs")
        if (
            (self.reviewed_footprint_pixels or self.reviewed_footprints)
            and self.review is None
            and self.assistance_mode != "ground-truth-assisted"
        ):
            raise ValueError("confirmed obstacle footprints require a capture review")
        return self


@dataclass(frozen=True)
class ObservationResult:
    observation: SpatialObservation
    calibration: CalibrationResult
    floor: FloorResult
    image: Image
    evidence_requests: tuple[EvidenceRequest, ...]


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


def _marker_floor_seeds(image: Image, matched: dict[int, tuple[XY, ...]]) -> tuple[XY, ...]:
    """Choose a common surface color from pixels just outside surveyed floor tags."""
    candidates = []
    for marker_id, corners in matched.items():
        vertices = np.asarray(corners, dtype=np.float64)
        centre = vertices.mean(axis=0)
        points = centre + 1.5 * ((vertices + np.roll(vertices, 1, axis=0)) / 2.0 - centre)
        for u, v in np.rint(points).astype(int):
            if 1 <= u < image.shape[1] - 1 and 1 <= v < image.shape[0] - 1:
                candidates.append((marker_id, int(u), int(v)))
    if len(candidates) < 4:
        return ()
    samples = np.array([image[v, u] for _, u, v in candidates], dtype=np.uint8).reshape(-1, 1, 3)
    lab = cv2.cvtColor(samples, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    similar = np.linalg.norm(lab[:, None, :] - lab[None, :, :], axis=-1) <= 8.0
    clusters = [[candidates[i] for i in np.flatnonzero(close)] for close in similar]
    best = max(clusters, key=lambda group: (len({marker for marker, _, _ in group}), len(group)))
    if len({marker for marker, _, _ in best}) < 2 or len(best) * 2 <= len(candidates):
        return ()
    return tuple(dict.fromkeys((float(u), float(v)) for _, u, v in best))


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
        self,
        image: Image,
        source: EvidenceReference,
        external: CalibrationEvidence | None,
        matched: dict[int, tuple[XY, ...]],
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
        automatic = marker_correspondences(matched, layout)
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
        config = self.config
        marker_ids = {marker.marker_id for marker in config.markers}
        if len(marker_ids) != len(config.markers):
            raise ValueError("marker layout IDs must be unique")
        detected = detect_markers(image, config.dictionary) if marker_ids else {}
        matched = {marker: points for marker, points in detected.items() if marker in marker_ids}
        if config.review is not None and config.review.image_sha256 != digest:
            raise ValueError("capture review does not match the image SHA-256")
        try:
            calibrated = self._calibration(image, source, calibration, matched)
        except (ValueError, cv2.error) as error:
            raise CalibrationRequired(
                str(error),
                EvidenceRequest(
                    frame_id=config.grid.frame_id,
                    subject_id=source.evidence_id,
                    reason="metric-calibration-unavailable",
                    action="calibrate",
                ),
            ) from error
        reviewed = config.review is not None or config.assistance_mode == "ground-truth-assisted"
        footprints = list(config.reviewed_footprints)
        for vertices in config.reviewed_footprint_pixels:
            _validate_capture_points(image, vertices)
            metric = calibrated.floor_points(vertices)
            footprints.append(
                Polygon2D(
                    exterior=tuple(MetricPoint(x_m=float(x), y_m=float(y)) for x, y in metric)
                )
            )
        seeds = (
            _marker_floor_seeds(image, matched)
            if config.assistance_mode == "automatic"
            else config.floor_seeds
        )
        floor = floor_evidence(
            image,
            calibrated,
            config.grid,
            FloorAnnotations(
                config.floor_polygons,
                config.contact_segments,
                config.occluder_polygons,
                config.inferred_footprints,
                tuple(footprints),
                reviewed,
            ),
            SegmentationConfig(
                seeds,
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
                GATE_ASSUMPTION
                + digest
                + config.model_dump_json()
                + self.config_source.model_dump_json()
                + calibrated.calibration.model_dump_json()
            ).encode()
        ).hexdigest()
        evidence = tuple(
            dict.fromkeys((source, self.config_source, *calibrated.calibration.evidence))
        )
        report = calibrated.calibration.uncertainty
        regions = tuple(run.region_id for run in runs(reasons))
        review_label = (
            f"Capture reviewed by {config.review.reviewer_id}."
            if config.review
            else "Synthetic ground-truth annotations."
            if reviewed
            else "Capture geometry is unreviewed."
        )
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
                unknown_region_ids=regions,
                assumptions=(
                    scene_assumption(config.scene_version),
                    f"Perception assistance mode: {config.assistance_mode}.",
                    *report.assumptions,
                    GATE_ASSUMPTION,
                    review_label,
                    "FREE requires complete reviewed floor coverage under the calibrated model.",
                    "Material segmentation is a proposal and cannot support FREE.",
                    "Reviewed contacts and footprints lie on the floor plane.",
                    "Opaque foreground annotations explain occlusion under the pinhole model.",
                    f"Automatic segmentation accepted: {floor.automated_accepted}.",
                ),
            ),
        )
        return ObservationResult(
            observation,
            calibrated,
            floor,
            image,
            region_requests(config.grid, observation.observation_id, regions),
        )
