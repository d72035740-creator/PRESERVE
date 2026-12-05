"""Classify floor-plane image evidence and rasterize it in site metres."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

import cv2  # type: ignore[import-not-found, unused-ignore]
import numpy as np  # type: ignore[import-not-found, unused-ignore]
from numpy.typing import NDArray  # type: ignore[import-not-found, unused-ignore]
from shapely.geometry import LineString, Polygon, box

from preserve.schemas import OccupancyState, Polygon2D
from preserve.world_model.grid import GridSpec

from .calibration import XY, CalibrationResult, FloatArray, Image, project


class CellEvidence(StrEnum):
    FLOOR_AUTOMATED = "floor-automated"
    FLOOR_MANUAL = "floor-manual"
    FLOOR_UNREVIEWED = "floor-unreviewed"
    FOOTPRINT_REVIEWED = "reviewed-footprint"
    CONFLICT = "conflict"
    OBSTACLE_CONTACT = "obstacle-contact"
    FOOTPRINT_INFERRED = "inferred-footprint"
    OCCLUDED = "occluded"
    PARTIAL_COVERAGE = "partial-coverage"
    OUT_OF_VIEW = "out-of-view"
    FLOOR_UNCONFIRMED = "floor-unconfirmed"


@dataclass(frozen=True)
class FloorAnnotations:
    """Image annotations use original pixels, footprints use site metres."""

    floor_polygons: tuple[tuple[XY, ...], ...] = ()
    contact_segments: tuple[tuple[XY, ...], ...] = ()
    occluder_polygons: tuple[tuple[XY, ...], ...] = ()
    inferred_footprints: tuple[Polygon2D, ...] = ()
    reviewed_footprints: tuple[Polygon2D, ...] = ()
    annotations_reviewed: bool = False


@dataclass(frozen=True)
class SegmentationConfig:
    floor_seeds: tuple[XY, ...] = ()
    lab_threshold: float = 18.0
    min_floor_fraction: float = 0.02
    max_floor_fraction: float = 0.85

    def __post_init__(self) -> None:
        if not (
            isfinite(self.lab_threshold)
            and self.lab_threshold > 0
            and 0 < self.min_floor_fraction < self.max_floor_fraction <= 1
        ):
            raise ValueError("invalid segmentation thresholds")


@dataclass(frozen=True)
class FloorResult:
    labels: tuple[tuple[CellEvidence, ...], ...]
    proposal_mask: Image
    reviewed_floor_mask: Image
    occluder_mask: Image
    floor_boundaries_m: tuple[tuple[XY, ...], ...]
    contact_boundaries_m: tuple[tuple[XY, ...], ...]
    automated_fraction: float
    automated_accepted: bool

    @property
    def floor_mask(self) -> Image:
        """Visible reviewed floor before cell-level conflict resolution."""
        return self.reviewed_floor_mask

    @property
    def observed_cells(self) -> int:
        observed = {
            CellEvidence.FLOOR_MANUAL,
            CellEvidence.OBSTACLE_CONTACT,
            CellEvidence.FOOTPRINT_REVIEWED,
        }
        return sum(label in observed for row in self.labels for label in row)


def _undistorted(image: Image, calibration: CalibrationResult) -> Image:
    intrinsics = calibration.intrinsics
    if intrinsics is None:
        return image
    result = cv2.undistort(image, np.asarray(intrinsics.matrix), np.asarray(intrinsics.distortion))
    return np.asarray(result, dtype=np.uint8)


def _polygon_mask(
    shape: tuple[int, int],
    polygons: tuple[tuple[XY, ...], ...],
    calibration: CalibrationResult,
    *,
    erode_boundary: bool = False,
) -> Image:
    mask = np.zeros(shape, dtype=np.uint8)
    for ring in polygons:
        raw = np.asarray(ring, dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] != 2 or not np.isfinite(raw).all():
            raise ValueError("annotation pixels must be finite XY pairs")
        if len(raw) < 3 or not Polygon(raw).is_valid or np.any(raw < 0):
            raise ValueError("annotation polygon must be simple and within the image")
        if np.any(raw >= (shape[1], shape[0])):
            raise ValueError("annotation polygon must be within the image")
        # Rasterize in raw pixels first so straight annotation edges may bend under correction.
        cv2.fillPoly(mask, [np.rint(raw * 16).astype(np.int32)], 255, shift=4)
    if erode_boundary:
        # fillPoly includes pixels touched by a rasterized boundary. Exclude that strip
        # before warping to ensure a fractional annotation edge cannot authorize free space.
        eroded = cv2.erode(
            mask,
            np.ones((3, 3), dtype=np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        mask = np.asarray(eroded, dtype=np.uint8).reshape(shape)
    corrected = _undistorted(mask, calibration)
    result: Image = np.where(corrected == 255, 255, 0).astype(np.uint8)
    return np.asarray(result, dtype=np.uint8)


def _segment(
    image: Image,
    valid: Image,
    excluded: Image,
    config: SegmentationConfig,
    calibration: CalibrationResult,
) -> tuple[Image, float, bool]:
    empty = np.zeros(image.shape[:2], dtype=np.uint8)
    if not config.floor_seeds:
        return empty, 0.0, False
    points = np.asarray(config.floor_seeds, dtype=np.float64)
    if not np.isfinite(points).all() or np.any(points < 0):
        raise ValueError("floor seeds must be finite pixels inside the image")
    if calibration.intrinsics:
        points = calibration.intrinsics.undistort(points)
    seeds = np.rint(points).astype(np.int32)
    width, height = image.shape[1], image.shape[0]
    if np.any(seeds < 0) or np.any(seeds >= (width, height)):
        raise ValueError("floor seeds must be inside the corrected image")
    x, y = seeds.T
    if np.any((excluded[y, x] > 0) | (valid[y, x] != 255)):
        raise ValueError("floor seeds must lie on valid pixels outside annotated occluders")
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    similar = np.zeros(image.shape[:2], dtype=np.bool_)
    for sample in lab[y, x]:
        similar |= np.sum((lab - sample) ** 2, axis=-1) <= config.lab_threshold**2
    candidate = (similar & (excluded == 0) & (valid == 255)).astype(np.uint8)
    _, components = cv2.connectedComponents(candidate, connectivity=4)
    mask: Image = (np.isin(components, components[y, x]) & (components != 0)).astype(np.uint8)
    fraction = float(int(mask.sum()) / max(1, int(np.count_nonzero(valid == 255))))
    accepted = config.min_floor_fraction <= fraction <= config.max_floor_fraction
    return mask * 255 if accepted else empty, fraction, accepted


def _pixel_geometry(
    grid: GridSpec, calibration: CalibrationResult
) -> tuple[FloatArray, NDArray[np.bool_]]:
    columns, rows = np.meshgrid(np.arange(grid.width_cells), np.arange(grid.height_cells))
    corners = np.stack(
        [
            np.stack(
                (
                    grid.origin.x_m + (columns + dx) * grid.resolution_m,
                    grid.origin.y_m + (rows + dy) * grid.resolution_m,
                    np.ones_like(columns),
                ),
                axis=-1,
            )
            for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))
        ],
        axis=-2,
    )
    forward = np.asarray(calibration.calibration.pixel_to_floor_homography)
    inverse = np.linalg.inv(forward)
    homogeneous = corners @ inverse.T
    reference_depth = float(forward[2] @ (*calibration.reference_pixel, 1))
    depth = homogeneous[..., 2]
    in_front = np.all(depth * np.sign(reference_depth) > 1e-12, axis=-1)
    depth = np.where(in_front[..., None], depth, np.nan)
    corrected = homogeneous[..., :2] / depth[..., None]
    return corrected, in_front


def _projected_bounds(pixels: FloatArray, image_shape: tuple[int, ...]) -> tuple[int, ...] | None:
    x0, y0 = np.floor(pixels.min(axis=0))
    x1, y1 = np.ceil(pixels.max(axis=0))
    height, width = image_shape[:2]
    if x0 < 0 or y0 < 0 or x1 >= width or y1 >= height:
        return None
    return int(x0), int(y0), int(x1), int(y1)


def _sum(integral: FloatArray, bounds: tuple[int, ...]) -> int:
    x0, y0, x1, y1 = bounds
    return int(
        integral[y1 + 1, x1 + 1] - integral[y0, x1 + 1] - integral[y1 + 1, x0] + integral[y0, x0]
    )


def _area(bounds: tuple[int, ...]) -> int:
    x0, y0, x1, y1 = bounds
    return (x1 - x0 + 1) * (y1 - y0 + 1)


def _contact_geometry(
    annotations: FloorAnnotations, calibration: CalibrationResult, shape: tuple[int, ...]
) -> tuple[tuple[XY, ...], ...]:
    boundaries = []
    for line in annotations.contact_segments:
        if len(line) < 2 or any(not (0 <= x < shape[1] and 0 <= y < shape[0]) for x, y in line):
            raise ValueError("contact polylines require two or more in-image floor contact pixels")
        # Densify before undistortion so curved corrected segments are followed.
        samples: list[XY] = []
        for start, end in zip(line, line[1:], strict=False):
            steps = max(2, int(np.linalg.norm(np.subtract(end, start))) + 1)
            samples.extend(
                zip(
                    np.linspace(start[0], end[0], steps),
                    np.linspace(start[1], end[1], steps),
                    strict=True,
                )
            )
        points = calibration.floor_points(tuple(samples))
        boundary = tuple((float(x), float(y)) for x, y in points)
        if LineString(boundary).length == 0:
            raise ValueError("contact polylines must have positive length")
        boundaries.append(boundary)
    return tuple(boundaries)


def _floor_boundaries(mask: Image, calibration: CalibrationResult) -> tuple[tuple[XY, ...], ...]:
    forward = np.asarray(calibration.calibration.pixel_to_floor_homography)
    side = float(forward[2] @ (*calibration.reference_pixel, 1))
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    output = []
    for contour in contours:
        pixels = contour.reshape(-1, 2)
        if len(pixels) < 3:
            continue
        try:
            mapped = project(forward, pixels.astype(np.float64), side=side)
        except ValueError:
            continue
        output.append(tuple((float(x), float(y)) for x, y in mapped))
    return tuple(output)


def _uses_occlusion_ray(occluders: FloatArray, bounds: tuple[int, ...]) -> bool:
    # Every projected floor ray terminates inside the annotated opaque foreground.
    # Silhouette rays explain unknown space only and never create free evidence.
    return _sum(occluders, bounds) == _area(bounds)


def _classify(
    bounds: tuple[int, ...],
    manual: FloatArray,
    automatic: FloatArray,
    occluders: FloatArray,
    valid: FloatArray,
) -> CellEvidence:
    area = _area(bounds)
    if _sum(valid, bounds) != area:
        return CellEvidence.OUT_OF_VIEW
    if _uses_occlusion_ray(occluders, bounds):
        return CellEvidence.OCCLUDED
    if _sum(manual, bounds) == area:
        return CellEvidence.FLOOR_MANUAL
    if _sum(automatic, bounds) == area:
        return CellEvidence.FLOOR_AUTOMATED
    if _sum(manual, bounds) or _sum(automatic, bounds):
        return CellEvidence.PARTIAL_COVERAGE
    return CellEvidence.FLOOR_UNCONFIRMED


def floor_evidence(
    image: Image,
    calibration: CalibrationResult,
    grid: GridSpec,
    annotations: FloorAnnotations = FloorAnnotations(),
    segmentation: SegmentationConfig = SegmentationConfig(),
) -> FloorResult:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or image.size == 0:
        raise ValueError("expected a nonempty uint8 BGR image")
    if grid.frame_id != calibration.calibration.frame_id:
        raise ValueError("grid and calibration must share the site frame")
    shape = (image.shape[0], image.shape[1])
    corrected = _undistorted(image, calibration)
    valid = _undistorted(np.full(shape, 255, dtype=np.uint8), calibration)
    occluders = _polygon_mask(shape, annotations.occluder_polygons, calibration)
    manual = _polygon_mask(shape, annotations.floor_polygons, calibration, erode_boundary=True)
    manual[occluders != 0] = 0
    manual[valid != 255] = 0
    automatic, fraction, accepted = _segment(corrected, valid, occluders, segmentation, calibration)
    # Do not accept mixed pixels immediately next to the segmented frontier.
    eroded = cv2.erode(
        automatic, np.ones((3, 3), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    automatic = np.asarray(eroded, dtype=np.uint8)
    combined = np.bitwise_or(manual, automatic)
    reviewed_mask = manual if annotations.annotations_reviewed else np.zeros_like(manual)
    contact_boundaries = _contact_geometry(annotations, calibration, image.shape)
    contacts = tuple(LineString(line) for line in contact_boundaries)

    def polygons(items: tuple[Polygon2D, ...]) -> tuple[Polygon, ...]:
        return tuple(
            Polygon(
                [(p.x_m, p.y_m) for p in item.exterior],
                [[(p.x_m, p.y_m) for p in hole] for hole in item.holes],
            )
            for item in items
        )

    footprints = polygons(annotations.inferred_footprints)
    reviewed_footprints = polygons(annotations.reviewed_footprints)
    manual_i, auto_i, occluder_i, valid_i = (
        cv2.integral((mask == 255).astype(np.uint8), sdepth=cv2.CV_64F)
        for mask in (manual, automatic, occluders, valid)
    )
    projected, in_front = _pixel_geometry(grid, calibration)
    rows = []
    for row in range(grid.height_cells):
        labels = []
        for col in range(grid.width_cells):
            bounds = (
                _projected_bounds(projected[row, col], image.shape) if in_front[row, col] else None
            )
            label = (
                _classify(bounds, manual_i, auto_i, occluder_i, valid_i)
                if bounds is not None
                else CellEvidence.OUT_OF_VIEW
            )
            if label is CellEvidence.FLOOR_MANUAL and not annotations.annotations_reviewed:
                label = CellEvidence.FLOOR_UNREVIEWED
            if contacts or footprints or reviewed_footprints:
                cell = box(*grid.bounds(row, col))
                contact = any(line.intersects(cell) for line in contacts)
                approved = any(shape.intersects(cell) for shape in reviewed_footprints)
                inferred = any(shape.intersects(cell) for shape in footprints)
                if label is CellEvidence.FLOOR_MANUAL and (approved or contact or inferred):
                    label = CellEvidence.CONFLICT
                elif approved:
                    label = CellEvidence.FOOTPRINT_REVIEWED
                elif contact and annotations.annotations_reviewed:
                    label = CellEvidence.OBSTACLE_CONTACT
                elif inferred or contact:
                    label = CellEvidence.FOOTPRINT_INFERRED
            labels.append(label)
        rows.append(tuple(labels))
    return FloorResult(
        tuple(rows),
        combined if not annotations.annotations_reviewed else automatic,
        reviewed_mask,
        occluders,
        _floor_boundaries(reviewed_mask, calibration),
        contact_boundaries if annotations.annotations_reviewed else (),
        fraction,
        accepted,
    )


def occupancy(label: CellEvidence) -> OccupancyState:
    if label is CellEvidence.FLOOR_MANUAL:
        return OccupancyState.FREE
    if label in (CellEvidence.OBSTACLE_CONTACT, CellEvidence.FOOTPRINT_REVIEWED):
        return OccupancyState.OCCUPIED
    return OccupancyState.UNKNOWN


def rectify(image: Image, calibration: CalibrationResult, grid: GridSpec) -> Image:
    """Rectify for display with +y up and one output pixel per grid cell."""
    if grid.frame_id != calibration.calibration.frame_id:
        raise ValueError("grid and calibration must share the site frame")
    pixels, in_front = _pixel_geometry(grid, calibration)
    # A projective quadrilateral's diagonal midpoints are not its projected centre.
    forward = np.asarray(calibration.calibration.pixel_to_floor_homography)
    inverse = np.linalg.inv(forward)
    x, y = np.meshgrid(np.arange(grid.width_cells), np.arange(grid.height_cells))
    centres = (
        np.stack(
            (
                grid.origin.x_m + (x + 0.5) * grid.resolution_m,
                grid.origin.y_m + (y + 0.5) * grid.resolution_m,
                np.ones_like(x),
            ),
            axis=-1,
        )
        @ inverse.T
    )
    valid = in_front & np.isfinite(pixels).all(axis=(-1, -2))
    depth = np.where(valid, centres[..., 2], np.nan)
    source = np.where(valid[..., None], centres[..., :2] / depth[..., None], -1)
    result = cv2.remap(
        _undistorted(image, calibration),
        source[::-1, :, 0].astype(np.float32),
        source[::-1, :, 1].astype(np.float32),
        cv2.INTER_LINEAR,
    )
    return np.asarray(result, dtype=np.uint8)
