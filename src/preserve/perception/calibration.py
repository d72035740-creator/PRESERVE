"""Metric floor calibration in undistorted pixel coordinates."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

import cv2  # type: ignore[import-not-found, unused-ignore]
import numpy as np  # type: ignore[import-not-found, unused-ignore]
from numpy.typing import NDArray  # type: ignore[import-not-found, unused-ignore]

from preserve.schemas import CalibrationEvidence, EvidenceReference, UncertaintyReport
from preserve.schemas.spatial import Matrix3

XY = tuple[float, float]
FloatArray = NDArray[np.float64]
Image = NDArray[np.uint8]


@dataclass(frozen=True)
class CameraIntrinsics:
    matrix: Matrix3
    distortion: tuple[float, ...]

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix)
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or not np.allclose(matrix[2], (0, 0, 1))
            or not np.allclose((matrix[0, 1], matrix[1, 0]), (0, 0))
            or min(matrix[0, 0], matrix[1, 1]) <= 0
            or len(self.distortion) not in (4, 5, 8, 12, 14)
            or not all(map(isfinite, self.distortion))
        ):
            raise ValueError("invalid OpenCV pinhole intrinsics or distortion coefficients")

    def undistort(self, pixels: FloatArray) -> FloatArray:
        matrix = np.asarray(self.matrix, dtype=np.float64)
        result = cv2.undistortPointsIter(
            pixels.reshape(-1, 1, 2),
            matrix,
            np.asarray(self.distortion, dtype=np.float64),
            np.eye(3),
            matrix,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-11),
        ).reshape(-1, 2)
        return np.asarray(result, dtype=np.float64)


@dataclass(frozen=True)
class Correspondence:
    pixel: XY
    floor_m: XY


@dataclass(frozen=True)
class DistanceCheck:
    first_pixel: XY
    second_pixel: XY
    measured_m: float


@dataclass(frozen=True)
class CalibrationResult:
    calibration: CalibrationEvidence
    fit_errors_px: tuple[float, ...]
    fit_errors_m: tuple[float, ...]
    holdout_errors_m: tuple[float, ...]
    distance_errors_m: tuple[float, ...]
    camera_floor_m: XY | None
    intrinsics: CameraIntrinsics | None
    reference_pixel: XY

    def floor_points(self, pixels: tuple[XY, ...]) -> FloatArray:
        """Project independently identified floor-plane points from the original image."""
        points = _pixels(pixels, self.intrinsics)
        matrix = np.asarray(self.calibration.pixel_to_floor_homography)
        side = float(matrix[2] @ (*self.reference_pixel, 1))
        return project(matrix, points, side=side)


def _points(values: tuple[XY, ...]) -> FloatArray:
    points = np.asarray(values, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(points).all():
        raise ValueError("point coordinates must be finite")
    return points


def _pixels(values: tuple[XY, ...], intrinsics: CameraIntrinsics | None) -> FloatArray:
    points = _points(values)
    return intrinsics.undistort(points) if intrinsics and len(points) else points


def project(matrix: FloatArray, points: FloatArray, *, side: float | None = None) -> FloatArray:
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    depth = homogeneous[:, 2]
    if (
        not np.isfinite(homogeneous).all()
        or np.any(np.abs(depth) <= 1e-12 * np.linalg.norm(matrix[2]))
        or (side is not None and np.any(np.sign(depth) != np.sign(side)))
    ):
        raise ValueError("projection crosses or touches the calibrated floor horizon")
    result: FloatArray = homogeneous[:, :2] / depth[:, None]
    return result


def detect_markers(image: Image, dictionary: str = "DICT_4X4_50") -> dict[int, tuple[XY, ...]]:
    """Detect ordered ArUco corners (top-left clockwise in marker orientation)."""
    code = getattr(cv2.aruco, dictionary, None)
    if not dictionary.startswith("DICT_") or not isinstance(code, int):
        raise ValueError("unknown OpenCV ArUco dictionary")
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(code), parameters)
    corners, ids, _ = detector.detectMarkers(image)
    detections: dict[int, tuple[XY, ...]] = {}
    if ids is not None:
        for marker_id, corners_px in zip(ids.ravel(), corners, strict=True):
            if int(marker_id) in detections:
                raise ValueError(f"duplicate ArUco ID {marker_id} in image")
            detections[int(marker_id)] = tuple(
                (float(u), float(v)) for u, v in corners_px.reshape(4, 2)
            )
    return detections


def marker_correspondences(
    detections: dict[int, tuple[XY, ...]], layout: Mapping[int, tuple[XY, ...]]
) -> tuple[Correspondence, ...]:
    return tuple(
        Correspondence(pixel, floor)
        for marker_id in sorted(detections.keys() & layout.keys())
        for pixel, floor in zip(detections[marker_id], layout[marker_id], strict=True)
    )


def _normalize(points: FloatArray) -> tuple[FloatArray, FloatArray]:
    center = points.mean(axis=0)
    centered = points - center
    singular = np.linalg.svd(centered, compute_uv=False)
    if singular[0] <= 0 or singular[1] / singular[0] < 1e-3:
        raise ValueError("reference points are collinear or poorly spread")
    scale = np.sqrt(2) / np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    transform = np.array(
        [[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1]]
    )
    return centered * scale, transform


def _homography(pixels: FloatArray, floor: FloatArray) -> FloatArray:
    src, src_norm = _normalize(pixels)
    dst, dst_norm = _normalize(floor)
    u, v = src.T
    x, y = dst.T
    ones, zeros = np.ones(len(src)), np.zeros(len(src))
    first = np.column_stack((-u, -v, -ones, zeros, zeros, zeros, x * u, x * v, x))
    second = np.column_stack((zeros, zeros, zeros, -u, -v, -ones, y * u, y * v, y))
    system = np.vstack((first, second))
    _, singular, vectors = np.linalg.svd(system, full_matrices=len(system) < 9)
    if singular[7] / singular[0] < 1e-4:
        raise ValueError("calibration correspondences do not constrain a stable homography")
    matrix = np.linalg.inv(dst_norm) @ vectors[-1].reshape(3, 3) @ src_norm
    result: FloatArray = matrix / np.max(np.abs(matrix))
    if abs(np.linalg.det(result)) <= 1e-15:
        raise ValueError("calibration homography is numerically singular")
    return result


def _camera_floor(
    pixels: FloatArray, floor: FloatArray, intrinsics: CameraIntrinsics | None, limit: float
) -> XY | None:
    if intrinsics is None:
        return None
    matrix = np.asarray(intrinsics.matrix, dtype=np.float64)
    points = np.column_stack((floor, np.zeros(len(floor))))
    success, rotation, translation = cv2.solvePnP(points, pixels, matrix, None)
    if not success:
        return None
    world_to_camera, _ = cv2.Rodrigues(rotation)
    camera = (-world_to_camera.T @ translation).ravel()
    predicted, _ = cv2.projectPoints(points, rotation, translation, matrix, None)
    depths = (points @ world_to_camera.T + translation.ravel())[:, 2]
    if (
        camera[2] <= 0
        or np.any(depths <= 0)
        or np.max(np.linalg.norm(predicted.reshape(-1, 2) - pixels, axis=1)) > limit
    ):
        return None
    return float(camera[0]), float(camera[1])


def calibrate(
    fit: tuple[Correspondence, ...],
    *,
    frame_id: str,
    floor_plane_id: str,
    evidence: tuple[EvidenceReference, ...],
    intrinsics: CameraIntrinsics | None = None,
    holdout: tuple[Correspondence, ...] = (),
    distances: tuple[DistanceCheck, ...] = (),
    max_fit_error_px: float = 3.0,
    max_holdout_error_m: float | None = None,
) -> CalibrationResult:
    """Fit a homography and evaluate independently reserved points and distances."""
    if len(fit) < 4 or not isfinite(max_fit_error_px) or max_fit_error_px <= 0:
        raise ValueError("four or more correspondences and a positive pixel threshold are required")
    fit_pixels = {point.pixel for point in fit}
    fit_floor = {point.floor_m for point in fit}
    if len(fit_pixels) != len(fit) or len(fit_floor) != len(fit):
        raise ValueError("fit pixels and metric references must each be distinct")
    if any(point.pixel in fit_pixels or point.floor_m in fit_floor for point in holdout):
        raise ValueError("holdout points must be independent of the fit")
    if len({point.pixel for point in holdout}) != len(holdout) or len(
        {point.floor_m for point in holdout}
    ) != len(holdout):
        raise ValueError("holdout references must be distinct")
    if any(
        check.first_pixel == check.second_pixel
        or check.first_pixel in fit_pixels
        or check.second_pixel in fit_pixels
        or not isfinite(check.measured_m)
        or check.measured_m <= 0
        for check in distances
    ):
        raise ValueError("distance checks require two distinct held-out pixels and positive metres")

    pixels = _pixels(tuple(point.pixel for point in fit), intrinsics)
    floor = _points(tuple(point.floor_m for point in fit))
    matrix = _homography(pixels, floor)
    center = pixels.mean(axis=0)
    reference = (float(center[0]), float(center[1]))
    side = float(matrix[2] @ (*reference, 1))
    recovered = project(matrix, pixels, side=side)
    inverse_matrix: FloatArray = np.asarray(np.linalg.inv(matrix), dtype=np.float64)
    reprojection = project(inverse_matrix, floor)
    pixel_errors = tuple(map(float, np.linalg.norm(reprojection - pixels, axis=1)))
    if max(pixel_errors) > max_fit_error_px:
        raise ValueError("fit exceeded the maximum reprojection error")
    metric_errors = tuple(map(float, np.linalg.norm(recovered - floor, axis=1)))
    held = project(matrix, _pixels(tuple(point.pixel for point in holdout), intrinsics), side=side)
    held_errors = tuple(
        map(float, np.linalg.norm(held - _points(tuple(p.floor_m for p in holdout)), axis=1))
    )
    endpoints = tuple(p for check in distances for p in (check.first_pixel, check.second_pixel))
    mapped = project(matrix, _pixels(endpoints, intrinsics), side=side).reshape(-1, 2, 2)
    distance_errors = tuple(
        abs(float(np.linalg.norm(pair[1] - pair[0])) - check.measured_m)
        for check, pair in zip(distances, mapped, strict=True)
    )
    if max_holdout_error_m is not None:
        if (
            not isfinite(max_holdout_error_m)
            or max_holdout_error_m <= 0
            or not (held_errors or distance_errors)
        ):
            raise ValueError("a positive holdout threshold requires independent checks")
        if max((*held_errors, *distance_errors)) > max_holdout_error_m:
            raise ValueError("independent validation exceeded the maximum holdout error")
    measured = held_errors or distance_errors
    identity = sha256(
        repr((frame_id, floor_plane_id, evidence, fit, intrinsics, holdout, distances)).encode()
    ).hexdigest()
    rows: Matrix3 = tuple(tuple(map(float, row)) for row in matrix)  # type: ignore[assignment]
    calibration = CalibrationEvidence(
        calibration_id=f"cal:{identity}",
        frame_id=frame_id,
        floor_plane_id=floor_plane_id,
        pixel_to_floor_homography=rows,
        evidence=evidence,
        uncertainty=UncertaintyReport(
            empirical_error_m=max(measured) if measured else None,
            sample_count=len(measured) or None,
            evidence=evidence,
            assumptions=(
                "Single planar floor at capture resolution.",
                "Distortion was corrected using supplied pinhole intrinsics."
                if intrinsics
                else "No lens distortion parameters were supplied.",
                "Empirical maximum on held-out points (or distance checks) has no verified bound.",
            ),
        ),
    )
    return CalibrationResult(
        calibration,
        pixel_errors,
        metric_errors,
        held_errors,
        distance_errors,
        _camera_floor(pixels, floor, intrinsics, max_fit_error_px),
        intrinsics,
        reference,
    )
