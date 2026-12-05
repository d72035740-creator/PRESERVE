"""Depth-only geometry in a right-handed, measured floor coordinate frame."""

import numpy as np

from preserve.schemas import MetricGrid, MetricPoint, OccupancyState

FLOOR_TOLERANCE_M = 0.035
MIN_OBSTACLE_HEIGHT_M = 0.06
MAX_OBSTACLE_HEIGHT_M = 1.8


def transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def fit_floor(points: np.ndarray, cameras: np.ndarray) -> np.ndarray:
    """Fit reviewed floor samples and orient +z toward the cameras."""
    if len(points) < 6:
        raise ValueError("floor requires at least six spatially distributed samples")
    origin = points.mean(axis=0)
    _, singular, axes = np.linalg.svd(points - origin, full_matrices=False)
    if singular[1] < 0.15:
        raise ValueError("floor requires at least six spatially distributed samples")
    normal = axes[-1]
    heights = (cameras - origin) @ normal
    if np.median(heights) < 0:
        normal = -normal
        heights = -heights
    if np.any(heights < 0.1) or np.max(abs((points - origin) @ normal)) > FLOOR_TOLERANCE_M:
        raise ValueError("floor samples or camera heights are inconsistent")
    direction = np.eye(3)[np.argmin(abs(normal))]
    x = direction - direction.dot(normal) * normal
    x /= np.linalg.norm(x)
    result = np.eye(4)
    result[:3, :3] = [x, np.cross(normal, x), normal]
    result[:3, 3] = -result[:3, :3] @ origin
    return result


def occupancy(
    points: np.ndarray,
    frame: str,
    resolution: float = 0.10,
    *,
    floor_mask: np.ndarray | None = None,
    unlabeled_mask: np.ndarray | None = None,
) -> MetricGrid:
    """Rasterize observed returns. Unsupported and occluded cells stay unknown."""
    floor = abs(points[:, 2]) <= FLOOR_TOLERANCE_M
    obstruction = (points[:, 2] >= MIN_OBSTACLE_HEIGHT_M) & (points[:, 2] <= MAX_OBSTACLE_HEIGHT_M)
    if floor_mask is not None:
        floor &= floor_mask
    unlabeled_returns = np.zeros(len(points), dtype=bool)
    if unlabeled_mask is not None:
        unlabeled_returns = obstruction & unlabeled_mask
        obstruction &= ~unlabeled_mask
    valid = floor | obstruction | unlabeled_returns
    coords = np.floor(points[valid, :2] / resolution).astype(int)
    if not len(coords):
        raise ValueError("no floor or obstacle observations in the configured height band")
    origin = coords.min(axis=0)
    width, height = map(int, coords.max(axis=0) - origin + 1)
    if width * height > 250_000:
        raise ValueError("ground-truth grid exceeds cell budget")
    cols, rows = (coords - origin).T
    labels = np.zeros((height, width), dtype=np.uint8)
    np.maximum.at(
        labels,
        (rows, cols),
        np.where(obstruction[valid], 3, np.where(unlabeled_returns[valid], 2, 1)),
    )
    states = (
        OccupancyState.UNKNOWN,
        OccupancyState.FREE,
        OccupancyState.UNKNOWN,
        OccupancyState.OCCUPIED,
    )
    return MetricGrid(
        frame_id=frame,
        origin=MetricPoint(x_m=float(origin[0] * resolution), y_m=float(origin[1] * resolution)),
        resolution_m=resolution,
        width_cells=width,
        height_cells=height,
        cells=tuple(tuple(states[value] for value in row) for row in labels),
    )


def homography(camera_to_site: np.ndarray, intrinsics: list[float]) -> tuple:
    fx, fy, cx, cy = intrinsics
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    site_to_camera = np.linalg.inv(camera_to_site)
    inverse = np.linalg.inv(k @ site_to_camera[:3, [0, 1, 3]])
    return tuple(tuple(map(float, row)) for row in inverse)
