"""Registered optical-depth observations with surveyed floor-control checks."""

from io import BytesIO
from typing import Annotated

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import AwareDatetime, Field, FiniteFloat

from preserve.schemas import (
    CalibrationEvidence,
    EvidenceReference,
    MetricPoint,
    OccupancyState,
    SpatialObservation,
    UncertaintyReport,
)
from preserve.schemas.base import Contract, Identifier, Nonnegative, Positive
from preserve.schemas.spatial import Matrix3
from preserve.world_model.evidence import GATE_ASSUMPTION
from preserve.world_model.grid import GridSpec, runs
from preserve.world_model.scene import scene_assumption

Vector4 = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
Pixel = tuple[Annotated[int, Field(ge=0)], Annotated[int, Field(ge=0)]]
DepthArray = NDArray[np.float64]


class FloorCheck(Contract):
    pixel_xy: Pixel
    floor_xy_m: MetricPoint


class RegisteredDepthConfig(Contract):
    observation_id: Identifier
    captured_at: AwareDatetime
    scene_version: Identifier
    floor_plane_id: Identifier
    grid: GridSpec
    intrinsics: Matrix3
    camera_to_site: tuple[Vector4, Vector4, Vector4, Vector4]
    checks: Annotated[tuple[FloorCheck, ...], Field(min_length=4, max_length=128)]
    max_control_error_m: Positive
    floor_band_m: Positive
    minimum_obstacle_height_m: Positive
    maximum_obstacle_height_m: Positive
    depth_sigma_m: Nonnegative | None = None
    max_cell_dropout_fraction: Annotated[float, Field(ge=0.0, le=0.10)] = 0.0
    min_cell_support_pixels: Annotated[int, Field(ge=1)] = 9
    calibration_source: EvidenceReference


class DepthDiagnostics(Contract):
    control_rmse_m: Nonnegative
    control_max_error_m: Nonnegative
    control_count: int
    depth_sigma_m: Nonnegative | None
    free_cells: int
    occupied_cells: int
    unknown_cells: int


def decode_optical_depth(data: bytes) -> DepthArray:
    """Read a single NPY array in SI metres. Missing depth is zero or nonfinite."""
    stream = BytesIO(data)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError("depth must be an NPY v1 or v2 array")
    if (
        len(shape) != 2
        or any(dimension < 2 or dimension > 4096 for dimension in shape)
        or dtype.kind != "f"
        or dtype.itemsize not in (4, 8)
        or len(data) - stream.tell() != shape[0] * shape[1] * dtype.itemsize
    ):
        raise ValueError("depth must be a bounded two-dimensional float32/64 array in metres")
    stream.seek(0)
    return np.asarray(np.load(stream, allow_pickle=False), dtype=np.float64)


def observe_registered_depth(
    depth: DepthArray,
    config: RegisteredDepthConfig,
    rgb_evidence: EvidenceReference,
    depth_evidence: EvidenceReference,
) -> tuple[SpatialObservation, DepthDiagnostics]:
    """Project whole cells onto the registered depth image and check visible floor support."""
    k = np.asarray(config.intrinsics, dtype=np.float64)
    camera_to_site = np.asarray(config.camera_to_site, dtype=np.float64)
    rotation = camera_to_site[:3, :3]
    center = camera_to_site[:3, 3]
    if (
        not np.allclose(k[2], (0, 0, 1))
        or k[0, 0] <= 0
        or k[1, 1] <= 0
        or abs(k[1, 0]) > 1e-9
        or not np.allclose(camera_to_site[3], (0, 0, 0, 1))
        or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)
        or center[2] <= 0
        or not config.floor_band_m
        < config.minimum_obstacle_height_m
        < config.maximum_obstacle_height_m
    ):
        raise ValueError("expected rectified camera intrinsics and a proper camera-to-floor pose")
    height, width = depth.shape
    pixels = np.array([check.pixel_xy for check in config.checks])
    expected = np.array([[c.floor_xy_m.x_m, c.floor_xy_m.y_m, 0.0] for c in config.checks])
    if (
        len(set(map(tuple, pixels))) != len(pixels)
        or np.linalg.matrix_rank(expected[:, :2] - expected[:, :2].mean(axis=0)) != 2
        or np.any(pixels[:, 0] >= width)
        or np.any(pixels[:, 1] >= height)
    ):
        raise ValueError("floor controls must be distinct, distributed and in the image")
    inverse_k = np.linalg.inv(k)
    u, v = pixels.T
    control_z = depth[v, u]
    control_rays = np.column_stack((pixels, np.ones(len(pixels)))) @ inverse_k.T
    measured = (control_rays * control_z[:, None]) @ rotation.T + center
    errors = np.linalg.norm(measured - expected, axis=1)
    if not np.all(np.isfinite(control_z) & (control_z > 0)) or (
        float(errors.max()) > config.max_control_error_m
    ):
        raise ValueError("independent floor controls failed the registered-depth calibration gate")

    site_to_camera = np.linalg.inv(camera_to_site)
    projection = k @ site_to_camera[:3, [0, 1, 3]]
    homography = np.linalg.inv(projection)
    y, x = np.indices(depth.shape, dtype=np.float64)
    site_rays = (
        x.reshape(height, width, 1) * inverse_k.T[0]
        + y.reshape(height, width, 1) * inverse_k.T[1]
        + inverse_k.T[2]
    )
    site_rays = site_rays @ rotation.T
    valid = np.isfinite(depth) & (depth > 0)
    heights = np.where(valid, depth, 0) * site_rays[..., 2] + center[2]
    support = valid & (site_rays[..., 2] < 0) & (abs(heights) <= config.floor_band_m)
    # Integral images permit a conservative outward rectangular bound for each projected cell.
    non_floor_valid = valid & ~support
    missing_depth = ~valid
    rejected_non_floor = cv2.integral(
        np.asarray(non_floor_valid, dtype=np.uint8), sdepth=cv2.CV_32S
    )
    missing_int = cv2.integral(np.asarray(missing_depth, dtype=np.uint8), sdepth=cv2.CV_32S)
    support_int = cv2.integral(np.asarray(support, dtype=np.uint8), sdepth=cv2.CV_32S)

    grid = config.grid
    if grid.height_cells * grid.width_cells > 100_000:
        raise ValueError("registered-depth grid exceeds the cell budget")
    elevated = valid & (heights >= config.minimum_obstacle_height_m)
    elevated &= heights <= config.maximum_obstacle_height_m
    contacts = site_rays[elevated, :2] * depth[elevated, None] + center[:2]
    columns = np.floor((contacts[:, 0] - grid.origin.x_m) / grid.resolution_m).astype(int)
    rows = np.floor((contacts[:, 1] - grid.origin.y_m) / grid.resolution_m).astype(int)
    inside = (
        (rows >= 0) & (rows < grid.height_cells) & (columns >= 0) & (columns < grid.width_cells)
    )
    hit = np.zeros((grid.height_cells, grid.width_cells), dtype=np.bool_)
    hit[rows[inside], columns[inside]] = True

    cells = []
    for row in range(grid.height_cells):
        states = []
        for col in range(grid.width_cells):
            if hit[row, col]:
                states.append(OccupancyState.OCCUPIED)
                continue
            x0, y0, x1, y1 = grid.bounds(row, col)
            projected = np.array([[x0, y0, 1], [x0, y1, 1], [x1, y0, 1], [x1, y1, 1]])
            projected = projected @ projection.T
            state = OccupancyState.UNKNOWN
            if np.all(projected[:, 2] > 0):
                image = projected[:, :2] / projected[:, 2, None]
                left, top = np.floor(image.min(axis=0)).astype(int)
                right, bottom = np.ceil(image.max(axis=0)).astype(int) + 1
                if 0 <= left < right <= width and 0 <= top < bottom <= height:
                    non_floor_cnt = (
                        rejected_non_floor[bottom, right]
                        - rejected_non_floor[top, right]
                        - rejected_non_floor[bottom, left]
                        + rejected_non_floor[top, left]
                    )
                    missing_cnt = (
                        missing_int[bottom, right]
                        - missing_int[top, right]
                        - missing_int[bottom, left]
                        + missing_int[top, left]
                    )
                    support_cnt = (
                        support_int[bottom, right]
                        - support_int[top, right]
                        - support_int[bottom, left]
                        + support_int[top, left]
                    )
                    area = (bottom - top) * (right - left)
                    if non_floor_cnt == 0 and (
                        missing_cnt == 0
                        if config.max_cell_dropout_fraction == 0.0
                        else (
                            support_cnt >= config.min_cell_support_pixels
                            and area > 0
                            and (missing_cnt / area) <= config.max_cell_dropout_fraction
                        )
                    ):
                        state = OccupancyState.FREE
            states.append(state)
        cells.append(tuple(states))
    counts = {state: sum(row.count(state) for row in cells) for state in OccupancyState}
    refs = (rgb_evidence, depth_evidence, config.calibration_source)
    error = float(np.sqrt(np.mean(errors**2)))
    calibration = CalibrationEvidence(
        calibration_id=f"cal-{config.observation_id[:100]}",
        frame_id=grid.frame_id,
        floor_plane_id=config.floor_plane_id,
        pixel_to_floor_homography=tuple(tuple(map(float, row)) for row in homography),  # type: ignore[arg-type]
        evidence=refs,
        uncertainty=UncertaintyReport(
            assumptions=("Independent floor-control residuals are empirical.",),
            empirical_error_m=error,
            sample_count=len(errors),
            evidence=refs,
        ),
    )
    observation = SpatialObservation(
        observation_id=config.observation_id,
        captured_at=config.captured_at,
        frame_id=grid.frame_id,
        image=rgb_evidence,
        calibration=calibration,
        floor_occupancy=grid.grid(tuple(cells)),
        uncertainty=UncertaintyReport(
            assumptions=(
                GATE_ASSUMPTION,
                scene_assumption(config.scene_version),
                "Registered optical Z in metres. FREE requires full projected floor support.",
                "Elevated measured returns mark occupied cells in the declared height band.",
                "Subpixel and overhead hazards are unresolved by this planar model.",
            ),
            unknown_region_ids=tuple(
                run.region_id
                for run in runs(
                    tuple(
                        tuple("unobserved" if c is OccupancyState.UNKNOWN else "" for c in row)
                        for row in cells
                    )
                )
            ),
            empirical_error_m=error,
            sample_count=len(errors),
            evidence=refs,
        ),
    )
    return observation, DepthDiagnostics(
        control_rmse_m=error,
        control_max_error_m=float(errors.max()),
        control_count=len(errors),
        depth_sigma_m=config.depth_sigma_m,
        free_cells=counts[OccupancyState.FREE],
        occupied_cells=counts[OccupancyState.OCCUPIED],
        unknown_cells=counts[OccupancyState.UNKNOWN],
    )
