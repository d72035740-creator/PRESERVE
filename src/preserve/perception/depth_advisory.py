"""Calibrated geometry anchors for advisory-only relative depth."""

from typing import Annotated

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import Field, FiniteFloat

from preserve.schemas import OccupancyState, SpatialObservation
from preserve.schemas.base import Contract, Identifier, Nonnegative
from preserve.world_model.grid import GridSpec

from .rgbd import RegisteredDepthConfig

Unit = Annotated[FiniteFloat, Field(ge=0, le=1)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
MIN_ANCHORS = 32
MAX_RELATIVE_RMSE = 0.20


class CellPrior(Contract):
    row: Annotated[int, Field(ge=0)]
    column: Annotated[int, Field(ge=0)]
    clear_score: Unit


class DepthAdvisory(Contract):
    observation_id: Identifier
    rgb_sha256: Digest
    prediction_sha256: Digest
    grid: GridSpec
    fit_count: Annotated[int, Field(ge=MIN_ANCHORS)]
    holdout_count: Annotated[int, Field(ge=MIN_ANCHORS)]
    holdout_relative_rmse: Nonnegative
    reliability: Unit
    cells: Annotated[tuple[CellPrior, ...], Field(max_length=5000)]

    @property
    def usable(self) -> bool:
        return bool(
            self.cells and 0 < self.reliability and self.holdout_relative_rmse < MAX_RELATIVE_RMSE
        )


def fit_inverse_depth(
    prediction: NDArray[np.float64],
    measured: NDArray[np.float64],
) -> tuple[float, float, int, int, float] | None:
    """Fit an affine inverse-depth model and score spatially disjoint anchor samples."""
    rows, cols = np.indices(measured.shape)
    valid = np.isfinite(measured) & (measured > 0.15) & np.isfinite(prediction)
    sampled = valid & (rows % 8 == 0) & (cols % 8 == 0)
    split = (rows // 8 + 2 * (cols // 8)) % 5
    fit = sampled & (split != 0)
    holdout = sampled & (split == 0)
    n_fit, n_holdout = int(fit.sum()), int(holdout.sum())
    if min(n_fit, n_holdout) < MIN_ANCHORS:
        return None
    z = measured[fit]
    p = prediction[fit]
    if float(np.std(p)) < 1e-5 or float(np.std(1 / z)) < 0.01:
        return None
    design = np.column_stack((p, np.ones_like(p)))
    coeff = np.linalg.lstsq(design, 1 / z, rcond=None)[0]
    residual = np.abs(design @ coeff - 1 / z)
    inliers = residual <= np.quantile(residual, 0.9)
    slope, offset = map(float, np.linalg.lstsq(design[inliers], 1 / z[inliers], rcond=None)[0])
    inv_z = slope * prediction[holdout] + offset
    if slope <= 0 or np.any(inv_z <= 0):
        return None
    error = float(np.sqrt(np.mean((1 / (inv_z * measured[holdout]) - 1) ** 2)))
    if not np.isfinite(error):
        return None
    return slope, offset, n_fit, n_holdout, error


def clear_advisory_score(relative_gap: float, reliability: float) -> float:
    """Bound the advisory adjustment toward or away from floor-like agreement."""
    return 0.5 + 0.25 * reliability * min(1.0, max(-1.0, 1 - relative_gap / 0.12))


def align_advisory(
    prediction: NDArray[np.float32],
    depth: NDArray[np.float64],
    config: RegisteredDepthConfig,
    observation: SpatialObservation,
    prediction_sha256: str,
) -> DepthAdvisory | None:
    """Sample aligned model depth only on currently UNKNOWN cell-center rays."""
    floor = observation.floor_occupancy
    image_hash = observation.image.sha256
    if floor is None or image_hash is None:
        return None
    height, width = depth.shape
    enlarged = np.asarray(
        cv2.resize(prediction, (width, height), interpolation=cv2.INTER_LINEAR),
        dtype=np.float64,
    )
    fit = fit_inverse_depth(enlarged, depth)
    if fit is None:
        return None
    slope, offset, n_fit, n_holdout, error = fit
    reliability = max(0.0, 1 - error / MAX_RELATIVE_RMSE)
    grid = config.grid
    camera = np.linalg.inv(np.asarray(config.camera_to_site))
    projection = np.asarray(config.intrinsics) @ camera[:3, [0, 1, 3]]
    cells = []
    if reliability:
        for row, values in enumerate(floor.cells):
            for column, value in enumerate(values):
                if value is not OccupancyState.UNKNOWN:
                    continue
                x0, y0, x1, y1 = grid.bounds(row, column)
                u, v, z = projection @ np.array([(x0 + x1) / 2, (y0 + y1) / 2, 1.0])
                if z <= 0:
                    continue
                px, py = round(float(u / z)), round(float(v / z))
                if not (0 <= px < width and 0 <= py < height):
                    continue
                inv_z = slope * float(enlarged[py, px]) + offset
                if inv_z <= 0:
                    continue
                # Floor-like relative agreement is merely a ranking signal.
                relative_gap = abs(1 / (inv_z * z) - 1)
                score = clear_advisory_score(relative_gap, reliability)
                cells.append(CellPrior(row=row, column=column, clear_score=score))
    return DepthAdvisory(
        observation_id=observation.observation_id,
        rgb_sha256=image_hash,
        prediction_sha256=prediction_sha256,
        grid=grid,
        fit_count=n_fit,
        holdout_count=n_holdout,
        holdout_relative_rmse=error,
        reliability=reliability,
        cells=tuple(cells[:5000]),
    )
