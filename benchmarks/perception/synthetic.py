"""Reproduce the Sprint 1A synthetic perspective benchmark and its diagnostics."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from preserve.perception.cli import process_photo
from preserve.schemas import OccupancyState, SpatialObservation
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec
from preserve.world_model.scene import StaticScene

WIDTH, HEIGHT = 960, 720
SCENE = StaticScene.model_validate_json(
    '{"scene_version":"synthetic-static-1","valid_from":"2026-12-05T00:00:00Z",'
    '"valid_until":"2026-12-05T01:00:00Z"}'
)
INTRINSICS = np.array([[785.0, 0, 480], [0, 785, 360], [0, 0, 1]])
BOX_LO = np.array([2.45, 1.55, 0.0])
BOX_HI = np.array([3.45, 2.45, 0.95])
FLOOR_HI = np.array([6.0, 4.0])
MARKERS = ((0.85, 0.85), (4.85, 0.85), (4.85, 3.05), (0.85, 3.05))
HOLDOUT = (
    (1.35, 1.8),
    (4.5, 2.15),
    (3.9, 3.15),
    (1.95, 0.55),
    (2.2, 3.1),
    (0.5, 2.25),
    (5.5, 2.1),
    (2.9, 0.7),
    (2.9, 3.6),
    (1.55, 3.35),
    (4.5, 0.4),
)
GRID = GridSpec.model_validate_json(
    '{"frame_id":"synthetic-site","origin":{"x_m":0,"y_m":0},'
    '"resolution_m":0.1,"width_cells":60,"height_cells":40}'
)


VIEWS = (
    ((0.1, -2.7, 3.5), (-0.18, 0.035, 0.001, -0.001, 0.0)),
    ((5.8, 6.9, 3.8), (0.075, -0.028, -0.001, 0.001, 0.0)),
    ((-1.7, 3.9, 4.7), (0.0, 0.0, 0.0, 0.0, 0.0)),
)


def scene(camera_xyz, distortion, *, floor_colored_box=False):
    """Render pixel rays against a 6 × 4 m floor and an opaque 3-D box."""
    camera = np.asarray(camera_xyz, dtype=np.float64)
    distortion = np.asarray(distortion, dtype=np.float64)
    forward = np.array([3.0, 2.0, 0.0]) - camera
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.array([right, np.cross(forward, right), forward])
    rod, _ = cv2.Rodrigues(rotation)
    translation = -rotation @ camera

    def pixel(points):
        projected, _ = cv2.projectPoints(
            np.asarray(points, dtype=np.float64), rod, translation, INTRINSICS, distortion
        )
        return projected.reshape(-1, 2)

    def floor3(points):
        return [(*point, 0.0) for point in points]

    u, v = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    normalized = cv2.undistortPointsIter(
        np.stack((u, v), axis=-1).astype(np.float64).reshape(-1, 1, 2),
        INTRINSICS,
        distortion,
        np.eye(3),
        np.eye(3),
        (3, 40, 1e-10),
    ).reshape(HEIGHT, WIDTH, 2)
    rays = np.dstack((normalized, np.ones_like(u))) @ rotation
    with np.errstate(divide="ignore", invalid="ignore"):
        floor_depth = -camera[2] / rays[..., 2]
        xy = (camera + floor_depth[..., None] * rays)[..., :2]
        axis_lo = (BOX_LO - camera) / rays
        axis_hi = (BOX_HI - camera) / rays
    entrance = np.minimum(axis_lo, axis_hi).max(axis=-1)
    exit_ = np.maximum(axis_lo, axis_hi).min(axis=-1)
    hit = (entrance > 0) & (exit_ >= entrance) & ((entrance < floor_depth) | (floor_depth < 0))
    floor = (floor_depth > 0) & np.all((xy >= 0) & (xy <= FLOOR_HI), axis=-1)
    image = np.full((HEIGHT, WIDTH, 3), (53, 43, 38), dtype=np.uint8)
    image[floor] = (171, 189, 204)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    surface = camera + entrance[..., None] * rays
    top = hit & np.isclose(surface[..., 2], BOX_HI[2])
    image[hit] = (82, 101, 161)
    image[top] = (95, 126, 194)
    if floor_colored_box:
        image[hit] = (171, 189, 204)
    contours, _ = cv2.findContours(hit.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    silhouettes = [
        cv2.approxPolyDP(contour, 1, True).reshape(-1, 2).tolist() for contour in contours
    ]
    contact = []
    for axis in (0, 1):
        boundary = BOX_LO[axis] if camera[axis] < BOX_LO[axis] else BOX_HI[axis]
        if BOX_LO[axis] <= camera[axis] <= BOX_HI[axis]:
            continue
        a, b = BOX_LO.copy(), BOX_LO.copy()
        a[axis] = boundary
        b[axis] = boundary
        b[1 - axis] = BOX_HI[1 - axis]
        # Sample straight world edges before lens projection to preserve distortion curvature.
        contact.append(pixel(np.linspace(a, b, 20)).tolist())
    markers = []
    for marker_id, (x, y) in enumerate(MARKERS):
        side = 0.31
        texel = (xy - [x, y]) / side
        marker_pixels = floor & ~hit & np.all((texel >= 0) & (texel < 1), axis=-1)
        px, py = (texel[marker_pixels] * 120).astype(int).T
        texture = cv2.aruco.generateImageMarker(dictionary, marker_id, 120)
        image[marker_pixels] = texture[119 - py, px, None]
        corners = [(x, y + side), (x + side, y + side), (x + side, y), (x, y)]
        markers.append({"marker_id": marker_id, "floor_corners_m": corners})

    visible_checks = []
    for floor_m, point in zip(HOLDOUT, pixel(floor3(HOLDOUT)), strict=True):
        px, py = np.rint(point).astype(int)
        if 0 <= px < WIDTH and 60 <= py < HEIGHT and tuple(image[py, px]) == (171, 189, 204):
            visible_checks.append((floor_m, point.tolist()))
    assert len(visible_checks) >= 7
    (first_m, first_px), (second_m, second_px) = visible_checks[-2:]
    config = {
        "grid": GRID.model_dump(mode="json"),
        "floor_plane_id": "synthetic-z0",
        "captured_at": "2026-12-05T00:00:00Z",
        "scene_version": SCENE.scene_version,
        "assistance_mode": "ground-truth-assisted",
        "intrinsics_matrix": INTRINSICS.tolist(),
        "distortion": distortion.tolist(),
        "markers": markers,
        "holdout": [{"pixel": point, "floor_m": floor_m} for floor_m, point in visible_checks[:5]],
        "distances": [
            {
                "first_pixel": first_px,
                "second_pixel": second_px,
                "measured_m": float(np.linalg.norm(np.subtract(first_m, second_m))),
            }
        ],
        "floor_seeds": [point for _, point in visible_checks[:2]],
        "max_floor_fraction": 0.98,
        "occluder_polygons": silhouettes,
        "contact_segments": contact,
        "synthetic": True,
    }
    cv2.putText(
        image, "SYNTHETIC", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA
    )
    elevated = np.array([[BOX_LO[0], BOX_LO[1], BOX_HI[2]]])
    return image, config, pixel(elevated)[0]


def hidden_centres(camera_xyz):
    """Analytically test rays to cell centres against the true box before the floor."""
    x, y = np.meshgrid(np.arange(GRID.width_cells), np.arange(GRID.height_cells))
    floor = np.stack(
        ((x + 0.5) * GRID.resolution_m, (y + 0.5) * GRID.resolution_m, np.zeros_like(x)), axis=-1
    )
    camera = np.asarray(camera_xyz)
    rays = floor - camera
    with np.errstate(divide="ignore", invalid="ignore"):
        first, second = (BOX_LO - camera) / rays, (BOX_HI - camera) / rays
    entrance = np.minimum(first, second).max(axis=-1)
    exit_ = np.maximum(first, second).min(axis=-1)
    return (entrance > 0) & (entrance < 1) & (exit_ >= entrance)


def run(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    observations: list[SpatialObservation] = []
    measurements = []
    for index, (camera, distortion) in enumerate(VIEWS, start=1):
        name = f"synthetic-view-{index}"
        image, config, elevated_px = scene(camera, distortion)
        photo = output / f"{name}.png"
        config_path = output / f"{name}.json"
        cv2.imwrite(str(photo), image)
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        started = perf_counter()
        result = process_photo(photo, config_path, output / name)
        elapsed = perf_counter() - started
        wrong_floor = result.calibration.floor_points((tuple(elevated_px),))[0]
        grid = result.observation.floor_occupancy
        assert grid is not None
        false_free = sum(
            grid.cells[row][col] is OccupancyState.FREE
            for row in range(GRID.height_cells)
            for col in range(GRID.width_cells)
            if (bounds := GRID.bounds(row, col))[0] < BOX_HI[0]
            and bounds[2] > BOX_LO[0]
            and bounds[1] < BOX_HI[1]
            and bounds[3] > BOX_LO[1]
        )
        hidden = hidden_centres(camera)
        false_free_hidden = sum(
            grid.cells[row][col] is OccupancyState.FREE
            for row, col in zip(*np.nonzero(hidden), strict=True)
        )
        measurements.append(
            {
                "view": name,
                "camera_xyz_m": camera,
                "fit_corners": len(result.calibration.fit_errors_px),
                "fit_rmse_px": float(np.sqrt(np.mean(np.square(result.calibration.fit_errors_px)))),
                "max_holdout_point_error_m": max(result.calibration.holdout_errors_m),
                "holdout_distance_error_m": result.calibration.distance_errors_m[0],
                "wrong_elevated_projection_error_m": float(
                    np.linalg.norm(wrong_floor - BOX_LO[:2])
                ),
                "false_free_cells_overlapping_true_box": false_free,
                "false_free_with_occluded_centres": false_free_hidden,
                "occluded_cells": sum(
                    label.value == "occluded" for row in result.floor.labels for label in row
                ),
                "photo_processing_s": elapsed,
            }
        )
        observations.append(result.observation)
    fusion = ConservativeFusion(
        FusionConfig(
            world_id="synthetic-world", floor_plane_id="synthetic-z0", grid=GRID, scene=SCENE
        )
    )
    fused = fusion.fuse_detailed(tuple(observations))
    (output / "synthetic-world.json").write_text(fused.world.model_dump_json(indent=2) + "\n")
    palette = {"FREE": (64, 159, 54), "OCCUPIED": (47, 54, 224), "UNKNOWN": (80, 80, 80)}
    merged = np.asarray(
        [[palette[state.value] for state in row] for row in fused.world.occupancy.cells],
        dtype=np.uint8,
    )[::-1]
    cv2.imwrite(
        str(output / "synthetic-fused.png"),
        cv2.resize(merged, (900, 600), interpolation=cv2.INTER_NEAREST),
    )
    metrics = {
        "synthetic": True,
        "views": measurements,
        "single_view_unknown_area_m2": {
            f"synthetic-view-{i}": dict(fused.input_unknown_area_m2)[obs.observation_id]
            for i, obs in enumerate(observations, start=1)
        },
        "fused_unknown_area_m2": fused.unknown_area_m2,
        "fused_conflict_cells": fused.conflict_cells,
        "verified_uncertainty_bound_m": None,
    }
    (output / "synthetic-metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
