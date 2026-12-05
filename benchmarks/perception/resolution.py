"""Measure CPU perception and fusion at several resolutions on labeled synthetic images."""

import argparse
import json
import subprocess
import sys
from math import sqrt
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPoint, box
from synthetic import BOX_HI, BOX_LO, GRID, SCENE, VIEWS, scene

from preserve.perception.cli import process_photo
from preserve.world_model.fusion import ConservativeFusion, FusionConfig
from preserve.world_model.grid import GridSpec

MODES = ("automatic", "human-assisted", "ground-truth-assisted")
MANUAL_FIELDS = ("floor_polygons", "floor_seeds", "occluder_polygons", "contact_segments")


def make_inputs(output, stress=False):
    traces = json.loads(Path(__file__).with_name("image_traces.json").read_text())
    for index, (camera, distortion) in enumerate(VIEWS, start=1):
        image, base, _ = scene(camera, distortion, floor_colored_box=stress)
        photo = output / f"synthetic-view-{index}.png"
        if not cv2.imwrite(str(photo), image):
            raise OSError(f"failed to write {photo}")
        for mode in ("automatic",) if stress else MODES:
            config = {**base, "assistance_mode": mode}
            if mode != "ground-truth-assisted":
                config = {key: value for key, value in config.items() if key not in MANUAL_FIELDS}
            if mode == "human-assisted":
                config.update(traces[",".join(map(str, camera))])
            (output / f"{mode}-view-{index}.json").write_text(json.dumps(config) + "\n")


def grid_at(cm):
    return GridSpec(
        frame_id=GRID.frame_id,
        origin=GRID.origin,
        resolution_m=cm / 100,
        width_cells=600 // cm,
        height_cells=400 // cm,
    )


def truth(camera):
    corners = np.asarray(
        [
            (x, y, z)
            for x in (BOX_LO[0], BOX_HI[0])
            for y in (BOX_LO[1], BOX_HI[1])
            for z in (BOX_LO[2], BOX_HI[2])
        ]
    )
    origin = np.asarray(camera)
    floor_rays = origin + (corners - origin) * (origin[2] / (origin[2] - corners[:, 2]))[:, None]
    shadow = MultiPoint(floor_rays[:, :2]).convex_hull
    edges = []
    for axis in range(2):
        if BOX_LO[axis] <= camera[axis] <= BOX_HI[axis]:
            continue
        start, end = BOX_LO[:2].copy(), BOX_HI[:2].copy()
        start[axis] = end[axis] = BOX_LO[axis] if camera[axis] < BOX_LO[axis] else BOX_HI[axis]
        edges.append(LineString([start, end]))
    return shadow, MultiLineString(edges)


def cell_geometry(cm, width, height):
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    left, right = x * cm / 100, (x + 1) * cm / 100
    bottom, top = y * cm / 100, (y + 1) * cm / 100
    return shapely.box(left, bottom, right, top), shapely.points(
        (left + right) / 2, (bottom + top) / 2
    )


def states(grid):
    return np.asarray([[cell.value for cell in row] for row in grid.cells])


def evaluate(photo_runs, fused, cm):
    grid = fused.world.occupancy
    cells, centres = cell_geometry(cm, grid.width_cells, grid.height_cells)
    footprint = box(*BOX_LO[:2], *BOX_HI[:2])
    box_area = shapely.area(shapely.intersection(cells, footprint))
    metrics = []
    for index, ((camera, _), result) in enumerate(zip(VIEWS, photo_runs, strict=True), start=1):
        shadow, contact = truth(camera)
        observed = states(result.observation.floor_occupancy)
        free, occupied = observed == "FREE", observed == "OCCUPIED"
        true_raster = shapely.intersects(cells, contact)
        occupied_errors = shapely.distance(centres[occupied], contact)
        overlap = shapely.area(shapely.intersection(cells, shadow))
        metrics.append(
            {
                "view": index,
                "free_cells": int(free.sum()),
                "occupied_cells": int(occupied.sum()),
                "false_free_footprint_cells": int((free & (box_area > 1e-12)).sum()),
                "false_free_shadow_cells": int((free & (overlap > 1e-12)).sum()),
                "contact_grid_only_max_center_error_m": float(
                    shapely.distance(centres[true_raster], contact).max()
                ),
                "occupied_max_center_error_m": float(occupied_errors.max())
                if len(occupied_errors)
                else None,
            }
        )
    cell_area = (cm / 100) ** 2
    return {
        "views": metrics,
        "cell_half_diagonal_m": sqrt(2) * cm / 200,
        "grid_only_footprint_overcoverage_m2": (
            float((box_area > 1e-12).sum()) * cell_area - footprint.area
        ),
        "fused_false_free_footprint_cells": int(
            ((states(grid) == "FREE") & (box_area > 1e-12)).sum()
        ),
    }


def process_memory_mib():
    if sys.platform.startswith("linux"):
        # VmHWM is scoped to the exec'ed worker. ru_maxrss can carry the renderer's
        # higher pre-exec watermark into every child and hide actual size differences.
        fields = {}
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("VmHWM", "VmRSS"):
                fields[key] = int(value.split()[0]) / 1024
        return fields["VmHWM"], fields["VmRSS"]
    rss = getrusage(RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024), None


def worker(output, mode, cm):
    cv2.setNumThreads(1)
    grid = grid_at(cm)
    destination = output / mode / f"{cm}cm"
    runs = []
    _, initial_rss_mib = process_memory_mib()
    started = perf_counter()
    for i in range(1, len(VIEWS) + 1):
        source = output / f"{mode}-view-{i}.json"
        config = json.loads(source.read_text())
        config["grid"] = grid.model_dump(mode="json")
        here = destination / f"view-{i}"
        here.mkdir(parents=True, exist_ok=True)
        config_path = here / "capture.json"
        config_path.write_text(json.dumps(config) + "\n")
        runs.append(process_photo(output / f"synthetic-view-{i}.png", config_path, here))
    fusion_start = perf_counter()
    fusion = ConservativeFusion(
        FusionConfig(
            world_id=f"synthetic-{mode}-{cm}", floor_plane_id="synthetic-z0", grid=grid, scene=SCENE
        )
    )
    fused = fusion.fuse_detailed(tuple(run.observation for run in runs))
    (destination / "world.json").write_text(fused.world.model_dump_json() + "\n")
    stopped = perf_counter()
    rss_mib, _ = process_memory_mib()
    return {
        "assistance_mode": mode,
        "resolution_cm": cm,
        "perception_seconds": fusion_start - started,
        "fusion_seconds": stopped - fusion_start,
        "peak_process_rss_mib": rss_mib,
        "initial_process_rss_mib": initial_rss_mib,
        "fused_unknown_m2": fused.unknown_area_m2,
        "fused_conflict_cells": fused.conflict_cells,
        **evaluate(runs, fused, cm),
    }


def run_worker(output, mode, cm):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        str(output),
        "--worker",
        mode,
        str(cm),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{mode} at {cm} cm worker failed:\n{result.stderr}")
    return json.loads(result.stdout)


def benchmark(output, repeats):
    output.mkdir(parents=True, exist_ok=True)
    make_inputs(output)
    stress = output / "floor-colored-box"
    stress.mkdir(exist_ok=True)
    make_inputs(stress, stress=True)
    groups = []
    for mode in MODES:
        for cm in (2, 5, 10):
            trials = [run_worker(output, mode, cm) for _ in range(repeats)]
            result = trials[0]
            for key in ("perception_seconds", "fusion_seconds", "peak_process_rss_mib"):
                result[key] = median(trial[key] for trial in trials)
            groups.append(result)
            print(
                f"{mode:22} {cm:2} cm  {result['perception_seconds']:.3f}s  "
                f"{result['peak_process_rss_mib']:.1f} MiB",
                flush=True,
            )
    metrics = {
        "synthetic": True,
        "repeat_count": repeats,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "results": groups,
        "floor_colored_box_stress": run_worker(stress, "automatic", 5),
    }
    (output / "resolution-metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", nargs=2, metavar=("MODE", "CM"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        mode, size = args.worker
        print(json.dumps(worker(args.output, mode, int(size))))
    elif args.repeats < 1:
        parser.error("at least one repeat is required")
    else:
        benchmark(args.output, args.repeats)
