"""Prepare people-free archived Middlebury stereo views for the physical test."""

import argparse
import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from preserve.mcp.physical import PhysicalInput
from preserve.perception.rgbd import FloorCheck, RegisteredDepthConfig
from preserve.schemas import EvidenceReference, MetricPoint
from preserve.world_model.grid import GridSpec

SOURCES = {
    "Motorcycle": "86676850791286c01600cf84448db6c2bb2afee9be9ad7f32e05c4bf89ddeb26",
    "Playtable": "7c4c6a803304aacd7ea5f4610adb1a0350754aeb5dbdb49a08aa90deb021d81e",
}
SOURCE_ROOT = "https://vision.middlebury.edu/stereo/data/scenes2014"
EPOCH = datetime(2000, 1, 1, tzinfo=UTC)  # Logical archive replay order only.


def fingerprint(data: bytes) -> str:
    return sha256(data).hexdigest()


def _report(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _perspective(units: dict[str, str], view: int) -> np.ndarray:
    return np.array(
        [
            [float(value) for value in row.split()]
            for row in units[f"cam{view}"].strip("[]").split(";")
        ]
    )


def _depth(data: bytes, k: np.ndarray, units: dict[str, str]) -> np.ndarray:
    stream = BytesIO(data)
    if stream.readline().strip() != b"Pf":
        raise ValueError("expected grayscale PFM")
    width, height = map(int, stream.readline().split())
    scale = float(stream.readline())  # sign gives byte order; disparities already in pixels
    disp = np.flipud(
        np.frombuffer(stream.read(), dtype="<f4" if scale < 0 else ">f4").reshape(height, width)
    )
    divisor = disp + float(units["doffs"])
    depth = np.zeros(disp.shape, dtype=np.float32)
    np.divide(
        k[0, 0] * float(units["baseline"]) / 1000,
        divisor,
        out=depth,
        where=np.isfinite(disp) & (divisor > 0),
    )
    return depth


def _points(k: np.ndarray, depth: np.ndarray, uv: np.ndarray) -> np.ndarray:
    return (np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(k).T) * depth[uv[:, 1], uv[:, 0], None]


def _view_pixels(x: tuple[int, int], y: tuple[int, int], step: int) -> np.ndarray:
    return np.array([(u, v) for v in range(*y, step) for u in range(*x, step)])


def prepare(scene: str, archive: Path, output: Path, grid: GridSpec) -> tuple[PhysicalInput, ...]:
    expected_sha = SOURCES[scene]
    with archive.open("rb") as stream:
        import hashlib

        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError("archive SHA-256 differs from the frozen sources")
    output.mkdir(parents=True, exist_ok=True)
    folder = f"{scene}-perfect"
    source_url = f"{SOURCE_ROOT}/zip/{folder}.zip"
    with ZipFile(archive) as bundle:
        calibration_data = bundle.read(f"{folder}/calib.txt")
        units = dict(line.split("=", 1) for line in calibration_data.decode().splitlines())
        rgb = [bundle.read(f"{folder}/im{i}.png") for i in range(2)]
        pfms = [bundle.read(f"{folder}/disp{i}.pfm") for i in range(2)]
    matrices = [_perspective(units, i) for i in range(2)]
    baseline_m = float(units["baseline"]) / 1000
    # Pixel decimation uses the exact coordinates (4u, 4v) in both modalities.
    images = [cv2.imdecode(np.frombuffer(blob, np.uint8), 1)[::4, ::4] for blob in rgb]
    depths = [_depth(blob, matrices[i], units)[::4, ::4].copy() for i, blob in enumerate(pfms)]
    for k in matrices:
        k[:2] /= 4

    height, width = depths[0].shape
    # The two fixed, disjoint bottom-image windows are visible floor in these scenes.
    fit_uv = _view_pixels(
        (width * 10 // 100, width * 40 // 100), (height * 85 // 100, height * 94 // 100), 5
    )
    fit = _points(matrices[0], depths[0], fit_uv)
    fit = fit[fit[:, 2] > 0]
    origin = fit.mean(axis=0)
    normal = np.linalg.svd(fit - origin, full_matrices=False)[2][-1]
    if normal[1] > 0:
        normal = -normal
    right = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
    right /= np.linalg.norm(right)
    rotation = np.stack((right, np.cross(normal, right), normal))
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[2, 3] = -normal @ origin

    check_uv = _view_pixels(
        (width * 15 // 100, width * 70 // 100), (height * 94 // 100, height * 98 // 100), 16
    )
    check = _points(matrices[0], depths[0], check_uv)
    check = check[check[:, 2] > 0]
    expected_xy = (check @ rotation.T + transform[:3, 3])[:, :2]
    disclosure = {
        "scene": scene,
        "archive_sha256": expected_sha,
        "source_url": source_url,
        "calibration_sha256": fingerprint(calibration_data),
        "native_rgb_sha256": [fingerprint(blob) for blob in rgb],
        "native_pfm_sha256": [fingerprint(blob) for blob in pfms],
        "left_camera_to_floor": transform.tolist(),
        "fit_pixels_decimated": fit_uv.tolist(),
        "holdout_pixels_decimated": check_uv.tolist(),
        "fit_count": len(fit),
        "fit_vertical_rmse_m": float(np.sqrt(np.mean(((fit - origin) @ normal) ** 2))),
        "calibration_basis": "Left disparity floor fit and disjoint image-position controls. "
        "Right checks use left-view XY and the publisher's stereo baseline.",
        "time_basis": "One stereo pair from a static archive. Replay timestamps are logical.",
    }
    _report(output / f"{scene}-calibration.json", disclosure)
    calibration_bytes = (output / f"{scene}-calibration.json").read_bytes()
    calibration_ref = EvidenceReference(
        evidence_id=f"middlebury-{scene}-calibration",
        source_uri=source_url,
        sha256=fingerprint(calibration_bytes),
        description="Derived floor calibration and publisher stereo registration provenance.",
    )

    requests = []
    for i, (k, image, depth) in enumerate(zip(matrices, images, depths, strict=True)):
        center = np.array([i * baseline_m, 0.0, 0.0])
        camera_pose = transform.copy()
        camera_pose[:3, 3] += rotation @ center
        reprojection = (check - center) @ k.T
        uv = np.rint(reprojection[:, :2] / reprojection[:, 2, None]).astype(int)
        controls = tuple(
            FloorCheck(
                pixel_xy=(int(u), int(v)), floor_xy_m=MetricPoint(x_m=float(x), y_m=float(y))
            )
            for (u, v), (x, y) in zip(uv, expected_xy, strict=True)
            if 0 <= u < width and 0 <= v < height and depth[v, u] > 0
        )
        label = f"{scene}-view-{i}"
        rgb_path, depth_path = output / f"{label}.png", output / f"{label}.npy"
        if not cv2.imwrite(str(rgb_path), image):
            raise OSError(f"failed to write {rgb_path}")
        np.save(depth_path, depth, allow_pickle=False)
        config = RegisteredDepthConfig.model_validate_json(
            json.dumps(
                {
                    "observation_id": label,
                    "captured_at": (EPOCH + timedelta(seconds=i)).isoformat(),
                    "scene_version": f"middlebury-{scene}",
                    "floor_plane_id": f"{scene}-floor",
                    "grid": grid.model_dump(mode="json"),
                    "intrinsics": k.tolist(),
                    "camera_to_site": camera_pose.tolist(),
                    "checks": [control.model_dump(mode="json") for control in controls],
                    "max_control_error_m": 0.04,
                    "floor_band_m": 0.017,
                    "minimum_obstacle_height_m": 0.04,
                    "maximum_obstacle_height_m": 0.65,
                    "calibration_source": calibration_ref.model_dump(mode="json"),
                },
            )
        )
        request = PhysicalInput(
            rgb_path=rgb_path.name,
            rgb=EvidenceReference(
                evidence_id=f"{label}-rgb",
                source_uri=f"{SOURCE_ROOT}/datasets/{folder}/im{i}.png",
                sha256=fingerprint(rgb_path.read_bytes()),
                description="Public Middlebury physical RGB, decimated on the source pixel grid.",
            ),
            depth_path=depth_path.name,
            depth=EvidenceReference(
                evidence_id=f"{label}-depth",
                source_uri=f"{SOURCE_ROOT}/datasets/{folder}/disp{i}.pfm",
                sha256=fingerprint(depth_path.read_bytes()),
                description="Publisher structured-light disparity converted to optical Z metres.",
            ),
            config=config,
        )
        _report(output / f"{label}.json", request.model_dump(mode="json"))
        requests.append(request)
    return tuple(requests)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SOURCES)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(
        args.scene,
        args.archive,
        args.output,
        GridSpec(
            frame_id=f"{args.scene}-metric-floor",
            origin=MetricPoint(x_m=-0.65, y_m=1.35 if args.scene == "Playtable" else 2.15),
            resolution_m=0.05,
            width_cells=28,
            height_cells=20,
        ),
    )


if __name__ == "__main__":
    main()
