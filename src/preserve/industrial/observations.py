"""Translate calibrated industrial sensor files without opening evaluator assets."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import AwareDatetime, Field

from preserve.mcp.physical import PhysicalInput
from preserve.perception.rgbd import FloorCheck, RegisteredDepthConfig, decode_optical_depth
from preserve.schemas import EvidenceReference, MetricPoint
from preserve.schemas.base import Contract, Identifier
from preserve.schemas.spatial import Matrix3
from preserve.world_model.grid import GridSpec

GRID = GridSpec(
    frame_id="site",
    origin=MetricPoint(x_m=0, y_m=0),
    resolution_m=0.25,
    width_cells=96,
    height_cells=64,
)
SURVEY = "industrial-pre-delivery-survey"
FLOOR = "industrial-z0"
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Row4 = tuple[float, float, float, float]
Transform = tuple[Row4, Row4, Row4, Row4]
NATIVE_ENCODING = "m (float32 NPY primary; PNG uint16 = 2000 units/m)"


class FileReference(Contract):
    path: Literal["rgb.png", "depth.png", "depth.npy", "depth.exr"]
    sha256: Digest


class SensorFiles(Contract):
    rgb_png: FileReference
    depth_png: FileReference | None = None
    depth_npy: FileReference | None = None
    depth_exr: FileReference | None = None


class Resolution(Contract):
    width: Annotated[int, Field(ge=32, le=4096)]
    height: Annotated[int, Field(ge=32, le=4096)]


class SensorMetadata(Contract):
    observation_id: Identifier
    scene_id: Identifier
    camera_id: Identifier
    captured_at_utc: AwareDatetime
    synthetic_notice: str
    depth_provenance: Literal["idealized_synthetic_raycast_z_depth"]
    coordinate_frame: Literal["site_z_up_right_handed_si_m"]
    camera_optical_frame: Literal["opencv_pinhole (+X right, +Y down, +Z forward)"]
    units: dict[str, str]
    resolution_px: Resolution
    intrinsics_matrix_K: Matrix3
    world_to_camera: Transform
    camera_to_world: Transform
    pixel_to_floor_homography: Matrix3
    perturbation_params: dict[str, float]
    files: SensorFiles


def sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def observation_folder(root: Path, scene: str, camera: str) -> Path:
    parts = (scene, camera)
    if any(
        not part or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in part)
        for part in parts
    ):
        raise ValueError("invalid scene or camera path")
    path = root / scene / camera
    if path.resolve() != root.resolve() / scene / camera:
        raise ValueError("sensor directories must be real directories inside the observation root")
    return path


def _read(path: Path, size_limit: int) -> bytes:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > size_limit:
        raise ValueError(f"unexpected sensor file: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(size_limit + 1)
    if len(data) > size_limit:
        raise ValueError(f"sensor file exceeds its byte limit: {path.name}")
    return data


def read_metadata(root: Path, scene: str, camera: str) -> tuple[SensorMetadata, str]:
    payload = _read(observation_folder(root, scene, camera) / "observation_metadata.json", 24_000)
    m = SensorMetadata.model_validate_json(payload)
    if (m.scene_id, m.camera_id, m.observation_id) != (scene, camera, f"{scene}__{camera}"):
        raise ValueError("sensor metadata identity differs from its directory")
    encoding = (
        "m (NPY float32 optical axis Z)" if m.files.depth_npy else "m (PNG uint16 = 5000 units/m)"
    )
    accepted = {encoding, NATIVE_ENCODING} if m.files.depth_npy else {encoding}
    if (
        set(m.units) != {"length", "depth"}
        or m.units["length"] != "m"
        or m.units["depth"] not in accepted
    ):
        raise ValueError("unrecognized metric depth units")
    w2c = np.array(m.world_to_camera)
    c2w = np.array(m.camera_to_world)
    camera_matrix = np.array(m.intrinsics_matrix_K)
    h = np.array(m.pixel_to_floor_homography)
    hcheck = h @ camera_matrix @ w2c[:3, [0, 1, 3]]
    if (
        not np.allclose(w2c @ c2w, np.eye(4), atol=1e-8)
        or not np.allclose(c2w[3], [0, 0, 0, 1], atol=1e-8)
        or not np.allclose(c2w[:3, :3].T @ c2w[:3, :3], np.eye(3), atol=1e-8)
        or not np.isclose(np.linalg.det(c2w[:3, :3]), 1)
        or not np.allclose(hcheck, np.eye(3) * hcheck[2, 2], atol=1e-8)
        or hcheck[2, 2] == 0
        or not np.allclose(camera_matrix[2], [0, 0, 1], atol=1e-8)
        or min(camera_matrix[0, 0], camera_matrix[1, 1]) <= 0
    ):
        raise ValueError("inconsistent camera transform, intrinsics or floor homography")
    return m, sha(payload)


def _controls(d: NDArray[np.float64], meta: SensorMetadata) -> tuple[FloorCheck, ...]:
    # Controls test registered depth/camera self-consistency conditional on visible
    # planar returns. They are explicitly not independent surveyed landmarks.
    H = np.asarray(meta.pixel_to_floor_homography)
    Kinv = np.linalg.inv(np.asarray(meta.intrinsics_matrix_K))
    camera = np.asarray(meta.camera_to_world)
    h, w = d.shape
    vs, us = np.mgrid[0:h:8, 0:w:8]
    pixels = np.stack((us, vs, np.ones_like(us)), axis=-1)
    rays = pixels @ Kinv.T @ camera[:3, :3].T
    z = d[vs, us]
    height = camera[2, 3] + rays[..., 2] * z
    picks = []
    min_downward = 0.20 if meta.units["depth"] == NATIVE_ENCODING else 0.02
    for row in np.array_split(np.arange(vs.shape[0]), 6):
        for col in np.array_split(np.arange(us.shape[1]), 6):
            selected = np.ix_(row, col)
            eligible = (
                (rays[..., 2][selected] < -min_downward)
                & (z[selected] > 0)
                & (abs(height[selected]) <= 0.008)
            )
            locations = np.argwhere(eligible)
            if not len(locations):
                continue
            yi, xi = locations[len(locations) // 2]
            u, v = int(us[row[yi], col[xi]]), int(vs[row[yi], col[xi]])
            px, py, weight = H @ [u, v, 1]
            picks.append(
                FloorCheck(
                    pixel_xy=(u, v),
                    floor_xy_m=MetricPoint(x_m=float(px / weight), y_m=float(py / weight)),
                )
            )
    return tuple(picks)


@dataclass(frozen=True)
class StagedCapture:
    request: PhysicalInput
    saturated_pixels: int


def stage_capture(
    root: Path,
    scene: str,
    camera: str,
    output: Path,
    *,
    grid: GridSpec = GRID,
    scene_version: str | None = None,
    conditional_planar_support: bool = False,
) -> StagedCapture:
    m, metadata_sha = read_metadata(root, scene, camera)
    folder = observation_folder(root, scene, camera)
    depth_info = m.files.depth_npy or m.files.depth_png
    expected_depth = "depth.npy" if m.files.depth_npy else "depth.png"
    if depth_info is None or depth_info.path != expected_depth or m.files.rgb_png.path != "rgb.png":
        raise ValueError("only RGB PNG and optical-depth PNG/NPY inputs are supported")
    rgb = _read(folder / "rgb.png", 20_000_000)
    raw = _read(folder / expected_depth, 140_000_000)
    if sha(rgb) != m.files.rgb_png.sha256 or sha(raw) != depth_info.sha256:
        raise ValueError("sensor digest mismatch")
    size = (m.resolution_px.height, m.resolution_px.width)
    image = cv2.imdecode(np.frombuffer(rgb, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.shape != (*size, 3):
        raise ValueError("RGB does not match the declared sensor raster")
    saturated = 0
    if expected_depth == "depth.png":
        depth = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.dtype != np.uint16 or depth.shape != size:
            raise ValueError("expected a co-registered uint16 optical depth PNG")
        saturated = int((depth == 65535).sum())
        optical = np.where(depth == 65535, 0, depth).astype(np.float64) / 5000
    else:
        if m.units["depth"] == NATIVE_ENCODING:
            from io import BytesIO

            array = np.load(BytesIO(raw), allow_pickle=False)
            if not isinstance(array, np.ndarray) or array.dtype != np.dtype("float32"):
                raise ValueError("corrected industrial depth must be float32")
        optical = decode_optical_depth(raw)
        if optical.shape != size:
            raise ValueError("optical depth does not match the declared sensor raster")
    checks = _controls(optical, m)
    prefix = m.observation_id
    source = f"urn:preserve:industrial:{scene}:{camera}"
    cal_source = EvidenceReference(
        evidence_id=f"{prefix}:cal",
        source_uri=f"{source}:metadata",
        sha256=metadata_sha,
        description="Synthetic camera metadata with self-consistency checks against sensor depth.",
    )
    output.mkdir(parents=True, exist_ok=True)
    rgb_name, depth_name = f"{prefix}.png", f"{prefix}.npy"
    (output / rgb_name).write_bytes(rgb)
    np.save(output / depth_name, optical.astype(np.float32), allow_pickle=False)
    config = RegisteredDepthConfig(
        observation_id=prefix,
        captured_at=m.captured_at_utc,
        scene_version=scene_version or scene,
        floor_plane_id=FLOOR,
        grid=grid,
        intrinsics=m.intrinsics_matrix_K,
        camera_to_site=m.camera_to_world,
        checks=checks,
        max_control_error_m=0.05 if m.units["depth"] == NATIVE_ENCODING else 0.25,
        floor_band_m=0.10 if conditional_planar_support else 0.025,
        minimum_obstacle_height_m=0.12 if conditional_planar_support else 0.055,
        maximum_obstacle_height_m=4.6 if scene == SURVEY else 2.4,
        calibration_source=cal_source,
    )
    return StagedCapture(
        PhysicalInput(
            rgb_path=rgb_name,
            rgb=EvidenceReference(
                evidence_id=f"{prefix}:rgb",
                source_uri=f"{source}:rgb",
                sha256=sha(rgb),
                description="Synthetic Blender RGB sensor render.",
            ),
            depth_path=depth_name,
            depth=EvidenceReference(
                evidence_id=f"{prefix}:depth",
                source_uri=f"{source}:depth",
                sha256=sha((output / depth_name).read_bytes()),
                description=(
                    f"Ideal optical Z. Source SHA-256 {depth_info.sha256}. Saturation excluded."
                ),
            ),
            config=config,
        ),
        saturated,
    )
