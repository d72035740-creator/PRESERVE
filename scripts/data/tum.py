"""TUM RGB-D sequence adapter, also used by the synthetic TUM-format fixture."""

import tarfile
from bisect import bisect_left
from decimal import Decimal
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

# TUM File Formats, Freiburg 1 RGB calibration, OpenCV coefficient order.
FR1_CAMERA = {
    "intrinsics": [517.3, 516.5, 318.6, 255.3],
    "distortion": [0.2624, -0.9531, -0.0054, 0.0026, 1.1633],
    "depth_units_per_m": 5000,
}
METADATA = {"rgb.txt", "depth.txt", "groundtruth.txt"}


def extract(archive: Path, root: str, requested: set[str]) -> dict[str, bytes]:
    """Read exact regular members without writing archive paths to disk."""
    found: dict[str, bytes] = {}
    total = 0
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            path = PurePosixPath(member.name)
            if path.parts[:1] != (root,) or ".." in path.parts:
                continue
            key = PurePosixPath(*path.parts[1:]).as_posix()
            if key not in requested:
                continue
            total += member.size
            if not member.isfile() or key in found or member.size > 16 * 1024**2:
                raise ValueError(f"invalid or duplicate archive member {key}")
            if total > 256 * 1024**2:
                raise ValueError("selected members exceed extraction budget")
            reader = stream.extractfile(member)
            if reader is None:
                raise ValueError(f"unreadable archive member {key}")
            with reader:
                found[key] = reader.read()
    missing = requested - found.keys()
    if missing:
        raise ValueError(f"missing archive members: {sorted(missing)}")
    return found


def indexed(data: bytes, columns: int) -> list[tuple[Decimal, tuple[str, ...]]]:
    rows = []
    for line in data.decode().splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        timestamp = Decimal(fields[0])
        if len(fields) != columns or not timestamp.is_finite():
            raise ValueError("invalid TUM index row")
        rows.append((timestamp, tuple(fields[1:])))
    rows.sort()
    if not rows or len({time for time, _ in rows}) != len(rows):
        raise ValueError("empty index or duplicate timestamp")
    return rows


def nearest(rows, times, timestamp, tolerance):
    at = bisect_left(times, timestamp)
    match = min(rows[max(0, at - 1) : at + 1], key=lambda row: abs(row[0] - timestamp))
    if abs(match[0] - timestamp) > tolerance:
        raise ValueError(f"no synchronized sample for {timestamp}")
    return match


def select(archive: Path, root: str, *, timestamps: list[str] | None = None, count: int = 0):
    info = extract(archive, root, METADATA)
    rgb = dict(indexed(info["rgb.txt"], 2))
    depths = indexed(info["depth.txt"], 2)
    poses = indexed(info["groundtruth.txt"], 8)
    depth_times = [time for time, _ in depths]
    pose_times = [time for time, _ in poses]
    frames = []
    times = list(rgb) if timestamps is None else sorted(map(Decimal, timestamps))
    for value in times:
        if value not in rgb:
            raise ValueError(f"RGB timestamp {value} absent")
        color = rgb[value][0]
        try:
            depth_time, (depth,) = nearest(depths, depth_times, value, Decimal("0.020"))
            # Pose transforms the depth sample, so match against depth capture time.
            pose_time, pose = nearest(poses, pose_times, depth_time, Decimal("0.025"))
        except ValueError:
            if timestamps is not None:
                raise
            continue
        for name, directory in [(color, "rgb"), (depth, "depth")]:
            path = PurePosixPath(name)
            if len(path.parts) != 2 or path.parts[0] != directory or path.suffix != ".png":
                raise ValueError(f"unexpected {directory} member name")
        frames.append((str(value), color, str(depth_time), depth, str(pose_time), pose))
    if timestamps is None:
        if not 2 <= count <= len(frames):
            raise ValueError(f"requested {count} previews, found {len(frames)} synchronized frames")
        frames = [frames[(i + 1) * len(frames) // (count + 1)] for i in range(count)]
    return frames, extract(archive, root, {p for f in frames for p in (f[1], f[3])})


def camera_to_world(pose: tuple[str, ...]) -> np.ndarray:
    values = np.array(pose, dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError("invalid camera pose")
    norm = np.linalg.norm(values[3:])
    if not 0.99 <= norm <= 1.01:
        raise ValueError("invalid camera quaternion")
    x, y, z, w = values[3:] / norm
    transform = np.eye(4)
    transform[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    transform[:3, 3] = values[:3]
    return transform


def unproject(depth: np.ndarray, pixels: np.ndarray, camera: dict) -> np.ndarray:
    fx, fy, cx, cy = camera["intrinsics"]
    k1, k2, p1, p2, k3 = camera["distortion"]
    u, v = pixels.T
    xd, yd = (u - cx) / fx, (v - cy) / fy
    x, y = xd.copy(), yd.copy()
    for _ in range(15):
        r2 = x * x + y * y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        x, y = (
            (xd - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / radial,
            (yd - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / radial,
        )
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    error = np.hypot(
        x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x) - xd,
        y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y - yd,
    )
    if not np.isfinite(error).all() or np.any(error > 1e-5):
        raise ValueError("camera undistortion did not converge")
    z = depth[v, u] / camera["depth_units_per_m"]
    return np.column_stack([x * z, y * z, z])


def read_images(rgb_stream, depth_stream) -> np.ndarray:
    with (
        Image.open(rgb_stream, formats=["PNG"]) as rgb,
        Image.open(depth_stream, formats=["PNG"]) as depth,
    ):
        if rgb.mode != "RGB" or depth.mode not in {"I", "I;16", "I;16B"}:
            raise ValueError("expected RGB and 16-bit depth PNGs")
        if rgb.size != depth.size or rgb.width * rgb.height > 2_000_000:
            raise ValueError("invalid registered image dimensions")
        rgb.load()
        result = np.asarray(depth, dtype=np.int32)
    if result.min() < 0 or result.max() > 65535:
        raise ValueError("invalid depth samples")
    return result
