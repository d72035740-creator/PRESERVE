"""Generate a tiny synthetic TUM-format archive and known floor annotations."""

import gzip
import hashlib
import json
import tarfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .acquire import sha256

FIXTURE = {
    "scene_id": "synthetic-floor",
    "split": "fixture",
    "source_url": "synthetic://preservebench/floor",
    "license": "PRESERVE-generated test data",
    "archive_root": "synthetic-floor",
    "max_bytes": 100_000,
    "camera": {
        "intrinsics": [50.0, 50.0, 39.5, 31.5],
        "distortion": [0.0] * 5,
        "depth_units_per_m": 5000,
    },
}


def png(pixels: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def generate(directory: Path) -> tuple[Path, Path, str]:
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    members = {}
    for index, timestamp in enumerate(("1.000000", "2.000000", "3.000000")):
        depth = np.full((64, 80), 10_000, dtype=np.uint16)
        depth[4:14, 4:18] = 7500
        depth[48:, 64:] = 0
        rgb = np.full((64, 80, 3), [180, 170, 160], dtype=np.uint8)
        rgb[4:14, 4:18] = [70, 100, 120]
        color_name, depth_name = f"rgb/{timestamp}.png", f"depth/{timestamp}.png"
        members[color_name] = png(rgb)
        members[depth_name] = png(depth)
        rows.append(
            {
                "timestamp": timestamp,
                "decision": "people_free" if index < 2 else "unreviewed",
                "rgb_sha256": hashlib.sha256(members[color_name]).hexdigest(),
                "depth_sha256": hashlib.sha256(members[depth_name]).hexdigest(),
                "floor_pixels": [[20, 20], [60, 20], [60, 40], [20, 40]],
                "holdout_floor_pixels": [[40, 32], [45, 36]],
            }
        )
    timestamps = [row["timestamp"] for row in rows]
    for directory_name in ("rgb", "depth"):
        members[f"{directory_name}.txt"] = "".join(
            f"{time} {directory_name}/{time}.png\n" for time in timestamps
        ).encode()
    members["groundtruth.txt"] = "".join(
        f"{time} {index * 0.1} 0 2 1 0 0 0\n" for index, time in enumerate(timestamps)
    ).encode()
    archive = directory / "synthetic-floor.tgz"
    with (
        archive.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
    ):
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name, data in sorted(members.items()):
                member = tarfile.TarInfo(f"synthetic-floor/{name}")
                member.size = len(data)
                tar.addfile(member, BytesIO(data))
    digest = sha256(archive)
    review = directory / "review.json"
    review.write_text(
        json.dumps(
            {
                "scene_id": FIXTURE["scene_id"],
                "archive_sha256": digest,
                "reviewer": "synthetic fixture generator",
                "frames": rows,
            }
        )
    )
    return archive, review, digest
