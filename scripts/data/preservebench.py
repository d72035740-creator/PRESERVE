"""PreserveBench dataset commands. Run as python -m scripts.data.preservebench."""

import argparse
import hashlib
import json
from pathlib import Path

from . import rohbau, tum
from .acquire import acquire
from .build import build, dump, verified_archive

MANIFEST = Path(__file__).resolve().parents[2] / "benchmarks" / "datasets" / "manifest.json"


def candidates(scene: dict, archive: Path, expected: str, output: Path, count: int) -> None:
    digest = verified_archive(scene, archive, expected)
    if not 2 <= count <= 60:
        raise ValueError("preview count must be between 2 and 60")
    frames, images = tum.select(archive, scene["archive_root"], count=count)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for timestamp, rgb, _, depth, _, _ in frames:
        for path in (rgb, depth):
            target = output / path
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(images[path])
        rows.append(
            {
                "timestamp": timestamp,
                "rgb_member": rgb,
                "depth_member": depth,
                "decision": "unreviewed",
                "rgb_sha256": hashlib.sha256(images[rgb]).hexdigest(),
                "depth_sha256": hashlib.sha256(images[depth]).hexdigest(),
                "floor_pixels": [],
                "holdout_floor_pixels": [],
            }
        )
    dump(
        output / "review.json",
        {
            "scene_id": scene["scene_id"],
            "archive_sha256": digest,
            "reviewer": "",
            "frames": rows,
        },
    )


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    catalog = manifest["scenes"] + manifest["scan_references"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["acquire", "candidates", "build"])
    parser.add_argument("scene", choices=[item["scene_id"] for item in catalog])
    parser.add_argument("archive", type=Path, help="scan cache directory or TUM archive file")
    parser.add_argument("--sha256", help="explicit pin when the catalog has no verified digest")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    scene = next(item for item in catalog if item["scene_id"] == args.scene)
    if scene["split"] == "scan_reference":
        if args.sha256 or args.review or args.command == "candidates":
            parser.error("scan reference uses catalog hashes and publisher labels")
        if args.command == "acquire":
            for source in scene["files"].values():
                acquire(
                    source["source_url"],
                    source["archive_sha256"],
                    source["max_bytes"],
                    args.archive / source["filename"],
                )
        elif args.output is None:
            parser.error("--output is required")
        else:
            rohbau.build_scan(scene, args.archive, args.output)
        return
    pinned = scene["archive_sha256"]
    if pinned and args.sha256 and pinned != args.sha256:
        parser.error("provided checksum conflicts with the catalog pin")
    expected = pinned or args.sha256
    if not expected:
        parser.error("this source has no verified catalog hash; pass a separately verified SHA-256")
    if args.command == "acquire":
        acquire(scene["source_url"], expected, scene["max_bytes"], args.archive)
    elif args.output is None:
        parser.error("--output is required")
    elif args.command == "candidates":
        candidates(scene, args.archive, expected, args.output, args.count)
    elif args.review is None:
        parser.error("--review is required to build")
    else:
        build(scene, args.archive, args.review, expected, args.output)


if __name__ == "__main__":
    main()
