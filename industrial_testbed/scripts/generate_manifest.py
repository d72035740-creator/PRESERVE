"""Generate complete source and asset manifest with SHA-256 hashes for the Industrial Testbed."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(
    root: Path, presentation: Path | None = None, output: Path | None = None
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if any(part.startswith("_frames") or part == "__pycache__" for part in p.parts) or (
            rel == "validation/asset_manifest.json" or p.suffix in {".blend1", ".exr", ".pyc"}
        ):
            continue
        entries.append(
            {
                "path": rel,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )

    manifest = {
        "manifest_version": "1.0.0",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "testbed_id": "industrial_datacenter_switchgear_v1",
        "asset_attribution": {
            "geometry": "100% procedural Blender Python (bpy) generation by PRESERVE engineering.",
            "materials": (
                "100% procedural Cycles Principled BSDF shader graphs (no external textures)."
            ),
            "external_assets": "none for scene geometry and materials",
            "typography": "Lato when available, or DejaVu Sans for regenerated overlays.",
        },
        "file_count": len(entries),
        "files": entries,
    }
    if presentation is not None:
        manifest["reconciled_presentation"] = [
            {"path": p.name, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(presentation.iterdir())
            if p.is_file()
        ]
    out = output or root / "validation" / "asset_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presentation", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    m = build_manifest(root_dir, args.presentation, args.output)
    print(f"Wrote asset_manifest.json with {m['file_count']} files")
