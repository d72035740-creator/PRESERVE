"""Loader and inspection helper for PRESERVE synthetic scenes."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from .spec import SceneManifest, SceneStateId


@dataclass(frozen=True)
class LoadedSyntheticScene:
    """Resolved paths and validated manifest for a generated synthetic scene."""

    scene_dir: Path
    manifest_path: Path
    rgb_path: Path
    depth_path: Path
    segmentation_path: Path
    topdown_path: Path
    manifest: SceneManifest


def load_manifest(manifest_path: Path) -> SceneManifest:
    """Read and validate a scene ``manifest.json`` file."""
    return SceneManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def load_scene(scene_dir: Path) -> LoadedSyntheticScene:
    """Load a single synthetic scene directory and resolve all artifact paths."""
    manifest_path = scene_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    return LoadedSyntheticScene(
        scene_dir=scene_dir,
        manifest_path=manifest_path,
        rgb_path=scene_dir / manifest.artifacts.rgb_image,
        depth_path=scene_dir / manifest.artifacts.depth_map,
        segmentation_path=scene_dir / manifest.artifacts.segmentation_mask,
        topdown_path=scene_dir / manifest.artifacts.topdown_schematic,
        manifest=manifest,
    )


def discover_scenes(root_dir: Path) -> list[LoadedSyntheticScene]:
    """Discover and load all valid synthetic scenes under ``root_dir``."""
    if not root_dir.exists():
        return []
    order = {state.value: idx for idx, state in enumerate(SceneStateId)}
    scenes: list[LoadedSyntheticScene] = []
    for child in root_dir.iterdir():
        if child.is_dir() and (child / "manifest.json").is_file():
            scenes.append(load_scene(child))
    scenes.sort(key=lambda s: order.get(s.manifest.scene_state.state_id.value, 999))
    return scenes


def summarize_scenes(root_dir: Path) -> list[dict[str, object]]:
    """Return a JSON-serializable summary of available synthetic scenes."""
    rows: list[dict[str, object]] = []
    for scene in discover_scenes(root_dir):
        m = scene.manifest
        rows.append(
            {
                "scenario_id": m.scenario_id,
                "state_id": m.scene_state.state_id.value,
                "render_backend": m.render_backend,
                "accessible": m.scene_state.accessible,
                "uncertainty_status": m.scene_state.uncertainty_status,
                "collective_blocking": m.scene_state.collective_blocking,
                "obstacle_count": len(m.obstacles),
                "camera_id": m.camera_extrinsics.camera_id,
                "rgb_path": str(scene.rgb_path),
                "depth_path": str(scene.depth_path),
                "segmentation_path": str(scene.segmentation_path),
                "topdown_path": str(scene.topdown_path),
                "manifest_path": str(scene.manifest_path),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List and inspect PRESERVE synthetic scenes.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("assets/synthetic_scenes"),
        help="Directory containing generated synthetic scenes.",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    args = parser.parse_args(argv)

    summary = summarize_scenes(args.dir)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    if not summary:
        print(f"No synthetic scenes found in {args.dir}")
        return 1
    for row in summary:
        print(
            f"{str(row['state_id']):25s} | accessible={str(row['accessible']):5s} | "
            f"uncertainty={str(row['uncertainty_status']):16s} | "
            f"obstacles={row['obstacle_count']} | rgb={row['rgb_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
