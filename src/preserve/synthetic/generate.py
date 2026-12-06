"""CLI and programmatic entrypoint to generate PRESERVE synthetic construction scenes."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from .manifest import build_manifest
from .presentation import generate_presentation_assets
from .renderer import (
    DEPTH_UNITS_PER_M,
    render_gt_depth_and_segmentation,
    render_scene_software,
)
from .spec import SCENARIO_FAMILY_ID, SceneManifest, SceneStateId, build_scenario_family

BackendChoice = Literal["auto", "blender", "software"]


def generate_scenes(
    output_dir: Path,
    *,
    backend: BackendChoice = "auto",
    states: tuple[str, ...] | None = None,
    samples: int = 48,
) -> list[SceneManifest]:
    """Generate the 6-state synthetic scenario family into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    blender_bin = shutil.which("blender")

    use_blender = backend == "blender" or (backend == "auto" and blender_bin is not None)
    if backend == "blender" and blender_bin is None:
        raise RuntimeError(
            "Blender binary not found on PATH. Use --backend software or install Blender."
        )

    selected_specs = [
        spec for spec in build_scenario_family() if states is None or spec.state_id.value in states
    ]

    manifests: list[SceneManifest] = []
    if use_blender and blender_bin is not None:
        script_path = Path(__file__).with_name("blender_scene.py")
        with tempfile.TemporaryDirectory(prefix="preserve_blender_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            spec_json = tmp_path / "specs.json"
            results_json = tmp_path / "results.json"
            spec_json.write_text(
                json.dumps([s.model_dump(mode="json") for s in selected_specs], indent=2),
                encoding="utf-8",
            )
            cmd = [
                blender_bin,
                "--background",
                "--python",
                str(script_path),
                "--",
                "--spec-json",
                str(spec_json),
                "--output",
                str(output_dir),
                "--samples",
                str(samples),
                "--results-json",
                str(results_json),
            ]
            subprocess.run(cmd, check=True)
            render_results = {
                row["state_id"]: row for row in json.loads(results_json.read_text(encoding="utf-8"))
            }

        for spec in selected_specs:
            scene_dir = output_dir / spec.state_id.value
            render_gt_depth_and_segmentation(spec, scene_dir)
            r_info = render_results[spec.state_id.value]
            manifest = build_manifest(
                spec,
                render_backend="blender",
                render_device=str(r_info["render_device"]),
                render_time_s=float(r_info["render_time_s"]),
                overview_image="overview.png" if (scene_dir / "overview.png").is_file() else None,
                smartphone_image=(
                    "smartphone_view.png" if (scene_dir / "smartphone_view.png").is_file() else None
                ),
                blend_file="scene.blend" if (scene_dir / "scene.blend").is_file() else None,
                depth_units_per_m=DEPTH_UNITS_PER_M,
            )
            (scene_dir / "manifest.json").write_text(
                manifest.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
            manifests.append(manifest)
    else:
        for spec in selected_specs:
            manifest = render_scene_software(spec, output_dir / spec.state_id.value)
            manifests.append(manifest)

    generate_presentation_assets(output_dir, manifests)

    index_payload = {
        "scenario_family_id": SCENARIO_FAMILY_ID,
        "scene_count": len(manifests),
        "scenes": [
            {
                "scenario_id": m.scenario_id,
                "state_id": m.scene_state.state_id.value,
                "accessible": m.scene_state.accessible,
                "uncertainty_status": m.scene_state.uncertainty_status,
                "collective_blocking": m.scene_state.collective_blocking,
                "render_backend": m.render_backend,
                "render_device": m.render_device,
                "render_time_s": m.render_time_s,
                "manifest_path": f"{m.scene_state.state_id.value}/manifest.json",
                "rgb_path": f"{m.scene_state.state_id.value}/{m.artifacts.rgb_image}",
                "depth_path": f"{m.scene_state.state_id.value}/{m.artifacts.depth_map}",
                "segmentation_path": (
                    f"{m.scene_state.state_id.value}/{m.artifacts.segmentation_mask}"
                ),
                "topdown_path": (f"{m.scene_state.state_id.value}/{m.artifacts.topdown_schematic}"),
            }
            for m in manifests
        ],
    }
    (output_dir / "index.json").write_text(
        json.dumps(index_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate PRESERVE synthetic construction-interior scenes."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("assets/synthetic_scenes"),
        help="Destination directory for generated scene folders and manifests.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "blender", "software"),
        default="auto",
        help="Rendering backend (auto uses Blender if available, else Python software 3D).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=48,
        help="Cycles render samples per image when using Blender.",
    )
    parser.add_argument(
        "--states",
        nargs="*",
        choices=[s.value for s in SceneStateId],
        default=None,
        help="Optional subset of scene states to generate.",
    )
    args = parser.parse_args(argv)
    manifests = generate_scenes(
        args.output,
        backend=args.backend,
        states=tuple(args.states) if args.states else None,
        samples=args.samples,
    )
    for m in manifests:
        t_str = f"{m.render_time_s:.2f}s" if m.render_time_s is not None else "-"
        print(
            f"[synthetic] {m.scene_state.state_id.value:24s} "
            f"backend={m.render_backend:18s} device={m.render_device:6s} "
            f"time={t_str:7s} accessible={str(m.scene_state.accessible):5s} "
            f"uncertainty={m.scene_state.uncertainty_status}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
