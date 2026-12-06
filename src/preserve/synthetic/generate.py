"""CLI and programmatic entrypoint to generate PRESERVE synthetic construction scenes."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Literal

from .renderer import render_scene_software
from .spec import SCENARIO_FAMILY_ID, SceneManifest, SceneStateId, build_scenario_family

BackendChoice = Literal["auto", "blender", "software"]


def generate_scenes(
    output_dir: Path,
    *,
    backend: BackendChoice = "auto",
    states: tuple[str, ...] | None = None,
) -> list[SceneManifest]:
    """Generate the 6-state synthetic scenario family into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    blender_bin = shutil.which("blender")

    use_blender = backend == "blender" or (backend == "auto" and blender_bin is not None)
    if backend == "blender" and blender_bin is None:
        raise RuntimeError(
            "Blender binary not found on PATH. Use --backend software or install Blender."
        )

    manifests: list[SceneManifest] = []
    if use_blender and blender_bin is not None:
        script_path = Path(__file__).with_name("blender_scene.py")
        cmd = [
            blender_bin,
            "--background",
            "--python",
            str(script_path),
            "--",
            "--output",
            str(output_dir),
        ]
        if states:
            cmd.extend(["--states", *states])
        subprocess.run(cmd, check=True)
        for spec in build_scenario_family():
            if states is not None and spec.state_id.value not in states:
                continue
            manifest_path = output_dir / spec.state_id.value / "manifest.json"
            manifests.append(SceneManifest.model_validate_json(manifest_path.read_text("utf-8")))
    else:
        for spec in build_scenario_family():
            if states is not None and spec.state_id.value not in states:
                continue
            manifest = render_scene_software(spec, output_dir / spec.state_id.value)
            manifests.append(manifest)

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
    )
    for m in manifests:
        print(
            f"[synthetic] {m.scene_state.state_id.value:24s} "
            f"backend={m.render_backend:18s} "
            f"accessible={str(m.scene_state.accessible):5s} "
            f"uncertainty={m.scene_state.uncertainty_status}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
