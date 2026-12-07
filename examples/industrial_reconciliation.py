"""Stage corrected industrial observations and run the operational MCP replay."""

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from preserve.industrial.boundary import guard_source_tree
from preserve.industrial.isolation import stage_tree


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("survey", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--blocked", nargs=2, type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        from examples.industrial_integration import run

        assert args.blocked
        guard_source_tree("industrial scientific boundary", tuple(args.blocked))
        asyncio.run(
            run(
                args.worker / "observations",
                args.worker / "survey",
                args.worker / "records",
                args.checkpoint,
                args.output,
                blocked=tuple(args.blocked),
            )
        )
        return

    from preserve.industrial.isolation import copy_regular
    from preserve.industrial.observations import SURVEY, read_metadata

    repo = Path(__file__).resolve().parents[1]
    asset = repo / "industrial_testbed"
    survey = args.survey.resolve(strict=True)
    weights = args.checkpoint.absolute()
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=True)
    plan = json.loads((asset / "project_context/sensor_plan.json").read_bytes())
    captures = [(scene, cam) for scene, cameras in plan["captures"].items() for cam in cameras]
    with TemporaryDirectory(prefix="industrial-input-", dir=output.parent) as tmp:
        staged = Path(tmp) / "inputs"
        stage_tree(asset, staged, captures)
        for metadata in sorted((survey / SURVEY).glob("*/observation_metadata.json")):
            cam = metadata.parent.name
            read_metadata(survey, SURVEY, cam)
            for name in ("observation_metadata.json", "depth.npy", "rgb.png"):
                copy_regular(metadata.parent / name, staged / "survey" / SURVEY / cam / name)
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                str(weights),
                str(survey),
                str(output),
                "--worker",
                str(staged),
                "--blocked",
                str(asset),
                str(survey),
            ],
            cwd=staged,
            env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1"},
            check=True,
        )


if __name__ == "__main__":
    main()
