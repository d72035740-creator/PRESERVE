"""Create an explicit sensor-and-project input tree for the operational replay."""

from collections.abc import Iterable
from pathlib import Path
from shutil import copyfile

from .observations import observation_folder, read_metadata

RECORDS = ("project_context.json", "planned_partitions.json", "sensor_plan.json")


def copy_regular(source: Path, target: Path) -> None:
    if not source.is_file() or source.is_symlink() or source.resolve() != source.absolute():
        raise ValueError(f"non-regular or aliased input: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, target)


def stage_tree(
    source: Path,
    destination: Path,
    captures: Iterable[tuple[str, str]],
) -> None:
    """Copy only exact allowlisted inputs. Never walk presentation or evaluator trees."""
    source = source.absolute()
    destination.mkdir()
    for record in RECORDS:
        copy_regular(source / "project_context" / record, destination / "records" / record)
    root = source / "observations"
    for scene, camera in captures:
        meta, _ = read_metadata(root, scene, camera)
        if meta.files.depth_npy is None or meta.files.depth_npy.path != "depth.npy":
            raise ValueError("P0 replay requires declared float32 depth.npy")
        folder = observation_folder(root, scene, camera)
        for name in ("observation_metadata.json", "rgb.png", "depth.npy"):
            copy_regular(folder / name, destination / "observations" / scene / camera / name)
