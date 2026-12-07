"""Auditable Python I/O boundary for the staged industrial scientific replay."""

import os
import sys
from pathlib import Path


def guard_source_tree(reason: str, roots: tuple[Path, ...]) -> None:
    """Deny opens and directory enumeration of unstaged fixture trees in this process."""
    blocked = tuple(root.resolve() for root in roots)

    def audit(event: str, args: tuple[object, ...]) -> None:
        if event not in {"open", "os.scandir", "os.listdir", "os.chdir"} or not args:
            return
        target = args[0]
        if not isinstance(target, (str, bytes, os.PathLike)):
            return
        # realpath resolves aliases without opening the candidate path.
        resolved = Path(os.path.realpath(os.fsdecode(target)))
        if any(resolved.is_relative_to(root) for root in blocked):
            raise PermissionError(f"{reason}: access denied to {resolved}")

    sys.addaudithook(audit)
