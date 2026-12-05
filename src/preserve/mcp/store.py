"""Session-isolated project store and safe artifact storage for the unified MCP server."""

import os
import re
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from uuid import uuid4

from pydantic import Field

from preserve.schemas import SpatialWorldState
from preserve.schemas.base import Contract, Identifier, PositiveInt, Text

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_safe_id(value: str, label: str) -> str:
    """Enforce strict identifier characters to prevent path traversal."""
    if not _SAFE_ID_RE.fullmatch(value):
        raise ValueError(f"{label} must match ^[A-Za-z0-9_-]{{1,64}}$")
    return value


def safe_resolve_within(root: Path, *parts: str) -> Path:
    """Resolve a path strictly inside root, rejecting any traversal outside root."""
    base = root.resolve()
    target = (base.joinpath(*parts)).resolve()
    if not target.is_relative_to(base) or target == base:
        raise ValueError("path escapes authorized root directory")
    return target


def default_trace_root() -> Path:
    return Path(os.getenv("PRESERVE_TRACE_DIR", "contextual-traces"))


class ProjectRecord(Contract):
    """Versioned project container isolated by project_id."""

    project_id: Identifier
    name: Text
    created_at: datetime
    revision: PositiveInt = 1
    world: SpatialWorldState | None = None
    artifact_ids: tuple[Identifier, ...] = ()


class ProjectStore:
    """Thread-safe, session-isolated in-memory project registry with safe artifact files."""

    def __init__(self, artifact_root: Path | None = None) -> None:
        self._lock = Lock()
        self._projects: dict[str, ProjectRecord] = {}
        self._artifact_root = artifact_root

    @property
    def artifact_root(self) -> Path:
        return self._artifact_root if self._artifact_root is not None else default_trace_root()

    def create_project(
        self,
        project_id: str,
        name: str,
        world: SpatialWorldState | None = None,
    ) -> ProjectRecord:
        pid = validate_safe_id(project_id, "project_id")
        if not name.strip() or len(name) > 200:
            raise ValueError("project name must be 1..200 characters")
        with self._lock:
            if pid in self._projects:
                raise ValueError(f"project {pid!r} already exists")
            record = ProjectRecord(
                project_id=pid,
                name=name.strip(),
                created_at=datetime.now(UTC),
                revision=1,
                world=world,
            )
            self._projects[pid] = record
            return record

    def get_project(self, project_id: str) -> ProjectRecord:
        pid = validate_safe_id(project_id, "project_id")
        with self._lock:
            record = self._projects.get(pid)
            if record is None:
                raise KeyError(f"unknown project {pid!r}")
            return record

    def update_world(self, project_id: str, world: SpatialWorldState) -> ProjectRecord:
        pid = validate_safe_id(project_id, "project_id")
        with self._lock:
            record = self._projects.get(pid)
            if record is None:
                raise KeyError(f"unknown project {pid!r}")
            updated = record.model_copy(update={"revision": record.revision + 1, "world": world})
            self._projects[pid] = updated
            return updated

    def save_artifact(
        self,
        project_id: str,
        artifact_name: str,
        payload_json: str,
    ) -> tuple[Identifier, Path]:
        pid = validate_safe_id(project_id, "project_id")
        aid = validate_safe_id(artifact_name, "artifact_id")
        root = self.artifact_root
        project_dir = safe_resolve_within(root, pid)
        project_dir.mkdir(parents=True, exist_ok=True)
        path = safe_resolve_within(root, pid, f"{aid}.json")
        tmp = safe_resolve_within(root, pid, f".{aid}.{uuid4().hex}.tmp")
        tmp.write_text(payload_json, encoding="utf-8")
        tmp.replace(path)
        with self._lock:
            record = self._projects.get(pid)
            if record is not None and aid not in record.artifact_ids:
                self._projects[pid] = record.model_copy(
                    update={"artifact_ids": (*record.artifact_ids, aid)}
                )
        return aid, path

    def load_artifact(self, project_id: str, artifact_id: str) -> str:
        pid = validate_safe_id(project_id, "project_id")
        aid = validate_safe_id(artifact_id, "artifact_id")
        path = safe_resolve_within(self.artifact_root, pid, f"{aid}.json")
        if not path.exists():
            raise FileNotFoundError(f"artifact {aid!r} not found in project {pid!r}")
        return path.read_text(encoding="utf-8")


class SafePathPolicy(Contract):
    """Validates image paths against an optional allow-listed root directory."""

    allowed_root: Text = Field(default="")

    @classmethod
    def check_image_path(cls, raw_path: str) -> Path:
        root_env = os.getenv("PRESERVE_ALLOWED_IMAGE_ROOT")
        candidate = Path(raw_path).resolve()
        if not candidate.exists() or not candidate.is_file():
            raise FileNotFoundError(f"image file does not exist: {raw_path}")
        if root_env:
            allowed = Path(root_env).resolve()
            if not candidate.is_relative_to(allowed):
                raise ValueError("image path is outside PRESERVE_ALLOWED_IMAGE_ROOT")
        return candidate
