"""Session-isolated project store and safe artifact storage for the unified MCP server."""

import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from stat import S_ISREG
from threading import Lock
from uuid import uuid4

from pydantic import Field

from preserve.schemas import EvidenceReference, SpatialWorldState
from preserve.schemas.base import Contract, Identifier, PositiveInt, Text

_MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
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
        self._artifact_digests: dict[tuple[str, str], bytes] = {}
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
        if world is not None:
            self._validate_world_evidence(world)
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
        self._validate_world_evidence(world)
        with self._lock:
            record = self._projects.get(pid)
            if record is None:
                raise KeyError(f"unknown project {pid!r}")
            updated = record.model_copy(update={"revision": record.revision + 1, "world": world})
            self._projects[pid] = updated
            return updated

    @staticmethod
    def _validate_world_evidence(world: SpatialWorldState) -> None:
        by_id: dict[str, EvidenceReference] = {}
        for ref in (*world.evidence, *world.uncertainty.evidence):
            if by_id.setdefault(ref.evidence_id, ref) != ref:
                raise ValueError("world evidence IDs must identify one reference each")
            if ref.source_uri.startswith("urn:sha256:") and (
                ref.sha256 is None or ref.source_uri != f"urn:sha256:{ref.sha256}"
            ):
                raise ValueError("content-addressed evidence must match its declared SHA-256")

    def save_artifact(
        self,
        project_id: str,
        artifact_name: str,
        payload_json: str,
    ) -> tuple[Identifier, Path]:
        pid = validate_safe_id(project_id, "project_id")
        aid = validate_safe_id(artifact_name, "artifact_id")
        with self._lock:
            record = self._projects.get(pid)
            if record is None:
                raise KeyError(f"unknown project {pid!r}")
            if aid in record.artifact_ids:
                raise FileExistsError(f"artifact {aid!r} already exists in project {pid!r}")
            if len(payload_json) > _MAX_ARTIFACT_BYTES:
                raise ValueError("artifact exceeds the byte limit")
            payload = payload_json.encode("utf-8")
            if len(payload) > _MAX_ARTIFACT_BYTES:
                raise ValueError("artifact exceeds the byte limit")
            if not isinstance(json.loads(payload), dict):
                raise ValueError("artifact payload must be a JSON object")

            name = f"{aid}.json"
            tmp = f".{aid}.{uuid4().hex}.tmp"
            root = self.artifact_root.resolve()
            with self._project_directory(root, pid, create=True) as directory:
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                fd = os.open(tmp, flags, 0o600, dir_fd=directory)
                try:
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(payload)
                    # Publish the completed file atomically and fail if the name already exists.
                    os.link(tmp, name, src_dir_fd=directory, dst_dir_fd=directory)
                finally:
                    os.unlink(tmp, dir_fd=directory)
            self._artifact_digests[pid, aid] = sha256(payload).digest()
            self._projects[pid] = record.model_copy(
                update={"artifact_ids": (*record.artifact_ids, aid)}
            )
        return aid, root / pid / name

    def load_artifact(self, project_id: str, artifact_id: str) -> str:
        record = self.get_project(project_id)
        aid = validate_safe_id(artifact_id, "artifact_id")
        if aid not in record.artifact_ids:
            raise FileNotFoundError(f"artifact {aid!r} not registered in project {project_id!r}")
        with self._project_directory(self.artifact_root.resolve(), record.project_id) as directory:
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            fd = os.open(f"{aid}.json", flags, dir_fd=directory)
            with os.fdopen(fd, "rb") as stream:
                stat = os.fstat(stream.fileno())
                if not S_ISREG(stat.st_mode) or stat.st_size > _MAX_ARTIFACT_BYTES:
                    raise ValueError("artifact must be a regular file within the byte limit")
                data = stream.read(_MAX_ARTIFACT_BYTES + 1)
                if len(data) > _MAX_ARTIFACT_BYTES:
                    raise ValueError("artifact exceeds the byte limit")
        if sha256(data).digest() != self._artifact_digests[record.project_id, aid]:
            raise ValueError("artifact content does not match the registered digest")
        return data.decode("utf-8")

    @staticmethod
    @contextmanager
    def _project_directory(root: Path, project_id: str, *, create: bool = False) -> Iterator[int]:
        if create:
            root.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        root_fd = os.open(root, flags)
        try:
            if create:
                try:
                    os.mkdir(project_id, 0o700, dir_fd=root_fd)
                except FileExistsError:
                    pass
            project_fd = os.open(project_id, flags, dir_fd=root_fd)
            try:
                yield project_fd
            finally:
                os.close(project_fd)
        finally:
            os.close(root_fd)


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
