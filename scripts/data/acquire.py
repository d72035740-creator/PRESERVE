"""Acquire one allowlisted archive with an explicit SHA-256 and byte budget."""

import hashlib
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import urlopen


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(url: str, expected: str, limit: int, destination: Path) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or limit <= 0:
        raise ValueError("acquisition requires a pinned SHA-256 and positive byte budget")
    if urlsplit(url).scheme not in {"https", "file"}:
        raise ValueError("source must be HTTPS or an explicit local file")
    if destination.exists():
        if destination.stat().st_size > limit or sha256(destination) != expected:
            raise ValueError("existing archive fails size or checksum verification")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        staging = Path(temporary.name)
        try:
            digest = hashlib.sha256()
            size = 0
            with urlopen(url, timeout=30) as source:
                if urlsplit(source.geturl()).scheme != urlsplit(url).scheme:
                    raise ValueError("source redirected to a different protocol")
                while chunk := source.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise ValueError("archive exceeds byte budget")
                    digest.update(chunk)
                    temporary.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError("archive SHA-256 mismatch")
            temporary.close()
            staging.replace(destination)
        finally:
            staging.unlink(missing_ok=True)
