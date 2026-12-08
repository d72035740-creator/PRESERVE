"""Generate SHA-256 asset manifest for PreserveBench-Industrial."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parent
    entries = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith("__pycache__") or rel == "results/asset_manifest.json":
            continue
        entries.append({"path": rel, "size_bytes": p.stat().st_size, "sha256": _sha256(p)})

    manifest = {
        "benchmark_id": "PreserveBench-Industrial-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "file_count": len(entries),
        "files": entries,
    }
    out = root / "results" / "asset_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({len(entries)} files)")


if __name__ == "__main__":
    main()
