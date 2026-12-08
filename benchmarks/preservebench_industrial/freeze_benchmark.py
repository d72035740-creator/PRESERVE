"""Freeze PreserveBench-Industrial specs, labels, camera offers, and dev/held-out split."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.preservebench_industrial.specs import export_frozen_benchmark


def main() -> None:
    root = Path(__file__).resolve().parent
    cfg_dir = root / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    payload = export_frozen_benchmark()
    payload["frozen_at_utc"] = datetime.now(UTC).isoformat()

    frozen_path = cfg_dir / "frozen_benchmark.json"
    frozen_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    frozen_path.write_bytes(frozen_bytes)
    frozen_sha = hashlib.sha256(frozen_bytes).hexdigest()

    scenarios = payload["scenarios"]
    dev_ids = [s["scenario_id"] for s in scenarios if s["split"] == "dev"]
    held_ids = [s["scenario_id"] for s in scenarios if s["split"] == "held_out"]

    split_manifest = {
        "benchmark_id": payload["benchmark_id"],
        "frozen_benchmark_sha256": frozen_sha,
        "frozen_at_utc": payload["frozen_at_utc"],
        "dev_environments": ["substation", "hospital_mech", "data_centre"],
        "held_out_environments": ["manufacturing_plant", "multistorey_floor"],
        "dev_scenario_count": len(dev_ids),
        "held_out_scenario_count": len(held_ids),
        "total_scenario_count": len(scenarios),
        "dev_scenarios": dev_ids,
        "held_out_scenarios": held_ids,
    }
    (cfg_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Froze {len(scenarios)} scenarios "
        f"(dev={len(dev_ids)}, held_out={len(held_ids)}) sha256={frozen_sha[:12]}"
    )


if __name__ == "__main__":
    main()
